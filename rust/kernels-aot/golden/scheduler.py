# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Scheduler goldens: the reference scheduler's step sequences under
synthetic loads (Phase 5, Baustein 4).

The route's model and KV-cache config come from `kv_manager.py`
(`reference_engine`). Per scenario this script builds a fresh scheduler of
the class the engine core uses (`AsyncScheduler`) and runs the engine core's
loop with a batch queue of two (`step_with_batch_queue`) against a fake
worker that samples one token per row unless the row is a prefill chunk.
Requests arrive and are aborted at the start of a loop iteration, as the
engine core's input queue would deliver them.

Logged per scenario, in order:
- arrivals and aborts;
- every `schedule()`: the plan (scheduled tokens in plan order, new
  requests with their blocks, running requests with their new blocks,
  finished and preempted ids, blocks to zero), the fake worker's tokens for
  it, and the scheduler's state afterwards (queues, per-request counters,
  free blocks);
- every `update_from_output()`: the engine-core outputs (new tokens, finish
  and stop reasons, the first one's prefill statistics) and the state
  afterwards.

The loads are the KV-manager scenarios plus stop criteria, aborts, prompt
logprobs, a prompt at the model's length limit and a queue under
preemption; a subset runs again with the long-prefill threshold the
launcher sets with DFlash (2560, from TP4 512). With a pool per group
(NVFP4 KV) the loads that need a small shared pool give way to ones with
small group pools (`group_pool_scenarios`), and the states hold every pool's
free blocks.

Writes OUT/config.json and OUT/<scenario>.json.

Test-time only; the Rust runtime does not use Python.
"""
import json
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kv_manager import (  # noqa: E402
    B,
    STOP_TOKEN,
    engine_args_parser,
    out_token,
    prompt_tokens,
    reference_engine,
    req,
    scenarios as kv_scenarios,
)

EOS_TOKEN = 2
# `long_prefill_token_threshold` as the launcher derives it with DFlash and
# more than one sequence: 2560, from TP4 512 (launcher.sh:5301-5306); and as
# the 4xT10 profile `qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image`
# sets it: 1024.
THRESHOLDS = (2560, 1024, 512)
THRESHOLD_SCENARIOS = ("chunks_and_decode", "twins_same_step", "junction", "concurrent",
                       "preempt", "stops", "preempt_queue")

DEFAULTS = {"eos_at": None, "repeat": None, "min_tokens": 0, "repetition": None,
            "ignore_eos": False, "prompt_logprobs": None, "prompt_logprob_start": None,
            "abort_at": None, "prefix_of": None}


def sreq(rid, segments, max_tokens, *, seed, at=None, after=None, salt=None, stop_at=None,
         **extra):
    unknown = set(extra) - set(DEFAULTS)
    assert not unknown, unknown
    spec = {**DEFAULTS, **req(rid, segments, max_tokens, seed=seed, at=at, after=after,
                              salt=salt, stop_at=stop_at)}
    spec.update(extra)
    return spec


def scheduler_scenarios(max_num_seqs, max_model_len):
    out = []
    for sc in kv_scenarios(max_num_seqs):
        out.append({**sc, "requests": [{**DEFAULTS, **r} for r in sc["requests"]]})
    # Each stop criterion of `check_stop`, in its order.
    out.append({"name": "stops", "num_blocks": None, "requests": [
        sreq("s0", [(220, 3000)], 10, at=0, seed=150, stop_at=0),
        sreq("s1", [(221, 1500)], 10, at=0, seed=151, eos_at=4),
        sreq("s2", [(222, 800)], 6, at=1, seed=152, eos_at=2, ignore_eos=True),
        sreq("s3", [(223, 2200)], 1, at=1, seed=153),
        sreq("s4", [(224, 600)], 2, at=2, seed=154),
        sreq("s5", [(225, 1000)], 40, at=3, seed=155, repeat=[3, 2], repetition=[4, 1, 3]),
        sreq("s6", [(226, 1000)], 40, at=4, seed=156, repeat=[3, 2], repetition=[4, 1, 3],
             min_tokens=12),
        sreq("s7", [(227, 700)], 10, at=5, seed=157, eos_at=2, min_tokens=5),
        sreq("s8", [(228, 500)], 8, at=6, seed=158, stop_at=7),
    ]})
    # Aborts while waiting, prefilling, decoding and after the end.
    out.append({"name": "aborts", "num_blocks": None, "requests": [
        sreq("a0", [(210, 9000)], 20, at=0, seed=160, abort_at=2),
        sreq("a1", [(211, 2000)], 20, at=0, seed=161, abort_at=0),
        sreq("a2", [(212, 3000)], 50, at=0, seed=162, abort_at=12),
        sreq("a3", [(213, 500)], 3, at=1, seed=163, abort_at=40),
        sreq("a4", [(214, 4000)], 10, at=1, seed=164, abort_at=3),
        sreq("a5", [(215, 2500)], 5, after="a2", seed=165),
        sreq("a6", [(216, 1000)], 30, at=2, seed=166, abort_at=5),
    ]})
    # Prompt logprobs: no prefix-cache reads, or none before the first
    # scored row.
    out.append({"name": "logprobs", "num_blocks": None, "requests": [
        sreq("g0", [(230, 5000)], 4, at=0, seed=170),
        sreq("g1", [(230, 5000)], 4, after="g0", seed=171, prompt_logprobs=1),
        sreq("g2", [(230, 5000)], 4, after="g1", seed=172, prompt_logprobs=1,
             prompt_logprob_start=2500),
        sreq("g3", [(230, 5000)], 4, after="g2", seed=173),
        sreq("g4", [(231, 3000)], 6, at=0, seed=174, prompt_logprobs=0),
    ]})
    # The model's length limit: a prompt three tokens short of it, then one
    # whose limit is its max_tokens, after a hit on the first.
    out.append({"name": "full_length", "num_blocks": None, "requests": [
        sreq("f0", [(250, max_model_len - 3)], 10, at=0, seed=180),
        sreq("f1", [(250, max_model_len - B - 5)], B + 5, after="f0", seed=181),
    ]})
    # Preemption with requests waiting behind it and their output in flight.
    queue = [sreq(f"q{n}", [(240 + n, 8 * B - 5)], 14, at=n, seed=190 + n) for n in range(3)]
    queue += [
        sreq("q3", [(243, 500)], 30, at=3, seed=193),
        sreq("q4", [(244, 3 * B)], 6, at=4, seed=194),
        sreq("q5", [(240, 8 * B - 5)], 4, after="q0", seed=195),
    ]
    out.append({"name": "preempt_queue", "num_blocks": 46, "requests": queue})
    # A conversation goes on: the next prompt holds the answer. Its first
    # block is prompt, its second was filled by the answer in the request's
    # last steps, ended by its length limit or by a stop token.
    out.append({"name": "continuation", "num_blocks": None, "requests": [
        sreq("t0", [(260, 2 * B - 100)], 101, at=0, seed=200),
        sreq("t1", [(261, 600)], 4, after="t0", seed=201, prefix_of=["t0", 101]),
        sreq("t2", [(262, 2 * B - 50)], 60, at=0, seed=202, stop_at=50),
        sreq("t3", [(263, 300)], 4, after="t2", seed=203, prefix_of=["t2", 51]),
    ]})
    # A request preempted after its output passed a block boundary resumes
    # without prefix hits (prompt logprobs): its prefill runs over its
    # outputs, aligned up to the last chunk.
    out.append({"name": "preempt_resume", "num_blocks": 20, "requests": [
        sreq("u0", [(270, 2 * B - 300)], 400, at=0, seed=210),
        sreq("u1", [(271, 4000)], 400, at=1, seed=211, prompt_logprobs=1),
    ]})
    for sc in out:
        sc["threshold"] = 0
    base = {sc["name"]: sc for sc in out}
    for thr in THRESHOLDS:
        for name in THRESHOLD_SCENARIOS:
            out.append({**base[name], "name": f"{name}@{thr}", "threshold": thr})
    return out


def group_pool_scenarios(scenarios, config):
    """The loads for a pool per group: those that keep the route's counts,
    and with more than one sequence some whose pools hold less than the
    sequences need. The main group is the one that grows by blocks."""
    counts = config["num_blocks_per_group"]
    main = [i for i, g in enumerate(config["groups"]) if g["manager"] == "FullAttentionManager"]
    assert len(main) == 1 and config["groups"][main[0]]["block_size"] == B, config["groups"]
    out = [sc for sc in scenarios if sc["num_blocks"] is None]
    if config["max_num_seqs"] < 2:
        return out

    def limits(main_blocks, others=None):
        return [1 + (main_blocks if i == main[0] else others or n - 1)
                for i, n in enumerate(counts)]

    # Two requests of eight blocks each run; the main pool has no block for
    # the ninth of either: preemption, though the other pools have room.
    pair = [sreq(f"m{n}", [(300 + n, 8 * B - 5)], 14, at=n, seed=230 + n) for n in range(3)]
    out.append({"name": "main_limit", "num_blocks": limits(16), "threshold": 0,
                "requests": pair})
    # The second request does not fit the main pool next to the first, a
    # third one behind it would.
    out.append({"name": "main_admission", "num_blocks": limits(9), "threshold": 0, "requests": [
        sreq("n0", [(310, 5 * B)], 20, at=0, seed=240),
        sreq("n1", [(311, 6 * B)], 10, at=1, seed=241),
        sreq("n2", [(312, 500)], 10, at=1, seed=242),
    ]})
    # The state pools hold one request, the main pool many.
    out.append({"name": "state_limit", "num_blocks": limits(counts[main[0]] - 1, others=1),
                "threshold": 0, "requests": [
                    sreq(f"o{n}", [(320 + n, 700 + 900 * n)], 12, at=n, seed=250 + n)
                    for n in range(4)]})
    return out


def fake_token(spec, k):
    """The fake worker's `k`-th sampled token of the request (Rust: same)."""
    if spec["stop_at"] is not None and k == spec["stop_at"]:
        return STOP_TOKEN
    if spec["eos_at"] is not None and k == spec["eos_at"]:
        return EOS_TOKEN
    rep = spec["repeat"]
    if rep is not None and k >= rep[0]:
        k = rep[0] + (k - rep[0]) % rep[1]
    return out_token(spec["seed"], k)


def full_prompt(spec, specs):
    """The prompt: the conversation so far (`prefix_of`: another request's
    prompt and its first sampled tokens), then the segments (Rust: same)."""
    tokens = []
    if spec["prefix_of"] is not None:
        rid, num_outputs = spec["prefix_of"]
        prev = specs[rid]
        tokens = full_prompt(prev, specs) + [fake_token(prev, k) for k in range(num_outputs)]
    return tokens + prompt_tokens(spec["segments"])


def blocks(groups):
    return [list(g) for g in groups]


def summarize(out):
    assert not out.scheduled_spec_decode_tokens and not out.scheduled_encoder_inputs
    assert not out.kv_cache_block_copies
    cached = out.scheduled_cached_reqs
    return {
        "tokens": [[rid, n] for rid, n in out.num_scheduled_tokens.items()],
        "total": out.total_num_scheduled_tokens,
        "new": [[r.req_id, blocks(r.block_ids), r.num_computed_tokens, len(r.prefill_token_ids)]
                for r in out.scheduled_new_reqs],
        "cached": [[rid, None if nb is None else blocks(nb), nc, no]
                   for rid, nb, nc, no in zip(cached.req_ids, cached.new_block_ids,
                                              cached.num_computed_tokens,
                                              cached.num_output_tokens)],
        "finished": sorted(out.finished_req_ids),
        "preempted": sorted(out.preempted_req_ids or ()),
        "zero": out.new_block_ids_to_zero,
    }


def prefill_stats(output):
    """Where a prefill's tokens came from; only with a request's first
    output."""
    s = output.prefill_stats
    if s is None:
        return None
    assert s.num_external_cached_tokens == 0 and s.num_cached_tokens == s.num_local_cached_tokens
    assert s.num_computed_tokens == s.num_prompt_tokens - s.num_cached_tokens
    return [s.num_prompt_tokens, s.num_cached_tokens, s.num_cache_creation_tokens]


def state(sched):
    assert not sched.kv_holding_waiting and not sched.async_kv_waiting
    reqs = {rid: [r.status.name, r.num_tokens, r.num_computed_tokens, r.num_in_flight_tokens,
                  r.num_output_placeholders, r.num_stale_output_tokens, r.num_preemptions,
                  r.is_prefill_chunk]
            for rid, r in sched.requests.items()}
    return {"running": [r.request_id for r in sched.running],
            "waiting": [r.request_id for r in sched.waiting], "reqs": reqs,
            "free": free_blocks(sched.kv_cache_manager)}


def free_blocks(mgr):
    """The shared pool's free blocks, or every group's."""
    if mgr.kv_cache_config.num_blocks_per_group is None:
        return mgr.block_pool.get_num_free_blocks()
    return [pool.get_num_free_blocks() for pool in mgr.coordinator.block_pools]


def run_scenario(sc, eng, make_request, route):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    sched_cfg = eng.vllm_config.scheduler_config
    sched_cfg.long_prefill_token_threshold = sc["threshold"]
    try:
        sched = eng.make_scheduler(sc["num_blocks"])
        specs = {r["id"]: r for r in sc["requests"]}
        pending = list(sc["requests"])
        aborts = sorted((r["abort_at"], r["id"]) for r in sc["requests"]
                        if r["abort_at"] is not None)
        added, finished = {}, set()
        events = []
        queue = deque()
        stats = Counter()
        chunk_sizes = set()
        it = step = 0
        max_iterations = 200000

        def note_finished():
            for rid, r in added.items():
                if rid not in finished and r.is_finished():
                    finished.add(rid)
                    events.append({"ev": "finished", "req": rid, "status": r.status.name,
                                   "num_output_tokens": r.num_output_tokens,
                                   "num_preemptions": r.num_preemptions})
                    stats[f"finish_{r.status.name}"] += 1

        while True:
            assert it < max_iterations, f"{sc['name']}: no end after {it} iterations"
            for spec in list(pending):
                ready = (spec["at"] is not None and spec["at"] <= it) or \
                        (spec["after"] is not None and spec["after"] in finished)
                if ready:
                    pending.remove(spec)
                    r = make_request(spec, specs)
                    events.append({"ev": "add", "req": spec["id"], "num_tokens": r.num_tokens,
                                   "hit_limit": r.prefix_cache_hit_limit})
                    sched.add_request(r)
                    added[spec["id"]] = r
            while aborts and aborts[0][0] <= it:
                _, rid = aborts.pop(0)
                assert rid in added, f"{sc['name']}: {rid} aborted before it arrived"
                done = sched.finish_requests(rid, RequestStatus.FINISHED_ABORTED)
                events.append({"ev": "abort", "req": rid, "aborted": [r.request_id for r in done]})
                note_finished()
            it += 1
            if sched.has_requests():
                out = sched.schedule()
                req_ids = list(out.num_scheduled_tokens)
                sampled = []
                for rid in req_ids:
                    r = sched.requests[rid]
                    if r.is_prefill_chunk:
                        sampled.append([])
                        continue
                    k = r.num_output_tokens + r.num_output_placeholders - 1
                    sampled.append([fake_token(specs[rid], k)])
                summary = summarize(out)
                events.append({"ev": "schedule", "step": step, "out": summary,
                               "sampled": [[rid, t] for rid, t in zip(req_ids, sampled)],
                               "state": state(sched)})
                stats["preemptions"] += len(summary["preempted"])
                stats["max_batch"] = max(stats["max_batch"], len(req_ids))
                stats["empty_steps"] += out.total_num_scheduled_tokens == 0
                chunk_sizes.update(n for _, n in summary["tokens"] if n > 1)
                executed = out.total_num_scheduled_tokens > 0
                output = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled) \
                    if executed else ModelRunnerOutput(req_ids=[], sampled_token_ids=[])
                queue.appendleft((output, out, step))
                step += 1
                if len(queue) < 2 and (executed or sched.has_requests()):
                    continue
            elif not queue:
                if pending or aborts:
                    continue
                break
            output, out, out_step = queue.pop()
            engine_outputs = sched.update_from_output(out, output)
            assert set(engine_outputs) <= {0}, engine_outputs
            eco = engine_outputs.get(0)
            outs = [[o.request_id, list(o.new_token_ids),
                     None if o.finish_reason is None else o.finish_reason.name, o.stop_reason,
                     prefill_stats(o)]
                    for o in (eco.outputs if eco is not None else [])]
            assert eco is None or not eco.finished_requests
            events.append({"ev": "update", "step": out_step, "outputs": outs,
                           "state": state(sched)})
            note_finished()
        assert not pending and len(finished) == len(sc["requests"]), \
            f"{sc['name']}: unfinished {set(specs) - finished}"
    finally:
        sched_cfg.long_prefill_token_threshold = 0
    stats["steps"] = step
    stats["chunk_sizes"] = len(chunk_sizes)
    stats["events"] = len(events)
    return {"route": route, "scenario": sc["name"], "threshold": sc["threshold"],
            "num_blocks": sched.kv_cache_config.num_blocks,
            "num_blocks_per_group": sched.kv_cache_config.num_blocks_per_group,
            "requests": sc["requests"], "stats": dict(stats), "events": events}


def scheduler_record(probe):
    cfg = probe.scheduler_config
    return {
        "max_num_running_reqs": probe.max_num_running_reqs,
        "max_num_active_reqs": probe.max_num_active_reqs,
        "max_num_scheduled_tokens": probe.max_num_scheduled_tokens,
        "max_num_batched_tokens": cfg.max_num_batched_tokens,
        "long_prefill_token_threshold": cfg.long_prefill_token_threshold,
        "long_prefill_token_threshold_adaptive": cfg.long_prefill_token_threshold_adaptive,
        "enable_chunked_prefill": cfg.enable_chunked_prefill,
        "scheduler_reserve_full_isl": probe.scheduler_reserve_full_isl,
        "policy": probe.policy.name,
        "cache_aware_window": probe.cache_aware_window,
        "local_prefill_interval": probe.local_prefill_interval,
        "sm75_isolate_prefill": probe.sm75_isolate_prefill,
        "requires_kv_delivery": probe.requires_kv_delivery,
        "defer_block_free": probe.defer_block_free,
        "max_model_len": probe.max_model_len,
        "num_sampled_tokens_per_step": probe.num_sampled_tokens_per_step,
        "decode_stagger": getattr(probe, "decode_stagger", None),
        "num_spec_tokens": probe.num_spec_tokens,
        "num_lookahead_tokens": probe.num_lookahead_tokens,
        "num_prefill_lookahead": probe.num_prefill_lookahead,
        "prefix_replay_tokens": probe.prefix_replay_tokens,
        "use_eagle_block_drop": probe.use_eagle_block_drop,
        "need_mamba_block_aligned_split": probe.need_mamba_block_aligned_split,
        "mamba_block_size": probe.mamba_block_size,
        "mamba_partial_cache_hit": probe.mamba_partial_cache_hit,
        "mamba_has_prefill_checkpoint_blocks": probe.mamba_has_prefill_checkpoint_blocks,
        "mamba_shared_prefix_checkpoint": probe.mamba_shared_prefix_checkpoint,
        "block_size": probe.block_size,
        "hash_block_size": probe.hash_block_size,
        "num_hash_lookahead_tokens": probe.num_hash_lookahead_tokens,
        "needs_kv_cache_zeroing": probe.needs_kv_cache_zeroing,
        "eos_token": EOS_TOKEN,
        "stop_token": STOP_TOKEN,
    }


def main() -> int:
    args = engine_args_parser(__doc__).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from vllm.sampling_params import RepetitionDetectionParams, SamplingParams
    from vllm.v1.request import Request

    with reference_engine(args) as eng:
        def make_request(spec, specs):
            extra = {}
            if spec["repetition"] is not None:
                max_size, min_size, count = spec["repetition"]
                extra["repetition_detection"] = RepetitionDetectionParams(
                    max_pattern_size=max_size, min_pattern_size=min_size, min_count=count)
            if spec["prompt_logprobs"] is not None:
                extra["prompt_logprobs"] = spec["prompt_logprobs"]
            if spec["prompt_logprob_start"] is not None:
                extra["prompt_logprob_start"] = spec["prompt_logprob_start"]
                extra["skip_reading_prefix_cache"] = False
            params = SamplingParams(max_tokens=spec["max_tokens"], temperature=0.0,
                                    stop_token_ids=[STOP_TOKEN], min_tokens=spec["min_tokens"],
                                    ignore_eos=spec["ignore_eos"], **extra)
            # The input processor sets the tokenizer's eos.
            params.update_from_generation_config({}, EOS_TOKEN)
            return Request(request_id=spec["id"], prompt_token_ids=full_prompt(spec, specs),
                           sampling_params=params, pooling_params=None, arrival_time=0.0,
                           cache_salt=spec["salt"], block_hasher=eng.hasher)

        config = {**eng.config, "scheduler": scheduler_record(eng.probe)}
        (args.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        print(f"{args.route}: {config['scheduler_cls']}, num_blocks {config['num_blocks']}, "
              f"mamba block {config['scheduler']['mamba_block_size']}", flush=True)

        only = {s for s in args.only.split(",") if s}
        scenarios = scheduler_scenarios(args.max_num_seqs, args.max_model_len)
        if config["num_blocks_per_group"] is not None:
            scenarios = group_pool_scenarios(scenarios, config)
        for sc in scenarios:
            if only and sc["name"] not in only:
                continue
            result = run_scenario(sc, eng, make_request, args.route)
            (args.out / f"{sc['name']}.json").write_text(json.dumps(result) + "\n")
            print(f"{args.route} {sc['name']}: {json.dumps(result['stats'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
