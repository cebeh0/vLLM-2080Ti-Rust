# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""KV-cache manager goldens: the reference's scheduler and manager, driven on
the CPU with synthetic requests (Phase 5, Baustein 3).

The manager's input is the KV-cache config the engine core plans from the
layers' specs, so this script first builds the reference model as rank 0 of
the route's two tensor-parallel ranks on one GPU, with dummy weights and the
server's arguments (prefix caching and `mamba_cache_mode` as the launcher
sets them), and plans the cache as `EngineCore._initialize_kv_caches` does,
with the route's block count fixed by `num_gpu_blocks_override` (decision 5).

Then, per scenario, it builds a fresh scheduler of the class the engine core
would use (asynchronous scheduling: `AsyncScheduler`) and runs the engine
core's loop with a batch queue of two (`step_with_batch_queue`) against a
fake worker: a row samples one token unless it is a prefill chunk, as the
worker's `_get_num_sampled_and_rejected_kernel` decides. No GPU is used for
this part.

Every top-level call the scheduler makes on its `KVCacheManager` is logged
with the request's state before the call, the arguments, the result (blocks
as ids per group) and the number of free blocks after it; every output token
the scheduler appends to a request is logged in order, so the port can keep
its own block hashes. At each step start the log holds the pool (free-queue
order, reference counts and hashed blocks) and the managers' per-request
state. The port replays the log against its manager (Rust test
`kv_manager`); hash values are the port's own (PLAN §2.3), the hit lengths
and block lists must match.

Prompts are built from segments (seed, length) with `seg_token`, which the
Rust test reproduces.

Writes OUT/config.json and OUT/<scenario>.json.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import contextlib
import copy
import json
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tp_weights import fake_group  # noqa: E402

MASK64 = (1 << 64) - 1
STOP_TOKEN = 7


def splitmix64(x):
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return z ^ (z >> 31)


def seg_token(seed, i):
    """Token `i` of the prompt segment with `seed` (Rust: `seg_token`)."""
    return 1000 + splitmix64(((seed << 32) | i) & MASK64) % 100000


def out_token(seed, k):
    """The fake worker's `k`-th sampled token of a request with `seed`."""
    return 1000 + splitmix64(((seed << 40) ^ (k * 0x9E37) ^ 0xABCDEF) & MASK64) % 100000


def prompt_tokens(segments):
    tokens = []
    for seed, length in segments:
        tokens.extend(seg_token(seed, i) for i in range(length))
    return tokens


B = 2112


def req(rid, segments, max_tokens, *, seed, at=None, after=None, salt=None, stop_at=None):
    return {"id": rid, "segments": [list(s) for s in segments], "max_tokens": max_tokens,
            "at": at, "after": after, "salt": salt, "stop_at": stop_at, "seed": seed}


def scenarios(max_num_seqs):
    """The synthetic loads. `num_blocks` None keeps the route's block count."""
    out = []
    # Chunks 2112/2112/776 with the state cached at the replay boundary, and
    # a decode that crosses a block boundary.
    out.append({"name": "chunks_and_decode", "num_blocks": None, "requests": [
        req("r0", [(1, 5000)], 30, at=0, seed=11),
        req("r1", [(2, B - 12)], 40, at=0, seed=12),
    ]})
    # The same prompt again (hit), with a cache salt (no hit, then a hit),
    # and a longer prompt that extends it.
    out.append({"name": "repeat_and_salt", "num_blocks": None, "requests": [
        req("a", [(3, 5000)], 8, at=0, seed=21),
        req("b", [(3, 5000)], 8, after="a", seed=22),
        req("c", [(3, 5000)], 8, after="b", salt="s1", seed=23),
        req("d", [(3, 5000)], 8, after="c", salt="s1", seed=24),
        req("e", [(3, 5000), (4, 3000)], 8, after="d", seed=25),
    ]})
    # Identical prompts in the same step: the second waits for the state the
    # first caches in that step (the deferred hit).
    out.append({"name": "twins_same_step", "num_blocks": None, "requests": [
        req("t0", [(5, 3000)], 6, at=0, seed=31),
        req("t1", [(5, 3000)], 6, at=0, seed=32),
        req("t2", [(5, 3000)], 6, at=0, seed=33),
    ]})
    # A shared prefix that the state groups have not cached: the junction is
    # pinned and the next request hits it.
    out.append({"name": "junction", "num_blocks": None, "requests": [
        req("j0", [(6, 6000), (7, 1500)], 4, at=0, seed=41),
        req("j1", [(6, 6000), (8, 1500)], 4, after="j0", seed=42),
        req("j2", [(6, 6000), (9, 1500)], 4, after="j1", seed=43),
        req("j3", [(6, 6000), (9, 1500), (10, 2500)], 4, after="j2", seed=44),
    ]})
    # Prompt lengths around block boundaries, each followed by itself again.
    edges = []
    prev = None
    for n, length in enumerate([B - 1, B, B + 1, 2 * B, 2 * B + 1, 3 * B]):
        first, again = f"e{n}", f"e{n}r"
        edges.append(req(first, [(20 + n, length)], 3, after=prev, at=0 if prev is None else None,
                         seed=50 + 2 * n))
        edges.append(req(again, [(20 + n, length)], 3, after=first, seed=51 + 2 * n))
        prev = again
    out.append({"name": "edges", "num_blocks": None, "requests": edges})
    # More requests than sequences, arriving over time, with shared prefixes,
    # early stops and prefills sharing the token budget.
    conc = []
    lengths = [9000, 300, 4500, 2112, 7000, 1200, 3000, 5200]
    for n, length in enumerate(lengths[: max_num_seqs + 3]):
        segs = [(60, 2500), (61 + n, length)] if n % 2 else [(61 + n, length)]
        conc.append(req(f"c{n}", segs, 20 + 7 * n, at=[0, 0, 1, 2, 3, 5, 8, 13][n],
                        stop_at=9 if n == 2 else None, seed=70 + n))
    conc.append(req("c_again", [(60, 2500), (62, lengths[1])], 10, after="c1", seed=90))
    out.append({"name": "concurrent", "num_blocks": None, "requests": conc})
    # A small pool: cached blocks are evicted from the free queue's head
    # (unhashed first, then least recently freed); early prompts lose their
    # hits, late ones keep them.
    lru = []
    prev = None
    for n in range(7):
        rid = f"l{n}"
        lru.append(req(rid, [(100 + n, 4 * B + 300)], 5, after=prev, at=0 if prev is None else None,
                       seed=110 + n))
        prev = rid
    lru.append(req("l0r", [(100, 4 * B + 300)], 5, after="l6", seed=120))
    lru.append(req("l6r", [(106, 4 * B + 300)], 5, after="l0r", seed=121))
    out.append({"name": "lru", "num_blocks": 30, "requests": lru})
    # A pool that the running requests outgrow while decoding across a block
    # boundary: preemption, and resumption with prefix hits.
    pre = [req(f"p{n}", [(130 + n, 8 * B - 5)], 14, at=n, seed=140 + n) for n in range(3)]
    out.append({"name": "preempt", "num_blocks": 46, "requests": pre})
    return out


def block_ids(blocks):
    return [[b.block_id for b in group] for group in blocks]


class Recorder:
    """Logs the scheduler's calls on the KV-cache manager."""

    def __init__(self, sched):
        from vllm.v1.core.kv_cache_manager import KVCacheBlocks
        from vllm.v1.request import Request

        self.KVCacheBlocks = KVCacheBlocks
        self.Request = Request
        self.sched = sched
        self.mgr = sched.kv_cache_manager
        self.ops = []
        self.depth = 0
        self.step = 0
        self.stats = {"hits": 0, "hit_tokens": 0, "refused": 0}
        for name in dir(type(self.mgr)):
            if name.startswith("_"):
                continue
            attr = getattr(type(self.mgr), name, None)
            if isinstance(attr, property) or not callable(attr):
                continue
            setattr(self.mgr, name, self.logged(name, getattr(self.mgr, name)))

    def request_state(self, r):
        return {"id": r.request_id, "num_tokens": r.num_tokens,
                "num_prompt_tokens": r.num_prompt_tokens,
                "num_computed_tokens": r.num_computed_tokens,
                "num_in_flight_tokens": r.num_in_flight_tokens,
                "num_output_placeholders": r.num_output_placeholders,
                "shared_prefix_boundary": r.shared_prefix_boundary,
                "status": r.status.name, "num_block_hashes": len(r.block_hashes),
                "hit_limit": r.prefix_cache_hit_limit}

    def encode(self, v):
        if isinstance(v, self.Request):
            return {"req": v.request_id}
        if isinstance(v, self.KVCacheBlocks):
            return {"blocks": block_ids(v.blocks)}
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        if isinstance(v, (list, tuple)):
            if v and all(hasattr(b, "block_id") for b in v):
                return {"block_list": [b.block_id for b in v]}
            return [self.encode(x) for x in v]
        if isinstance(v, (set, frozenset)):
            return sorted(self.encode(x) for x in v)
        if isinstance(v, dict):
            return {str(k): self.encode(x) for k, x in v.items()}
        if hasattr(v, "block_id"):
            return {"block": v.block_id}
        return {"repr": type(v).__name__}

    def logged(self, name, fn):
        def call(*args, **kwargs):
            if self.depth:
                return fn(*args, **kwargs)
            op = {"op": name, "step": self.step}
            reqs = [a for a in (*args, *kwargs.values()) if isinstance(a, self.Request)]
            if reqs:
                op["state"] = self.request_state(reqs[0])
            if name == "new_step_starts":
                op["pool"] = self.pool_state()
            op["args"] = [self.encode(a) for a in args]
            op["kwargs"] = {k: self.encode(v) for k, v in kwargs.items()}
            self.depth += 1
            try:
                ret = fn(*args, **kwargs)
            finally:
                self.depth -= 1
            op["ret"] = self.encode(ret)
            op["free"] = self.mgr.block_pool.get_num_free_blocks()
            self.ops.append(op)
            if name == "get_computed_blocks" and ret[1]:
                self.stats["hits"] += 1
                self.stats["hit_tokens"] += ret[1]
            if name == "allocate_slots" and ret is None:
                self.stats["refused"] += 1
            return ret
        return call

    def pool_state(self):
        pool = self.mgr.block_pool
        free = []
        node = pool.free_block_queue.fake_free_list_head.next_free_block
        while node is not None and node is not pool.free_block_queue.fake_free_list_tail:
            free.append(node.block_id)
            node = node.next_free_block
        blocks = [[b.block_id, b.ref_cnt, b.block_hash_num_tokens] for b in pool.blocks
                  if not b.is_null and (b.ref_cnt or b.block_hash is not None)]
        managers = []
        for m in self.mgr.coordinator.single_type_managers:
            rec = {"cls": type(m).__name__, "reqs": {}}
            for rid, blocks_ in m.req_to_blocks.items():
                r = {"blocks": [b.block_id for b in blocks_],
                     "cached": m.num_cached_block.get(rid)}
                if hasattr(m, "last_state_block_idx"):
                    r["last_state"] = m.last_state_block_idx.get(rid)
                    r["retired"] = m._num_retired_blocks.get(rid)
                    r["allocated"] = rid in m._allocated_block_reqs
                rec["reqs"][rid] = r
            if hasattr(m, "cached_blocks_this_step"):
                rec["cached_this_step"] = len(m.cached_blocks_this_step)
            managers.append(rec)
        return {"free_order": free, "blocks": blocks, "managers": managers}


def summarize_output(out):
    cached = out.scheduled_cached_reqs
    return {
        "tokens": dict(out.num_scheduled_tokens),
        "new": [{"id": r.req_id, "block_ids": [list(g) for g in r.block_ids],
                 "num_computed_tokens": r.num_computed_tokens} for r in out.scheduled_new_reqs],
        "cached": [{"id": rid, "new_block_ids": None if nb is None else [list(g) for g in nb],
                    "num_computed_tokens": nc}
                   for rid, nb, nc in zip(cached.req_ids, cached.new_block_ids,
                                          cached.num_computed_tokens)],
        "finished": sorted(out.finished_req_ids),
        "preempted": sorted(out.preempted_req_ids or ()),
        "zero": out.new_block_ids_to_zero,
        "copies": [[c.src_block_id, c.dst_block_id] for c in (out.kv_cache_block_copies or [])],
    }


def run_scenario(sc, make_scheduler, make_request, route):
    from vllm.v1.outputs import ModelRunnerOutput

    sched = make_scheduler(sc["num_blocks"])
    rec = Recorder(sched)
    specs = {r["id"]: r for r in sc["requests"]}
    pending = list(sc["requests"])
    added, finished = {}, set()
    queue = deque()
    it = 0
    max_iterations = 200000
    while True:
        assert it < max_iterations, f"{sc['name']}: no end after {it} iterations"
        # Arrivals before this engine step.
        for spec in list(pending):
            ready = (spec["at"] is not None and spec["at"] <= it) or \
                    (spec["after"] is not None and spec["after"] in finished)
            if ready:
                pending.remove(spec)
                r = make_request(spec)
                orig = r.append_output_token_ids

                def append(token_ids, _r=r, _orig=orig):
                    ids = token_ids if isinstance(token_ids, list) else [token_ids]
                    rec.ops.append({"op": "append", "step": rec.step, "req": _r.request_id,
                                    "tokens": list(ids)})
                    return _orig(token_ids)

                r.append_output_token_ids = append
                rec.ops.append({"op": "add_request", "step": rec.step, "req": spec["id"],
                                "segments": spec["segments"], "salt": spec["salt"],
                                "num_tokens": r.num_tokens,
                                "token_sum": sum(r.prompt_token_ids) % (1 << 61),
                                "hit_limit": r.prefix_cache_hit_limit})
                sched.add_request(r)
                added[spec["id"]] = r
        it += 1
        if sched.has_requests():
            out = sched.schedule()
            rec.ops.append({"op": "schedule", "step": rec.step, "out": summarize_output(out)})
            rec.step += 1
            executed = out.total_num_scheduled_tokens > 0
            req_ids = list(out.num_scheduled_tokens)
            sampled = []
            for rid in req_ids:
                r = sched.requests[rid]
                if r.is_prefill_chunk:
                    sampled.append([])
                    continue
                k = r.num_output_tokens + r.num_output_placeholders - 1
                stop_at = specs[rid]["stop_at"]
                tok = STOP_TOKEN if stop_at is not None and k == stop_at else \
                    out_token(specs[rid]["seed"], k)
                sampled.append([tok])
            output = ModelRunnerOutput(req_ids=req_ids, sampled_token_ids=sampled) \
                if executed else ModelRunnerOutput(req_ids=[], sampled_token_ids=[])
            queue.appendleft((output, out))
            if len(queue) < 2 and (executed or sched.has_requests()):
                continue
        elif not queue:
            if pending:
                continue
            break
        output, out = queue.pop()
        sched.update_from_output(out, output)
        for rid, r in added.items():
            if rid not in finished and r.is_finished():
                finished.add(rid)
                rec.ops.append({"op": "finished", "step": rec.step, "req": rid,
                                "status": r.status.name,
                                "num_output_tokens": r.num_output_tokens,
                                "num_preemptions": r.num_preemptions})
    assert not pending and len(finished) == len(sc["requests"]), \
        f"{sc['name']}: unfinished {set(specs) - finished}"
    rec.stats["preemptions"] = sum(r.num_preemptions for r in added.values())
    rec.stats["steps"] = rec.step
    rec.stats["ops"] = len(rec.ops)
    return {"route": route, "scenario": sc["name"], "num_blocks": sched.kv_cache_manager.block_pool.num_gpu_blocks,
            "requests": sc["requests"], "stats": rec.stats, "ops": rec.ops}


def spec_record(spec):
    rec = {"cls": type(spec).__name__, "block_size": spec.block_size}
    for key in ("prefix_cacheable", "dcp_sharded", "mamba_cache_mode", "num_speculative_blocks",
                "num_prefill_checkpoint_blocks", "prefill_checkpoint_alignment"):
        try:
            value = getattr(spec, key, None)
        except NotImplementedError:
            value = None
        if isinstance(value, (bool, int, str)) or value is None:
            rec[key] = value
    return rec


def engine_args_parser(doc):
    """The arguments of a route's reference engine (and the output dir)."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quantization", required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--max-model-len", type=int, required=True)
    ap.add_argument("--max-num-seqs", type=int, required=True)
    ap.add_argument("--num-blocks", type=int, required=True)
    ap.add_argument("--prefix-caching", type=int, choices=(0, 1), default=1)
    ap.add_argument("--kv-cache-dtype", choices=("fp8", "nvfp4"), default="fp8",
                    help="nvfp4: the compact plan, a pool per group; --num-blocks is not used")
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096)
    ap.add_argument("--available-memory", type=int, default=16 << 30)
    ap.add_argument("--only", default="", help="comma-separated scenario names")
    ap.add_argument("--port", type=int, default=29537)
    return ap


@contextlib.contextmanager
def reference_engine(args):
    """Builds the route's model and KV-cache config (see the module doc) and
    yields the scheduler factory, the block hasher and the config record,
    inside the engine's current vLLM config."""
    from vllm.config import set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.distributed import parallel_state
    from vllm.distributed.kv_transfer.kv_connector.utils import get_current_attn_backends
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model
    from vllm.platforms import current_platform
    from vllm.utils.hashing import get_hash_fn_by_name
    from vllm.v1.attention.backends.utils import (
        get_supported_kv_cache_layouts,
        resolve_kv_cache_layout,
    )
    from vllm.v1.core import kv_cache_utils
    from vllm.v1.core.kv_cache_planning import get_global_kv_cache_groups, get_kv_cache_configs
    from vllm.v1.core.kv_cache_utils import (
        generate_scheduler_kv_cache_config,
        get_request_block_hasher,
        init_none_hash,
        resolve_cache_hit_alignment_tokens,
        resolve_kv_cache_block_sizes,
        update_kv_cache_capacity,
    )
    from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
    from vllm.v1.structured_output import StructuredOutputManager
    from vllm.v1.worker.gpu.attn_utils import get_kv_cache_spec
    from vllm.v1.worker.workspace import init_workspace_manager

    # The server's arguments (capture c7, launcher route), with dummy weights.
    caching = bool(args.prefix_caching)
    cache_mode = {"mamba_cache_mode": "align"} if caching else {}
    engine_args = EngineArgs(
        model=args.model,
        trust_remote_code=True,
        dtype="half",
        quantization=args.quantization,
        max_model_len=args.max_model_len,
        enforce_eager=True,
        tensor_parallel_size=2,
        distributed_executor_backend="mp",
        gpu_memory_utilization=0.95,
        enable_extensible_kv_cache=False,
        # The server's value for NVFP4 KV as well: the reference switches the
        # payload by VLLM_QWEN4_NVFP4_KV alone (kv_manager.sh sets it).
        kv_cache_dtype="fp8",
        enable_prefix_caching=caching,
        **cache_mode,
        limit_mm_per_prompt={"image": 64, "video": 0, "audio": 0},
        mm_processor_kwargs={"size": {"shortest_edge": 65536, "longest_edge": 1048576}},
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        enable_chunked_prefill=True,
        # The compact plan derives its counts and takes no override.
        num_gpu_blocks_override=args.num_blocks if args.kv_cache_dtype == "fp8" else None,
        load_format="dummy",
        engram_config={"disk_offload": True},
        kernel_config={"enable_jit_warmup": False},
        additional_config={"gdn_prefill_backend": "flashqla_legacy"},
    )
    vllm_config = engine_args.create_engine_config()
    vllm_config.parallel_config.rank = 0

    torch.cuda.set_device(0)
    device = torch.device("cuda", 0)
    with set_current_vllm_config(vllm_config):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{args.port}", backend="nccl",
        )
        parallel = vllm_config.parallel_config
        tp = parallel.tensor_parallel_size
        parallel.tensor_parallel_size = 1
        initialize_model_parallel(1, 1)
        parallel.tensor_parallel_size = tp
        fake_group(parallel_state.get_tp_group(), range(2), 0, "tp")
        fake_group(parallel_state.get_dcp_group(), range(0, 1), 0, "dcp")
        init_workspace_manager(device)
        get_model(vllm_config=vllm_config)
        torch.cuda.synchronize()

        # The worker after loading, then its spec collection.
        current_platform.update_block_size_for_backend(vllm_config)
        specs = get_kv_cache_spec(vllm_config)

        # The engine core (`_initialize_kv_caches`).
        register_all_kvcache_specs(vllm_config)
        layouts = [layout.name for layout in
                   get_supported_kv_cache_layouts(get_current_attn_backends(vllm_config))]
        resolve_kv_cache_layout(vllm_config, [layouts], specs.values())
        groups = get_global_kv_cache_groups(vllm_config, [specs])
        vllm_config.adjust_dcp_kv_cache_interleave_size(groups)
        configs = get_kv_cache_configs(vllm_config, [specs], [args.available_memory], groups)
        sched_config = generate_scheduler_kv_cache_config(configs)
        vllm_config.cache_config.num_gpu_blocks = sched_config.num_blocks
        participating = [g.kv_cache_spec.block_size for g in sched_config.kv_cache_groups
                         if g.kv_cache_spec.prefix_cacheable]
        vllm_config.cache_config.block_size = min(
            participating or [g.kv_cache_spec.block_size for g in sched_config.kv_cache_groups])
        update_kv_cache_capacity(vllm_config, sched_config)
        vllm_config.validate_block_size()
        scheduler_block_size, hash_block_size = resolve_kv_cache_block_sizes(sched_config, vllm_config)
        alignment = resolve_cache_hit_alignment_tokens(
            sched_config, vllm_config, scheduler_block_size, hash_block_size)
        for cfg in (*configs, sched_config):
            cfg.hash_block_size = hash_block_size
            cfg.cache_hit_alignment_tokens = alignment

        hash_fn = get_hash_fn_by_name(vllm_config.cache_config.prefix_caching_hash_algo)
        init_none_hash(hash_fn)
        hasher = get_request_block_hasher(hash_block_size, hash_fn,
                                          vllm_config.num_hash_lookahead_tokens)
        sched_cls = vllm_config.scheduler_config.get_scheduler_cls()

        def make_scheduler(num_blocks):
            """`num_blocks`: other counts than the route's, one per group for
            a pool per group."""
            cfg = copy.deepcopy(sched_config)
            if isinstance(num_blocks, (list, tuple)):
                assert len(num_blocks) == len(cfg.num_blocks_per_group)
                cfg.num_blocks_per_group = tuple(num_blocks)
                cfg.num_blocks = sum(num_blocks) - len(num_blocks) + 1
            elif num_blocks is not None:
                assert cfg.num_blocks_per_group is None
                cfg.num_blocks = num_blocks
            return sched_cls(
                vllm_config=vllm_config, kv_cache_config=cfg,
                structured_output_manager=StructuredOutputManager(vllm_config),
                include_finished_set=False, log_stats=False,
                block_size=scheduler_block_size, hash_block_size=hash_block_size)

        probe = make_scheduler(None)
        mgr = probe.kv_cache_manager
        coord = mgr.coordinator
        config = {
            "route": args.route, "max_model_len": args.max_model_len,
            "max_num_seqs": args.max_num_seqs, "prefix_caching": caching,
            "num_blocks": sched_config.num_blocks,
            "num_blocks_per_group": sched_config.num_blocks_per_group,
            "qsa_gpu_block_limit": getattr(sched_config, "qsa_gpu_block_limit", None),
            "needs_kv_cache_zeroing": sched_config.needs_kv_cache_zeroing,
            "retention_interval": sched_config.prefix_cache_retention_interval,
            "scheduler_block_size": scheduler_block_size, "hash_block_size": hash_block_size,
            "cache_hit_alignment_tokens": alignment,
            "async_scheduling": vllm_config.scheduler_config.async_scheduling,
            "scheduler_cls": type(probe).__name__,
            "max_num_batched_tokens": vllm_config.scheduler_config.max_num_batched_tokens,
            "num_hash_lookahead_tokens": vllm_config.num_hash_lookahead_tokens,
            "hash_algo": vllm_config.cache_config.prefix_caching_hash_algo,
            "coordinator": type(coord).__name__,
            "enable_partial_hash_hits": getattr(coord, "enable_partial_hash_hits", None),
            "coordinator_alignment": getattr(coord, "_cache_hit_alignment_tokens", None),
            "attention_groups": [[type(g.spec).__name__, list(g.group_ids), g.manager_cls.__name__]
                                 for g in getattr(coord, "attention_groups", [])],
            "use_eagle": mgr.use_eagle,
            "watermark_blocks": mgr.watermark_blocks,
            "max_in_flight_tokens": vllm_config.max_in_flight_tokens,
            "groups": [{
                "layers": list(g.layer_names),
                "spec": spec_record(g.kv_cache_spec),
                "manager": type(m).__name__,
                "block_size": m.block_size,
                "records_new_block_ids": m.records_new_block_ids,
                "max_admission_blocks_per_request": m.max_admission_blocks_per_request,
                "cache_hit_alignment_tokens": m.cache_hit_alignment_tokens,
            } for g, m in zip(sched_config.kv_cache_groups, coord.single_type_managers)],
            "none_hash": kv_cache_utils.NONE_HASH.hex(),
        }
        yield SimpleNamespace(vllm_config=vllm_config, hasher=hasher,
                              make_scheduler=make_scheduler, probe=probe, config=config)


def main() -> int:
    args = engine_args_parser(__doc__).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    from vllm.sampling_params import SamplingParams
    from vllm.v1.request import Request

    with reference_engine(args) as eng:
        def make_request(spec):
            params = SamplingParams(max_tokens=spec["max_tokens"], temperature=0.0,
                                    stop_token_ids=[STOP_TOKEN])
            return Request(request_id=spec["id"], prompt_token_ids=prompt_tokens(spec["segments"]),
                           sampling_params=params, pooling_params=None, arrival_time=0.0,
                           cache_salt=spec["salt"], block_hasher=eng.hasher)

        config = eng.config
        (args.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        print(f"{args.route}: {config['coordinator']}, {len(config['groups'])} groups, "
              f"num_blocks {config['num_blocks']}, block {config['scheduler_block_size']}/"
              f"{config['hash_block_size']}, {config['scheduler_cls']}", flush=True)

        only = {s for s in args.only.split(",") if s}
        for sc in scenarios(args.max_num_seqs):
            if only and sc["name"] not in only:
                continue
            result = run_scenario(sc, eng.make_scheduler, make_request, args.route)
            (args.out / f"{sc['name']}.json").write_text(json.dumps(result) + "\n")
            print(f"{args.route} {sc['name']}: {json.dumps(result['stats'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
