# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Scheduler goldens: the reference scheduler's step sequences under
synthetic loads (Phase 5, building block 4).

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

GOLDEN_IMAGES=1 runs loads of requests with images instead
(`image_scenarios`, building block 13): only where an image is, its size and its
identifier matter here. The plans then also hold the images to encode and the
embeddings to drop, and the states the space in the encoder cache and what
nobody refers to there.

With `--draft` (Phase 6, building block 4) the engine runs DFlash2 as the launcher
starts it, and the loads are `draft_loads`. The fake worker then samples one
token more than the drafts it accepts, as in `kv_manager.py`: the pattern
`accept` of the request says how many, and a step whose request had no draft
from the step before (its rows are padded) accepts none. The plans also hold
the draft rows of each request and whether the step has to make drafts, the
states the drafts each request waits for and the counts of the metrics, and
the last output of a request its own counts.

Writes OUT/config.json and OUT/<scenario>.json.

Test-time only; the Rust runtime does not use Python.
"""
import json
import os
import random
import sys
from collections import Counter, deque
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kv_manager import (  # noqa: E402
    ACCEPT,
    B,
    STOP_TOKEN,
    draft_scenarios,
    draft_shape,
    engine_args_parser,
    is_muse,
    load_length,
    muse_pools,
    muse_scenarios,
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
IMAGES = os.environ.get("GOLDEN_IMAGES") == "1"
# The token that stands for an image, as often as it has embeddings: prompts
# with different images of one size have the same tokens.
IMAGE_TOKEN = 9
# How many tokens at each end of an image only frame it: one with Muse Glimmer
# (`main` sets it).
FRAME = 0


def sreq(rid, segments, max_tokens, *, seed, at=None, after=None, salt=None, stop_at=None,
         accept=None, **extra):
    unknown = set(extra) - set(DEFAULTS)
    assert not unknown, unknown
    spec = {**DEFAULTS, **req(rid, segments, max_tokens, seed=seed, at=at, after=after,
                              salt=salt, stop_at=stop_at, accept=accept)}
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


def ireq(rid, parts, max_tokens, **extra):
    """A request whose prompt is made of `parts`: (seed, length) of text, or
    (identifier, embeddings) of an image."""
    segments, images, at = [], [], 0
    for what, length in parts:
        if isinstance(what, str):
            length += 2 * FRAME
            images.append([what, at, length, *([FRAME] if FRAME else [])])
        segments.append((0 if isinstance(what, str) else what, length))
        at += length
    return {**sreq(rid, segments, max_tokens, **extra), "images": images}


def image_scenarios(max_num_seqs, budget, B=B, tight_pool=46, pools=(40, 60)):
    """Loads of requests with images. A step computes at most `budget`
    embeddings, and the cache holds as many. `B` is the block size,
    `tight_pool` a pool that preempts, `pools` small ones."""
    big = min(1024, budget // 2)
    out = []

    def add(name, requests, num_blocks=None, threshold=0):
        out.append({"name": name, "num_blocks": num_blocks, "threshold": threshold,
                    "requests": requests})

    # More images than a step computes, one of them twice, then the same
    # prompt again, with another image in the third place, and salted.
    many = [(400, 30)] + [(f"m{i}", big) for i in range(5)] + [(401, 7), ("m1", big), (402, 900)]
    other = [("n2", big) if part[0] == "m2" else part for part in many]
    add("many", [
        ireq("a0", many, 6, at=0, seed=300),
        ireq("a1", many, 6, after="a0", seed=301),
        ireq("a2", other, 6, after="a1", seed=302),
        ireq("a3", many, 6, after="a2", seed=303, salt="s"),
        sreq("a4", [(403, 700)], 40, at=1, seed=304),
    ])
    # The same images in requests at the same time, and none in between.
    add("shared", [
        ireq("b0", [(410, 100), ("x", 300), (411, 50), ("y", 200)], 12, at=0, seed=310),
        ireq("b1", [(412, 90), ("y", 200), ("x", 300), (413, 40)], 12, at=0, seed=311),
        ireq("b2", [("x", 300), ("x", 300), ("x", 300)], 5, at=1, seed=312),
        sreq("b3", [(414, 2500)], 9, at=1, seed=313),
        ireq("b4", [("x", 300), (415, 3 * B), ("y", 200)], 5, at=2, seed=314),
    ])
    # A prefix hit that ends inside an image whose embedding is gone, and one
    # that ends inside an image there is no budget for.
    long = [(420, B - 500), ("p", big), (421, 100)]
    add("hit_inside", [
        ireq("c0", long, 4, at=0, seed=320),
        ireq("c1", [("q0", big), ("q1", big), ("q2", budget - big)], 4, after="c0", seed=321),
        ireq("c2", long, 4, after="c1", seed=322),
        ireq("c3", [("q3", big), ("q4", budget - big)], 4, after="c2", seed=323),
        ireq("c4", long, 4, after="c2", seed=324),
        ireq("c5", [(422, 40), ("q5", big)], 4, after="c2", seed=325),
    ])
    # The cache is full of what running requests still need: requests wait,
    # and those behind them go on.
    full = [(430, B - 60)] + [(f"r{i}", big) for i in range(budget // big)]
    add("full_cache", [
        ireq("d0", full, 8, at=0, seed=330),
        ireq("d1", [("s0", budget), (431, 60)], 8, at=0, seed=331),
        ireq("d2", [(432, 20), ("s1", 64), (433, 60)], 8, at=1, seed=332),
        sreq("d3", [(434, 900)], 30, at=1, seed=333),
        ireq("d4", [(435, 3 * B), ("s2", budget), (436, 5)], 8, at=2, seed=334),
        ireq("d5", [("s0", budget), (437, 10)], 8, at=3, seed=335),
    ])
    # Conversations: every turn repeats the images of the ones before.
    add("turns", [
        ireq("e0", [(440, 60), ("t0", big), (441, 30)], 40, at=0, seed=340),
        ireq("e1", [(442, 200), ("t1", 500), (443, 20)], 50, after="e0", seed=341,
             prefix_of=["e0", 40]),
        ireq("e2", [(444, 10), ("t0", big), (445, 20)], 30, after="e1", seed=342,
             prefix_of=["e1", 50]),
        ireq("e3", [(446, 900)], 10, after="e2", seed=343, prefix_of=["e2", 30]),
    ])
    # An identifier that comes back with another size: the request ends with
    # an error, while others run.
    add("mismatch", [
        sreq("f0", [(450, 600)], 60, at=0, seed=350),
        ireq("f1", [("u", 256), (451, 300)], 6, at=1, seed=351),
        ireq("f2", [(452, 40), ("u", 128), (453, 30)], 6, after="f1", seed=352),
        ireq("f3", [("w", 100), (454, 10), ("w", 64)], 6, at=2, seed=353),
        ireq("f4", [(455, 40), ("u", 256), (456, 30)], 6, after="f2", seed=354),
        ireq("f5", [(457, budget + 100), ("v", 64), ("v", 65)], 6, after="f2", seed=355),
    ])
    # Aborts while images wait, are computed and are done.
    add("aborts", [
        ireq("g0", full, 20, at=0, seed=360, abort_at=2),
        ireq("g1", [("r0", big), ("z", big), (460, 80)], 20, at=0, seed=361, abort_at=1),
        ireq("g2", [("r0", big), (461, 80)], 20, at=1, seed=362, abort_at=9),
        ireq("g3", [("z", big), (462, 800)], 5, at=2, seed=363),
    ])
    # Preemption: the images are computed again, or are still there.
    tight = [ireq(f"h{n}", [(470 + n, 6 * B), (f"k{n}", big), (480 + n, 2 * B - big - 5),
                            ("k", 200), (485 + n, 60)], 90, at=n, seed=370 + n)
             for n in range(4)]
    add("preempt", tight, num_blocks=tight_pool)
    for thr in THRESHOLDS:
        add(f"many@{thr}", out[0]["requests"], threshold=thr)
        add(f"preempt@{thr}", tight, num_blocks=tight_pool, threshold=thr)
    # Drawn at random: images from a small set that comes back often, up to
    # nine in a prompt, with prefixes in common.
    for n in range(24):
        rng = random.Random(9000 + n)
        sizes = {f"i{k}": rng.choice([64, 100, 256, 300, 777, 1024, rng.randint(64, 1024)])
                 for k in range(rng.choice([4, 10, 40]))}
        names = sorted(sizes)
        heads = [[(500 + k, rng.randint(1, 3 * B))]
                 + [(im, sizes[im]) for im in rng.choices(names, k=rng.randint(0, 2))]
                 for k in range(3)]
        requests = []
        for k in range(rng.randint(3, 12)):
            parts = list(rng.choice(heads)) if rng.random() < 0.6 else []
            for i in range(rng.choice([0, 1, 2, 3, 7])):
                if rng.random() < 0.7:
                    parts.append((1000 * n + 10 * k + i + 600, rng.randint(1, 600)))
                image = rng.choice(names)
                parts.append((image, sizes[image]))
            parts.append((1000 * n + 10 * k + 609, rng.randint(1, 2 * B)))
            when = {"at": rng.randint(0, 25)}
            if requests and rng.random() < 0.2:
                when = {"after": rng.choice(requests)["id"]}
            elif rng.random() < 0.15:
                when["abort_at"] = when["at"] + rng.randint(0, 12)
            requests.append(ireq(f"r{k}", parts, rng.randint(1, 60), seed=1000 * n + k, **when))
        add(f"random{n:02}", requests, num_blocks=rng.choice([None, None, *pools]),
            threshold=rng.choice([0, 0, 512, 1024, 2560]))
    return [sc for sc in out if max_num_seqs > 1 or not sc["name"].startswith("preempt")]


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

    def limits(main_blocks, others=1):
        # What `others` requests need, or all.
        return [1 + (main_blocks if i == main[0] else (n - 1) // others)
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
    out.append({"name": "state_limit", "num_blocks": limits(counts[main[0]] - 1, others=config["max_num_seqs"]),
                "threshold": 0, "requests": [
                    sreq(f"o{n}", [(320 + n, 700 + 900 * n)], 12, at=n, seed=250 + n)
                    for n in range(4)]})
    return out


def draft_loads(config):
    """The loads with DFlash2: those of the KV-cache manager, then what the
    scheduler decides with drafts, with the launcher's long-prefill threshold
    (v0.3.5-post8: 2560 for a route of more than one sequence; v0.3.8: 128)."""
    b, fixed, draft = draft_shape(config)
    main = [g["manager"] for g in config["groups"]].index("FullAttentionManager")
    window = draft["max_admission_blocks_per_request"]
    seqs, limit = config["max_num_seqs"], config["max_model_len"]
    shared = config["num_blocks_per_group"] is None
    align = config["scheduler"]["need_mamba_block_aligned_split"]
    budget = config["max_num_batched_tokens"]
    threshold = config["long_prefill_token_threshold"]
    rows = 1 + config["num_speculative_tokens"]
    names = list(ACCEPT)
    out = [{**sc, "threshold": threshold, "requests": [{**DEFAULTS, **r} for r in sc["requests"]]}
           for sc in draft_scenarios(config)]

    def add(name, requests, num_blocks=None, threshold=threshold):
        out.append({"name": name, "num_blocks": num_blocks, "threshold": threshold,
                    "requests": requests})

    def accept(n):
        return ACCEPT[names[n % len(names)]]

    def turn(prefix, n):
        """As many at once as there are sequences, then one after the other."""
        return {"at": 0} if n < seqs else {"after": f"{prefix}{n - seqs}"}

    # Each stop criterion, among the tokens of a step.
    add("stops", [
        sreq("s0", [(220, 3000)], 10, at=0, seed=150, stop_at=0, accept=accept(0)),
        sreq("s1", [(221, 1500)], 10, at=0, seed=151, eos_at=4, accept=accept(0)),
        sreq("s2", [(222, 800)], 26, at=1, seed=152, eos_at=2, ignore_eos=True, accept=accept(2)),
        sreq("s3", [(223, 2200)], 1, at=1, seed=153, accept=accept(0)),
        sreq("s4", [(224, 600)], 2, at=2, seed=154, accept=accept(0)),
        sreq("s5", [(225, 1000)], 40, at=3, seed=155, repeat=[3, 2], repetition=[4, 1, 3],
             accept=accept(0)),
        sreq("s6", [(226, 1000)], 40, at=4, seed=156, repeat=[3, 2], repetition=[4, 1, 3],
             min_tokens=12, accept=accept(4)),
        sreq("s7", [(227, 700)], 10, at=5, seed=157, eos_at=2, min_tokens=5, accept=accept(2)),
        sreq("s8", [(228, 500)], 18, at=6, seed=158, stop_at=17, accept=accept(0)),
    ])
    # A stop at every place of a step, and every length: the last step of a
    # request makes no drafts if nobody else needs them.
    add("stop_places", [
        sreq(f"k{n}", [(600 + n, 300 + 17 * n)], 40, seed=600 + n, accept=accept(n // 9),
             **{("stop_at", "eos_at")[n % 2]: n}, **turn("k", n)) for n in range(27)])
    add("lengths", [
        sreq(f"n{n}", [(630 + n, 200 + n)], 1 + n % 25, seed=630 + n, accept=accept(n // 5),
             **turn("n", n)) for n in range(50)])
    # Aborts while waiting, prefilling, decoding with drafts and after the
    # end.
    add("aborts", [
        sreq("a0", [(210, 9000)], 20, at=0, seed=160, abort_at=2, accept=accept(0)),
        sreq("a1", [(211, 2000)], 20, at=0, seed=161, abort_at=0, accept=accept(0)),
        sreq("a2", [(212, 3000)], 90, at=0, seed=162, abort_at=12, accept=accept(2)),
        sreq("a3", [(213, 500)], 3, at=1, seed=163, abort_at=60, accept=accept(0)),
        sreq("a4", [(214, 4000)], 10, at=1, seed=164, abort_at=3, accept=accept(4)),
        sreq("a5", [(215, 2500)], 15, after="a2", seed=165, accept=accept(0)),
        sreq("a6", [(216, 1000)], 70, at=2, seed=166, abort_at=9, accept=accept(3)),
        sreq("a7", [(217, 700)], 200, at=10, seed=167, abort_at=30, accept=accept(4)),
    ])
    add("logprobs", [
        sreq("g0", [(230, 5000)], 12, at=0, seed=170, accept=accept(2)),
        sreq("g1", [(230, 5000)], 12, after="g0", seed=171, prompt_logprobs=1, accept=accept(0)),
        sreq("g2", [(230, 5000)], 12, after="g1", seed=172, prompt_logprobs=1,
             prompt_logprob_start=2500, accept=accept(4)),
        sreq("g3", [(230, 5000)], 12, after="g2", seed=173, accept=accept(1)),
        sreq("g4", [(231, 3000)], 16, at=0, seed=174, prompt_logprobs=0, accept=accept(3)),
    ])
    # The model's length limit cuts the drafts of the last steps.
    full = []
    for n in range(14):
        full.append(sreq(f"f{n}", [(250, limit - 1 - n)], 30, after=f"f{n - 1}" if n else None,
                         at=None if n else 0, seed=180 + n, accept=accept(n)))
    full.append(sreq("f14", [(250, limit - b - 5)], b + 5, after="f13", seed=199,
                     accept=accept(2)))
    add("full_length", full)
    # Requests with one token to compute: alone, next to a prefill and next
    # to decodes, which pad them; also after a prefix hit.
    add("one_token", [
        sreq("o0", [(280, 1)], 30, at=0, seed=280, accept=accept(0)),
        sreq("o1", [(281, 9000)], 40, at=9, seed=281, accept=accept(1)),
        sreq("o2", [(282, 1)], 30, at=10, seed=282, accept=accept(2)),
        sreq("o3", [(283, 1)], 30, after="o2", seed=283, accept=accept(4)),
        sreq("o4", [(284, 2)], 30, after="o3", seed=284, accept=accept(0)),
        sreq("o5", [(285, b), (289, 5)], 30, after="o1", seed=285, accept=accept(3)),
        sreq("o6", [(285, b), (286, 1)], 30, after="o5", seed=286, accept=accept(0)),
        sreq("o7", [(285, b), (287, 1)], 30, after="o6", seed=287, accept=accept(4)),
        sreq("o8", [(285, b), (288, 2)], 30, after="o6", seed=288, accept=accept(2)),
        sreq("o9", [(289, 1)], 1, after="o6", seed=289, accept=accept(0)),
        sreq("o10", [(290, 1)], 1, after="o9", seed=290, accept=accept(0)),
        sreq("o11", [(291, 1)], 9, after="o10", seed=291, accept=accept(0)),
    ])
    if seqs > 3:
        # What is left of the step's tokens is less than the padded rows, or
        # just enough.
        first = b if align else 2560
        load = [sreq("p", [(650, 100)], 400, at=0, seed=650, accept=accept(1))]
        for n, left in enumerate([0, 1, rows - 1, rows, rows + 1]):
            at = 30 + 40 * n
            load += [
                sreq(f"p{n}a", [(651 + 5 * n, first)], 9, at=at, seed=651 + 5 * n,
                     accept=accept(n)),
                sreq(f"p{n}b", [(652 + 5 * n, budget - rows - first - left)], 9, at=at,
                     seed=652 + 5 * n, accept=accept(n + 1)),
                sreq(f"p{n}c", [(653 + 5 * n, 1)], 9, at=at, seed=653 + 5 * n,
                     accept=accept(n + 2)),
            ]
        add("pad_budget", load)
    if 7 * b + 8 <= limit < 8 * b:
        # The padded rows and a sampled token just fit the model's length, or
        # do not.
        add("pad_limit", [
            sreq("z0", [(290, 7 * b)], 5, at=0, seed=290, accept=accept(0)),
            sreq("z1", [(290, 7 * b), (291, 1)], 30, after="z0", seed=291, accept=accept(0)),
            sreq("z2", [(290, 7 * b), (292, 1)], 30, after="z1", seed=292, accept=accept(1)),
            sreq("z3", [(293, 60)], 90, after="z1", seed=293, accept=accept(1)),
        ])
    # Conversations go on: the next prompt holds the answer, whose accepted
    # tokens filled a block.
    talk = []
    for n in range(8):
        kept = 61 + n if n % 2 else 40 + n
        talk.append(sreq(f"t{n}", [(260 + n, 2 * b - 40 - n)], 61 + n, seed=200 + 2 * n,
                         stop_at=None if n % 2 else kept - 1, accept=accept(n), **turn("u", n)))
        talk.append(sreq(f"u{n}", [(270 + n, 300)], 14, after=f"t{n}", seed=201 + 2 * n,
                         prefix_of=[f"t{n}", kept], accept=accept(n + 1)))
    add("continuation", talk)
    if seqs > 1:
        # The pools of `draft_scenarios`: two requests of eight blocks run,
        # and there is no ninth block for both.
        tight = 1 + 2 * (fixed + 8) + window + 1 if shared else \
            next(sc["num_blocks"] for sc in out if sc["name"] == "main_limit")
        # Two requests of two blocks decode, and the first gets to its third.
        near = 1 + 2 * fixed + 2 * 2 + 2 * 2 if shared else \
            [1 + 2 * 2 if i == main else n for i, n in enumerate(tight)]
        # Requests wait behind the preempted one.
        for extra in range(3):
            queue = [sreq(f"q{n}", [(240 + n, 8 * b - 21)], 60, at=n, seed=190 + n,
                          accept=accept(n + extra)) for n in range(3)]
            queue += [
                sreq("q3", [(243, 500)], 70, at=3, seed=193, accept=accept(2)),
                sreq("q4", [(244, 3 * b)], 16, at=4, seed=194, accept=accept(0)),
                sreq("q5", [(240, 8 * b - 21)], 14, after="q0", seed=195, accept=accept(4)),
            ]
            add(f"preempt_queue{extra}", queue, tight + 2 * extra if shared else tight)
        # The second is preempted with a step of drafts in flight, or before
        # it has any, whichever it accepts.
        pair = [sreq(f"p{n}", [(130 + n, 2 * b - 70 - 50 * n)], 100, at=0, seed=140 + n,
                     accept=accept(0)) for n in range(2)]
        for n, name in enumerate(names):
            for extra in range(6) if shared else [0]:
                add(f"preempt_decode{extra}-{name}", [pair[0], {**pair[1], "accept": accept(n)}],
                    near + extra if shared else near)
        # That step brings a stop, at every place; or the request is aborted
        # before it is back, or after.
        for extra in (2, 3) if shared else [0]:
            pool = near + extra if shared else near
            for n in range(64):
                add(f"stale_stop{extra}-{n:02}", [pair[0], {**pair[1], "stop_at": n}], pool)
            for n in range(4, 28):
                add(f"stale_abort{extra}-{n:02}", [pair[0], {**pair[1], "abort_at": n}], pool)
        # Many requests next to a block's end in a pool for two or three.
        for n in range(24):
            rng = random.Random(7700 + n)
            load = []
            for k in range(rng.randint(3, 7)):
                length = rng.randint(20, 200)
                extra = {}
                if rng.random() < 0.3:
                    extra[rng.choice(["stop_at", "eos_at"])] = rng.randint(0, length)
                if rng.random() < 0.15:
                    extra["abort_at"] = rng.randint(5, 40)
                if rng.random() < 0.2:
                    extra["prompt_logprobs"] = 1
                load.append(sreq(
                    f"c{k}", [(8000 + 10 * n + k, rng.randint(1, 2) * b - rng.randint(1, 120))],
                    length, at=rng.randint(0, 6), seed=8000 + 10 * n + k,
                    accept=[rng.choice([0, 7, rng.randint(0, 7)])
                            for _ in range(rng.randint(1, 9))], **extra))
            more = rng.randint(0, 6) if n % 2 else rng.randint(0, 3 * fixed // 2)
            add(f"crowd{n:02}", load, near + more if shared else
                [c + more % 4 if i == main else c for i, c in enumerate(near)])
    if shared and seqs > 1:
        # Preempted after the output passed a block boundary, a request
        # without prefix hits (prompt logprobs) computes its outputs again.
        for extra in range(6):
            add(f"preempt_resume{extra}", [
                sreq("u0", [(270, 2 * b - 300)], 400, at=0, seed=210, accept=accept(2 + extra)),
                sreq("u1", [(271, 2 * b - 200)], 400, at=1, seed=211, prompt_logprobs=1,
                     accept=accept(extra)),
            ], 1 + 2 * fixed + 2 * 2 + 2 * 2 + 2 + extra)
    # Drawn at random, with every criterion.
    for n in range(30):
        rng = random.Random(6400 + n)
        heads = [[(900 + 10 * n + k, rng.choice([b, 2 * b, rng.randint(1, 4 * b)]))]
                 for k in range(3)]
        load = []
        for k in range(rng.randint(3, 12)):
            segments = list(rng.choice(heads)) if rng.random() < 0.6 else []
            segments.append((1000 * n + k + 9000, rng.choice(
                [1, 1, 2, rng.randint(1, 60), rng.randint(1, 3 * b)])))
            when = {"at": rng.randint(0, 25)}
            if load and rng.random() < 0.3:
                when = {"after": rng.choice(load)["id"]}
            elif rng.random() < 0.15:
                when["abort_at"] = when["at"] + rng.randint(0, 20)
            length = rng.randint(1, 120)
            extra = {}
            if rng.random() < 0.3:
                extra[rng.choice(["stop_at", "eos_at"])] = rng.randint(0, length)
            if rng.random() < 0.15:
                extra.update(repeat=[rng.randint(0, 20), rng.randint(1, 3)],
                             repetition=[4, 1, 3], min_tokens=rng.randint(0, min(30, length)))
            if rng.random() < 0.1:
                extra["prompt_logprobs"] = 1
            if rng.random() < 0.1:
                extra["salt"] = "s"
            pattern = [rng.choice([0, 7, rng.randint(0, 7)]) for _ in range(rng.randint(1, 9))]
            load.append(sreq(f"r{k}", segments, length, seed=1000 * n + k + 12000,
                             accept=pattern, **extra, **when))
        longest = max(sum(length for _, length in r["segments"]) for r in load)
        pool = None
        if shared and rng.random() < 0.6:
            pool = fixed + 2 * (longest // b) + window + 6 + rng.randint(0, 2 * fixed)
        add(f"mixed{n:02}", load, pool, rng.choice([threshold, threshold, 0, 512, 1024]))
    base = {sc["name"]: sc for sc in out}
    for thr in (0, 1024, 512):
        for name in ("chunks_and_decode", "twins_same_step", "junction", "concurrent", "one_token",
                     "preempt1", "preempt_queue0"):
            if thr != threshold and name in base:
                out.append({**base[name], "name": f"{name}@{thr}", "threshold": thr})
    return [sc for sc in out
            if all(sum(length for _, length in r["segments"]) < limit for r in sc["requests"])]


def draft_image_loads(config, budget):
    """The loads of requests with images, with DFlash2. The draft reads the
    token after the step's last one: an image that starts there is computed
    in this step."""
    b, fixed, draft = draft_shape(config)
    window = draft["max_admission_blocks_per_request"]
    out = image_scenarios(config["max_num_seqs"], budget, b,
                          tight_pool=1 + 2 * (fixed + 8) + window + 3,
                          pools=(fixed + window + 18, 2 * fixed + window + 20))
    big = min(1024, budget // 2)
    # The steps of a prefill end at a block, the threshold or the budget.
    threshold = config["long_prefill_token_threshold"] or 2560
    ends = [b, threshold, config["max_num_batched_tokens"]]
    for thr in (0, threshold):
        load = [sreq("e", [(700, 40)], 60, at=0, seed=700)]
        for n, end in enumerate(end + d for end in ends for d in (-1, 0, 1)):
            load.append(ireq(f"e{n}", [(701 + n, end), (f"g{n}", big), (720 + n, 30)], 12,
                             seed=701 + n, **({"at": 2} if not n else {"after": f"e{n - 1}"})))
        # Its embedding has no space yet.
        load.append(ireq("w0", [("h0", budget), (740, 50)], 30, after="e8", seed=740))
        load.append(ireq("w1", [(741, b), ("h1", big), (742, 9)], 9, after="e8", seed=741))
        out.append({"name": f"after_chunk@{thr}", "num_blocks": None, "threshold": thr,
                    "requests": load})
    names = list(ACCEPT)
    return [{**sc, "requests": [{**r, "accept": list(ACCEPT[names[n % len(names)]])}
                                for n, r in enumerate(sc["requests"])]} for sc in out]


def prompt_length(spec, specs):
    """The length of `full_prompt`."""
    length = load_length(spec)
    if spec["prefix_of"] is not None:
        rid, num_outputs = spec["prefix_of"]
        length += prompt_length(specs[rid], specs) + num_outputs
    return length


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
    prompt = prompt_tokens(spec["segments"])
    for _, offset, length, *_ in spec.get("images", ()):
        prompt[offset:offset + length] = [IMAGE_TOKEN] * length
    return tokens + prompt


def full_images(spec, specs):
    """The images of the prompt, those of the conversation so far first
    (Rust: same)."""
    images, start = [], 0
    if spec["prefix_of"] is not None:
        prev = specs[spec["prefix_of"][0]]
        images = full_images(prev, specs)
        start = len(full_prompt(spec, specs)) - sum(n for _, n in spec["segments"])
    return images + [[name, start + offset, *size]
                     for name, offset, *size in spec.get("images", ())]


def blocks(groups):
    return [list(g) for g in groups]


def summarize(out, num_spec_tokens):
    assert not out.kv_cache_block_copies
    assert out.num_spec_tokens_to_schedule == num_spec_tokens and not out.num_invalid_spec_tokens
    # The scheduler does not see the drafts, only that there are some.
    assert all(set(ids) == {-1} for ids in out.scheduled_spec_decode_tokens.values())
    drafts = {"drafts": [[rid, len(ids)] for rid, ids in out.scheduled_spec_decode_tokens.items()],
              "skip_drafts": out.skip_drafts} if num_spec_tokens else {}
    assert num_spec_tokens or not out.scheduled_spec_decode_tokens and not out.skip_drafts
    assert IMAGES or not out.scheduled_encoder_inputs and not out.free_encoder_mm_hashes
    encoder = {"encoder": [[rid, list(ids)] for rid, ids in out.scheduled_encoder_inputs.items()],
               "free_encoder": list(out.free_encoder_mm_hashes)} if IMAGES else {}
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
        **drafts,
        **encoder,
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


def draft_metrics(output):
    """A request's own counts, with its last output."""
    m = output.spec_decode_metrics
    if m is None:
        return None
    return [m.histogram, m.num_draft_tokens, m.per_step_accepted, m.per_step_drafted]


def state(sched, verified):
    assert not sched.kv_holding_waiting and not sched.async_kv_waiting
    drafts = verified is not None
    reqs = {rid: [r.status.name, r.num_tokens, r.num_computed_tokens, r.num_in_flight_tokens,
                  r.num_output_placeholders, r.num_stale_output_tokens, r.num_preemptions,
                  r.is_prefill_chunk, *([len(r.spec_token_ids)] if drafts else [])]
            for rid, r in sched.requests.items()}
    cache = sched.encoder_cache_manager
    encoder = {"encoder": [cache.num_free_slots, cache.num_freeable_slots, list(cache.freeable)]} \
        if IMAGES else {}
    if drafts:
        encoder["verified"] = [verified.num_drafts, verified.num_draft_tokens,
                               verified.num_accepted_tokens,
                               list(verified.num_accepted_tokens_per_pos)]
    return {**encoder, "running": [r.request_id for r in sched.running],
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
    from vllm.v1.spec_decode.metrics import SpecDecodingStats

    sched_cfg = eng.vllm_config.scheduler_config
    route_threshold = sched_cfg.long_prefill_token_threshold
    sched_cfg.long_prefill_token_threshold = sc["threshold"]
    try:
        sched = eng.make_scheduler(sc["num_blocks"])
        num_spec = sched.num_spec_tokens
        verified = None
        if num_spec:
            # What the scheduler counts for the metrics (it does so only with
            # `log_stats`).
            verified = SpecDecodingStats.new(num_spec)
            count = sched.make_spec_decoding_stats

            def make_spec_decoding_stats(stats, **kwargs):
                verified.observe_draft(kwargs["num_draft_tokens"], kwargs["num_accepted_tokens"])
                return count(stats, **kwargs)

            sched.make_spec_decoding_stats = make_spec_decoding_stats
        # The fake worker with drafts: tokens sampled so far, steps that
        # verified drafts, and the requests its last step made drafts for.
        produced, steps_verified, drafted = Counter(), Counter(), set()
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
                drafted -= set(out.preempted_req_ids or ())
                for rid in req_ids:
                    r = sched.requests[rid]
                    if r.is_prefill_chunk:
                        sampled.append([])
                        continue
                    if num_spec:
                        drafts, accepted = len(out.scheduled_spec_decode_tokens.get(rid, ())), 0
                        if drafts and rid in drafted:
                            pattern = specs[rid]["accept"]
                            accepted = min(pattern[steps_verified[rid] % len(pattern)], drafts)
                            steps_verified[rid] += 1
                        if out.skip_drafts:
                            drafted.discard(rid)
                        else:
                            drafted.add(rid)
                        first = produced[rid]
                        produced[rid] += 1 + accepted
                        sampled.append([fake_token(specs[rid], k)
                                        for k in range(first, produced[rid])])
                        stats["cut_drafts"] += 0 < drafts < num_spec
                        continue
                    k = r.num_output_tokens + r.num_output_placeholders - 1
                    sampled.append([fake_token(specs[rid], k)])
                summary = summarize(out, num_spec)
                events.append({"ev": "schedule", "step": step, "out": summary,
                               # A copy: a stop cuts the scheduler's list.
                               "sampled": [[rid, list(t)] for rid, t in zip(req_ids, sampled)],
                               "state": state(sched, verified)})
                if num_spec:
                    new = {r.req_id for r in out.scheduled_new_reqs}
                    stats["padded"] += len(new & set(out.scheduled_spec_decode_tokens))
                    stats["single"] += sum(out.num_scheduled_tokens[rid] == 1 for rid in new)
                    stats["skipped_drafts"] += out.skip_drafts and bool(req_ids)
                stats["preemptions"] += len(summary["preempted"])
                stats["max_batch"] = max(stats["max_batch"], len(req_ids))
                stats["empty_steps"] += out.total_num_scheduled_tokens == 0
                stats["images"] += sum(map(len, out.scheduled_encoder_inputs.values()))
                stats["dropped"] += len(out.free_encoder_mm_hashes)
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
            stale = {rid for rid in out.num_scheduled_tokens if rid in sched.requests
                     and sched.requests[rid].num_stale_output_tokens}
            engine_outputs = sched.update_from_output(out, output)
            assert set(engine_outputs) <= {0}, engine_outputs
            eco = engine_outputs.get(0)
            outs = [[o.request_id, list(o.new_token_ids),
                     None if o.finish_reason is None else o.finish_reason.name, o.stop_reason,
                     prefill_stats(o), *([draft_metrics(o)] if num_spec else [])]
                    for o in (eco.outputs if eco is not None else [])]
            stats["stale"] += len(stale)
            stats["stale_tokens"] += sum(len(t) for rid, t in
                                         zip(output.req_ids, output.sampled_token_ids)
                                         if rid in stale)
            stats["stale_stops"] += sum(o[0] in stale and o[2] is not None for o in outs)
            assert eco is None or not eco.finished_requests
            events.append({"ev": "update", "step": out_step, "outputs": outs,
                           "state": state(sched, verified)})
            note_finished()
        assert not pending and len(finished) == len(sc["requests"]), \
            f"{sc['name']}: unfinished {set(specs) - finished}"
    finally:
        sched_cfg.long_prefill_token_threshold = route_threshold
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
        **({"spec_decode_metrics_level": probe.spec_decode_metrics_level,
            "use_eagle": probe.use_eagle,
            "can_skip_drafts": probe.can_skip_drafts} if probe.num_spec_tokens else {}),
        **({"max_num_encoder_input_tokens": probe.max_num_encoder_input_tokens,
            "encoder_cache_size": probe.encoder_cache_manager.cache_size,
            "image_token": IMAGE_TOKEN} if IMAGES else {}),
        "eos_token": EOS_TOKEN,
        "stop_token": STOP_TOKEN,
    }


def main() -> int:
    args = engine_args_parser(__doc__).parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    import torch
    from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange
    from vllm.sampling_params import RepetitionDetectionParams, SamplingParams
    from vllm.v1.request import Request

    def mask(length):
        """Which tokens of an image stand for an embedding; None for all."""
        if not FRAME:
            return None
        embeds = torch.ones(length, dtype=torch.bool)
        embeds[:FRAME] = embeds[length - FRAME:] = False
        return embeds

    global FRAME
    with reference_engine(args) as eng:
        FRAME = int(is_muse(eng.config))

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
            images = [MultiModalFeatureSpec(data=None, modality="image", identifier=name,
                                            mm_position=PlaceholderRange(offset, length, mask(length)))
                      for name, offset, length, *_ in full_images(spec, specs)]
            return Request(request_id=spec["id"], prompt_token_ids=full_prompt(spec, specs),
                           mm_features=images or None,
                           sampling_params=params, pooling_params=None, arrival_time=0.0,
                           cache_salt=spec["salt"], block_hasher=eng.hasher)

        config = {**eng.config, "scheduler": scheduler_record(eng.probe)}
        (args.out / "config.json").write_text(json.dumps(config, indent=1) + "\n")
        print(f"{args.route}: {config['scheduler_cls']}, num_blocks {config['num_blocks']}, "
              f"mamba block {config['scheduler']['mamba_block_size']}", flush=True)

        only = {s for s in args.only.split(",") if s}
        scenarios = scheduler_scenarios(args.max_num_seqs, args.max_model_len)
        if args.draft:
            scenarios = draft_image_loads(config, eng.probe.max_num_encoder_input_tokens) \
                if IMAGES else draft_loads(config)
            if IMAGES and config["num_blocks_per_group"] is not None:
                scenarios = [sc for sc in scenarios if sc["num_blocks"] is None]
        elif IMAGES:
            scenarios = image_scenarios(args.max_num_seqs, eng.probe.max_num_encoder_input_tokens)
            if config["num_blocks_per_group"] is not None:
                scenarios = [sc for sc in scenarios if sc["num_blocks"] is None]
        elif config["num_blocks_per_group"] is not None:
            scenarios = group_pool_scenarios(scenarios, config)
        if FRAME:
            if not IMAGES and not args.draft:
                more = muse_scenarios(config)
                scenarios += [{**sc, "threshold": 128, "requests": [
                    {**DEFAULTS, **r} for r in sc["requests"]]} for sc in more]
            muse_pools(config, scenarios, prompt_length)
        for sc in scenarios:
            if only and sc["name"] not in only:
                continue
            result = run_scenario(sc, eng, make_request, args.route)
            (args.out / f"{sc['name']}.json").write_text(json.dumps(result) + "\n")
            print(f"{args.route} {sc['name']}: {json.dumps(result['stats'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
