# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""KV-cache manager goldens: the reference's scheduler and manager, driven on
the CPU with synthetic requests (Phase 5, building block 3).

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

With `--draft` (Phase 6, building block 3) the engine runs DFlash2 as the launcher
starts it: the draft model is built after the target, so its sliding-window
layers join the plan, the state groups get speculative blocks and the block
size grows. The fake worker then samples one token more than the drafts it
accepts of those the step carries; how many it accepts is a pattern of the
request (`accept`), as the reference's sampler could decide them. A step
whose request had no draft from the step before (its rows are padded) accepts
none. The loads are `draft_scenarios`.

config.json also holds the plan itself (`plan`): the tensors of the buffer
and, per group, the pages and the most blocks one request takes.

Muse Glimmer (Phase 8) has blocks of 64 tokens and no states; what its loads
are measured in is the sliding window of its layers (2,048 tokens), and small
pools hold the longest prompt of a load and a little more (`muse_pools`).

Writes OUT/config.json and OUT/<scenario>.json.

Test-time only; the Rust runtime does not use Python.
"""
import argparse
import contextlib
import copy
import json
import random
import sys
from collections import Counter, deque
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


# How many drafts of a request its successive steps accept, repeated.
ACCEPT = {
    "all": [7],
    "none": [0],
    "mixed": [7, 0, 3, 1, 7, 7, 2, 5, 0, 4, 6],
    "few": [1, 0, 0, 2, 0, 1, 3, 0],
    "most": [7, 7, 6, 7, 5, 7, 7, 4],
}


def req(rid, segments, max_tokens, *, seed, at=None, after=None, salt=None, stop_at=None,
        accept=None):
    r = {"id": rid, "segments": [list(s) for s in segments], "max_tokens": max_tokens,
         "at": at, "after": after, "salt": salt, "stop_at": stop_at, "seed": seed}
    return r if accept is None else {**r, "accept": list(accept)}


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


def draft_shape(config):
    """What the loads with drafts are measured in: the main group's block, the
    blocks a request takes besides its main blocks and the draft's (the
    states with their speculative blocks and the ring), and the draft's
    group."""
    groups = config["groups"]
    main = [i for i, g in enumerate(groups) if g["manager"] == "FullAttentionManager"]
    assert len(main) == 1, groups
    if is_muse(config):
        window = groups[[g["manager"] for g in groups].index("SlidingWindowManager")]
        return window["spec"]["sliding_window"], 1, window
    fixed = sum(1 + (g["spec"]["num_speculative_blocks"] or 0) for g in groups
                if g["manager"] == "MambaManager") + 1
    draft = groups[[g["manager"] for g in groups].index("SlidingWindowManager")]
    return groups[main[0]]["block_size"], fixed, draft


def is_muse(config):
    return config["model_type"] == "muse_glimmer"


def muse_pools(config, scenarios, length_of):
    """Gives the loads with a small pool one for Muse Glimmer: the blocks of its
    longest request and up to as many again. `length_of` is the length of the
    prompt of a request among those of its load, by id."""
    for n, sc in enumerate(scenarios):
        if sc["num_blocks"] is None:
            continue
        specs = {r["id"]: r for r in sc["requests"]}
        most = max(length_of(r, specs) + r["max_tokens"] for r in sc["requests"])
        # The drafts of the last step and the step in flight.
        most = min(most + 16, config["max_model_len"])
        need = sum(min(-(-most // g["block_size"]),
                       g["max_admission_blocks_per_request"] or most) for g in config["groups"])
        sc["num_blocks"] = min(1 + need + 37 * n % need, config["num_blocks"])
    return scenarios


def muse_scenarios(config):
    """What the other loads leave out for Muse Glimmer: prompts and hits next to
    the ends of its blocks, its window and its steps."""
    window, _, _ = draft_shape(config)
    block = config["groups"][0]["block_size"]
    limit = config["max_model_len"]
    names = list(ACCEPT)
    out = []

    def add(name, requests, num_blocks=None):
        out.append({"name": name, "num_blocks": num_blocks, "requests": [
            {**r, "accept": ACCEPT[names[n % len(names)]]} for n, r in enumerate(requests)]})

    def chain(prefix, loads):
        """One request after the other."""
        return [req(f"{prefix}{n}", segments, length, seed=2000 + 100 * ord(prefix) + n,
                    **({"after": f"{prefix}{n - 1}"} if n else {"at": 0}))
                for n, (segments, length) in enumerate(loads)]

    ends = [block, 2 * block, window, window + block, 2 * window, 3 * window + 5 * block]
    lengths = [end + d for end in ends for d in (-1, 0, 1)]
    add("block_edges", chain("a", [([(2000 + n // 2, lengths[n // 2])], 9)
                                   for n in range(2 * len(lengths))]))
    # A long prompt, then ones that leave it at another place: the windows hit
    # where all their blocks before that place are still cached.
    long = (2100, 6 * window + 100)
    cuts = [6 * window, 5 * window + 1, 5 * window, 4 * window - block, 3 * window + 40,
            2 * window, window + block, window, window - 1, block, block - 1]
    leave = [([long], 20)]
    for n, cut in enumerate(cuts):
        leave += [([(2100, cut), (2101 + n, 300)], 12), ([long], 5)]
    add("leave", chain("b", leave))
    # The same where the pool holds little more than one request.
    add("leave_small", chain("c", leave), num_blocks=0)
    # Long answers: the windows give their blocks back while they grow.
    add("long_answers", chain("d", [
        ([(2200, 40)], 1200), ([(2200, 40)], 30), ([(2201, window - 30)], 700),
        ([(2201, window - 30), (2202, 500)], 300)]))
    add("eviction", chain("e", [([(2300 + n % 5, 2 * window + 77 * n)], 25) for n in range(15)]),
        num_blocks=0)
    assert all(sum(n for _, n in r["segments"]) + r["max_tokens"] < limit
               for sc in out for r in sc["requests"]), limit
    return out


def load_length(request, _specs=None):
    return sum(length for _, length in request["segments"])


def draft_scenarios(config):
    """The loads with drafts."""
    max_num_seqs = config["max_num_seqs"]
    groups = config["groups"]
    counts = config["num_blocks_per_group"]
    b, fixed, draft = draft_shape(config)
    names = list(ACCEPT)
    out = []

    def add(name, requests, num_blocks=None):
        out.append({"name": name, "num_blocks": num_blocks, "requests": requests})

    add("chunks_and_decode", [
        req("r0", [(1, 5000)], 60, at=0, seed=11, accept=ACCEPT["mixed"]),
        req("r1", [(2, b - 12)], 80, at=0, seed=12, accept=ACCEPT["all"]),
        req("r2", [(3, 2 * b - 30)], 50, at=2, seed=13, accept=ACCEPT["none"]),
    ])
    # Decodes over a block boundary from every offset a step can start at,
    # with every pattern.
    cross = []
    for n in range(20):
        cross.append(req(f"x{n}", [(700 + n, 2 * b - 1 - n)], 45,
                         after=None if n < max_num_seqs else f"x{n - max_num_seqs}",
                         at=0 if n < max_num_seqs else None, seed=700 + n,
                         accept=ACCEPT[names[n % len(names)]]))
    add("boundaries", cross)
    add("repeat_and_salt", [
        req("a", [(3, 5000)], 20, at=0, seed=21, accept=ACCEPT["mixed"]),
        req("b", [(3, 5000)], 20, after="a", seed=22, accept=ACCEPT["few"]),
        req("c", [(3, 5000)], 20, after="b", salt="s1", seed=23, accept=ACCEPT["all"]),
        req("d", [(3, 5000)], 20, after="c", salt="s1", seed=24, accept=ACCEPT["most"]),
        req("e", [(3, 5000), (4, 3000)], 20, after="d", seed=25, accept=ACCEPT["mixed"]),
    ])
    add("twins_same_step", [
        req(f"t{n}", [(5, 3000)], 16, at=0, seed=31 + n, accept=ACCEPT[names[n]])
        for n in range(3)])
    add("junction", [
        req("j0", [(6, 6000), (7, 1500)], 9, at=0, seed=41, accept=ACCEPT["all"]),
        req("j1", [(6, 6000), (8, 1500)], 9, after="j0", seed=42, accept=ACCEPT["mixed"]),
        req("j2", [(6, 6000), (9, 1500)], 9, after="j1", seed=43, accept=ACCEPT["none"]),
        req("j3", [(6, 6000), (9, 1500), (10, 2500)], 9, after="j2", seed=44,
            accept=ACCEPT["few"]),
    ])
    # Among them prompts one token longer than the hit: the step is padded
    # to the drafts' rows.
    edges, prev = [], None
    for n, length in enumerate([b - 1, b, b + 1, 2 * b, 2 * b + 1, 3 * b, 3 * b + 1]):
        first, again = f"e{n}", f"e{n}r"
        edges.append(req(first, [(20 + n, length)], 12, after=prev,
                         at=0 if prev is None else None, seed=50 + 2 * n,
                         accept=ACCEPT["mixed"]))
        edges.append(req(again, [(20 + n, length)], 12, after=first, seed=51 + 2 * n,
                         accept=ACCEPT["most"]))
        prev = again
    add("edges", edges)
    # Prompts longer than the draft window holds, extended and cut short:
    # the draft group hits only where its last block is still cached.
    add("window", [
        req("w0", [(80, 12 * b + 100)], 30, at=0, seed=801, accept=ACCEPT["mixed"]),
        req("w1", [(80, 12 * b + 100)], 10, after="w0", seed=802, accept=ACCEPT["all"]),
        req("w2", [(80, 12 * b + 100), (81, 3 * b)], 10, after="w1", seed=803,
            accept=ACCEPT["few"]),
        req("w3", [(80, 7 * b), (82, 2 * b)], 10, after="w2", seed=804, accept=ACCEPT["most"]),
        req("w4", [(80, 7 * b), (83, 5 * b)], 10, after="w3", seed=805, accept=ACCEPT["all"]),
    ])
    # Decodes one token at a time, and a few, past the tokens where the
    # window leaves a block of the draft.
    window = draft["spec"]["sliding_window"]
    leave = []
    for n in range(8):
        leave.append(req(f"v{n}", [(840 + n, (1 + n % 3) * b + window - 6 + n)], 14,
                         after=None if n < max_num_seqs else f"v{n - max_num_seqs}",
                         at=0 if n < max_num_seqs else None, seed=840 + n,
                         accept=ACCEPT[["none", "few"][n % 2]]))
    add("window_edge", leave)
    if config["max_num_batched_tokens"] >= 4 * b:
        # No profile has such a budget: chunks of several blocks, after which
        # the speculative blocks move behind the state's new block.
        add("wide_chunks", [
            req("k0", [(860, 23 * b + 40)], 30, at=0, seed=861, accept=ACCEPT["mixed"]),
            req("k1", [(860, 11 * b), (861, 2 * b + 9)], 20, after="k0", seed=862,
                accept=ACCEPT["all"]),
            req("k2", [(862, 13 * b - 1)], 20, after="k1", seed=863, accept=ACCEPT["few"]),
            req("k3", [(862, 12 * b), (863, 14 * b)], 20, after="k2", seed=864,
                accept=ACCEPT["most"]),
        ])
    conc = []
    lengths = [9000, 300, 4500, b, 7000, 1200, 3000, 5200]
    for n, length in enumerate(lengths[: max_num_seqs + 3]):
        segs = [(60, 2700), (61 + n, length)] if n % 2 else [(61 + n, length)]
        conc.append(req(f"c{n}", segs, 60 + 17 * n, at=[0, 0, 1, 2, 3, 5, 8, 13][n],
                        stop_at=9 if n == 2 else None, seed=70 + n,
                        accept=ACCEPT[names[n % len(names)]]))
    conc.append(req("c_again", [(60, 2700), (62, lengths[1])], 25, after="c1", seed=90,
                    accept=ACCEPT["mixed"]))
    add("concurrent", conc)
    # Drawn at random: prefixes in common, patterns, pools.
    for n in range(12):
        rng = random.Random(6300 + n)
        heads = [[(900 + 10 * n + k, rng.randint(1, 4 * b))] for k in range(3)]
        load = []
        for k in range(rng.randint(3, 9)):
            segs = list(rng.choice(heads)) if rng.random() < 0.6 else []
            segs.append((1000 * n + k + 5000, rng.choice([1, rng.randint(1, 60),
                                                          rng.randint(1, 3 * b)])))
            when = {"at": rng.randint(0, 25)}
            if load and rng.random() < 0.3:
                when = {"after": rng.choice(load)["id"]}
            pattern = [rng.choice([0, 7, rng.randint(0, 7)]) for _ in range(rng.randint(1, 9))]
            load.append(req(f"q{k}", segs, rng.randint(1, 120), seed=1000 * n + k + 7000,
                            accept=pattern, **when))
        longest = max(sum(length for _, length in r["segments"]) for r in load)
        pool = None
        if counts is None and rng.random() < 0.6:
            # Room for one request of the longest prompt and a little more.
            pool = 2 * (longest // b) + fixed + len(groups) + 6 + rng.randint(0, 2 * fixed)
        add(f"random{n:02}", load, pool)
    if counts is None:
        # A small pool: eviction from the free queue's head.
        lru, prev = [], None
        for n in range(7):
            lru.append(req(f"l{n}", [(100 + n, 4 * b + 300)], 12, after=prev,
                           at=0 if prev is None else None, seed=110 + n,
                           accept=ACCEPT[names[n % len(names)]]))
            prev = f"l{n}"
        lru.append(req("l0r", [(100, 4 * b + 300)], 12, after="l6", seed=120,
                       accept=ACCEPT["mixed"]))
        lru.append(req("l6r", [(106, 4 * b + 300)], 12, after="l0r", seed=121,
                       accept=ACCEPT["all"]))
        add("lru", lru, fixed + 30)
        if is_muse(config):
            assert max_num_seqs == 1, "the loads that preempt are for blocks of Qwen4"
            return muse_pools(config, out + muse_scenarios(config), load_length)
        if max_num_seqs > 1:
            # Prompts of eight blocks that reach the ninth while decoding:
            # the pool admits two of them (the draft group's need is capped
            # by its window) and not both ninth blocks, so one is preempted,
            # with its last step's tokens still to come, and resumes with a
            # prefix hit.
            admitted = fixed + 8 + draft["max_admission_blocks_per_request"]
            for extra in range(4):
                add(f"preempt{extra}", [
                    req(f"p{n}", [(130 + n, 8 * b - 21)], 60, at=n, seed=140 + n,
                        accept=ACCEPT[names[(n + extra) % len(names)]]) for n in range(3)],
                    1 + admitted + fixed + 8 + 1 + 2 * extra)
    elif max_num_seqs > 1:
        # A pool per group: the main, the draft or the state pools run out.
        def limits(**small):
            role = {"FullAttentionManager": "main", "SlidingWindowManager": "draft",
                    "MambaManager": "state", "CircularBufferManager": "ring"}
            return [1 + small.get(role[g["manager"]], n - 1) for g, n in zip(groups, counts)]

        # One request; with `align` it holds its last state until the next is cached.
        spec = groups[0]["spec"]
        states = 1 + spec["num_speculative_blocks"] + (spec["mamba_cache_mode"] == "align")
        pair = [req(f"m{n}", [(300 + n, 8 * b - 21)], 60, at=n, seed=230 + n,
                    accept=ACCEPT[names[n]]) for n in range(3)]
        add("main_limit", pair, limits(main=16))
        add("draft_limit", pair, limits(draft=6))
        add("state_limit", [req(f"o{n}", [(320 + n, 700 + 900 * n)], 30, at=n, seed=250 + n,
                                accept=ACCEPT[names[n]]) for n in range(4)],
            limits(state=states))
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
        # One pool, or one per group.
        self.pools = [self.mgr.block_pool]
        self.per_group = self.mgr.kv_cache_config.num_blocks_per_group is not None
        if self.per_group:
            self.pools = list(self.mgr.coordinator.block_pools)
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
            op["free"] = sum(pool.get_num_free_blocks() for pool in self.pools)
            self.ops.append(op)
            if name == "get_computed_blocks" and ret[1]:
                self.stats["hits"] += 1
                self.stats["hit_tokens"] += ret[1]
            if name == "allocate_slots" and ret is None:
                self.stats["refused"] += 1
            return ret
        return call

    def blocks_of(self, pool):
        free = []
        node = pool.free_block_queue.fake_free_list_head.next_free_block
        while node is not None and node is not pool.free_block_queue.fake_free_list_tail:
            free.append(node.block_id)
            node = node.next_free_block
        blocks = [[b.block_id, b.ref_cnt, b.block_hash_num_tokens] for b in pool.blocks
                  if not b.is_null and (b.ref_cnt or b.block_hash is not None)]
        return {"free_order": free, "blocks": blocks}

    def pool_state(self):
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
        pools = [self.blocks_of(pool) for pool in self.pools]
        return {**({"pools": pools} if self.per_group else pools[0]), "managers": managers}


def summarize_output(out):
    cached = out.scheduled_cached_reqs
    drafts = {rid: len(ids) for rid, ids in out.scheduled_spec_decode_tokens.items()}
    return {
        "tokens": dict(out.num_scheduled_tokens),
        **({"drafts": drafts} if drafts else {}),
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
    # The fake worker with drafts: tokens sampled so far, steps that verified
    # drafts, and the requests its last step made drafts for.
    produced, verified, drafted = Counter(), Counter(), set()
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
            accepted = {}
            drafted -= set(out.preempted_req_ids or ())
            for rid in req_ids:
                r = sched.requests[rid]
                if r.is_prefill_chunk:
                    sampled.append([])
                    continue
                if sched.num_spec_tokens:
                    n = 0
                    drafts = len(out.scheduled_spec_decode_tokens.get(rid, ()))
                    if drafts and rid in drafted:
                        pattern = specs[rid]["accept"]
                        n = min(pattern[verified[rid] % len(pattern)], drafts)
                        verified[rid] += 1
                        accepted[rid] = n
                    drafted.add(rid)
                    first = produced[rid]
                    produced[rid] += 1 + n
                    sampled.append([
                        STOP_TOKEN if k == specs[rid]["stop_at"] else
                        out_token(specs[rid]["seed"], k) for k in range(first, produced[rid])])
                    continue
                k = r.num_output_tokens + r.num_output_placeholders - 1
                stop_at = specs[rid]["stop_at"]
                tok = STOP_TOKEN if stop_at is not None and k == stop_at else \
                    out_token(specs[rid]["seed"], k)
                sampled.append([tok])
            if accepted:
                rec.ops[-1]["accepted"] = accepted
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
    if sched.num_spec_tokens:
        rec.stats["verified"] = sum(verified.values())
    rec.stats["ops"] = len(rec.ops)
    counts = sched.kv_cache_manager.kv_cache_config.num_blocks_per_group
    return {"route": route, "scenario": sc["name"], "num_blocks": sched.kv_cache_manager.block_pool.num_gpu_blocks,
            **({} if counts is None else {"num_blocks_per_group": list(counts)}),
            "requests": sc["requests"], "stats": rec.stats, "ops": rec.ops}


def spec_record(spec):
    rec = {"cls": type(spec).__name__, "block_size": spec.block_size}
    for key in ("prefix_cacheable", "dcp_sharded", "mamba_cache_mode", "num_speculative_blocks",
                "num_prefill_checkpoint_blocks", "prefill_checkpoint_alignment",
                "sliding_window", "extra_retained_tokens", "num_kv_heads", "head_size",
                "page_size_bytes", "page_size_padded"):
        try:
            value = getattr(spec, key, None)
        except NotImplementedError:
            value = None
        if isinstance(value, (bool, int, str)) or value is None:
            rec[key] = value
    return rec


def plan_record(config, vllm_config):
    """The planned buffer: its tensors and per group the page and the most
    blocks one request of `max_model_len` takes of the pool."""
    from vllm.utils.math_utils import cdiv
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs, get_block_table_width

    groups = []
    max_len = vllm_config.model_config.max_model_len
    for g in config.kv_cache_groups:
        spec = g.kv_cache_spec
        width = spec.max_num_blocks_per_req(vllm_config, max_len)
        groups.append({
            "layers": list(g.layer_names),
            "is_eagle_group": g.is_eagle_group,
            "page_size_bytes": spec.page_size_bytes,
            "max_blocks": (spec.max_memory_usage_pages(vllm_config)
                           if isinstance(spec, UniformTypeKVCacheSpecs)
                           else cdiv(spec.max_memory_usage_bytes(vllm_config),
                                     spec.page_size_bytes)),
            "max_num_blocks_per_req": width,
            "table_width": get_block_table_width(
                width, spec.block_size, token_alignment=spec.block_table_token_alignment),
        })
    cache = vllm_config.cache_config
    return {
        "num_blocks": config.num_blocks,
        "num_blocks_per_group": config.num_blocks_per_group,
        "block_size": cache.block_size,
        "mamba_page_size_padded": getattr(cache, "mamba_page_size_padded", None),
        "groups": groups,
        "tensors": [
            {"size": t.size, "layers": list(t.layers), "layer_stride": t.layer_stride,
             "block_stride": t.block_stride, "offset": t.offset,
             "group_num_blocks": t.group_num_blocks}
            for t in config.kv_cache_tensors
        ],
    }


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
    ap.add_argument("--draft", default=None, help="DFlash2 checkpoint: run with drafts")
    ap.add_argument("--long-prefill-token-threshold", type=int, default=0)
    ap.add_argument("--prefill-schedule-interval", type=int, default=1)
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
    drafting = {}
    if args.draft:
        # The launcher's `dflash2/7` (FINDINGS-PHASE6).
        drafting["speculative_config"] = {
            "method": "dflash", "num_speculative_tokens": 7, "model": args.draft,
            "attention_backend": "TRITON_ATTN", "kv_cache_dtype": "float16",
            "draft_sample_method": "greedy"}
        drafting["per_request_spec_decode_metrics"] = "detailed"
    pace = {}
    if args.long_prefill_token_threshold:
        pace["long_prefill_token_threshold"] = args.long_prefill_token_threshold
    if args.prefill_schedule_interval > 1:
        pace["prefill_schedule_interval"] = args.prefill_schedule_interval
    model_type = json.loads((Path(args.model) / "config.json").read_text())["model_type"]
    if model_type == "muse_glimmer":
        # The server's arguments of run `p8-eng-safe-draft`.
        cache_mode = {}
        family = {}
    else:
        family = {
            "mm_processor_kwargs": {"size": {"shortest_edge": 65536, "longest_edge": 1048576}},
            "engram_config": {"disk_offload": True},
            "additional_config": {"gdn_prefill_backend": "flashqla_legacy"},
        }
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
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        enable_chunked_prefill=True,
        # The compact plan derives its counts and takes no override.
        num_gpu_blocks_override=args.num_blocks if args.kv_cache_dtype == "fp8" else None,
        load_format="dummy",
        kernel_config={"enable_jit_warmup": False},
        **drafting,
        **pace,
        **family,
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
        model = get_model(vllm_config=vllm_config)
        if args.draft:
            # The model runner's order: the speculator loads its model after
            # the target and marks its attention layers as the draft's.
            from vllm.v1.worker.gpu.spec_decode import init_speculator
            init_speculator(vllm_config, device, None).load_model(model)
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
        # As in v1/engine/core.py: without prefix caching requests get no hashes.
        hasher = get_request_block_hasher(hash_block_size, hash_fn,
                                          vllm_config.num_hash_lookahead_tokens) if caching else None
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
            "route": args.route, "model_type": model_type, "max_model_len": args.max_model_len,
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
            "num_speculative_tokens": vllm_config.num_speculative_tokens,
            "num_lookahead_tokens": probe.num_lookahead_tokens,
            "long_prefill_token_threshold":
                vllm_config.scheduler_config.long_prefill_token_threshold,
            "plan": plan_record(configs[0], vllm_config),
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
        loads = draft_scenarios(config) if args.draft else scenarios(args.max_num_seqs)
        if is_muse(config) and not args.draft:
            loads = muse_pools(config, loads + muse_scenarios(config), load_length)
        for sc in loads:
            if only and sc["name"] not in only:
                continue
            result = run_scenario(sc, eng.make_scheduler, make_request, args.route)
            (args.out / f"{sc['name']}.json").write_text(json.dumps(result) + "\n")
            print(f"{args.route} {sc['name']}: {json.dumps(result['stats'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
