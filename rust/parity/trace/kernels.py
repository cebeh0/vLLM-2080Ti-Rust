# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Reads what recorder.cpp wrote and says where the time of a request goes.

    kernels.py <bench/run> requests            the requests with their GPU time
    kernels.py <bench/run> steps <label>       the passes of a request
    kernels.py <bench/run> table <label> prefill|decode [--top N]
                                               time per kernel, per pass
    kernels.py <bench/run> order <label> prefill|decode [--from A --to B]
                                               one pass, kernel by kernel

A pass is everything between two waits of more than --wait microseconds in
which the process launched nothing new; a decode request has many of them, a
long prompt one per chunk. "decode" are the passes that run mostly inside CUDA
graphs, "prefill" the others; passes of up to 300 kernels are left out.
Times are those of the first card (rank 0) unless --rank says otherwise. Needs
numpy, which the reference image has.
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np

RECORD = np.dtype([("start", "<u8"), ("end", "<u8"), ("name", "<u4"), ("corr", "<u4"),
                   ("grid", "<u4", 3), ("block", "<u4", 3), ("stream", "<u4"), ("device", "<u4"),
                   ("graph", "<u4"), ("node", "<u4")])


def short(name):
    """A readable name for a mangled one: what tells kernels apart, no more."""
    for pattern, text in (
        (r"cutlass_75_wmma_tensorop_f16_s161616gemm_f16_(\w+?)_128x2", r"cublas few rows \1"),
        (r"(turing_\w*gemm_fp16_\w+)", r"cublas \1"),
        (r"humming", "humming"), (r"splitKreduce", "cublas splitK reduce"),
        (r"ipc_tp2_remote_push", "push to the other card"), (r"ncclDevKernel_(\w+?)_RING", r"nccl \1"),
        (r"topkGating", "expert choice"), (r"cross_device_reduce_scatter", "reduce scatter"),
    ):
        m = re.search(pattern, name)
        if m:
            return m.expand(text) if "\\" in text else text
    if "elementwise_kernel" in name or "vectorized" in name:
        m = re.search(r"(direct_copy|MulFunctor|CUDAFunctor_add|sigmoid|clamp|silu|DivFunctor|FillFunctor|"
                      r"index_kernel|CompareEq|CompareFunctor|where|sqrt|exp|log|Bitwise\w+)", name)
        return "torch " + (m.group(1) if m else "elementwise")
    m = re.match(r"_ZN?K?((?:\d+[A-Za-z_]\w*)+)", name)
    if m:  # the longest part of a nested C++ name
        parts, rest = [], m.group(1)
        while (n := re.match(r"\d+", rest)):
            size = int(n.group())
            parts.append(rest[n.end():n.end() + size])
            rest = rest[n.end() + size:]
        named = [p for p in parts if "kernel" in p.lower()] or parts
        return max(named, key=len)[:60]
    return name[:60]


def load(run, rank):
    """The kernels of one card in the order they ran, and the short names."""
    found = []
    for path in glob.glob(os.path.join(run, "trace", "*.rec")):
        data = np.fromfile(path, RECORD)
        if len(data) > 1000:
            with open(path[:-4] + ".names", encoding="utf-8") as f:
                names = [line.rstrip("\n").split("\t", 1)[1] for line in f]
            found.append((int(data["device"][0]), os.path.basename(path), data, names))
        if os.path.exists(path[:-4] + ".lost"):
            print("records lost:", path)
    found.sort(key=lambda x: x[1])
    if rank >= len(found):
        raise SystemExit(f"no rank {rank} in {run}: {[f[1] for f in found]}")
    _, file, data, names = found[rank]
    return data[np.argsort(data["start"], kind="stable")], names, file


def busy(data):
    """Time in which at least one kernel ran."""
    if not len(data):
        return 0
    end = np.maximum.accumulate(data["end"].astype(np.int64))
    start = data["start"].astype(np.int64)
    free = np.maximum(0, start[1:] - end[:-1])
    return int(end[-1] - start[0] - free.sum())


def passes(data, wait):
    """Splits a request where the card waited longer than `wait` ns."""
    end = np.maximum.accumulate(data["end"].astype(np.int64))
    cuts = np.flatnonzero(data["start"][1:].astype(np.int64) - end[:-1] > wait) + 1
    return np.split(data, cuts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("what", choices=("requests", "steps", "table", "order"))
    ap.add_argument("label", nargs="?")
    ap.add_argument("part", nargs="?", choices=("prefill", "decode"))
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--wait", type=float, default=200.0)
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--from", dest="first", type=int, default=0)
    ap.add_argument("--to", dest="last", type=int, default=120)
    ap.add_argument("--start", help="a pass begins with each kernel of this name instead: where the card "
                                    "never waits, as with Muse Glimmer, whose passes begin with lookup")
    args = ap.parse_args()
    data, names, file = load(args.run, args.rank)
    label_of = [short(n) for n in names]
    with open(os.path.join(args.run, "requests.jsonl"), encoding="utf-8") as f:
        requests = [json.loads(line) for line in f]
    if args.what == "requests":
        print(f"{file}: {len(data)} records, {len(names)} names")
    for q in requests:
        if args.label and q["label"] != args.label:
            continue
        a, b = q["unix_ns"]
        part = data[(data["start"] >= a) & (data["start"] < b)]
        if args.what == "requests":
            print(f"{q['label']:>10} {q['prompt_tokens']:6} -> {q['completion_tokens']:5}  ttft {q['ttft_s'] * 1e3:8.1f} ms  "
                  f"wall {(b - a) / 1e6:8.1f} ms  busy {busy(part) / 1e6:8.1f} ms  kernels {len(part):7}  "
                  f"in graphs {np.count_nonzero(part['graph']):7}")
            continue
        if args.start:
            hit = np.array([args.start == n for n in label_of])[part["name"]]
            groups = np.split(part, np.flatnonzero(hit))
        else:
            groups = passes(part, args.wait * 1000)
        if args.what == "steps":
            for i, g in enumerate(groups):
                if len(g):
                    span = int(g["end"].max()) - int(g["start"][0])
                    print(f"{i:4}  at {(int(g['start'][0]) - a) / 1e6:9.2f} ms  span {span / 1e6:8.2f}  busy "
                          f"{busy(g) / 1e6:8.2f}  kernels {len(g):6}  in graphs {np.count_nonzero(g['graph']):6}")
            continue
        in_graph = [np.count_nonzero(g["graph"]) * 2 > len(g) for g in groups]
        chosen = [g for g, d in zip(groups, in_graph) if len(g) > 300 and d == (args.part == "decode")]
        if not chosen:
            raise SystemExit("no such pass; see steps, and --start")
        if args.what == "order":
            g = sorted(chosen, key=len)[len(chosen) // 2]
            end = 0
            for i, x in enumerate(g[args.first:args.last]):
                gap = (int(x["start"]) - end) / 1e3 if end else 0.0
                end = max(end, int(x["end"]))
                print(f"{i + args.first:5} {(int(x['end']) - int(x['start'])) / 1e3:8.1f} us  gap {gap:7.1f}  "
                      f"{label_of[x['name']]:58} {x['grid'].tolist()} {x['block'].tolist()}")
            continue
        total = collections.defaultdict(lambda: [0, 0, collections.Counter()])
        everything = 0
        for g in chosen:
            for x, t in zip(g, (g["end"] - g["start"]).tolist()):
                row = total[label_of[x["name"]]]
                row[0] += 1
                row[1] += t
                row[2][str(x["grid"].tolist())] += t
                everything += t
        n = max(1, len(chosen))
        spans = [int(g["end"].max()) - int(g["start"][0]) for g in chosen]
        print(f"{q['label']} {args.part}: {len(chosen)} passes, median span {np.median(spans) / 1e6:.2f} ms, busy "
              f"{np.median([busy(g) for g in chosen]) / 1e6:.2f} ms, kernels {np.median([len(g) for g in chosen]):.0f}")
        for name, (count, t, grids) in sorted(total.items(), key=lambda kv: -kv[1][1])[:args.top]:
            top = ", ".join(f"{k} {v / t:.0%}" for k, v in grids.most_common(3))
            print(f"{t / everything:6.1%} {t / n / 1e3:10.1f} us {count / n:8.1f} x {t / count / 1e3:9.1f} us  {name:58} {top}")


if __name__ == "__main__":
    main()
