# SPDX-License-Identifier: Apache-2.0
# Phase-0 helper for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Builds the Triton table of INVENTORY.md section 7.3: every hand-written
# Triton kernel seen in any of the given runs, with source file, fork flag,
# cached variants, constexpr parameters, GPU time in the first run and the
# proposal (V = precompile, V+A = precompile after enumerating variants).
# Usage: triton_table.py <triton-kernels.tsv> <triton-variants.tsv> <fork-files.txt> <run-dir>...
import json
import os
import sys
from collections import defaultdict

import report

SHAPE_HINTS = ("stride", "CTX", "CONTEXT", "WIDTH", "ENTRIES", "seqlen", "state_len", "N", "TOPK", "NUM_TILES")


def main() -> None:
    names = report.load_triton(sys.argv[1])
    variants = dict(line.rstrip("\n").split("\t", 1) for line in open(sys.argv[2], encoding="utf-8"))
    fork_files = {l.strip() for l in open(sys.argv[3], encoding="utf-8") if l.strip()}
    gpu_ms = defaultdict(dict)
    files = {}
    for i, run in enumerate(sys.argv[4:]):
        summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
        executed = report.executed_files(summary)
        for (label, rank), t in report.windows(summary).items():
            if rank != "rank0":
                continue
            for k, v in t["kernels"].items():
                if report.origin(k, names) != "Triton (hand-written)":
                    continue
                gpu_ms[k][i] = gpu_ms[k].get(i, 0) + v["gpu_us"] / 1000
                files.setdefault(k, report.pick_file(k, names, executed))
    for k in sorted(gpu_ms, key=lambda k: -gpu_ms[k].get(0, 0)):
        f = files[k]
        const = report.CONSTEXPR.get((k, f), "")
        var = int(variants.get(k, "1") or 1)
        shape = var > 1 or any(
            c == h if len(h) == 1 else h.lower() in c.lower()
            for c in const.split(",") for h in SHAPE_HINTS
        )
        shown = ", ".join(const.split(",")[:6]) + (", …" if len(const.split(",")) > 6 else "")
        print(f"| `{k}` | `{f}` | {'ja' if f in fork_files else ''} | {var} | {shown} | "
              f"{gpu_ms[k].get(0, 0):.1f} | {'V+A' if shape else 'V'} |")


if __name__ == "__main__":
    main()
