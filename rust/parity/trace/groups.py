# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Adds up the kernels of a trace by what they do in the model (Phase 9, building
block 1), and compares the matrix products with reading their weights once:

    groups.py qwen4 <bench/run> <label>...   decode steps of Qwen4-35B-A3B, 1x1M
    groups.py muse <bench/run> <label>...    all passes of Muse Glimmer 1.5 30B
    groups.py museint4 <bench/run> <label>... the same with INT4 weights

The sizes of the products follow from the number of blocks cuBLAS starts and
from the order inside a layer; they are those of the two routes on two cards.
Times are medians over the passes of a request on rank 0. See kernels.py."""
import collections
import json
import os
import sys

import kernels as K
import numpy as np

GBPS = 531  # what the LM head of Qwen4 reaches
# Blocks of a cuBLAS product for 8 rows -> weights (Qwen4, FP16).
QWEN4 = {(8, 970, 1): 2048 * 124160, (8, 48, 1): 2048 * 6144, (8, 16, 1): 2048 * 2048, (8, 64, 1): 256 * 8192,
         (8, 3, 8): 8192 * 272, (8, 4, 6): 2048 * 512, (8, 2, 8): 2048 * 256, (8, 8, 1): 256 * 2048,
         (2, 1, 11): 2048 * 32, (8, 41, 1): 2048 * 5248, (8, 80, 1): 2048 * 10240, (8, 10, 1): 2048 * 1280}
# The five products of a layer of Muse Glimmer in their order (NVFP4, half of each on a card).
MUSE = [("q, k, v", 6656 * (2048 + 256)), ("gate of the attention", 6656 * 2048), ("output of the attention", 2048 * 6656),
        ("MLP, gate and up", 6656 * 19968), ("MLP, down", 9984 * 6656)]
# With INT4 weights the port computes the first two in one call.
MERGED = [("q, k, v and the gate of the attention", 6656 * (2048 + 256 + 2048)), *MUSE[2:]]
NVFP4_BYTES = 0.5 + 1 / 16  # 4 bit and one FP8 scale for 16 weights
INT4_BYTES = 0.5 + 4 / 256  # 4 bit, an FP16 scale and an FP16 offset for 256 weights
# The kernels a pass of Muse Glimmer begins with: of the text model and of the draft
# model with NVFP4 weights, and of each of them with INT4 weights.
NVFP4_BEGINS = ("lookup",)
INT4_BEGINS = ("_prepare_pos_seq_lens_kernel", "_post_update_kernel")


def requests(run, labels):
    with open(os.path.join(run, "requests.jsonl"), encoding="utf-8") as f:
        found = {q["label"]: q for q in map(json.loads, f)}
    return [found[label] for label in labels]


def cut(data, q):
    a, b = q["unix_ns"]
    return data[(data["start"] >= a) & (data["start"] < b)]


def micros(x):
    return (int(x["end"]) - int(x["start"])) / 1e3


def qwen4_group(name, grid, kind):
    """The group of a kernel between two hyperconnections; kind: what the block holds."""
    if "push" in name:
        return "copies to the other card"
    product = "cublas few rows" in name
    if kind == "GDN":
        if "fused_sigmoid" in name:
            return "GDN: recurrence"
        return "GDN: two large products" if product and grid in ((8, 48, 1), (8, 16, 1)) else "GDN: small kernels"
    if kind == "QSA":
        if "_qsa_sparse" in name:
            return "QSA: attention"
        if "uniform" in name or "topk" in name:
            return "QSA: choice of the blocks"
        return "QSA: two large products" if product else "QSA: small kernels"
    return "experts: Humming" if name == "humming" else "experts: shared expert, routing, glue"


def qwen4(run, labels):
    data, names, _ = K.load(run, 0)
    label_of = [K.short(n) for n in names]
    for q in requests(run, labels):
        rows = collections.defaultdict(list)
        steps = [g for g in K.passes(cut(data, q), 200_000)
                 if len(g) > 2200 and np.count_nonzero(g["graph"]) * 2 > len(g)]
        for g in steps:
            name = [label_of[x["name"]] for x in g]
            grid = [tuple(int(v) for v in x["grid"]) for x in g]
            group = [None] * len(g)
            begin = [i for i, n in enumerate(name) if "_hc_combine_norm" in n]
            for i, following in zip(begin, begin[1:] + [None]):
                end = next(j for j in range(i, i + 8) if "_hc_gate_mix" in name[j])
                group[i:end + 1] = ["hyperconnections"] * (end + 1 - i)
                if following is None or following - end > 80:
                    continue
                inside = " ".join(name[end + 1:following])
                kind = "GDN" if "fused_sigmoid" in inside else "QSA" if "qsa" in inside else "experts"
                for j in range(end + 1, following):
                    group[j] = qwen4_group(name[j], grid[j], kind)
            total = collections.defaultdict(lambda: np.zeros(4))
            for i, x in enumerate(g):
                gap = max(0, int(g[i + 1]["start"]) - int(x["end"])) / 1e3 if i + 1 < len(g) else 0
                weights = QWEN4[grid[i]] * 2 if "few rows" in name[i] else 0
                what = group[i] or ("LM head" if grid[i] == (8, 970, 1) else "rest: draft model, sampling, embedding")
                for key in (what, "whole step"):
                    total[key] += (micros(x), gap, 1, weights)
            for key, value in total.items():
                rows[key].append(value)
        print(f"{q['label']}: {len(steps)} decode steps")
        for key, value in sorted(rows.items()):
            t, gap, n, weights = np.median(np.array(value), axis=0)
            read = f"weights {weights / 1e6:5.0f} MB, {weights / GBPS / 1e3:5.0f} us at {GBPS} GB/s" if weights else ""
            print(f"  {key:40} {t:7.0f} us + gaps {gap:4.0f} us  {n:5.0f} kernels  {read}")


def muse(run, labels, int4=False):
    """With INT4 weights a prefill computes the MLP in pieces, so there the order
    says nothing and the products are one group."""
    data, names, _ = K.load(run, 0)
    label_of = [K.short(n) for n in names]
    begins = np.array([n in (INT4_BEGINS if int4 else NVFP4_BEGINS) for n in label_of])
    for q in requests(run, labels):
        part = cut(data, q)
        kinds = collections.defaultdict(list)
        for g in np.split(part, np.flatnonzero(begins[part["name"]])):
            if len(g) > 1150:
                kinds["text decode" if np.count_nonzero(g["graph"]) * 2 > len(g) else "text prefill"].append(g)
            elif len(g) > 100:
                kinds["draft model"].append(g)
        for kind, found in kinds.items():
            rows = collections.defaultdict(list)
            for g in found:
                total = collections.defaultdict(lambda: np.zeros(3))
                product = 0
                calls = sum("w4a8_gemm" in label_of[n] for n in g["name"])
                layer = MERGED if int4 and calls < 52 * len(MUSE) else MUSE
                for x in g:
                    what, weights = label_of[x["name"]], 0
                    if int4 and "w4a8_gemm" in what and kind == "text prefill":
                        what = "products of the layers"
                    elif ("w4a8_gemm" in what if int4 else what == "humming") and kind != "draft model":
                        what = "product after the layers"
                        if product < 52 * len(layer):
                            what, weights = layer[product % len(layer)]
                        product += 1
                    total[what] += (micros(x), 1, weights * (INT4_BYTES if int4 else NVFP4_BYTES))
                total["whole pass"] += ((int(g["end"].max()) - int(g["start"][0])) / 1e3, len(g), 0)
                for key, value in total.items():
                    rows[key].append(value)
            print(f"{q['label']}, {kind}: {len(found)} passes")
            for key, value in sorted(rows.items(), key=lambda kv: -np.median([v[0] for v in kv[1]]))[:18]:
                t, n, weights = np.median(np.array(value), axis=0)
                read = f"weights {weights / 1e6:5.0f} MB: {weights / t / 1e3:4.0f} GB/s" if weights else ""
                print(f"  {key:42} {t:9.0f} us {n:5.0f} x {t / max(n, 1):8.1f} us  {read}")


if __name__ == "__main__":
    if len(sys.argv) < 4 or sys.argv[1] not in ("qwen4", "muse", "museint4"):
        raise SystemExit(__doc__)
    if sys.argv[1] == "qwen4":
        qwen4(sys.argv[2], sys.argv[3:])
    else:
        muse(sys.argv[2], sys.argv[3:], sys.argv[1] == "museint4")
