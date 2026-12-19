# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Checks fixed_topk (sitecustomize.py next to this file) against
torch.ops._C.persistent_topk on one GPU, before the diagnostic run uses it:

1. Rows with at most 512 visible blocks: persistent_topk returns them in
   ascending order, and fixed_topk returns the same entries.
2. Rows with more visible blocks and distinct scores: the same set.
3. Scores with ties (ReLU zeros): fixed_topk returns the same output 50 times,
   and it is a valid top-k (no unselected visible score above a selected one)
   with ties going to the lower block index.

Usage, in the reference image with one GPU:
  python3 check.py
"""
import importlib.util
import os
import sys

import torch

import vllm._custom_ops  # noqa: F401  loads the vLLM extensions (torch.ops._C)

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fixed_topk_hook",
                                              os.path.join(HERE, "sitecustomize.py"))
hook = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hook)

K = 512
dev = torch.device("cuda:0")
torch.manual_seed(1)
failures = []


def persistent(logits, visible):
    out = torch.full((logits.shape[0], K), -7, dtype=torch.int32, device=dev)
    ws = torch.zeros(1024 * 1024, dtype=torch.uint8, device=dev)
    torch.ops._C.persistent_topk(logits, visible, out, ws, K, logits.shape[1])
    return out.cpu()


def fixed(logits, visible):
    out = torch.empty((logits.shape[0], K), dtype=torch.int32, device=dev)
    hook.fixed_topk(logits, visible, out, K)
    return out.cpu()


def check(name, ok):
    print(f"{'ok  ' if ok else 'FAIL'} {name}")
    if not ok:
        failures.append(name)


# 1. At most K visible blocks: all of them, ascending, in both.
for width in (64, 512, 1024, 4096):
    rows = 256
    logits = torch.randn(rows, width, device=dev)
    visible = torch.randint(0, min(K, width) + 1, (rows,), dtype=torch.int32, device=dev)
    p, f = persistent(logits, visible), fixed(logits, visible)
    vis = visible.cpu()
    asc = all(torch.equal(p[r, :vis[r]], torch.arange(int(vis[r]), dtype=torch.int32))
              for r in range(rows))
    same = all(torch.equal(p[r, :vis[r]], f[r, :vis[r]]) for r in range(rows))
    tail = sorted({int(x) for r in range(rows) for x in p[r, vis[r]:].tolist()})[:5]
    check(f"width {width}: visible <= {K} ascending in persistent_topk", asc)
    check(f"width {width}: visible <= {K} same entries in fixed_topk "
          f"(persistent tail values {tail})", same)

# 2. More than K visible blocks, distinct scores: same set.
for rows, width in ((64, 1024), (1024, 1024), (64, 4096), (16, 65536)):
    logits = torch.randn(rows, width, device=dev)
    visible = torch.randint(K + 1, width + 1, (rows,), dtype=torch.int32, device=dev)
    p, f = persistent(logits, visible), fixed(logits, visible)
    same = torch.equal(torch.sort(p, dim=1).values, f)
    check(f"{rows}x{width}: distinct scores, same set as persistent_topk", same)

# 3. Ties: fixed output, valid top-k, ties to the lower index.
for rows, width in ((64, 1024), (1024, 1024), (16, 65536)):
    base = torch.randn(rows, width, device=dev)
    for name, logits in (("relu", base.clamp_min(0)), ("relu-sparse", (base - 0.5).clamp_min(0)),
                         ("signed zeros", torch.where(base > 0, base, -0.0 * base.abs()))):
        visible = torch.randint(K + 1, width + 1, (rows,), dtype=torch.int32, device=dev)
        outs = [fixed(logits, visible) for _ in range(50)]
        stable = all(torch.equal(outs[0], o) for o in outs[1:])
        f = outs[0].long()
        lc, vis = logits.cpu(), visible.cpu()
        valid = True
        for r in range(rows):
            sel = f[r]
            mask = torch.zeros(width, dtype=torch.bool)
            mask[sel] = True
            v = int(vis[r])
            chosen = lc[r, sel]
            rest = lc[r, :v][~mask[:v]]
            threshold = chosen.min()
            # every unselected visible score is at most the threshold, and
            # on the threshold the selected indices are the lowest ones
            ties_rest = torch.nonzero(lc[r, :v].eq(threshold) & ~mask[:v]).flatten()
            ties_sel = sel[chosen.eq(threshold)]
            ok = ((rest.numel() == 0 or rest.max() <= threshold)
                  and (ties_rest.numel() == 0 or ties_sel.max() < ties_rest.min())
                  and bool((sel < v).all()) and torch.equal(sel, torch.sort(sel).values))
            valid &= ok
        check(f"{rows}x{width} {name}: same output 50 times", stable)
        check(f"{rows}x{width} {name}: valid top-k, ties to the lower index", valid)

print("FAILED: " + ", ".join(failures) if failures else "all checks passed")
sys.exit(1 if failures else 0)
