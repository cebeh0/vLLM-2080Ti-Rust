# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Determinism of torch.ops._C.persistent_topk, the block selection of the
Qwen4 QSA indexer on SM75 (vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py,
_topk: cooperative_topk needs SM90, so SM75 always takes persistent_topk).

Calls the op 50 times on the same input and reports whether the output order
and the selected set stay the same: once with distinct scores and twice with
ties at 0, as the indexer's ReLU scores produce. Runs in the reference image
on one GPU (docs/rust-port/FINDINGS-PHASE2.md, section 1):

  docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=0 -e HOME=/tmp \
    -v $PWD/topk_determinism.py:/t.py:ro --entrypoint python3 \
    vllm-2080ti:0.3.5-post8-vllm0.34.0 /t.py
"""
import torch

import vllm._custom_ops  # noqa: F401  loads the vLLM extensions (torch.ops._C)

torch.manual_seed(0)
dev = torch.device("cuda:0")
K = 512
WS = 1024 * 1024


def run(logits, visible, reps=50):
    outs = []
    for _ in range(reps):
        idx = torch.empty(logits.shape[0], K, dtype=torch.int32, device=dev)
        ws = torch.zeros(WS, dtype=torch.uint8, device=dev)
        torch.ops._C.persistent_topk(logits, visible, idx, ws, K, logits.shape[1])
        torch.cuda.synchronize()
        outs.append(idx.cpu())
    raw_same = all(torch.equal(outs[0], o) for o in outs[1:])
    sets = [torch.sort(o, dim=1).values for o in outs]
    set_same = all(torch.equal(sets[0], s) for s in sets[1:])
    return raw_same, set_same


for rows, width in ((64, 1024), (1024, 1024), (64, 4096), (16, 65536)):
    visible = torch.randint(K + 1, width + 1, (rows,), dtype=torch.int32, device=dev)
    base = torch.randn(rows, width, device=dev, dtype=torch.float32)
    cases = {
        "distinct": base.abs() + 1e-3,
        "relu(ties at 0)": base.clamp_min(0),
        "relu-sparse(70% zeros)": (base - 0.5).clamp_min(0),
    }
    for name, logits in cases.items():
        raw_same, set_same = run(logits.contiguous(), visible)
        print(f"rows={rows:5d} width={width:6d} {name:24s} order_same={raw_same} set_same={set_same}")
