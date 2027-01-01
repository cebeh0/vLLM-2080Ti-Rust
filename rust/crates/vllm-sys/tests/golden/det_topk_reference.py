# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/det_topk.rs.

Builds the fork's qsa_det_topk.cu (since v0.3.9) as a pybind11 extension the
way docker/sm75/runtime/qwen4/build-sm75.py does for the image, lets
torch.ops._C.persistent_topk select blocks from seeded scores and puts its
selection in order with the extension. Writes the extension and, per case, the
scores, the visible blocks, the selection before and after as raw little-endian
files plus manifest.json.

Test-time only; the Rust runtime does not use Python.
Usage: python3 det_topk_reference.py <output-dir>
"""
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

import vllm._custom_ops  # noqa: F401  loads the vLLM extensions (torch.ops._C)

out = Path(sys.argv[1])
build = out / "build"
build.mkdir(parents=True, exist_ok=True)
source = Path(os.environ.get("VLLM_FORK_SOURCE_DIR")
              or Path(__file__).resolve().parents[5] / "docker/sm75/runtime/qwen4")
os.environ["TORCH_CUDA_ARCH_LIST"] = "7.5"
module = load(name="qsa_det_topk", sources=[str(source / "qsa_det_topk.cu")],
              build_directory=str(build), extra_cuda_cflags=["-O3", "-std=c++20"],
              extra_cflags=["-O3"], is_python_module=True)
assert module.API_VERSION == 2, module.API_VERSION

torch.manual_seed(20270101)
dev = torch.device("cuda", 0)
K = 512
files = 0


def save(t: torch.Tensor) -> dict:
    global files
    files += 1
    name = f"t{files:04d}.bin"
    (out / name).write_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


cases = []


def case(name: str, logits: torch.Tensor, visible: torch.Tensor, spoil=None) -> None:
    rows, width = logits.shape
    raw = torch.full((rows, K), -7, dtype=torch.int32, device=dev)
    workspace = torch.zeros(1024 * 1024, dtype=torch.uint8, device=dev)
    torch.ops._C.persistent_topk(logits, visible, raw, workspace, K, width)
    if spoil is not None:
        spoil(raw)
    ordered = raw.clone()
    module.canonicalize_topk(logits, visible, ordered, K)
    torch.cuda.synchronize()
    cases.append({"name": name, "logits": save(logits), "visible": save(visible),
                  "raw": save(raw), "ordered": save(ordered), "k": K,
                  "spoiled": spoil is not None})


def seen(rows: int, width: int) -> torch.Tensor:
    """Rows below, at and above the K blocks of a selection, up to all of them."""
    v = torch.randint(K + 1, width + 1, (rows,), dtype=torch.int32, device=dev)
    for row, blocks in enumerate((width, K, K + 1, K - 1, 3)):
        if row < rows - 1:
            v[row] = blocks
    return v


for rows, width in ((64, 1024), (2048, 1100), (8, 65536), (1, 262144)):
    base = torch.randn(rows, width, device=dev, dtype=torch.float32)
    v = seen(rows, width)
    case(f"distinct_{rows}x{width}", base.abs() + 1e-3, v)
    # As the indexer's ReLU makes them: most of the scores are 0.
    case(f"ties_at_0_{rows}x{width}", (base - 0.5).clamp_min(0), v)
    case(f"steps_{rows}x{width}", (base * 2).round().clamp_min(0), v)
case("all_equal", torch.zeros(4, 4096, device=dev), seen(4, 4096))


def double(raw: torch.Tensor) -> None:
    raw[0, 5] = raw[0, 4]


def missing(raw: torch.Tensor) -> None:
    raw[0, 5] = -1


spoil_logits = torch.randn(6, 2048, device=dev).abs()
case("a_block_missing", spoil_logits, seen(6, 2048), missing)
case("a_block_twice", spoil_logits, seen(6, 2048), double)

(out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1))
print(f"{len(cases)} cases, {files} tensors")
