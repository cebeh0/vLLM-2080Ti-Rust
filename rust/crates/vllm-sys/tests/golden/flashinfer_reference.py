# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/flashinfer_ops.rs.

Loads the FlashInfer 0.7.3 modules that the reference run JIT-compiled
(<cache>/flashinfer/0.7.3/75/cached_ops/<module>/<module>.so) with
tvm_ffi.load_module, as FlashInfer does, and calls the functions the route
uses with torch tensors on seeded inputs. Writes, per case, every argument
before the call, every tensor argument after the call and the return value
(raw little-endian tensor files plus manifest.json). The Rust test replays the
cases through its own build of the modules and compares bitwise.

Test-time only; the Rust runtime does not use Python.
Usage: python3 flashinfer_reference.py <cached_ops-dir> <output-dir>
"""
import json
import sys
from pathlib import Path

import torch
import tvm_ffi

cached_ops = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
modules = {
    name: tvm_ffi.load_module(str(cached_ops / name / f"{name}.so"))
    for name in ("norm", "sampling", "topk", "pcie_ipc_comm")
}
files = 0


def save(t: torch.Tensor) -> dict:
    global files
    files += 1
    name = f"t{files:04d}.bin"
    data = t.detach().contiguous().cpu()
    if data.dtype == torch.bool:
        data = data.view(torch.uint8)
    (out / name).write_bytes(data.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


def encode(value) -> dict:
    if value is None:
        return {"none": True}
    if isinstance(value, torch.Tensor):
        return {"tensor": save(value)}
    if isinstance(value, bool):
        return {"bool": value}
    if isinstance(value, int):
        return {"int": value}
    if isinstance(value, float):
        return {"float": value}
    raise TypeError(type(value))


cases = []


def case(name: str, module: str, function: str, *args) -> None:
    before = [encode(a) for a in args]
    call_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    result = getattr(modules[module], function)(*call_args)
    torch.cuda.synchronize()
    after = [save(a) if isinstance(a, torch.Tensor) else None for a in call_args]
    cases.append(
        {
            "name": name,
            "module": module,
            "function": function,
            "args": before,
            "after": after,
            "returns": encode(result),
        }
    )


torch.manual_seed(20261219)
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
f16, f32, i32 = torch.float16, torch.float32, torch.int32
# flashinfer/topk.py _ROW_STATES_NBYTES; zeroed scratch of the multi-CTA
# radix kernels (flashinfer.topk._get_row_states_buffer).
ROW_STATES_NBYTES = 1024 * 1024
# device_support_pdl() is False below compute capability 9.0.
PDL = False


def row_states() -> torch.Tensor:
    return torch.zeros(ROW_STATES_NBYTES, dtype=torch.uint8, device=dev)


# norm.gemma_rmsnorm(out, input, weight, eps, enable_pdl): QSA indexer, rows
# are tokens x index heads.
for rows, dim in ((64, 128), (7, 256)):
    x = (torch.randn(rows, dim, device=dev) * 3).to(f16)
    w = (torch.randn(dim, device=dev) * 0.1).to(f16)
    case(f"gemma_rmsnorm_{rows}x{dim}", "norm", "gemma_rmsnorm", torch.zeros_like(x), x, w, 1e-6, PDL)

# topk.radix_topk(input, output_indices, output_values, row_states, k,
# sorted_output, deterministic, tie_break, dsa_graph_safe): flashinfer.top_k(
# sorted=True, deterministic=True) of vLLM's logits processor on f16 logits.
# 131072 columns take the multi-CTA path, 32000 the single-CTA path; f16
# logits of that length contain many ties.
for batch, vocab, k in ((1, 131072, 8), (4, 32000, 64), (2, 131072, 256)):
    logits = (torch.randn(batch, vocab, device=dev) * 4).to(f16)
    case(
        f"radix_topk_{batch}x{vocab}_k{k}",
        "topk",
        "radix_topk",
        logits,
        torch.full((batch, k), -1, dtype=i32, device=dev),
        torch.zeros(batch, k, dtype=f16, device=dev),
        row_states(),
        k,
        True,
        True,
        0,
        False,
    )

# sampling: the functions behind vLLM's FlashInfer sampler (top-k/top-p),
# deterministic, with explicit Philox seed and offset.
batch, vocab = 4, 32000
logits = torch.randn(batch, vocab, device=dev) * 3
probs = torch.softmax(logits, dim=-1)
case("top_k_mask_logits", "sampling", "top_k_mask_logits", logits, torch.zeros_like(logits), None, 50, row_states())
case(
    "top_k_mask_logits_per_row",
    "sampling",
    "top_k_mask_logits",
    logits,
    torch.zeros_like(logits),
    torch.tensor([1, 20, 50, vocab], dtype=i32, device=dev),
    0,
    row_states(),
)


def sample_outputs():
    return torch.full((batch,), -1, dtype=i32, device=dev), torch.zeros(batch, dtype=torch.bool, device=dev)


case(
    "top_p_sampling_from_probs",
    "sampling",
    "top_p_sampling_from_probs",
    probs,
    *sample_outputs(),
    None,
    None,
    0.9,
    True,
    None,
    1234,
    None,
    0,
)
case(
    "top_k_sampling_from_probs",
    "sampling",
    "top_k_sampling_from_probs",
    probs,
    *sample_outputs(),
    None,
    None,
    20,
    True,
    None,
    1234,
    None,
    4,
)
case(
    "top_k_top_p_sampling_from_probs",
    "sampling",
    "top_k_top_p_sampling_from_probs",
    probs,
    *sample_outputs(),
    None,
    torch.tensor([1, 5, 50, vocab], dtype=i32, device=dev),
    0.0,
    torch.tensor([0.5, 0.9, 0.95, 1.0], dtype=f32, device=dev),
    0.0,
    True,
    None,
    99,
    None,
    8,
)

# pcie_ipc_comm: host-side queries (the all-reduce itself needs two ranks and
# is compared in the TP phase). max_numel = largest capture batch x hidden
# size, max_blocks = AR_MAX_BLOCKS (flashinfer/comm/pcie_ipc_collectives).
case("pcie_ipc_memop_supported", "pcie_ipc_comm", "pcie_ipc_memop_supported")
for world, numel in ((2, 8 * 2048), (4, 64 * 2048)):
    case(f"pcie_ipc_workspace_size_tp{world}", "pcie_ipc_comm", "pcie_ipc_workspace_size", world, numel, 2, 128)

(out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1))
