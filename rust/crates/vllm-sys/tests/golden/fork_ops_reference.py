# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/fork_ops.rs.

Runs the fork's pybind11 extensions as shipped in the reference image
(qwen4_sm75_gdn, qwen4_sm75_qsa_paged, flash_qla_legacy_gdn) on seeded inputs
and writes, per case, every argument before the call, every tensor argument
after the call and the returned tensors as raw little-endian files plus
manifest.json. The Rust test replays the cases through the operator named in
"op" (sm75_fork:: or sm75_flashqla::) and compares all tensors bitwise.

Test-time only; the Rust runtime does not use Python.
Usage: python3 fork_ops_reference.py <output-dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

SITE = Path("/usr/local/lib/python3.12/dist-packages")


def load(name: str, relative: str):
    spec = importlib.util.spec_from_file_location(name, SITE / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


gdn = load("qwen4_sm75_gdn", "qwen4_sm75_gdn.so")
qsa = load("qwen4_sm75_qsa_paged", "vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so")
flashqla = load("flash_qla_legacy_gdn", "flash_qla_legacy_gdn.so")

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
files = 0


def save(t: torch.Tensor) -> dict:
    global files
    files += 1
    name = f"t{files:04d}.bin"
    (out / name).write_bytes(t.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes())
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


def case(name: str, op: str, fn, *args) -> None:
    before = [encode(a) for a in args]
    call_args = [a.clone() if isinstance(a, torch.Tensor) else a for a in args]
    result = fn(*call_args)
    torch.cuda.synchronize()
    after = [save(a) if isinstance(a, torch.Tensor) else None for a in call_args]
    returned = [] if result is None else [save(r) for r in result]
    cases.append({"name": name, "op": op, "args": before, "after": after, "returns": returned})


torch.manual_seed(20261219)
dev = torch.device("cuda", 0)
f16, f32 = torch.float16, torch.float32


def rnd(*shape, scale=1.0, dtype=f32):
    return (torch.randn(*shape, device=dev) * scale).to(dtype)


# GDN: D = 128 with fp16 q/k/v and fp32 gate/beta/state, as on the route
# (gdn_forward_kernel<c10::Half, float, float, 128, 1, 16> in the trace).
D, HQ, HV = 128, 2, 4
scale = D ** -0.5


def gdn_inputs(batch, tokens):
    q = rnd(batch, tokens, HQ, D, scale=0.3, dtype=f16)
    k = rnd(batch, tokens, HQ, D, scale=0.3, dtype=f16)
    v = rnd(batch, tokens, HV, D, scale=0.5, dtype=f16)
    gate = -torch.rand(batch, tokens, HV, device=dev) * 0.2
    beta = torch.rand(batch, tokens, HV, device=dev)
    return q, k, v, gate, beta


q, k, v, gate, beta = gdn_inputs(2, 3)
h0 = rnd(2, HV, D, D, scale=0.05)
case("gdn_forward_with_state", "sm75_fork::gdn_forward", gdn.gdn_forward, q, k, v, gate, beta, h0, scale)
case("gdn_forward_without_state", "sm75_fork::gdn_forward", gdn.gdn_forward, q, k, v, gate, beta, None, scale)

q, k, v, gate, beta = gdn_inputs(1, 7)
cu = torch.tensor([0, 3, 7], dtype=torch.int32, device=dev)
h0 = rnd(2, HV, D, D, scale=0.05)
case("gdn_forward_varlen", "sm75_fork::gdn_forward_varlen", gdn.gdn_forward_varlen,
     q, k, v, gate, beta, h0, scale, cu)
checkpoints = torch.zeros(8, HV, D, D, dtype=f32, device=dev)
starts = torch.tensor([0, 4, 8], dtype=torch.int64, device=dev)
case("gdn_forward_varlen_checkpoints", "sm75_fork::gdn_forward_varlen_checkpoints",
     gdn.gdn_forward_varlen_checkpoints, q, k, v, gate, beta, h0, scale, cu, checkpoints, starts, 2)

# QSA paged: head dim 256, GROUP_SIZE 4, page size 16, TOPK 40 (two tiles).
ROWS, HEADS, KV_HEADS, PAGE, BLOCKS, TOPK, HD = 3, 4, 1, 16, 8, 40, 256
lut = ((torch.arange(256, device=dev, dtype=f32) - 128.0) / 64.0).to(f16)
block_table = torch.tensor([[5, 2, 7, 0], [1, 6, 3, -1]], dtype=torch.int32, device=dev)
token_to_req = torch.tensor([0, 1, 1], dtype=torch.int32, device=dev)
indices = torch.randint(0, 3 * PAGE, (ROWS, TOPK + 1), dtype=torch.int32, device=dev)
indices[0, 5] = -1
indices[1, 17] = -1
indices[:, TOPK] = torch.tensor([37, 40, 5], dtype=torch.int32, device=dev)
q_qsa = rnd(ROWS, HEADS, HD, scale=0.5, dtype=f16)
gate_qsa = rnd(ROWS, HEADS, HD, dtype=f16)
cache_u8 = torch.randint(0, 256, (BLOCKS, PAGE, KV_HEADS, HD), dtype=torch.uint8, device=dev)
v_u8 = torch.randint(0, 256, (BLOCKS, PAGE, KV_HEADS, HD), dtype=torch.uint8, device=dev)
cache_f16 = rnd(BLOCKS, PAGE, KV_HEADS, HD, scale=0.5, dtype=f16)
v_f16 = rnd(BLOCKS, PAGE, KV_HEADS, HD, scale=0.5, dtype=f16)


def qsa_case(name, k_cache, v_cache, num_splits, return_lse):
    partial_output = torch.zeros(num_splits, ROWS, HEADS, HD, dtype=f32, device=dev)
    partial_lse = torch.zeros(num_splits, ROWS, HEADS, dtype=f32, device=dev)
    output = torch.zeros(ROWS, HEADS, HD, dtype=f32 if return_lse else f16, device=dev)
    case(name, "sm75_fork::qsa_attn_wmma_launch", qsa.qsa_attn_wmma_launch,
         q_qsa, k_cache, v_cache, indices, block_table, token_to_req, partial_output,
         partial_lse, output, gate_qsa, HD ** -0.5, 0.75, num_splits, return_lse, lut)


qsa_case("qsa_fp8_one_split", cache_u8, v_u8, 1, False)
qsa_case("qsa_fp8_one_split_lse", cache_u8, v_u8, 1, True)
qsa_case("qsa_fp8_two_splits_lse", cache_u8, v_u8, 2, True)
qsa_case("qsa_fp16_one_split", cache_f16, v_f16, 1, False)

# Legacy FlashQLA GDN (GDN prefill of the parity reference): per TP2 rank
# Hq 8, Hv 16, D 128, fp16 q/k/v, fp32 gate/beta/state, batch 1, as in the
# tape of the parity reference (vllm_sm75_flashqla.chunk_gated_delta_rule_fwd_legacy).
HQ, HV = 8, 16
q, k, v, gate, beta = gdn_inputs(1, 5)
h0 = rnd(1, HV, D, D, scale=0.05)
case("flashqla_gdn_forward_with_state", "sm75_flashqla::gdn_forward", flashqla.gdn_forward,
     q, k, v, gate, beta, h0, scale)
case("flashqla_gdn_forward_without_state", "sm75_flashqla::gdn_forward", flashqla.gdn_forward,
     q, k, v, gate, beta, None, scale)
q, k, v, gate, beta = gdn_inputs(1, 7)
cu = torch.tensor([0, 3, 7], dtype=torch.int32, device=dev)
h0 = rnd(2, HV, D, D, scale=0.05)
case("flashqla_gdn_forward_varlen", "sm75_flashqla::gdn_forward_varlen",
     flashqla.gdn_forward_varlen, q, k, v, gate, beta, h0, scale, cu)

(out / "manifest.json").write_text(json.dumps({"cases": cases}, indent=1))
print(f"{len(cases)} cases, {files} tensors")
