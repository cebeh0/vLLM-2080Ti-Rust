# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/muse_ops.rs.

Calls the kernels of Muse Glimmer as the reference (v0.3.8) does, on seeded
inputs: norm.so, embed.so and libw4a8.so of its image through ctypes
(vllm_sm75_muse/muse_fast.py, muse_embed.py, w4a8.py) and the two FlashInfer modules
that it JIT-compiled, through tvm_ffi (the plan and the launch that
BatchPrefillWithPagedKVCacheWrapper and BatchDecodeWithPagedKVCacheWrapper
make). Writes every input and output as raw little-endian tensor files plus
manifest.json.

Test-time only; the Rust runtime does not use Python.
Usage: python3 muse_reference.py <directory with norm.so, embed.so, libw4a8.so, cached_ops/> <output-dir>
"""
import ctypes as ct
import json
import sys
from pathlib import Path

import torch
import tvm_ffi

kernels = Path(sys.argv[1])
out = Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

HIDDEN = 6656
HEADS, KV_HEADS, HEAD_DIM, PAGE = 16, 1, 128, 64
SM_SCALE = HEAD_DIM**-0.5
# flashinfer.utils: MaskMode.NON_CAUSAL, MaskMode.CAUSAL, TensorLayout["HND"]
NON_CAUSAL, CAUSAL, HND = 0, 1, 1
MODULE = (
    "batch_prefill_with_kv_cache_dtype_q_f16_dtype_kv_e4m3_dtype_o_f16_dtype_idx_i32_"
    "head_dim_qk_128_head_dim_vo_128_posenc_0_use_swa_{}_use_logits_cap_False_f16qk_False_"
    "kv_stride_equal"
)
files = 0


def save(t: torch.Tensor) -> dict:
    global files
    files += 1
    name = f"t{files:04d}.bin"
    data = t.detach().contiguous().cpu()
    (out / name).write_bytes(data.view(torch.uint8).numpy().tobytes())
    return {"file": name, "dtype": str(t.dtype).removeprefix("torch."), "shape": list(t.shape)}


torch.manual_seed(20261228)
dev = torch.device("cuda", 0)
torch.cuda.set_device(dev)
f16, f32, i32 = torch.float16, torch.float32, torch.int32


def stream() -> int:
    return torch.cuda.current_stream().cuda_stream


# --- norm ---------------------------------------------------------------------

muse_norm = ct.CDLL(str(kernels / "norm.so")).muse_norm
muse_norm.argtypes = [ct.c_void_p] * 4 + [ct.c_int, ct.c_float, ct.c_void_p]
norms = []
# (rows, eps, with residual); the residual form is the post norm
for rows, eps, residual in ((1, 1e-5, False), (37, 1e-5, False), (1, 1e-8, True), (300, 1e-8, True)):
    x = (torch.randn(rows, HIDDEN, device=dev) * 5).to(f16)
    w = (torch.randn(HIDDEN, device=dev) * 0.3).to(f16)
    r = (torch.randn(rows, HIDDEN, device=dev) * 9).to(f16) if residual else None
    y = torch.empty_like(x)
    rc = muse_norm(x.data_ptr(), w.data_ptr(), r.data_ptr() if residual else None, y.data_ptr(),
                   rows, eps, stream())
    assert rc == 0, rc
    norms.append({"eps": eps, "x": save(x), "weight": save(w),
                  "residual": save(r) if residual else None, "out": save(y)})

# --- embedding ----------------------------------------------------------------

gather = ct.CDLL(str(kernels / "embed.so")).gather_fp4
gather.argtypes = [ct.c_void_p] * 5 + [ct.c_int, ct.c_int, ct.c_void_p]
vocab = 300
weight = torch.randint(0, 256, (vocab, HIDDEN // 2), dtype=torch.uint8, device=dev)
# e4m3 without its two NaN codes
scale = torch.randint(0, 127, (vocab, HIDDEN // 16), dtype=torch.uint8, device=dev)
scale_2 = torch.tensor([0.00123], dtype=f32, device=dev)
# ids outside the vocabulary (image placeholders) as well
ids = torch.cat([torch.randint(0, vocab, (61,), device=dev), torch.tensor([0, vocab - 1, vocab, -7, 10**9], device=dev)])
y = torch.empty((len(ids), HIDDEN), dtype=f16, device=dev)
rc = gather(ids.data_ptr(), weight.data_ptr(), scale.data_ptr(), scale_2.data_ptr(), y.data_ptr(),
            len(ids), vocab, stream())
assert rc == 0, rc
embedding = {"ids": save(ids), "weight": save(weight), "weight_scale": save(scale),
             "weight_scale_2": save(scale_2), "out": save(y)}

# --- INT4 weights with INT8 activations -------------------------------------------

w4a8 = ct.CDLL(str(kernels / "libw4a8.so"))
P, I, F = ct.c_void_p, ct.c_int, ct.c_float
for name, argtypes in {
    "padded_n": [I],
    "repack": [P] * 5 + [I] * 3 + [P],
    "quantize": [P] * 4 + [I] * 2 + [P],
    "norm_quantize": [P] * 5 + [I, F, P],
    "silu_quantize": [P] * 4 + [I, P],
    "gemm": [P] * 6 + [I] * 4 + [P],
    "fused_post_attn_norm_quant": [P] * 6 + [I] * 2 + [P] * 4 + [I, F, F, P],
    "fused_norm_residual": [P] * 5 + [I] * 2 + [P, I, F, P],
}.items():
    getattr(w4a8, f"muse_w4a8_{name}").argtypes = argtypes


def call(name, *args):
    args = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
    rc = getattr(w4a8, f"muse_w4a8_{name}")(*args, stream())
    assert rc == 0, (name, rc)


def rows(m, k):
    """get_workspace"""
    return [torch.zeros((m + 63) // 64 * 64 * k, dtype=torch.uint8, device=dev),
            torch.zeros(k // 256 * ((m + 7) // 8 * 8), dtype=i32, device=dev),
            torch.zeros(m, dtype=f32, device=dev)]


def halves(*shape, scale=1.0):
    return (torch.randn(*shape, device=dev) * scale).to(f16)


def matrix(n, k):
    packed = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8, device=dev)
    scale = (torch.rand(n, k // 256, device=dev) * 2e-3 + 1e-4).to(f16)
    offset = (torch.rand(n, k // 256, device=dev) * -8 - 4).to(f16)
    npad = w4a8.muse_w4a8_padded_n(n)
    codes = torch.zeros(k // 64 * npad * 32, dtype=torch.uint8, device=dev)
    params = torch.zeros(k // 256 * npad, dtype=i32, device=dev)
    call("repack", packed, scale, offset, codes, params, n, npad, k)
    saved = {"packed": save(packed), "scale": save(scale), "offset": save(offset)}
    return saved, lambda x, m: product(codes, params, x, m, n, k, npad)


def product(codes, params, x, m, n, k, npad):
    y = torch.empty((m, n), dtype=f16, device=dev)
    call("gemm", codes, params, *x, y, m, n, k, npad)
    return save(y)


POST_EPS, EPS, INNER = 1e-8, 1e-5, 9984
quantized = []
# (outputs, inputs, rows): a rank's qkv with one row, an odd number of outputs, o_proj, lm_head,
# and the sizes of a step that only decodes, for which v0.3.9 has kernels of its own
for n, k, m in ((2304, HIDDEN, 1), (1001, 512, 8), (HIDDEN, 2048, 129), (3000, HIDDEN, 300),
                *((1001, 512, m) for m in (2, 7, 9, 15, 16, 17, 31, 32, 33, 47, 63, 64, 65)),
                *((HIDDEN, 2048, m) for m in (1, 8, 24, 64))):
    x = halves(m, k, scale=4)
    q = rows(m, k)
    call("quantize", x, *q, m, k)
    weight, times = matrix(n, k)
    quantized.append({"weight": weight, "x": save(x), "scales": save(q[2]), "out": times(q, m)})
to_hidden, times_hidden = matrix(700, HIDDEN)
from_inner, times_inner = matrix(700, INNER)
normed, activated, sums = [], [], []
for m in (1, 37, 256):
    x, w = halves(m, HIDDEN, scale=5), halves(HIDDEN, scale=0.3)
    q = rows(m, HIDDEN)
    call("norm_quantize", x, w, *q, m, EPS)
    normed.append({"x": save(x), "weight": save(w), "eps": EPS, "scales": save(q[2]),
                   "out": times_hidden(q, m)})
    gate_up = halves(m, 2 * INNER, scale=2)
    q = rows(m, INNER)
    call("silu_quantize", gate_up, *q, m)
    activated.append({"gate_up": save(gate_up), "scales": save(q[2]), "out": times_inner(q, m)})
# The norms that add the peer's part. All its rows are there: its flags are past every number.
flags = torch.full((64,), 1000, dtype=i32, device=dev)
for m in (128, 256, 300):
    own, peer, hidden = halves(m, HIDDEN), halves(m, HIDDEN), halves(m, HIDDEN, scale=9)
    w, w_next = halves(HIDDEN, scale=0.3), halves(HIDDEN, scale=0.3)
    residual, y, q = torch.empty_like(hidden), torch.empty_like(hidden), rows(m, HIDDEN)
    call("fused_post_attn_norm_quant", own, peer, hidden, w, w_next, flags, 7, 128, residual, *q, m,
         POST_EPS, EPS)
    call("fused_norm_residual", own, peer, hidden, w, flags, 7, 128, y, m, POST_EPS)
    assert torch.equal(residual, y)
    sums.append({"own": save(own), "peer": save(peer), "hidden": save(hidden), "weight": save(w),
                 "next_weight": save(w_next), "eps": POST_EPS, "next_eps": EPS, "flags": save(flags),
                 "seq": 7, "chunk_rows": 128, "residual": save(residual), "scales": save(q[2]),
                 "out": times_hidden(q, m)})
int4 = {"quantized": quantized, "to_hidden": to_hidden, "from_inner": from_inner,
        "normed": normed, "activated": activated, "sums": sums}

# --- attention ------------------------------------------------------------------

BLOCKS, LAYERS, LAYER = 400, 3, 1
# KV layout BLHNC of the fp8 cache: [blocks, layers, heads, page, K then V]
kv = (torch.randn(BLOCKS, LAYERS, KV_HEADS, PAGE, 2 * HEAD_DIM, device=dev) * 0.8).to(torch.float8_e4m3fn)
k_cache, v_cache = kv[:, LAYER].split(HEAD_DIM, dim=-1)
attention = []


def attend(name, window, q_lens, kv_lens, uniform):
    """uniform: the decode wrapper's plan (every request q_lens[0] rows), else the
    prefill wrapper's."""
    module = tvm_ffi.load_module(str(kernels / "cached_ops" / MODULE.format(window >= 0) / f"{MODULE.format(window >= 0)}.so"))
    qo = torch.tensor([0, *q_lens], dtype=i32).cumsum(0).to(i32)
    pages = [-(-n // PAGE) for n in kv_lens]
    indptr = torch.tensor([0, *pages], dtype=i32).cumsum(0).to(i32)
    indices = torch.randperm(BLOCKS, device=dev)[: sum(pages)].to(i32)
    last = torch.tensor([n - (p - 1) * PAGE for n, p in zip(kv_lens, pages)], dtype=i32)
    lens = torch.tensor(kv_lens, dtype=i32)
    rows = sum(q_lens)
    q = (torch.randn(rows, HEADS, HEAD_DIM, device=dev) * 3.87).to(f16)
    causal = q_lens[0] > 1 if uniform else True
    float_ws = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
    int_ws = torch.zeros(8 << 20, dtype=torch.uint8, device=dev)
    host_ws = torch.zeros(8 << 20, dtype=torch.uint8).pin_memory()
    plan = list(module.plan(
        float_ws, int_ws, host_ws, qo, indptr, lens, rows, len(q_lens), HEADS, KV_HEADS, PAGE,
        False, HEAD_DIM, HEAD_DIM, causal, window, -1, False, 0, q_lens[0] if uniform else 0, uniform))
    o = torch.empty(rows, HEADS, HEAD_DIM, dtype=f16, device=dev)
    module.paged_run(
        float_ws, int_ws, plan, q, k_cache, v_cache, qo.to(dev), indptr.to(dev), indices, last.to(dev),
        o, None, CAUSAL if causal else NON_CAUSAL, HND, window, False, None, None, None, None, None,
        None, None, None, 0.0, SM_SCALE, 1.0, 1.0 / 1e4, 0)
    torch.cuda.synchronize()
    attention.append({
        "name": name, "window": window, "q_lens": q_lens, "kv_lens": kv_lens, "uniform": uniform,
        "causal": causal, "qo_indptr": save(qo), "kv_indptr": save(indptr), "kv_lens_host": save(lens),
        "last_page_len": save(last), "indices": save(indices), "q": save(q), "plan": plan,
        "out": save(o)})


for window in (-1, 2047):
    tag = "window" if window >= 0 else "full"
    attend(f"{tag}: first prefill", window, [77], [77], False)
    attend(f"{tag}: prefill behind a prefix", window, [90], [3000], False)
    attend(f"{tag}: long prefill", window, [2048], [4100], False)
    attend(f"{tag}: decode", window, [1], [4097], True)
    attend(f"{tag}: verification of 7 drafts", window, [8], [5003], True)
    attend(f"{tag}: decodes of two requests", window, [1, 1], [16, 2900], True)
    attend(f"{tag}: two prefills", window, [40, 100], [40, 400], False)

(out / "manifest.json").write_text(json.dumps({
    "norm": norms, "embedding": embedding, "int4": int4,
    "kv": {"cache": save(kv.view(torch.uint8)), "layer": LAYER}, "attention": attention}, indent=1))
