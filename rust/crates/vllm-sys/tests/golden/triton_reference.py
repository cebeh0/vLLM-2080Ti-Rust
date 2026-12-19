# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Golden data for vllm-sys/tests/triton_launch.rs.

JIT-compiles a small Triton kernel with the Triton 3.8 of the reference image
and launches it through Triton's own launcher. Writes the cache entry
(k.cubin, k.json, k.ptx), the inputs and the output to <output-dir>, plus
launch.json with the scalar arguments and the grid. The Rust test loads the
same cubin with vllm_sys::triton and compares the output bitwise.

Test-time only; the Rust runtime does not use Python.
Usage: python3 triton_reference.py <output-dir>
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
cache = Path(tempfile.mkdtemp())
os.environ["TRITON_CACHE_DIR"] = str(cache)

import torch  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def k(x_ptr, y_ptr, out_ptr, n, alpha, beta: tl.float16, shift, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask).to(tl.float32)
    shifted = (shift - 1099511627776).to(tl.float32)
    tl.store(out_ptr + offs, x * alpha + y * beta.to(tl.float32) + shifted, mask=mask)


torch.manual_seed(20261219)
n, block = 1000, 256
grid = (triton.cdiv(n, block), 1, 1)
alpha, beta, shift = 0.75, 1.5, 2**40 + 3
x = torch.randn(n + 24, device="cuda")  # 24 elements past n stay untouched
y = torch.randn(n + 24, device="cuda", dtype=torch.float16)
result = torch.full_like(x, -2.0)
initial = result.clone()

compiled = k[grid[:1]](x, y, result, n, alpha, beta, shift, BLOCK=block)
torch.cuda.synchronize()

entry = next(p.parent for p in cache.glob("*/k.cubin"))
for suffix in ("cubin", "json", "ptx"):
    shutil.copy(entry / f"k.{suffix}", out / f"k.{suffix}")
for name, t in (("x", x), ("y", y), ("initial", initial), ("result", result)):
    (out / f"{name}.bin").write_bytes(t.cpu().view(torch.uint8).numpy().tobytes())
(out / "launch.json").write_text(json.dumps({
    "signature": compiled.src.signature,
    "grid": list(grid),
    "n": n,
    "len": n + 24,
    "alpha": alpha,
    "beta": beta,
    "shift": shift,
}))
print("ok", compiled.metadata.name)
