# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
"""Measures the trial's kernels (Phase 9, building block 3): the FP16 product
for few rows in C++ and in Rust, against cuBLAS (what torch calls) and against
the same product in FP64. Six matrices of Qwen4 as one card holds them, with
the model's own weights, and 1, 8 and 16 rows.

    trial.py --model-dir <Qwen4 checkpoint> --kernels <output of build.sh> [--json FILE]

With an amafloat.cubin among the kernels (build.sh) also `df_gemv` of AmaFloat
(github.com/AmaLS367/AmaFloat, Apache-2.0), which takes up to 8 rows in BF16.

The times are those of the kernels alone, as CUPTI reports them to
torch.profiler. The versions take turns, call by call. As in a decode step the
weights come from the card's memory and not from its cache, since every call
takes the next of many copies, while the rows were written just before."""
import argparse
import ctypes
import itertools
import json
import statistics
import struct
from collections import defaultdict
from pathlib import Path

import torch

LAYER = "model.language_model.layers.0."
SIZES = {  # outputs x inputs on one of two cards
    "routing": ("mlp.gate", 256, 2048),
    "shared expert": ("mlp.shared_expert.up_proj", 512, 2048),
    "hyperconnection down": ("mlp_hyper_connection.input_mix_weight_down", 256, 8192),
    "hyperconnection up": ("mlp_hyper_connection.input_mix_weight_up", 8192, 256),
    "GDN out": ("linear_attn.out_proj", 2048, 2048),
    "GDN in": ("linear_attn.in_proj_qkv", 6144, 2048),
}
ROWS = (1, 8, 16)
WARPS = (2, 4, 8)
# Several times the cards' cache of 5.5 MB.
COLD_BYTES = 64 << 20


class Kernels:
    """The functions of a cubin, launched in torch's context."""

    def __init__(self, path):
        self.cuda = ctypes.CDLL("libcuda.so.1")
        self.module = ctypes.c_void_p()
        self.data = path.read_bytes()
        self.check(self.cuda.cuModuleLoadData(ctypes.byref(self.module), self.data))
        self.found = {}

    @staticmethod
    def check(status):
        if status:
            raise RuntimeError(f"CUDA error {status}")

    def launch(self, name, blocks, threads, *args):
        if name not in self.found:
            f = ctypes.c_void_p()
            self.check(self.cuda.cuModuleGetFunction(ctypes.byref(f), self.module, name.encode()))
            self.found[name] = f
        values = [ctypes.c_void_p(a.data_ptr()) if torch.is_tensor(a) else ctypes.c_int(a) for a in args]
        pointers = (ctypes.c_void_p * len(values))(*(ctypes.addressof(v) for v in values))
        self.check(self.cuda.cuLaunchKernel(
            self.found[name], blocks, 1, 1, threads, 1, 1, 0, None, pointers, None))


def tensor(model_dir, name):
    index = json.loads((model_dir / "model.safetensors.index.json").read_text())["weight_map"]
    with open(model_dir / index[name], "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(n))[name]
        begin, end = entry["data_offsets"]
        f.seek(8 + n + begin)
        data = bytearray(f.read(end - begin))
    return torch.frombuffer(data, dtype={"BF16": torch.bfloat16, "F16": torch.float16}[entry["dtype"]]).view(
        entry["shape"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--kernels", type=Path, required=True)
    p.add_argument("--calls", type=int, default=200)
    p.add_argument("--json", type=Path)
    a = p.parse_args()
    torch.manual_seed(0)
    torch.zeros(1).cuda()
    versions = {name: Kernels(a.kernels / f"few_rows_{name}.cubin") for name in ("cpp", "rust")}
    amafloat = a.kernels / "amafloat.cubin"
    amafloat = Kernels(amafloat) if amafloat.exists() else None
    results = []
    for label, (weight, m, k) in SIZES.items():
        original = tensor(a.model_dir, f"{LAYER}{weight}.weight")[:m, :k].contiguous().cuda()
        w = original.half()
        assert w.shape == (m, k), (label, w.shape)
        copies = [w.clone() for _ in range(COLD_BYTES // (2 * m * k) + 2)]
        turn = itertools.count()

        def cold(copies=copies, turn=turn):
            return copies[next(turn) % len(copies)]

        for rows in ROWS:
            # The values are the same in both 16-bit formats.
            x_bf16 = torch.randn(rows, k, device="cuda").bfloat16()
            x = x_bf16.half()
            exact = x.double() @ w.double().T
            outs, calls = {}, {}
            for warps in WARPS:
                for name, kernels in versions.items():
                    out = torch.zeros(rows, m, dtype=torch.half, device="cuda")
                    function = f"few_rows_{1 if rows <= 8 else 2}x{warps}"
                    outs[name, warps] = out
                    calls[name, warps] = lambda kernels=kernels, function=function, out=out, warps=warps: (
                        kernels.launch(function, m // 16, 32 * warps, cold(), x, out, m, k, rows))
            if amafloat and rows <= 8:
                out = torch.zeros(rows, m, dtype=torch.float, device="cuda")
                outs["amafloat", 0] = out
                calls["amafloat", 0] = lambda out=out: amafloat.launch(
                    "df_gemv", m // 32, 256, x_bf16, cold().view(torch.bfloat16), out, rows, m, k, 1)
            linear = torch.nn.functional.linear
            outs["cublas", 0] = linear(x, w)
            calls["cublas", 0] = lambda: linear(x, cold())
            if amafloat and rows <= 8:
                amafloat.launch("df_gemv", m // 32, 256, x_bf16, original, outs["amafloat", 0], rows, m, k, 1)
                errors = {("amafloat", 0): outs["amafloat", 0].double() - exact}
            else:
                errors = {}
            for call in calls.values():
                call()
            torch.cuda.synchronize()
            errors |= {name: outs[name].double() - exact for name in outs if name not in errors}
            written, written_bf16 = x.clone(), x_bf16.clone()
            times = defaultdict(list)
            activities = [torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as profile:
                for _ in range(a.calls):
                    for name, call in calls.items():
                        # The rows are in the cache, as behind the kernel that makes them.
                        if name[0] == "amafloat":
                            x_bf16.copy_(written_bf16)
                        else:
                            x.copy_(written)
                        call()
                torch.cuda.synchronize()
            kernels = sorted(
                (e for e in profile.profiler.kineto_results.events() if e.device_type() == torch.autograd.DeviceType.CUDA
                 and "Memcpy" not in e.name() and "Memset" not in e.name() and e.duration_ns() > 0),
                key=lambda e: e.start_ns())
            per_round = len(kernels) // a.calls
            assert per_round * a.calls == len(kernels) and per_round >= len(calls), (per_round, len(calls))
            names = list(calls)
            for at, event in enumerate(kernels):
                # cuBLAS comes last and may take several kernels.
                call = at // per_round, names[min(at % per_round, len(names) - 1)]
                times[call].append(event.duration_ns() / 1000)
            for name in names:
                spent = sorted(sum(v) for (_, n), v in times.items() if n == name)
                results.append({
                    "matrix": label, "m": m, "k": k, "rows": rows, "version": name[0], "warps": name[1],
                    "us": statistics.median(spent), "p10": spent[len(spent) // 10], "p90": spent[len(spent) * 9 // 10],
                    "gb_per_s": 2 * m * k / statistics.median(spent) / 1000,
                    "error": float(errors[name].norm() / exact.norm()), "equal_to_cpp": bool(
                        name[0] == "rust" and torch.equal(outs[name], outs["cpp", name[1]])),
                })
    if a.json:
        a.json.write_text(json.dumps(results, indent=1))
    print(f"{'matrix':>21} {'rows':>4} {'cuBLAS':>8} {'AmaFloat':>8} " + " ".join(f"{f'C++ {n}':>7} {f'Rust {n}':>7}" for n in WARPS)
          + f" {'best':>7} {'Rust/C++':>8}  errors cuBLAS, C++, Rust")
    for label in SIZES:
        for rows in ROWS:
            of = {(r["version"], r["warps"]): r for r in results if (r["matrix"], r["rows"]) == (label, rows)}
            # Each version with the number of warps that suits it best.
            best, rust = (min(WARPS, key=lambda n: of[v, n]["us"]) for v in ("cpp", "rust"))
            print(f"{label:>21} {rows:4} {of['cublas', 0]['us']:8.2f} "
                  + (f"{of['amafloat', 0]['us']:8.2f} " if ("amafloat", 0) in of else f"{'-':>8} ")
                  + " ".join(f"{of['cpp', n]['us']:7.2f} {of['rust', n]['us']:7.2f}" for n in WARPS)
                  + f" {of['cpp', best]['gb_per_s']:4.0f}GB/s {of['rust', rust]['us'] / of['cpp', best]['us']:8.3f}  "
                  + " ".join(f"{of[v]['error']:.2e}" for v in (("cublas", 0), ("cpp", best), ("rust", rust)))
                  + f" {'equal' if of['rust', rust]['equal_to_cpp'] else 'DIFFERENT'}")


if __name__ == "__main__":
    main()
