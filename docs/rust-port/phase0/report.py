# SPDX-License-Identifier: Apache-2.0
# Phase-0 report for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Turns the summary.json files written by analyze.py into Markdown tables:
#   - GPU kernels per profile window, grouped by origin (cuBLAS, ATen, vLLM
#     _C, fork CUDA extension, hand-written Triton, Inductor Triton, NCCL ...)
#   - Triton kernels with their source file, marked when the fork adds or
#     patches that file
#   - Python modules executed in the serving phase per process role
# Usage: report.py <triton-kernels.tsv> <triton-variants.tsv> <fork-files.txt> <run-dir>...
import json
import os
import re
import sys
from collections import defaultdict

WINDOWS = ["p1-4k", "p2-32k", "p3-dec", "p4-image"]

ORIGIN_RULES = [
    (r"^ncclDevKernel", "NCCL"),
    (r"flashinfer::", "FlashInfer"),
    (r"^void humming<|process_input_kernel<Config, TuningConfig", "Humming (NVFP4 MoE)"),
    (r"gdn_forward_kernel|gdn_.*checkpoint", "Fork CUDA: GDN (FlashQLA-SM75 / qwen4_sm75_gdn)"),
    (r"qsa_.*wmma|qsa_attn_wmma", "Fork CUDA: QSA (qwen4_sm75_qsa_*)"),
    (r"dcp_direct|direct_dcp", "Fork CUDA: DCP direct a2a"),
    (r"marlin", "Marlin"),
    (r"vllm::moe::", "vLLM _moe_C"),
    (r"vllm::cross_device|vllm::Signal", "vLLM custom all-reduce"),
    (r"vllm::", "vLLM _C"),
    (r"^triton_(poi|red|per|tem)_", "Inductor (Triton, generated)"),
    (r"cutlass::Kernel2<cutlass_\d+_|^(turing|volta|ampere|sm\d+)_.*gemm|cublas|splitKreduce|gemv|dot_kernel"
     r"|reduce_1Block_kernel|gemmk1|gemmSN|cublasLt", "cuBLAS / cuBLASLt"),
    (r"at::native::|at_cuda_detail|^void cub::|cunn_|softmax_warp|elementwise_kernel", "ATen (PyTorch)"),
    (r"flash_fwd|flash::", "FlashAttention"),
]


def origin(name: str, triton_names: dict) -> str:
    for pattern, label in ORIGIN_RULES:
        if re.search(pattern, name):
            return label
    if name in triton_names:
        return "Triton (hand-written)"
    return "other"


def load_triton(path: str) -> dict:
    names = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 3:
            names[parts[0]].append(parts[1])
            CONSTEXPR[(parts[0], parts[1])] = parts[3] if len(parts) > 3 else ""
    return names


CONSTEXPR: dict = {}


def windows(summary: dict) -> dict:
    """Map (window, rank) to the torch summary of that trace file."""
    out = {}
    for rank in ("rank0", "rank1", "rank2", "rank3"):
        files = sorted(f for f in summary["torch"] if rank in f and f.endswith(".gz"))
        for label, f in zip(WINDOWS, files):
            out[(label, rank)] = summary["torch"][f]
    return out


def executed_files(summary: dict) -> set:
    files = set()
    for key, v in summary["python"].items():
        if key.startswith("worker_tp"):
            for m in v["module_functions"]:
                files.add(m.replace(".", "/") + ".py")
    return files


def pick_file(name: str, triton_names: dict, executed: set) -> str:
    cands = triton_names.get(name, [])
    hits = [c for c in cands if c in executed]
    if len(hits) == 1:
        return hits[0]
    if hits:
        return " | ".join(hits)
    return " | ".join(cands) + (" (not imported)" if cands else "")


def main() -> None:
    triton_names = load_triton(sys.argv[1])
    variants = {}
    for line in open(sys.argv[2], encoding="utf-8"):
        name, _, count = line.rstrip("\n").partition("\t")
        variants[name] = count
    fork_files = {l.strip() for l in open(sys.argv[3], encoding="utf-8") if l.strip()}
    for run in sys.argv[4:]:
        summary = json.load(open(os.path.join(run, "summary.json"), encoding="utf-8"))
        executed = executed_files(summary)
        win = windows(summary)
        print(f"\n## {summary['run']}\n")
        print("| Window | Rank | GPU busy | Span ms | Kernel ms | Distinct kernels |")
        print("|---|---|---:|---:|---:|---:|")
        for (label, rank), t in sorted(win.items()):
            for dev, b in t["gpu_busy"].items():
                print(f"| {label} | {rank} | {b['busy_share']:.1%} | {b['span_ms']:.0f} | "
                      f"{b['kernel_busy_ms']:.0f} | {len(t['kernels'])} |")
        print("\n### GPU time by kernel origin (rank0)\n")
        print("| Origin | " + " | ".join(WINDOWS) + " |")
        print("|---|" + "---:|" * len(WINDOWS))
        share = defaultdict(dict)
        for label in WINDOWS:
            t = win.get((label, "rank0"))
            if not t:
                continue
            tot = sum(v["gpu_us"] for v in t["kernels"].values()) or 1
            for k, v in t["kernels"].items():
                o = origin(k, triton_names)
                share[o][label] = share[o].get(label, 0) + v["gpu_us"] / tot
        for o in sorted(share, key=lambda o: -max(share[o].values())):
            print(f"| {o} | " + " | ".join(f"{share[o].get(l, 0):.1%}" for l in WINDOWS) + " |")
        print("\n### Triton and unclassified kernels (rank0, all windows)\n")
        print("| Kernel | Origin | Source file | Fork file | constexpr | Cached variants | Launches | GPU ms |")
        print("|---|---|---|---|---|---:|---:|---:|")
        agg = defaultdict(lambda: [0, 0.0])
        for label in WINDOWS:
            t = win.get((label, "rank0"))
            for k, v in (t or {}).get("kernels", {}).items():
                agg[k][0] += v["n"]
                agg[k][1] += v["gpu_us"]
        for k, (n, us) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            o = origin(k, triton_names)
            if o not in ("Triton (hand-written)", "Inductor (Triton, generated)", "other"):
                continue
            f = pick_file(k, triton_names, executed) if o != "Inductor (Triton, generated)" else "-"
            fork = "yes" if any(p in fork_files for p in f.split(" | ")) else ""
            const = CONSTEXPR.get((k, f), "")
            print(f"| `{k[:90]}` | {o} | {f} | {fork} | {const} | {variants.get(k, '')} | "
                  f"{n} | {us / 1000:.1f} |")
        print("\n### Other kernels (rank0, all windows)\n")
        print("| Kernel | Origin | Launches | GPU ms |")
        print("|---|---|---:|---:|")
        for k, (n, us) in sorted(agg.items(), key=lambda kv: -kv[1][1]):
            o = origin(k, triton_names)
            if o in ("Triton (hand-written)", "Inductor (Triton, generated)", "other"):
                continue
            print(f"| `{k[:110]}` | {o} | {n} | {us / 1000:.1f} |")
        print("\n### CPU ops (rank0) per window: launches\n")
        print("| Op | " + " | ".join(WINDOWS) + " |")
        print("|---|" + "---:|" * len(WINDOWS))
        ops = defaultdict(dict)
        for label in WINDOWS:
            for k, v in (win.get((label, "rank0")) or {}).get("ops", {}).items():
                ops[k][label] = v["n"]
        for k in sorted(ops):
            print(f"| `{k}` | " + " | ".join(str(ops[k].get(l, "")) for l in WINDOWS) + " |")
        print("\n### vLLM Python modules executed while serving (phase `hot`)\n")
        print("| Role | Module | Functions | Fork file |")
        print("|---|---|---:|---|")
        for key, v in sorted(summary["python"].items()):
            role, _, phase = key.partition("/")
            if phase != "hot" or role.startswith(("other", "mp_")):
                continue
            for m, n in sorted(v["module_functions"].items()):
                if m.startswith(("vllm", "humming", "flashinfer")):
                    fork = "yes" if m.replace(".", "/") + ".py" in fork_files else ""
                    print(f"| {role} | `{m}` | {n} | {fork} |")


if __name__ == "__main__":
    main()
