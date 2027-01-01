<!--
SPDX-License-Identifier: Apache-2.0
Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Architecture of the Rust port (Phase 0, draft for approval)

As of: 2026-12-19. The basis is the traced runs on `ki-rig` (2× RTX 2080 Ti 22 GB, NVLink).
The reference is the image `vllm-2080ti:0.3.5-post8-vllm0.34.0` on the route
`2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`.
All numbers come from [INVENTORY.md](INVENTORY.md) and [BASELINE.md](BASELINE.md).
This document does not contain any port code yet.

## 1. What the findings mean for the architecture

1. **The GPU work is third-party code.** In mode `fast`, the default mode of the launcher, GPU time per window is distributed as follows:
   - 28–49 % cuBLAS/cuBLASLt (FP16 GEMM, called through `aten::mm`/`aten::linear`)
   - 15–18 % Humming (NVFP4 MoE, generated at runtime via NVRTC)
   - 11–16 % handwritten Triton kernels
   - 0.2–31 % fork CUDA extensions (GDN 0.2–13.5 %, QSA-WMMA 0–17.2 %)
   - 4–7 % ATen elementary kernels
   - rest: vLLM `_C`/`_moe_C`, custom all-reduce, NCCL, FlashInfer

   Rust rewrites none of this. Rust must call all of these kernels with identical inputs, shapes and alignments.
2. **The host share is small.** Measured under the profiler: in the decode window, the GPU is 83.8 % busy. 8.4 % of wall time is gaps longer than 200 µs between two forward steps, that is, host work. Another 7.8 % is micro gaps shorter than 200 µs between kernels within a CUDA graph; they are a GPU property. Prefill is 91–97 % busy.

   This gives the following upper bounds for a faster host with the same kernels:

   | Phase | Upper bound | Reason |
   |---|---|---|
   | Decode | ≈ 1.09× | host gaps removed completely |
   | Prefill | ≤ 1.1× | GPU 91–97 % busy |
   | Image requests | clearly higher | GPU only 21 % busy in the window |

   For image requests, CPU preprocessing in the API server dominates.
3. **Runtime code generation is the real Python ballast.** Four classes of generated kernels run on the route:
   - 63 handwritten Triton kernels with `constexpr` specializations, 27 of them from fork files
   - 25 Humming cubins, built via NVRTC on every start
   - four FlashInfer JIT modules
   - Inductor: no kernel, because torch.compile is not active in any mode (`CompilationMode.NONE`)

   Two QSA prefill kernels of the fork are recompiled per context length, also while requests are running.
   A Python-free port needs an ahead-of-time build with the identical compiler for all classes, see section 5.
4. **Bitwise equality depends on ATen and cuBLAS.** Greedy parity at token level over 50 prompts tolerates practically no deviation in the logits. Otherwise the argmax flips when the top 2 are close. Therefore the following must stay the same:
   - the cuBLAS algorithm choice (call type, compute type, workspace, math mode)
   - the ATen elementary kernels
   - the reduction orders

## 2. Tensor layer: comparison

The criteria come from the assignment. Parity and host targets are added because they are acceptance criteria.

| Criterion | (a) libtorch (tch-rs or own layer) | (b) cudarc + own thin tensor layer | (c) candle |
|---|---|---|---|
| **SM75** | libtorch 2.14.0+cu130 is exactly the reference runtime, SM75 runs there in production | driver/runtime API without restriction | CUDA kernels can be built for SM75, FP16 ok |
| **CUDA graphs** | `at::cuda::CUDAGraph` with graph memory pools of the caching allocator, the same mechanism as `torch.cuda.graph` in the reference | raw capture via `cuStreamBeginCapture`, safe only without allocation during capture | no graph support, allocates per op |
| **Binding existing kernels** | fork extensions (pybind11/`TORCH_LIBRARY`) and vLLM ops (stable ABI) take `at::Tensor` or `torch::stable::Tensor`. They are linked directly, only a C ABI layer is added | all launchers must be converted to raw pointers. For the stable ABI, the `aoti_torch_*` shim layer would have to be rebuilt. ~40 computing ATen ops (elementary, reduction, sorting, indexing) would need own kernels | like (b), in addition against candle's tensor model |
| **Memory at 22 GB/card** | same caching allocator as the reference (peak 21 380 MiB/GPU at `gpu_memory_utilization=0.95`), controllable | full control (arena), smallest overhead | allocation per op, no fixed arena |
| **Parity (greedy exact)** | ATen and cuBLAS path are identical if the same libtorch version is linked | elementary ops reproducible. ATen reductions and the cuBLAS call parameters (Lt vs. GemmEx, workspace, heuristics) would have to be replicated exactly. High risk | own kernels, parity practically ruled out |
| **Host overhead** | ATen dispatch a few µs/op: hidden by graphs in decode, uncritical in prefill at 91–97 % GPU load | minimal | low |
| **Startup/binary size** | libtorch_cuda + dependencies (several GB, loaded lazily) | small | small |
| **Maintenance** | coupling to the libtorch version of the reference. tch-rs pins each version to exactly one libtorch version: whether a matching one exists for 2.14 has to be checked; otherwise a patch of `torch-sys` | rebuilding and maintaining own kernels for ATen ops (in CUDA/C++, not Rust), following up on every reference update | candle releases plus own kernels |

## 3. Decision (proposal)

**The choice is (a): libtorch in exactly the version of the reference (torch 2.14.0+cu130).** It is bound through an own, narrow C ABI layer, not through tch-rs.

Reasons:

1. **Parity:** In mode `fast`, 32–56 % of GPU time runs through ATen and the cuBLAS that ATen calls. Only (a) makes these paths identical without replicating them. With (b), every ATen reduction and every cuBLAS call variant would be a parity risk of its own.
2. **The gain from (b) is capped:** The advantage of (b) is low host overhead. But the host share is limited to ≈ 9 % (decode) or ≤ 10 % (prefill). The host targets (CPU/token, startup time, TTFT) are decided elsewhere:
   - no JIT compilation at startup
   - faster loading of the safetensors
   - image preprocessing in Rust

   This holds regardless of the tensor layer.
3. **Binding without conversion:** The existing extensions are linked without changes. This matches the requirement "kernels stay CUDA/C++, binding via FFI".
4. **Graphs the same as in the reference:** CUDA graphs run through `at::cuda::CUDAGraph` and the same allocator pools. No Python runtime is needed for this.
5. **Why an own layer instead of tch-rs:** The version must correspond exactly to the reference wheel. Graph and allocator APIs are needed that tch-rs does not offer. With 106 ATen ops, the set of ops is manageable and fully known.

(b) and (c) are not pursued further. cudarc is not needed: driver calls for precompiled cubins and NCCL also go through the C ABI layer. This keeps `unsafe` bundled in one crate.

Costs of the decision (stated openly):
- The delivery contains libtorch_cuda and the CUDA libraries from the reference wheel.
- The startup time includes loading libtorch, about 1–2 s; this is measured in Phase 6.

## 4. Target picture

```
rust/
  Cargo.toml                    Workspace
  crates/
    vllm-sys/                   FFI: build.rs → CMake; C ABI layer (C++) over
                                libtorch, vLLM _C/_moe_C/custom_ar, fork extensions
                                (GDN, QSA, Marlin), FlashInfer AOT modules, Humming launcher,
                                Triton/Humming cubin launcher (driver API), NCCL.
                                The only place for `unsafe`, every block with a SAFETY comment.
    vllm-cuda/                  safe wrappers: tensor handle, stream, event, graph, allocator statistics
    vllm-kernels/               typed calls per kernel incl. grid/specialization logic
                                of the Python wrappers (Triton specialization on alignment 16 / ==1)
    vllm-model-qwen4/           Qwen4-35B-A3B (qwen4_exp/nvidia): GDN, QSA, HC, MoE (Humming),
                                PLE/Engram (rows from the file or from RAM), vision encoder, DFlash2 draft
    vllm-engine/                scheduler, KV block manager incl. prefix caching and
                                Mamba/GDN state cache ("align"), spec decode, sampling, stop
    vllm-loader/                safetensors (NVFP4/FP8/INT4), weight reshaping like the reference
    vllm-server/                OpenAI HTTP (axum/tokio), chat templates, tokenizer, detokenizer,
                                reasoning/tool parser (qwen4), image preprocessing
    vllm-launcher/              modes normal/fast/aggressive/safe, env MODEL_DIR, PROFILE, MODE,
                                GPU_DEVICES, TP_SIZE, NON_INTERACTIVE; reads profiles/
  kernels-aot/                  build recipe + manifest of the precompiled Triton/Humming cubins
```

Process model: one process per GPU rank, like the worker processes of the reference. The user decided this on 2026-12-20 ([FINDINGS-PHASE2.md](FINDINGS-PHASE2.md), section 7). This replaces the earlier decision of the same day for one process with one thread per rank.
- **Reason:** With threads, the ranks shared the locks of the CUDA driver. A rank that loaded a module on first use while its all-reduce was waiting for the other GPU blocked the other rank. This led to a deadlock.
- **Start:** `vllm_sys::dist::run_ranks` makes the calling process rank 0. It starts the other ranks as copies of its own program. The ranks exchange host values in a blocking way over a Unix socket, in place of the Gloo group.
- **Idle:** Waiting via shared-memory broadcast is dropped. In the reference it keeps three cores fully busy, also while idle between steps (server CPU ≈ 3.0 cores at 443 tok/s). Phase 5 defines the message path from the scheduler to the ranks, also without active waiting.

TP communication runs as in the reference through:
- vLLM custom all-reduce
- FlashInfer PCIe IPC (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC`, TP2 only)
- NCCL (AllGather; in the parity reference in mode `safe` also the all-reduce from 8 MiB, see [FINDINGS-PHASE2.md](FINDINGS-PHASE2.md), section 4)

The ranks share the buffers of the custom all-reduce as the reference does, via CUDA IPC handles (`allocate_shared_buffer_and_handle`, `open_mem_handle`).

Frontend: `vllm-frontend-rs` from upstream vLLM is reused (branch `0.2.x` of this fork under `rust/`, Apache-2.0).
- Structure and building blocks are taken over: axum server, minijinja templates, tokenizer/detokenizer.
- The Qwen4-specific parsers of the fork are ported: `vllm/parser/qwen4.py`, `reasoning/qwen4_engine_reasoning_parser.py`, `tool_parsers/qwen4_engine_tool_parser.py`.
- The ZMQ/MessagePack path to the Python EngineCore is removed.

As of Phase 5: The server is an own one on axum and tokio (decision 1 in [PLAN-PHASE5.md](PLAN-PHASE5.md) §8). Nothing is taken over from `vllm-frontend-rs`, the responses are derived from the Python reference ([FINDINGS-PHASE5.md](FINDINGS-PHASE5.md) §16.2).

## 5. Runtime-generated kernels: proposal per class

The requirement is: do not replace silently. Principle: **precompile with exactly the compiler of the reference.** A reimplementation in CUDA/C++ is only an option if the variant space cannot be managed, and only after approval. The itemized list with a proposal per kernel is in [INVENTORY.md](INVENTORY.md), section 7.

| Class | On the route | Proposal | Proof of parity |
|---|---|---|---|
| Triton, handwritten | 63 kernels, 3–55 % GPU time per mode/window | build step with Triton 3.8.0 and the kernel sources from the image. Produces cubin + metadata (signature, `constexpr`, num_warps/stages, shared memory) per variant. Rust starts them via `cuLaunchKernel` on the Torch stream and takes over grid calculation and specialization keys (alignment 16, value 1) from the Python wrappers | hash comparison of the cubins with the Triton cache of the reference |
| of these: shape-dependent `constexpr` | e.g. `_masked_softmax`/`_fill_selection_mask` (CTX/CONTEXT up to 4096), `_store_qsa_rows_kernel` (21 variants observed) | enumerate the variant space per kernel from the route limits and precompile it completely, measure size and build time. Only if not viable: reimplementation with a runtime parameter, with its own approval and parity test | as above |
| Humming (NVRTC) | 25 cubins, 15–18 % GPU time in `fast` (4–19 % across all modes); configuration by heuristics (`get_heuristics_config`), not by benchmark | build step with Humming's `nvrtc_compile` (NVRTC 13.0) for the configurations of the route. Start via the Humming launcher (C++) | cubin hash against `/tmp/.humming/cache` of a reference run |
| FlashInfer JIT | `norm`, `sampling`, `topk`, `pcie_ipc_comm` (FlashInfer 0.7.3, TVM FFI) | AOT build of the same sources and flags via CMake | kernel names and results equal |
| TorchInductor | no kernel in any of the four modes, cache empty | not needed on this route | — |

Open decision: The build step needs Python with Triton. This is a build dependency, not a runtime dependency, and must be approved.

## 6. Parity and measurement

- Reference data:
  - Token IDs and logits via `return_token_ids`/logprobs.
  - Intermediate tensors via hook on the same image, for debugging.
- Cubin equality (Triton, Humming) against the caches of the reference. This separates kernel deviations from host deviations.
- Benchmarks:
  - the same scripts (`tools/profile_request.py`) and the same prompts (`--repeat-text " 1 2 3 4"`, `--ignore-eos`)
  - the same measurement of host CPU (`/proc/<pid>/stat`)
  - scripts: `docs/rust-port/phase0/`
- The modes stay separately checkable: `fast` (`VLLM_QWEN4_SM75_TUNING=1`, `--enable-hc-sp`) selects different kernels than `aggressive`. Example: QSA prefill via fork WMMA CUDA instead of via Triton. Parity therefore applies per mode.

## 7. Risks

| Risk | Effect | Countermeasure |
|---|---|---|
| Image preprocessing (PIL resampling) not pixel-exact | image embeddings and tokens differ | replicate Pillow's resampling exactly and test against PIL outputs. Alternative with approval: Pillow C core via FFI |
| Shape-dependent Triton specializations too numerous | build time/size | enumerate and measure; decision per kernel after approval |
| Nondeterminism of the reference itself (split-K, atomic reductions) | token parity not achievable | Phase 2 first checks reference against reference. On a deviation: stop, document with measured values, ask |
| libtorch version | ABI break on a reference update | version coupled to the reference wheel, check in the build |
| Routes without target hardware (4×T10, DCP2, TP4) | cannot be measured on site | no longer in the port since 2027-01-01, which is for two RTX 2080 Ti with 22 GB and NVLink alone |
