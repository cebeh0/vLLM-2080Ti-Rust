<!--
SPDX-License-Identifier: Apache-2.0
Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Inventory of the reference (Phase 0, from trace)

As of: 2026-12-19. This inventory rests on real runs, not on assumptions.
What the trace does not show is marked as such (section 10).

## 0. Method

| Item | Value |
|---|---|
| Machine | `ki-rig`: 2 × RTX 2080 Ti 22 GB (CC 7.5, NVLink NV2), driver 580.196.07, 12 CPU cores, 15 GiB RAM, 260 W per card |
| Reference | image `vllm-2080ti:0.3.5-post8-vllm0.34.0`: vLLM 0.34.0, torch 2.14.0+cu130, Triton 3.8.0, CUDA 13.0; fork checkout `v0.3.5-post8` |
| Route | `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, model `Qwen4-35B-A3B-UNCENSORED-NVFP4`, draft `Qwen4-35B-A3B-Dflash2`, TP2, launcher arguments as in the production start (`--ple-placement ssd`, `ENABLE_AUTO_TOOL_CHOICE=1`) |
| Load | measurement method of the launcher (`tools/profile_request.py`): prompt token IDs with `--repeat-text " 1 2 3 4"`, `--ignore-eos`, temperature 0, unique prompt variant per request because of prefix caching. Sequence: 1 warmup request, 3 × 4K/128, 3 × 32K/512, 5 × 128/16, 1 × 128/2048, 1 image request (448 × 224 PNG, 128 tokens) |
| Python trace | `sitecustomize.py` with `sys.monitoring` (PY_START, once per function), in every process, separated by phase: `startup` (until `/health`), `warm` (load sequence), `hot` (profile window) |
| GPU trace | vLLM torch profiler (CUPTI, `record_shapes`) in four windows: p1 4K/128, p2 32K/512, p3 128/1024 (decode), p4 image |
| Libraries | `/proc/<pid>/maps` per server process at the end of the run |
| Runtime code generation | Triton cache, Humming cache (`/tmp/.humming`), FlashInfer JIT cache: entries that were newly created during a run |
| Scripts | `docs/rust-port/phase0/`: `prepare_trace_fork.sh`, `measure.sh`, `bench_client.py`, `trace_site/sitecustomize.py`, `analyze.py`, `report.py`, `list_triton_kernels.py`, `fork-files-v0.3.5-post8.txt` |
| Raw data | on `ki-rig` under `~/rustport/runs/` (not in the repo, AGENTS.md). Generated tables per run: `docs/rust-port/phase0/results/` |

The trace runs use a copy of the fork checkout. Two hooks plug them in:
- mount of `sitecustomize`
- additional argument `--profiler-config`

The production checkout stays unchanged (run `r1-baseline-fast`). Throughput numbers from trace runs are affected by the profiler; [BASELINE.md](BASELINE.md) is authoritative.

## 1. Modes and what they switch

Sources:
- engine configuration and `non-default args` in the server logs of the four trace runs
- For the environment variables: `launcher.sh` and `tools/docker_runtime.sh` (`v0.3.5-post8`). The run logs do not record them.

| Mode | Arguments | CUDA graphs (effective) | In addition |
|---|---|---|---|
| `safe` | `--enforce-eager` | none | – |
| `normal` | `{"cudagraph_mode":"PIECEWISE"}` | `PIECEWISE` | `--disable-log-stats` |
| `fast` (default) | `{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}` | `FULL_DECODE_ONLY` | `--enable-hc-sp`, `--disable-log-stats`; launcher sets `QWEN4_SM75_TUNING=1` (conditions in `launcher.sh`: `MODE=fast`, TP2 without DCP, `modelopt_mixed` or the INT4 profile with `compressed-tensors`, FP8 or NVFP4 KV, DFlash, SM75) → env `VLLM_QWEN4_SM75_TUNING=1`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`, `VLLM_QWEN4_SM75_GDN_WARPS=2`, `VLLM_SM75_QSA_INDEXER_CUBLAS=1`, `VLLM_SM75_QSA_ATTN_CUDA=1` |
| `aggressive` | no graph/compilation arguments | `FULL_AND_PIECEWISE` (upstream default) | `--disable-log-stats` |

**torch.compile runs in no mode.** The engine configuration reports `CompilationMode.NONE` in `fast`, `normal` and `aggressive`. `safe` is eager.

In all modes the following apply:
- `--trust-remote-code` and `--kernel-config.enable_jit_warmup=false` (set in the launcher for `qwen4_moe`)
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` (`qwen4_moe` with TP2)

The SM75 tuning variables switch on other kernels (section 6). Parity must therefore be checked per mode.

## 2. Processes

| Role | Task in operation (from the `hot` trace) | CPU in decode (128/2048) |
|---|---|---|
| API server (`vllm serve`) | OpenAI routes, renderer/chat templates, Qwen4 parser, tokenizer/detokenizer, multimodal preprocessing (PIL, `qwen2_vl`/`qwen3_vl` processor), `AsyncLLM`, output processor | 0.08 s |
| EngineCore | scheduler (`v1.core.sched.scheduler`), KV cache manager incl. prefix caching and single type manager, encoder cache, request state, shared-memory broadcast to the workers | 4.75 s |
| Worker_TP0 / Worker_TP1 | model runner V2 (`v1.worker.gpu.*`), model, kernel calls, CUDA graphs, spec decode (DFlash2, rejection sampler) | 4.82 s / 4.76 s |
| resource_tracker | Python multiprocessing helper | ≈ 0 |

Wall time of the request: 4.7 s. EngineCore and both workers are therefore each at ≈ 100 % of one core: they wait actively. The server CPU time per generated token is 7.04 ms.

## 3. Python modules in operation

Number of executed functions and modules per process and phase (run `r2-trace-fast`):

| Role | startup | warm | hot |
|---|---:|---:|---:|
| API server | 35 613 / 6 960 | 1 877 / 316 | 1 311 / 254 |
| EngineCore | 33 001 / 6 470 | 404 / 69 | 405 / 67 |
| Worker_TP0 | 37 498 / 6 849 | 1 783 / 293 | 1 549 / 276 |

For the port, the `hot` set counts, that is, what runs in operation. The `startup` set contains imports, configuration, loading the weights and compiling.

**Worker, `hot`:** 180 modules from `vllm`, `humming`, `flashinfer` and `vllm_sm75_*`. Of these, 41 are added or patched by the fork; the list of fork files was generated from the patches and `install` lines of the Dockerfile at `v0.3.5-post8`. Groups:
- Model `vllm.models.qwen4_exp.{common,nvidia}`:
  - `model`, `hyperconnection`, `qsa`, `qsa_indexer`, `qsa_sm75_prefill`, `ple_layer`, `ngram_embedding`
  - Ops: `hc`, `qsa`, `qsa_indexer`, `qsa_sm75_paged`, `ple`
- GDN: `model_executor.layers.mamba.gdn.qwen_gdn_linear_attn`, `mamba.ops.{causal_conv1d, gather_initial_states, scatter_states}`, `third_party.flash_linear_attention.ops.*`, `vllm_sm75_flashqla`
- MoE: `fused_moe.experts.fused_humming_moe`, `moe_fused_mul_sum`, router, `humming.{forward, ops, kernel, tune}`
- Quantization: `quantization.modelopt` (NVFP4, `modelopt_mixed`), `utils.fp8_utils`, `utils.humming.activation`
- Draft: `models.qwen3_dflash`, `qwen3_dflash2`, `dflash2_sm75`; `v1.worker.gpu.spec_decode.{speculator, dflash.speculator, rejection_sampler, rejection_sampler_utils}`
- Vision: `models.qwen3_vl`, `rotary_embedding.mrope`
- Attention backends: `gdn_attn`, `mamba_attn`, `short_conv_attn`, `triton_attn`; `triton_reshape_and_cache_flash`
- Communication: `device_communicators.{custom_all_reduce, cuda_communicator, all_reduce_utils}`, `flashinfer.comm.pcie_ipc_ar`

**EngineCore, `hot`:** 41 `vllm` modules:
- `v1.core.sched.*`, `v1.core.kv_cache_*`, `single_type_kv_cache_manager`, `block_pool`, `encoder_cache_manager`
- `v1.request`, `v1.engine.core`, `multiproc_executor`, `shm_broadcast`

**API server, `hot`:** 104 `vllm` modules:
- `entrypoints.openai.{completion, chat_completion}`, `renderers.*` (among others `renderers.qwen4`)
- `parser.engine.*`, `parser.qwen4`
- `multimodal.*`, `tokenizers.*`
- `v1.engine.{async_llm, input_processor, output_processor, detokenizer}`

The complete list per role with fork marking is in `phase0/results/r2-trace-fast.md`.

Notable: in the worker, `triton.compiler.*` and `triton.runtime.*` also run in `hot`. So Triton compiles during operation (section 7).

## 4. Native libraries (Worker_TP0, from `/proc/<pid>/maps`)

| Group | Libraries |
|---|---|
| PyTorch | `libtorch{,_cpu,_cuda,_python,_global_deps,_nvshmem}.so`, `libc10{,_cuda}.so`, `torch/_C` |
| CUDA | `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libnvrtc.so.13` (+ builtins), `libnvJitLink.so.13`, `libcupti.so.13`, `libcurand`, `libcusparse(Lt)`, `libcufft`, `libcudnn{,_graph}.so.9`, `libnccl.so.2`, `libnvshmem_host.so.3`, `libcuda.so.580.196.07` |
| vLLM | `vllm/_C_stable_libtorch.abi3.so`, `vllm/_moe_C_stable_libtorch.abi3.so`, `vllm/_deepselect_C`, `_flashmla_C`, `_flashmla_extension_C`, `vllm_flash_attn/_vllm_fa{2,3}_C` (loaded, on SM75 without a kernel call in the trace) |
| Fork | `qwen4_sm75_gdn.so` (from `docker/sm75/qwen4/gdn_checkpoints.cu`), `vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so` (`qsa_sm75_paged.cu`), `_vllm_sm75_nvfp4_marlin.so` (loaded, no Marlin kernel in the trace), `vllm_gguf_plugin/_C_gguf` (loaded) |
| Humming | `humming/_native/x86_64/libhumming_launcher.so`, `_device_info.abi3.so` |
| FlashInfer JIT (cache `…/.cache/flashinfer/0.7.3/75/cached_ops/`) | `norm.so`, `pcie_ipc_comm.so`, `sampling.so`, `topk.so` |
| Triton | `triton/_C/libtriton.so`, `cuda_utils` module from the Triton cache |

`flash_qla_legacy_gdn.so` and `qwen4_sm75_qsa_wmma.so` (`TORCH_LIBRARY qwen4_sm75::qsa_wmma`) were not loaded. The fork builds them, on this route they stay unused. According to the source code, only the DCP2 path (4 × T10) uses `qsa_sm75_wmma.grouped_qsa_prefill`.

## 5. Called C++/CUDA symbols

### 5.1 Via the Torch dispatcher (CPU ops in the trace, rank 0, mode `fast`)

| Op | p1 4K | p2 32K | p3 decode | p4 image | Origin |
|---|---:|---:|---:|---:|---|
| `_C::silu_and_mul` | 80 | 600 | 40 | 40 | vLLM `_C` (stable ABI) |
| `_C::persistent_topk` | 20 | 180 | 10 | 10 | vLLM `_C` |
| `_C::vocab_parallel_embedding` | 19 | 80 | 130 | 10 | vLLM `_C` |
| `_C::rms_norm`, `_C::rotary_embedding` | 2 | 15 | 1 | 1 | vLLM `_C` |
| `_C_cache_ops::reshape_and_cache_flash` | 20 | 150 | 10 | 10 | vLLM `_C` |
| `_C_custom_ar::custom_reduce_scatter` | 160 | 1 200 | – | 80 | vLLM custom_ar |
| `_C_custom_ar::custom_all_gather` | – | 81 | – | 81 | vLLM custom_ar |
| `_C_custom_ar::all_reduce` | 1 | 1 | 81 | 1 | vLLM custom_ar |
| `_moe_C::topk_softmax`, `_moe_C::moe_align_block_size` | 80 | 600 | 40 | 40 | vLLM `_moe_C` |
| `humming::launch_kernel` | 160 | 1 200 | 80 | 80 | Humming launcher |
| `humming::launch_process_input` | 80 | 600 | 40 | 40 | Humming launcher |
| `vllm::all_gather`, `vllm::all_reduce` | 183 / 19 | 1 299 / 80 | 130 / 210 | 11 / 10 | Python custom op (vLLM) |
| `vllm::moe_forward_shared` | 80 | 600 | 40 | 40 | Python custom op |
| `vllm::qwen_gdn_attention_core`, `vllm::fla_rms_norm_gated` | 60 | 450 | 30 | 30 | Python custom op |

In window p3, the decode steps run as CUDA graph replay. Ops inside the graph do not appear there as CPU ops. The kernels appear in section 6.

### 5.2 Called directly (pybind11, without dispatcher; from kernel trace and modules)

| Library | Function | Kernel in the trace |
|---|---|---|
| `qwen4_sm75_gdn.so` | `gdn_forward`, `gdn_forward_varlen`, `gdn_forward_varlen_checkpoints` | `gdn_forward_kernel<c10::Half, float, float, 128, 1, 16>` |
| `qwen4_sm75_qsa_paged.so` | `qsa_attn_wmma_launch` | `qsa_sparse_paged_gqa_splitk_wmma_kernel<1, false>` (only `fast`) |
| FlashInfer `pcie_ipc_comm` | TP2 all-reduce (`flashinfer.comm.pcie_ipc_ar`) | `ipc_tp2_remote_push_kernel<__half, true, false>` (only `fast`) |
| FlashInfer `norm` | RMSNorm | `RMSNormKernel<8u, __half>` |
| FlashInfer `sampling`/`topk` | top-k | `RadixTopKKernel_Unified<…>` |
| NCCL | `ncclAllGather`, `ncclAllReduce` (pynccl) | `ncclDevKernel_AllGather_RING`, `ncclDevKernel_AllReduce_f16_RING` |
| cuBLAS/cuBLASLt | via `aten::mm`/`aten::linear`/`aten::matmul` | see 6 |

## 6. GPU kernels by origin

Share of kernel time per window, rank 0.

**Mode `fast`** (`r2-trace-fast`):

| Origin | p1 4K | p2 32K | p3 decode | p4 image |
|---|---:|---:|---:|---:|
| cuBLAS / cuBLASLt | 39.1 % | 27.9 % | 49.1 % | 39.9 % |
| Humming (NVFP4 MoE) | 18.0 % | 15.0 % | 15.4 % | 18.1 % |
| Fork CUDA: QSA (WMMA) | 0.0 % | 17.2 % | 0.0 % | 0.0 % |
| Triton (handwritten) | 16.3 % | 14.3 % | 14.6 % | 11.4 % |
| Fork CUDA: GDN | 13.3 % | 13.5 % | 0.2 % | 4.7 % |
| vLLM custom all-reduce | 1.9 % | 2.2 % | 5.3 % | 12.5 % |
| ATen | 4.8 % | 3.9 % | 6.8 % | 5.5 % |
| FlashInfer | 0.9 % | 0.5 % | 3.1 % | 3.8 % |
| NCCL | 3.2 % | 3.4 % | 0.8 % | 0.6 % |
| vLLM `_moe_C` | 1.3 % | 0.9 % | 3.0 % | 2.3 % |
| vLLM `_C` | 1.1 % | 1.2 % | 1.2 % | 0.9 % |
| other (`memcpy32_post`, `memset32`) | 0.1 % | 0.1 % | 0.4 % | 0.3 % |

**Mode `aggressive`** (`r4-trace-aggressive`):

| Origin | p1 4K | p2 32K | p3 decode | p4 image |
|---|---:|---:|---:|---:|
| Triton (handwritten) | 45.2 % | 52.2 % | 15.9 % | 17.3 % |
| cuBLAS / cuBLASLt | 24.1 % | 19.2 % | 51.6 % | 44.0 % |
| Humming (NVFP4 MoE) | 11.2 % | 9.4 % | 16.1 % | 19.0 % |
| Fork CUDA: GDN | 12.0 % | 12.5 % | 0.2 % | 6.0 % |
| ATen | 2.3 % | 1.6 % | 7.2 % | 5.4 % |
| vLLM custom all-reduce | 1.6 % | 0.3 % | 2.7 % | 3.6 % |
| NCCL | 1.8 % | 3.3 % | 0.7 % | 0.5 % |
| vLLM `_moe_C` | 0.8 % | 0.5 % | 3.2 % | 2.5 % |
| vLLM `_C` | 0.7 % | 0.8 % | 1.3 % | 1.0 % |
| FlashInfer | 0.1 % | 0.1 % | 0.5 % | 0.4 % |

Difference between the modes (rank 0). All three points depend on the SM75 tuning, which is active only in `fast`:
- **QSA prefill:** In `aggressive`, the Triton kernel `_qsa_sparse_paged_gqa_splitk_kernel` computes: 525 ms in the 4K window, 4 222 ms in the 32K window.
  - In `fast`, at 32K the fork kernel `qsa_sparse_paged_gqa_splitk_wmma_kernel` takes over (1 179 ms).
  - At 4K, the short SM75 QSA prefill from `qsa_sm75_prefill.py` runs in `fast`, with `_fill_selection_mask` and `_masked_softmax`. Both kernels are missing in the other modes.
- **GDN:** In `fast`, `gdn_forward_kernel<Half, float, float, 128, 1, 16>` runs, otherwise `<…, 128, 4, 16>`. In the 32K window this takes 930 ms versus 1 360 ms.
- **All-reduce:** The TP2 all-reduce runs in `fast` via FlashInfer PCIe IPC, otherwise via vLLM custom all-reduce.

This explains the prefill difference in the trace runs: 32K 3 417 tok/s in `aggressive` versus 5 756 tok/s in `fast`, 4K 3 580 versus 6 727 tok/s.

**Modes `safe` and `normal`** (`r3-trace-safe`, `r5-trace-normal`, window p3 with 256 instead of 1 024 decode tokens because of 15 GiB host RAM):

| Origin | `safe` p1 | p2 | p3 | p4 | `normal` p1 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM custom all-reduce | 15.4 % | 0.7 % | 75.3 % | 44.5 % | 4.5 % | 0.8 % | 8.2 % | 52.8 % |
| Triton (handwritten) | 39.0 % | 54.9 % | 3.4 % | 9.2 % | 44.0 % | 52.1 % | 14.0 % | 7.6 % |
| cuBLAS / cuBLASLt | 20.3 % | 16.5 % | 11.9 % | 25.1 % | 23.4 % | 19.2 % | 48.8 % | 21.4 % |
| Fork CUDA: GDN | 10.3 % | 13.7 % | 0.2 % | 3.6 % | 11.5 % | 12.5 % | 0.8 % | 3.1 % |
| Humming (NVFP4 MoE) | 9.6 % | 8.8 % | 4.1 % | 11.1 % | 10.8 % | 9.4 % | 16.2 % | 9.1 % |
| NCCL | 2.5 % | 3.4 % | 2.5 % | 2.3 % | 2.2 % | 3.1 % | 1.3 % | 2.4 % |
| ATen | 1.6 % | 1.1 % | 1.4 % | 2.3 % | 2.0 % | 1.5 % | 6.0 % | 2.1 % |
| vLLM `_moe_C` / `_C` / FlashInfer | 1.4 % | 0.8 % | 1.1 % | 1.9 % | 1.6 % | 1.4 % | 4.7 % | 1.5 % |

High custom all-reduce share in `safe` decode and in the image windows: the kernel waits actively until the other rank arrives. This time is waiting, not computing. The rank is slowed down by the host (eager), see section 9.

**TorchInductor generates no kernel in any mode.** This fits `CompilationMode.NONE` (section 1): the traces contain no `triton_poi/red/per` kernel, and the Inductor cache is empty after all four runs.

The largest individual kernels (`fast`, all windows together):
1. cuBLAS `cutlass_75_wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_tn_align8` with split-K reduce (1 854 ms, 85 496 calls; in decode 44 % of kernel time)
2. `qsa_sparse_paged_gqa_splitk_wmma_kernel` (1 179 ms)
3. `gdn_forward_kernel` (1 077 ms)
4. cuBLAS `turing_fp16_s1688gemm_*` (together > 1 400 ms)
5. Humming GEMMs (10 variants, together 1 584 ms)

The complete lists are in `phase0/results/`.

## 7. Runtime-generated kernels

### 7.1 Overview

| Class | Generation | Observed | When |
|---|---|---|---|
| Triton (handwritten) | `@triton.jit`, own variant per `constexpr` combination and alignment | 63 kernels across all modes; `fast` uses all 63, the other modes 61 of them each. 27 of the 63 come from fork files | at startup (warmup, graph capture) and **during operation**: see 7.2 |
| Humming | NVRTC (`nvrtc_compile`), configuration by heuristics `get_heuristics_config` | 25 cubins per start | anew on every start, because the cache is under `HOME=/tmp` in the container |
| FlashInfer 0.7.3 | JIT build (nvcc) of the modules `norm`, `sampling`, `topk`, `pcie_ipc_comm`, TVM FFI | 4 modules | on the first start with an empty cache, then from `RUNTIME_ROOT/.cache` |
| TorchInductor | torch.compile, active in no mode | no kernel | – |

Influence on startup time: with an empty Triton and FlashInfer cache, the server started in 387 s (`r2`), with a warm cache in 167 s (`r1`).

### 7.2 Triton compilation during operation

After the start (`/health` reached, startup phase of the Python trace ended at 15:13:01), new entries appeared in the Triton cache in run `r2`:

| Time | Kernel | Trigger |
|---|---|---|
| 15:13:03–07 | 34 compiles of 27 kernels, among others `_prepare_prefill_inputs_kernel`, `_zero_kv_blocks_kernel`, `_qsa_mqa_paged_prefill_kernel`, `_rejection_kernel` | first request: TTFT 3.41 s, decode 131 tok/s. The same request with a warm cache (`r1`): 0.99 s and 382 tok/s |
| 15:13:16 | `_qsa_merge_splitk_kernel` | new specialization |
| 15:13:31, 15:13:37, 15:15:26 | `_fill_selection_mask`, `_masked_softmax` | new context length |

`_masked_softmax` and `_fill_selection_mask` (`qsa_sm75_prefill.py`, from the fork) have the context length as a `constexpr`: `CTX`/`WIDTH` and `CONTEXT`/`ENTRIES`/`TILE`. The path "SM75 local short QSA prefill" applies to contexts up to 4096. Every new length recompiles both kernels.

### 7.3 Triton kernels of the route with proposal

Proposal for all kernels:
- **V** = precompile with Triton 3.8.0 from the sources of the image, check the cubin hash against the reference cache.
- **V+A** = additionally enumerate the variant space from the route limits in Phase 1. Applies where `constexpr` depends on runtime shapes (observed variants > 1, strides or lengths as `constexpr`).

A reimplementation in CUDA/C++ is proposed for no kernel. It would only be an option after individual approval, if the enumeration is not viable. "Fork" means: file added or patched by the fork. "Var." = variants in the Triton cache of reference and trace runs.

| Kernel | Source | Fork | Var. | `constexpr` (excerpt) | GPU ms `fast` | Proposal |
|---|---|---|---:|---|---:|---|
| `_qsa_mqa_paged_prefill_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | yes | 1 | PAGE_SIZE, NUM_HEADS, HEAD_DIM, TILE_R, BLOCK_N, K_TILES, … | 217.7 | V |
| `_hc_combine_norm_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | HC_DIM, HC, W_SHARED, EPS, BLOCK_SIZE, launch_pdl | 213.7 | V |
| `_qsa_sparse_paged_gqa_splitk_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | yes | 8 | TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH, GROUP_SIZE, HEAD_DIM, NUM_QUERY_HEADS, … | 166.4 | V+A |
| `_hc_gate_mix_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, HC, BLOCK_SIZE, launch_pdl | 155.4 | V |
| `fused_sigmoid_gating_delta_rule_update_kernel` | `vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` | yes | 5 | B, H, HV, K, V, BK, … | 153.7 | V+A |
| `moe_fused_mul_sum_kernel` | `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py` | yes | 1 | has_topk_ids, has_expert_map, has_num_valid, already_weighted, top_k, hidden_size, … | 135.7 | V+A |
| `_qsa_mqa_paged_uniform_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | yes | 4 | PAGE_SIZE, PAGE_TABLE_WIDTH, NUM_HEADS, HEAD_DIM, DECODE_QUERY_LEN, BLOCK_N, … | 74.5 | V+A |
| `kernel_unified_attention` | `vllm/v1/attention/ops/triton_unified_attention.py` | yes | 1 | num_query_heads, num_queries_per_kv, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED, … | 51.8 | V+A |
| `layer_norm_fwd_kernel` | `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` |  | 3 | N, BLOCK_N, ROWS_PER_BLOCK, HAS_BIAS, HAS_Z, NORM_BEFORE_GATE, … | 43.4 | V+A |
| `_fused_post_conv_kernel` | `vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py` |  | 3 | H, HV, K, V, APPLY_L2NORM, L2NORM_EPS, … | 40.7 | V+A |
| `_causal_conv1d_fwd_kernel` | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |  | 5 | dim, stride_x_dim, stride_w_dim, stride_w_width, stride_istate_seq, stride_istate_dim, … | 40.0 | V+A |
| `_hc_silu_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, HC, launch_pdl | 30.8 | V |
| `_causal_conv1d_update_kernel` | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |  | 3 | dim, seqlen, state_len, stride_x_seq, stride_x_dim, stride_w_dim, … | 26.1 | V+A |
| `_fused_qk_rmsnorm_rope_gate_kernel` | `vllm/model_executor/layers/fused_qk_norm_rope.py` |  | 1 | num_q_heads, num_kv_heads, head_dim, rotary_dim, half_rotary, eps, … | 22.1 | V |
| `_masked_softmax` | `vllm/models/qwen4_exp/nvidia/qsa_sm75_prefill.py` | yes | 11 | HEADS, CTX, MASK_STRIDE, WIDTH | 14.9 | V+A |
| `_expand_qsa_indices_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | yes | 1 | BLOCK_TOPK, COMPRESS_RATIO, COLUMN_BLOCK | 14.0 | V+A |
| `_qsa_merge_splitk_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | yes | 3 | HEAD_DIM, NUM_QUERY_HEADS, NUM_SPLITS, BLOCK_SPLITS, APPLY_GATE | 13.7 | V+A |
| `_store_qsa_rows_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | yes | 21 | PAGE_SIZE, WIDTH, BLOCK_D | 13.1 | V+A |
| `_triton_mrope_forward` | `vllm/model_executor/layers/rotary_embedding/mrope.py` |  | 9 | n_qh, n_kh, hd, rd, pad_n_qh, pad_n_kh, … | 9.6 | V+A |
| `_dflash2_grouped_conv_kernel` | `vllm/model_executor/models/qwen3_dflash2.py` | yes | 2 | NUM_CHANNELS, BLOCK_SIZE, GROUP_SIZE, TAPS, ELEMENT_BLOCK | 8.0 | V+A |
| `_sm75_residual_norm` | `vllm/model_executor/models/dflash2_sm75.py` | yes | 3 | hidden_size, epsilon, residual_gain, WRITES_STATE, BLOCK | 7.8 | V+A |
| `_compress_qsa_groups_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | yes | 9 | COMPRESSOR_STATE_SIZE, COMPRESS_RATIO, HEAD_DIM, BLOCK_D, LOAD_ROPE_POSITIONS | 7.5 | V+A |
| `_ple_conv_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 3 | C, BLOCK_C, STATE_LEN, DILATION, KERNEL_SIZE, SPEC_QUERY_LEN, … | 7.3 | V+A |
| `_ple_gate_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 1 | H, HC, BLOCK_H, launch_pdl | 6.9 | V |
| `reshape_and_cache_kernel_flash` | `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` |  | 1 | num_heads, head_size, block_size, x, USE_HEAD_MAJOR_LAYOUT, INTERLEAVED_V_PACK_FACTOR, … | 5.6 | V |
| `_fill_selection_mask` | `vllm/models/qwen4_exp/nvidia/qsa_sm75_prefill.py` | yes | 11 | SELECTION_STRIDE, ENTRIES, CONTEXT, TILE | 3.7 | V+A |
| `_dflash2_score_edges_kernel` | `vllm/model_executor/models/qwen3_dflash2.py` | yes | 1 | NUM_STEPS, TOP_K, RANK, ADD_UNARY, BLOCK_K, BLOCK_R | 3.6 | V |
| `_sm75_encode_mlp_rows` | `vllm/model_executor/models/dflash2_sm75.py` | yes | 1 | intermediate_width, activation_gain, payload_limit, accumulation_limit, BLOCK | 3.5 | V+A |
| `_grouped_gemma_rmsnorm_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, NUM_GROUPS, W_SHARED, EPS, launch_pdl | 3.4 | V |
| `reduce_segments` | `vllm/v1/attention/ops/triton_unified_attention.py` | yes | 1 | num_query_heads, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED, BLOCK_Q, NUM_SEGMENTS_PER_SEQ, … | 3.1 | V |
| `precopy_mamba_align_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | COPY_BLOCK_SIZE, CONV_STATE_DIM_FIRST, HAS_IDX_MAPPING, ZERO_TEMPORAL_TOKEN_BIAS, TEMPORAL_TILES | 2.8 | V |
| `_gather_initial_states_kernel` | `vllm/model_executor/layers/mamba/ops/gather_initial_states.py` |  | 4 | row_size, BLOCK_SIZE, launch_pdl | 2.7 | V+A |
| `_scatter_states_kernel` | `vllm/model_executor/layers/mamba/ops/scatter_states.py` |  | 3 | row_size, BLOCK_SIZE, launch_pdl | 2.2 | V+A |
| `_compute_local_logits_stats_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | BLOCK_SIZE, HAS_DRAFT_LOGITS | 2.2 | V+A |
| `_hc_combine_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | HC_DIM, HC, BLOCK_SIZE, launch_pdl | 2.0 | V |
| `_sm75_restore_mlp_rows` | `vllm/model_executor/models/dflash2_sm75.py` | yes | 1 | row_width, residual_gain, BLOCK | 1.9 | V+A |
| `_resample_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | BLOCK_SIZE, HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH, WATERMARK, … | 1.7 | V+A |
| `_rejection_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | PADDED_VOCAB_NUM_BLOCKS, HAS_DRAFT_LOGITS, SYNTHETIC_MODE, USE_BLOCK_VERIFICATION, FLY_WINDOW_SIZE | 1.6 | V+A |
| `_zero_kv_blocks_kernel` | `vllm/v1/worker/utils.py` | yes | 1 | BLOCK_SIZE | 1.5 | V |
| `_gather_block_tables_kernel` | `vllm/v1/worker/gpu/block_table.py` |  | 1 | MASK_SLIDING_WINDOW, BLOCK_SIZE | 1.0 | V |
| `_prepare_dflash_inputs_kernel` | `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` |  | 1 | SAMPLE_FROM_ANCHOR, PAD_SLOT_ID, CP_SIZE, CP_INTERLEAVE, BLOCK_SIZE, NUM_PAD_PROGRAMS | 1.0 | V |
| `_selector_walk_kernel` | `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` | yes | 1 | num_steps, top_k, BLOCK_K, SAMPLE_PROBABILISTIC, USE_FP64 | 1.0 | V |
| `_prepare_rope_positions_kernel` | `vllm/v1/worker/gpu/mm/rope.py` |  | 1 | BLOCK_SIZE, NUM_DIMS | 1.0 | V |
| `_post_update_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 2 |  | 1.0 | V+A |
| `_ple_conv_writeback_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 3 | C, BLOCK_C, STATE_LEN, SPEC_QUERY_LEN, STATE_WIDTH, MODE, … | 1.0 | V+A |
| `_gather_draft_sampled_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` |  | 1 | BLOCK_SIZE | 0.8 | V |
| `_insert_resampled_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 1 | PADDED_RESAMPLE_NUM_BLOCKS | 0.8 | V |
| `_combine_sampled_and_draft_tokens_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 1 | BLOCK_SIZE, NUM_NEW_SAMPLED_TOKENS | 0.8 | V |
| `_build_qsa_metadata_kernel` | `vllm/models/qwen4_exp/common/qsa_indexer.py` | yes | 2 | block_table_stride_0, block_table_stride_1, storage_block_size, compress_ratio, circular_buffer_size, num_block_table_columns, … | 0.7 | V+A |
| `_get_num_sampled_and_rejected_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 1 |  | 0.7 | V |
| `_compute_slot_mappings_kernel` | `vllm/v1/worker/gpu/block_table.py` |  | 1 | CP_SIZE, CP_INTERLEAVE, PAD_ID, TRITON_BLOCK_SIZE | 0.7 | V |
| `postprocess_mamba_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | block_size, COPY_BLOCK_SIZE, CONV_STATE_DIM_FIRST, HAS_IDX_MAPPING, PRECOMPUTED_NEW_COMPUTED, SKIP_TEMPORAL_STATE_COPY, … | 0.6 | V |
| `_ple_ngram_ids_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 1 | NGRAM_CONTEXT_LEN, HEADS_PER_NGRAM, BLOCK_T, launch_pdl | 0.6 | V+A |
| `preprocess_mamba_align_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | BLOCK_SIZE, MAMBA_BLOCK_SIZE, HAS_IDX_MAPPING | 0.4 | V |
| `get_aligned_state_indices_multi_group_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 2 | seq_lens_stride, state_indices_stride_0, state_indices_stride_1, state_indices_stride_2, CACHE_BLOCK_SIZE, NUM_GROUPS, … | 0.4 | V+A |
| `_prepare_pos_seq_lens_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 1 | BLOCK_SIZE | 0.3 | V |
| `_apply_write_kernel` | `vllm/v1/worker/gpu/buffer_utils.py` |  | 5 | BLOCK_SIZE, MULTI_GROUP | 0.3 | V+A |
| `_mamba_align_block_table_kernel` | `vllm/v1/attention/backends/utils.py` |  | 1 | BLOCK | 0.3 | V |
| `_scatter_num_accepted_kernel` | `vllm/v1/worker/gpu/model_states/mamba_hybrid.py` |  | 1 |  | 0.3 | V |
| `_expand_idx_mapping_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 1 | BLOCK_SIZE | 0.3 | V |
| `_prepare_prefill_inputs_kernel` | `vllm/v1/worker/gpu/input_batch.py` | yes | 1 | BLOCK_SIZE, LOOKAHEAD_BLOCK | 0.1 | V |
| `_gumbel_sample_kernel` | `vllm/v1/worker/gpu/sample/gumbel.py` |  | 2 | BLOCK_SIZE, IS_DRAFTING, APPLY_TEMPERATURE, USE_FP64, PER_TOKEN_COL, HAS_BIAS | 0.1 | V+A |
| `_gumbel_combine_kernel` | `vllm/v1/worker/gpu/sample/gumbel.py` |  | 1 | PADDED_NUM_BLOCKS | 0.0 | V |

## 8. PyTorch ops on the hot path

105 different `aten::` ops in the profile windows (`fast`, rank 0). Computing ops and those that start their own kernels:

| Group | Ops |
|---|---|
| GEMM (cuBLAS/cuBLASLt) | `mm`, `linear`, `matmul` |
| Elementary | `add`, `sub`, `mul`, `mul_`, `neg`, `sigmoid`, `sigmoid_`, `clamp`, `clamp_min_`, `where`, `masked_fill_`, `remainder`, `floor_divide`, comparisons (`eq`, `ne`, `ge`, `gt`, `le`, `lt`), bit ops (`bitwise_and/or/not`, `__and__`, `__or__`, …), `fill_`, `zero_` |
| Reduction/scan | `sum`, `max`, `all`, `any`, `cumsum`, `diff` |
| Sorting/selection | `sort`, `_unique2`, `nonzero` |
| Indexing/copy | `index`, `index_put_`, `_index_put_impl_`, `index_select`, `cat`, `stack`, `repeat`, `roll`, `copy_`, `_to_copy`, `clone`, `contiguous`, `arange`, `full`, `zeros`, `ones_like`, `empty*`, `_pin_memory` |
| Synchronizing | `item`, `_local_scalar_dense`, `is_nonzero`, `nonzero`, `_unique2` |
| pure views | `view`, `reshape`, `slice`, `select`, `narrow`, `transpose`, `permute`, `t`, `expand`, `squeeze`, `unsqueeze`, `flatten`, `split`, `chunk`, `unbind`, `unfold`, `movedim`, `as_strided`, `alias`, `detach` … |

The ATen kernels in the trace are:
- Copy: `direct_copy_kernel_cuda`
- Elementary: `CUDAFunctor_add<Half/int>`, `BinaryFunctor<float…>`, `sigmoid_kernel_cuda`, `clamp_scalar`, `compare_scalar_kernel`, `bitwise_not_kernel_cuda`, `FillFunctor<…>`
- Reduction: `reduce_kernel<…ReduceOp<float…>>`
- Indexing: `index_elementwise_kernel`, `index_put_kernel`, `vectorized_gather_kernel`, scatter/gather
- Concatenation: `CatArrayBatchedCopy_vectorized`

Together they make up 1–7 % of kernel time depending on mode and window. They still count for parity; the consequences are in [ARCHITECTURE.md](ARCHITECTURE.md), section 3.

## 9. GPU utilization and host share

Share of time in which at least one kernel runs, in the profile window (rank 0 / rank 1):

| Window | `fast` | `aggressive` | `safe` | `normal` |
|---|---|---|---|---|
| p1 4K/128 | 91.2 % / 91.1 % | 94.8 % / 94.8 % | 51.3 % / 60.6 % | 77.8 % / 88.0 % |
| p2 32K/512 | 94.5 % / 94.3 % | 97.1 % / 97.2 % | 84.9 % / 87.5 % (128 tokens decode) | 86.8 % / 94.1 % |
| p3 decode (1 024 or 256 tokens) | 74.9 % / 70.6 % | 81.7 % / 83.8 % | 50.9 % / 28.7 % | 25.2 % / 52.6 % |
| p4 image | 20.9 % / 18.7 % | 39.5 % / 46.1 % | 18.4 % / 31.4 % | 27.7 % / 21.2 % |

In `safe` and `normal`, the active waiting of the all-reduce kernel counts as busy; the real compute load there is even lower.

The decode part of p3 (without the first 10 % of the graph starts, that is, without prefill and profiler ramp-up), rank 0, mode `fast`:

| Quantity | Value |
|---|---|
| GPU busy | 83.8 % |
| Gaps > 200 µs | 233 of them, together 193 ms = 8.4 % of the span, median 0.90 ms. There is one of them per graph start, that is, between the forward steps: host work |
| Gaps ≤ 200 µs | 211 958 of them, together 178 ms = 7.8 %: distances between kernels inside the graphs, that is, on the GPU side |

`aggressive` gives the same values (83.9 %, 197 ms, 177 ms).

Without full decode graphs, on the other hand, decode is host-bound (rank 0, decode part of p3):

| Mode | GPU busy | Gaps > 200 µs | Gaps ≤ 200 µs |
|---|---:|---:|---:|
| `normal` (PIECEWISE) | 41.0 % | 74 ms | 663 ms of 1 249 ms |
| `safe` (eager) | 50.9 %, the largest part of it active all-reduce waiting | 759 ms | 1 780 ms of 5 169 ms |

In these modes, a faster host can raise throughput clearly. This does not apply to the validated route in the default mode `fast`.

The measurement method uses a synthetic continuation with high draft acceptance (README of the fork: "high-acceptance synthetic continuation"). Because of `--disable-log-stats`, the run does not log the acceptance. In window p3, 259 CUDA graph starts fall on 1 024 tokens.

The fork documentation (`docs/nvfp4-marlin-fp16-overflow.md`) states 99.8–100 % acceptance for synthetic continuations and 34–46 % for real programming tasks. The decode throughput of real requests is therefore clearly below the baseline values. For parity this is irrelevant as long as both sides measure the same load.

Conclusion, computed by Amdahl with the same kernels:
- A host share that disappears completely raises decode by at most ≈ 1/(1 − 0.084) = 1.09×.
- Prefill rises by at most ≈ 1.06–1.10×.

Image requests are host-heavy: GPU busy 21 % and 40 %.

## 10. Not covered

- Only the route 2 × 2080 Ti, NVFP4, FP8 KV, 1 × 1M was traced. Not measured, because not executable on `ki-rig` (two GPUs):
  - 2 × T10 INT4
  - 2 × T10 NVFP4 KV
  - 4 × T10 FP8/NVFP4 with TP4/DCP2

  Their additional paths (e.g. `qsa_sm75_wmma`, `dcp_direct_a2a_fp32`, NVFP4 KV) are known only from the source code.
- Only one request at a time (`max_num_seqs=1` on this route), temperature 0. Sampling kernels for temperature, penalties, min-p and top-k logprobs were compiled at startup but did not run in the windows.
- Tool calls and reasoning parsers ran only in the text/image path without a tool call.
- The trace does not show pybind11 calls as a CPU op. They are attributed via kernel names and modules (5.2).
