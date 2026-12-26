<!--
SPDX-License-Identifier: Apache-2.0
Rust-Port von vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
basierend auf Upstream-vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Inventar der Referenz (Phase 0, aus Trace)

Stand: 2026-12-19. Dieses Inventar beruht auf echten Läufen, nicht auf Annahmen.
Was der Trace nicht zeigt, ist als solches markiert (Abschnitt 10).

## 0. Methode

| Punkt | Wert |
|---|---|
| Rechner | `ki-rig`: 2 × RTX 2080 Ti 22 GB (CC 7.5, NVLink NV2), Treiber 580.196.07, 12 CPU-Kerne, 15 GiB RAM, 260 W je Karte |
| Referenz | Image `vllm-2080ti:0.3.5-post8-vllm0.34.0`: vLLM 0.34.0, torch 2.14.0+cu130, Triton 3.8.0, CUDA 13.0; Fork-Checkout `v0.3.5-post8` |
| Route | `profiles/2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, Modell `Qwen4-35B-A3B-UNCENSORED-NVFP4`, Draft `Qwen4-35B-A3B-Dflash2`, TP2, Launcher-Argumente wie im Produktivstart (`--ple-placement ssd`, `ENABLE_AUTO_TOOL_CHOICE=1`) |
| Last | Messmethode des Launchers (`tools/profile_request.py`): Prompt-Token-IDs mit `--repeat-text " 1 2 3 4"`, `--ignore-eos`, Temperatur 0, eindeutige Prompt-Variante je Anfrage wegen Prefix-Caching. Abfolge: 1 Aufwärmanfrage, 3 × 4K/128, 3 × 32K/512, 5 × 128/16, 1 × 128/2048, 1 Bildanfrage (448 × 224 PNG, 128 Token) |
| Python-Trace | `sitecustomize.py` mit `sys.monitoring` (PY_START, einmal je Funktion), in jedem Prozess, getrennt nach Phase: `startup` (bis `/health`), `warm` (Lastabfolge), `hot` (Profilfenster) |
| GPU-Trace | vLLM-Torch-Profiler (CUPTI, `record_shapes`) in vier Fenstern: p1 4K/128, p2 32K/512, p3 128/1024 (Decode), p4 Bild |
| Bibliotheken | `/proc/<pid>/maps` je Serverprozess am Ende des Laufs |
| Laufzeit-Codeerzeugung | Triton-Cache, Humming-Cache (`/tmp/.humming`), FlashInfer-JIT-Cache: Einträge, die während eines Laufs neu entstanden |
| Skripte | `docs/rust-port/phase0/`: `prepare_trace_fork.sh`, `measure.sh`, `bench_client.py`, `trace_site/sitecustomize.py`, `analyze.py`, `report.py`, `list_triton_kernels.py`, `fork-files-v0.3.5-post8.txt` |
| Rohdaten | auf `ki-rig` unter `~/rustport/runs/` (nicht im Repo, AGENTS.md). Erzeugte Tabellen je Lauf: `docs/rust-port/phase0/results/` |

Die Trace-Läufe nutzen eine Kopie des Fork-Checkouts. Zwei Hooks hängen sie ein:
- Mount von `sitecustomize`
- Zusatzargument `--profiler-config`

Der Produktiv-Checkout bleibt unverändert (Lauf `r1-baseline-fast`). Durchsatzzahlen aus Trace-Läufen sind durch den Profiler beeinflusst; maßgeblich ist [BASELINE.md](BASELINE.md).

## 1. Modi und was sie umschalten

Quellen:
- Engine-Konfiguration und `non-default args` in den Server-Logs der vier Trace-Läufe
- Für die Umgebungsvariablen: `launcher.sh` und `tools/docker_runtime.sh` (`v0.3.5-post8`). Die Run-Logs zeichnen sie nicht auf.

| Modus | Argumente | CUDA-Graphen (wirksam) | Zusätzlich |
|---|---|---|---|
| `safe` | `--enforce-eager` | keine | – |
| `normal` | `{"cudagraph_mode":"PIECEWISE"}` | `PIECEWISE` | `--disable-log-stats` |
| `fast` (Standard) | `{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}` | `FULL_DECODE_ONLY` | `--enable-hc-sp`, `--disable-log-stats`; Launcher setzt `QWEN4_SM75_TUNING=1` (Bedingungen in `launcher.sh`: `MODE=fast`, TP2 ohne DCP, `modelopt_mixed` oder das INT4-Profil mit `compressed-tensors`, FP8- oder NVFP4-KV, DFlash, SM75) → Env `VLLM_QWEN4_SM75_TUNING=1`, `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`, `VLLM_QWEN4_SM75_GDN_WARPS=2`, `VLLM_SM75_QSA_INDEXER_CUBLAS=1`, `VLLM_SM75_QSA_ATTN_CUDA=1` |
| `aggressive` | keine Graph-/Kompilierungsargumente | `FULL_AND_PIECEWISE` (Upstream-Standard) | `--disable-log-stats` |

**torch.compile läuft in keinem Modus.** Die Engine-Konfiguration meldet in `fast`, `normal` und `aggressive` `CompilationMode.NONE`. `safe` ist eager.

In allen Modi gelten:
- `--trust-remote-code` und `--kernel-config.enable_jit_warmup=false` (für `qwen4_moe` im Launcher gesetzt)
- `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=32` (`qwen4_moe` mit TP2)

Die SM75-Tuning-Variablen schalten andere Kernel ein (Abschnitt 6). Parität ist deshalb je Modus zu prüfen.

## 2. Prozesse

| Rolle | Aufgabe im Betrieb (aus dem `hot`-Trace) | CPU im Decode (128/2048) |
|---|---|---|
| API-Server (`vllm serve`) | OpenAI-Routen, Renderer/Chat-Templates, Qwen4-Parser, Tokenizer/Detokenizer, Multimodal-Vorverarbeitung (PIL, `qwen2_vl`/`qwen3_vl`-Prozessor), `AsyncLLM`, Output-Processor | 0,08 s |
| EngineCore | Scheduler (`v1.core.sched.scheduler`), KV-Cache-Manager inkl. Prefix-Caching und Single-Type-Manager, Encoder-Cache, Request-Zustand, Shared-Memory-Broadcast an die Worker | 4,75 s |
| Worker_TP0 / Worker_TP1 | Model-Runner V2 (`v1.worker.gpu.*`), Modell, Kernelaufrufe, CUDA-Graphen, Spec-Decode (DFlash2, Rejection-Sampler) | 4,82 s / 4,76 s |
| resource_tracker | Python-Multiprocessing-Helfer | ≈ 0 |

Wandzeit der Anfrage: 4,7 s. EngineCore und beide Worker liegen damit je bei ≈ 100 % eines Kerns: Sie warten aktiv. Die Server-CPU-Zeit je erzeugtem Token beträgt 7,04 ms.

## 3. Python-Module im Betrieb

Anzahl der ausgeführten Funktionen bzw. Module je Prozess und Phase (Lauf `r2-trace-fast`):

| Rolle | startup | warm | hot |
|---|---:|---:|---:|
| API-Server | 35 613 / 6 960 | 1 877 / 316 | 1 311 / 254 |
| EngineCore | 33 001 / 6 470 | 404 / 69 | 405 / 67 |
| Worker_TP0 | 37 498 / 6 849 | 1 783 / 293 | 1 549 / 276 |

Für den Port zählt die `hot`-Menge, also was im Betrieb läuft. Die `startup`-Menge enthält Importe, Konfiguration, Laden der Gewichte und das Kompilieren.

**Worker, `hot`:** 180 Module aus `vllm`, `humming`, `flashinfer` und `vllm_sm75_*`. Davon sind 41 vom Fork hinzugefügt oder gepatcht; die Liste der Fork-Dateien wurde aus den Patches und `install`-Zeilen des Dockerfiles bei `v0.3.5-post8` erzeugt. Gruppen:
- Modell `vllm.models.qwen4_exp.{common,nvidia}`:
  - `model`, `hyperconnection`, `qsa`, `qsa_indexer`, `qsa_sm75_prefill`, `ple_layer`, `ngram_embedding`
  - Ops: `hc`, `qsa`, `qsa_indexer`, `qsa_sm75_paged`, `ple`
- GDN: `model_executor.layers.mamba.gdn.qwen_gdn_linear_attn`, `mamba.ops.{causal_conv1d, gather_initial_states, scatter_states}`, `third_party.flash_linear_attention.ops.*`, `vllm_sm75_flashqla`
- MoE: `fused_moe.experts.fused_humming_moe`, `moe_fused_mul_sum`, Router, `humming.{forward, ops, kernel, tune}`
- Quantisierung: `quantization.modelopt` (NVFP4, `modelopt_mixed`), `utils.fp8_utils`, `utils.humming.activation`
- Draft: `models.qwen3_dflash`, `qwen3_dflash2`, `dflash2_sm75`; `v1.worker.gpu.spec_decode.{speculator, dflash.speculator, rejection_sampler, rejection_sampler_utils}`
- Vision: `models.qwen3_vl`, `rotary_embedding.mrope`
- Attention-Backends: `gdn_attn`, `mamba_attn`, `short_conv_attn`, `triton_attn`; `triton_reshape_and_cache_flash`
- Kommunikation: `device_communicators.{custom_all_reduce, cuda_communicator, all_reduce_utils}`, `flashinfer.comm.pcie_ipc_ar`

**EngineCore, `hot`:** 41 `vllm`-Module:
- `v1.core.sched.*`, `v1.core.kv_cache_*`, `single_type_kv_cache_manager`, `block_pool`, `encoder_cache_manager`
- `v1.request`, `v1.engine.core`, `multiproc_executor`, `shm_broadcast`

**API-Server, `hot`:** 104 `vllm`-Module:
- `entrypoints.openai.{completion, chat_completion}`, `renderers.*` (u. a. `renderers.qwen4`)
- `parser.engine.*`, `parser.qwen4`
- `multimodal.*`, `tokenizers.*`
- `v1.engine.{async_llm, input_processor, output_processor, detokenizer}`

Die vollständige Liste je Rolle mit Fork-Markierung steht in `phase0/results/r2-trace-fast.md`.

Auffällig: Im Worker laufen in `hot` auch `triton.compiler.*` und `triton.runtime.*`. Triton kompiliert also während des Betriebs (Abschnitt 7).

## 4. Native Bibliotheken (Worker_TP0, aus `/proc/<pid>/maps`)

| Gruppe | Bibliotheken |
|---|---|
| PyTorch | `libtorch{,_cpu,_cuda,_python,_global_deps,_nvshmem}.so`, `libc10{,_cuda}.so`, `torch/_C` |
| CUDA | `libcudart.so.13`, `libcublas.so.13`, `libcublasLt.so.13`, `libnvrtc.so.13` (+ builtins), `libnvJitLink.so.13`, `libcupti.so.13`, `libcurand`, `libcusparse(Lt)`, `libcufft`, `libcudnn{,_graph}.so.9`, `libnccl.so.2`, `libnvshmem_host.so.3`, `libcuda.so.580.196.07` |
| vLLM | `vllm/_C_stable_libtorch.abi3.so`, `vllm/_moe_C_stable_libtorch.abi3.so`, `vllm/_deepselect_C`, `_flashmla_C`, `_flashmla_extension_C`, `vllm_flash_attn/_vllm_fa{2,3}_C` (geladen, auf SM75 ohne Kernelaufruf im Trace) |
| Fork | `qwen4_sm75_gdn.so` (aus `docker/sm75/qwen4/gdn_checkpoints.cu`), `vllm/models/qwen4_exp/nvidia/ops/qwen4_sm75_qsa_paged.so` (`qsa_sm75_paged.cu`), `_vllm_sm75_nvfp4_marlin.so` (geladen, kein Marlin-Kernel im Trace), `vllm_gguf_plugin/_C_gguf` (geladen) |
| Humming | `humming/_native/x86_64/libhumming_launcher.so`, `_device_info.abi3.so` |
| FlashInfer-JIT (Cache `…/.cache/flashinfer/0.7.3/75/cached_ops/`) | `norm.so`, `pcie_ipc_comm.so`, `sampling.so`, `topk.so` |
| Triton | `triton/_C/libtriton.so`, `cuda_utils`-Modul aus dem Triton-Cache |

Nicht geladen wurden `flash_qla_legacy_gdn.so` und `qwen4_sm75_qsa_wmma.so` (`TORCH_LIBRARY qwen4_sm75::qsa_wmma`). Der Fork baut sie, auf dieser Route bleiben sie ungenutzt. Laut Quelltext nutzt nur der DCP2-Pfad (4 × T10) `qsa_sm75_wmma.grouped_qsa_prefill`.

## 5. Aufgerufene C++/CUDA-Symbole

### 5.1 Über den Torch-Dispatcher (CPU-Ops im Trace, Rang 0, Modus `fast`)

| Op | p1 4K | p2 32K | p3 Decode | p4 Bild | Herkunft |
|---|---:|---:|---:|---:|---|
| `_C::silu_and_mul` | 80 | 600 | 40 | 40 | vLLM `_C` (stabile ABI) |
| `_C::persistent_topk` | 20 | 180 | 10 | 10 | vLLM `_C` |
| `_C::vocab_parallel_embedding` | 19 | 80 | 130 | 10 | vLLM `_C` |
| `_C::rms_norm`, `_C::rotary_embedding` | 2 | 15 | 1 | 1 | vLLM `_C` |
| `_C_cache_ops::reshape_and_cache_flash` | 20 | 150 | 10 | 10 | vLLM `_C` |
| `_C_custom_ar::custom_reduce_scatter` | 160 | 1 200 | – | 80 | vLLM custom_ar |
| `_C_custom_ar::custom_all_gather` | – | 81 | – | 81 | vLLM custom_ar |
| `_C_custom_ar::all_reduce` | 1 | 1 | 81 | 1 | vLLM custom_ar |
| `_moe_C::topk_softmax`, `_moe_C::moe_align_block_size` | 80 | 600 | 40 | 40 | vLLM `_moe_C` |
| `humming::launch_kernel` | 160 | 1 200 | 80 | 80 | Humming-Launcher |
| `humming::launch_process_input` | 80 | 600 | 40 | 40 | Humming-Launcher |
| `vllm::all_gather`, `vllm::all_reduce` | 183 / 19 | 1 299 / 80 | 130 / 210 | 11 / 10 | Python-Custom-Op (vLLM) |
| `vllm::moe_forward_shared` | 80 | 600 | 40 | 40 | Python-Custom-Op |
| `vllm::qwen_gdn_attention_core`, `vllm::fla_rms_norm_gated` | 60 | 450 | 30 | 30 | Python-Custom-Op |

Im Fenster p3 laufen die Decode-Schritte als CUDA-Graph-Replay. Ops innerhalb des Graphen erscheinen dort nicht als CPU-Op. Die Kernel erscheinen in Abschnitt 6.

### 5.2 Direkt aufgerufen (pybind11, ohne Dispatcher; aus Kerneltrace und Modulen)

| Bibliothek | Funktion | Kernel im Trace |
|---|---|---|
| `qwen4_sm75_gdn.so` | `gdn_forward`, `gdn_forward_varlen`, `gdn_forward_varlen_checkpoints` | `gdn_forward_kernel<c10::Half, float, float, 128, 1, 16>` |
| `qwen4_sm75_qsa_paged.so` | `qsa_attn_wmma_launch` | `qsa_sparse_paged_gqa_splitk_wmma_kernel<1, false>` (nur `fast`) |
| FlashInfer `pcie_ipc_comm` | TP2-All-Reduce (`flashinfer.comm.pcie_ipc_ar`) | `ipc_tp2_remote_push_kernel<__half, true, false>` (nur `fast`) |
| FlashInfer `norm` | RMSNorm | `RMSNormKernel<8u, __half>` |
| FlashInfer `sampling`/`topk` | Top-k | `RadixTopKKernel_Unified<…>` |
| NCCL | `ncclAllGather`, `ncclAllReduce` (pynccl) | `ncclDevKernel_AllGather_RING`, `ncclDevKernel_AllReduce_f16_RING` |
| cuBLAS/cuBLASLt | über `aten::mm`/`aten::linear`/`aten::matmul` | siehe 6 |

## 6. GPU-Kernel nach Herkunft

Anteil an der Kernelzeit je Fenster, Rang 0.

**Modus `fast`** (`r2-trace-fast`):

| Herkunft | p1 4K | p2 32K | p3 Decode | p4 Bild |
|---|---:|---:|---:|---:|
| cuBLAS / cuBLASLt | 39,1 % | 27,9 % | 49,1 % | 39,9 % |
| Humming (NVFP4-MoE) | 18,0 % | 15,0 % | 15,4 % | 18,1 % |
| Fork-CUDA: QSA (WMMA) | 0,0 % | 17,2 % | 0,0 % | 0,0 % |
| Triton (handgeschrieben) | 16,3 % | 14,3 % | 14,6 % | 11,4 % |
| Fork-CUDA: GDN | 13,3 % | 13,5 % | 0,2 % | 4,7 % |
| vLLM Custom-All-Reduce | 1,9 % | 2,2 % | 5,3 % | 12,5 % |
| ATen | 4,8 % | 3,9 % | 6,8 % | 5,5 % |
| FlashInfer | 0,9 % | 0,5 % | 3,1 % | 3,8 % |
| NCCL | 3,2 % | 3,4 % | 0,8 % | 0,6 % |
| vLLM `_moe_C` | 1,3 % | 0,9 % | 3,0 % | 2,3 % |
| vLLM `_C` | 1,1 % | 1,2 % | 1,2 % | 0,9 % |
| sonstige (`memcpy32_post`, `memset32`) | 0,1 % | 0,1 % | 0,4 % | 0,3 % |

**Modus `aggressive`** (`r4-trace-aggressive`):

| Herkunft | p1 4K | p2 32K | p3 Decode | p4 Bild |
|---|---:|---:|---:|---:|
| Triton (handgeschrieben) | 45,2 % | 52,2 % | 15,9 % | 17,3 % |
| cuBLAS / cuBLASLt | 24,1 % | 19,2 % | 51,6 % | 44,0 % |
| Humming (NVFP4-MoE) | 11,2 % | 9,4 % | 16,1 % | 19,0 % |
| Fork-CUDA: GDN | 12,0 % | 12,5 % | 0,2 % | 6,0 % |
| ATen | 2,3 % | 1,6 % | 7,2 % | 5,4 % |
| vLLM Custom-All-Reduce | 1,6 % | 0,3 % | 2,7 % | 3,6 % |
| NCCL | 1,8 % | 3,3 % | 0,7 % | 0,5 % |
| vLLM `_moe_C` | 0,8 % | 0,5 % | 3,2 % | 2,5 % |
| vLLM `_C` | 0,7 % | 0,8 % | 1,3 % | 1,0 % |
| FlashInfer | 0,1 % | 0,1 % | 0,5 % | 0,4 % |

Unterschied der Modi (Rang 0). Alle drei Punkte hängen am SM75-Tuning, das nur in `fast` aktiv ist:
- **QSA-Prefill:** In `aggressive` rechnet der Triton-Kernel `_qsa_sparse_paged_gqa_splitk_kernel`: 525 ms im 4K-Fenster, 4 222 ms im 32K-Fenster.
  - In `fast` übernimmt bei 32K der Fork-Kernel `qsa_sparse_paged_gqa_splitk_wmma_kernel` (1 179 ms).
  - Bei 4K läuft in `fast` der kurze SM75-QSA-Prefill aus `qsa_sm75_prefill.py`, mit `_fill_selection_mask` und `_masked_softmax`. Beide Kernel fehlen in den anderen Modi.
- **GDN:** In `fast` läuft `gdn_forward_kernel<Half, float, float, 128, 1, 16>`, sonst `<…, 128, 4, 16>`. Im 32K-Fenster dauert das 930 ms gegenüber 1 360 ms.
- **All-Reduce:** Der TP2-All-Reduce läuft in `fast` über FlashInfer-PCIe-IPC, sonst über vLLM-Custom-All-Reduce.

Das erklärt den Prefill-Unterschied in den Trace-Läufen: 32K 3 417 tok/s in `aggressive` gegenüber 5 756 tok/s in `fast`, 4K 3 580 gegenüber 6 727 tok/s.

**Modi `safe` und `normal`** (`r3-trace-safe`, `r5-trace-normal`, Fenster p3 mit 256 statt 1 024 Decode-Token wegen 15 GiB Host-RAM):

| Herkunft | `safe` p1 | p2 | p3 | p4 | `normal` p1 | p2 | p3 | p4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM Custom-All-Reduce | 15,4 % | 0,7 % | 75,3 % | 44,5 % | 4,5 % | 0,8 % | 8,2 % | 52,8 % |
| Triton (handgeschrieben) | 39,0 % | 54,9 % | 3,4 % | 9,2 % | 44,0 % | 52,1 % | 14,0 % | 7,6 % |
| cuBLAS / cuBLASLt | 20,3 % | 16,5 % | 11,9 % | 25,1 % | 23,4 % | 19,2 % | 48,8 % | 21,4 % |
| Fork-CUDA: GDN | 10,3 % | 13,7 % | 0,2 % | 3,6 % | 11,5 % | 12,5 % | 0,8 % | 3,1 % |
| Humming (NVFP4-MoE) | 9,6 % | 8,8 % | 4,1 % | 11,1 % | 10,8 % | 9,4 % | 16,2 % | 9,1 % |
| NCCL | 2,5 % | 3,4 % | 2,5 % | 2,3 % | 2,2 % | 3,1 % | 1,3 % | 2,4 % |
| ATen | 1,6 % | 1,1 % | 1,4 % | 2,3 % | 2,0 % | 1,5 % | 6,0 % | 2,1 % |
| vLLM `_moe_C` / `_C` / FlashInfer | 1,4 % | 0,8 % | 1,1 % | 1,9 % | 1,6 % | 1,4 % | 4,7 % | 1,5 % |

Hoher Custom-All-Reduce-Anteil bei `safe`-Decode und in den Bildfenstern: Der Kernel wartet aktiv, bis der andere Rang ankommt. Diese Zeit ist Warten, nicht Rechnen. Der Rang wird vom Host gebremst (eager), siehe Abschnitt 9.

**TorchInductor erzeugt in keinem Modus einen Kernel.** Das passt zu `CompilationMode.NONE` (Abschnitt 1): Die Traces enthalten keinen `triton_poi/red/per`-Kernel, und der Inductor-Cache ist nach allen vier Läufen leer.

Die größten Einzelkernel (`fast`, alle Fenster zusammen):
1. cuBLAS `cutlass_75_wmma_tensorop_f16_s161616gemm_f16_16x16_128x2_tn_align8` mit Split-K-Reduce (1 854 ms, 85 496 Aufrufe; im Decode 44 % der Kernelzeit)
2. `qsa_sparse_paged_gqa_splitk_wmma_kernel` (1 179 ms)
3. `gdn_forward_kernel` (1 077 ms)
4. cuBLAS `turing_fp16_s1688gemm_*` (zusammen > 1 400 ms)
5. Humming-GEMMs (10 Varianten, zusammen 1 584 ms)

Die vollständigen Listen stehen in `phase0/results/`.

## 7. Laufzeit-erzeugte Kernel

### 7.1 Übersicht

| Klasse | Erzeugung | Beobachtet | Wann |
|---|---|---|---|
| Triton (handgeschrieben) | `@triton.jit`, je `constexpr`-Kombination und Ausrichtung eigene Variante | 63 Kernel über alle Modi; `fast` nutzt alle 63, die übrigen Modi je 61 davon. 27 der 63 stammen aus Fork-Dateien | beim Start (Aufwärmen, Graph-Capture) und **während des Betriebs**: siehe 7.2 |
| Humming | NVRTC (`nvrtc_compile`), Konfiguration per Heuristik `get_heuristics_config` | 25 Cubins je Start | bei jedem Start neu, weil der Cache unter `HOME=/tmp` im Container liegt |
| FlashInfer 0.7.3 | JIT-Build (nvcc) der Module `norm`, `sampling`, `topk`, `pcie_ipc_comm`, TVM-FFI | 4 Module | beim ersten Start mit leerem Cache, dann aus `RUNTIME_ROOT/.cache` |
| TorchInductor | torch.compile, in keinem Modus aktiv | kein Kernel | – |

Einfluss auf die Startzeit: Mit leerem Triton- und FlashInfer-Cache startete der Server in 387 s (`r2`), mit warmem Cache in 167 s (`r1`).

### 7.2 Triton-Kompilierung während des Betriebs

Nach dem Start (`/health` erreicht, Startphase des Python-Trace beendet um 15:13:01) entstanden im Lauf `r2` neue Einträge im Triton-Cache:

| Zeit | Kernel | Anlass |
|---|---|---|
| 15:13:03–07 | 34 Kompilate von 27 Kerneln, u. a. `_prepare_prefill_inputs_kernel`, `_zero_kv_blocks_kernel`, `_qsa_mqa_paged_prefill_kernel`, `_rejection_kernel` | erste Anfrage: TTFT 3,41 s, Decode 131 tok/s. Dieselbe Anfrage mit warmem Cache (`r1`): 0,99 s und 382 tok/s |
| 15:13:16 | `_qsa_merge_splitk_kernel` | neue Spezialisierung |
| 15:13:31, 15:13:37, 15:15:26 | `_fill_selection_mask`, `_masked_softmax` | neue Kontextlänge |

`_masked_softmax` und `_fill_selection_mask` (`qsa_sm75_prefill.py`, vom Fork) haben die Kontextlänge als `constexpr`: `CTX`/`WIDTH` bzw. `CONTEXT`/`ENTRIES`/`TILE`. Der Pfad „SM75 local short QSA prefill“ gilt für Kontexte bis 4096. Jede neue Länge kompiliert beide Kernel neu.

### 7.3 Triton-Kernel der Route mit Vorschlag

Vorschlag für alle Kernel:
- **V** = vorkompilieren mit Triton 3.8.0 aus den Quellen des Images, Cubin-Hash gegen den Referenz-Cache prüfen.
- **V+A** = zusätzlich den Variantenraum in Phase 1 aus den Routen-Grenzen aufzählen. Gilt, wo `constexpr` von Laufzeitformen abhängt (beobachtete Varianten > 1, Strides oder Längen als `constexpr`).

Ein Nachbau in CUDA/C++ wird für keinen Kernel vorgeschlagen. Er käme nur nach Einzelfreigabe in Frage, wenn die Aufzählung nicht tragbar ist. „Fork“ heißt: Datei vom Fork hinzugefügt oder gepatcht. „Var.“ = Varianten im Triton-Cache von Referenz und Trace-Läufen.

| Kernel | Quelle | Fork | Var. | `constexpr` (Auszug) | GPU-ms `fast` | Vorschlag |
|---|---|---|---:|---|---:|---|
| `_qsa_mqa_paged_prefill_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | ja | 1 | PAGE_SIZE, NUM_HEADS, HEAD_DIM, TILE_R, BLOCK_N, K_TILES, … | 217.7 | V |
| `_hc_combine_norm_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | HC_DIM, HC, W_SHARED, EPS, BLOCK_SIZE, launch_pdl | 213.7 | V |
| `_qsa_sparse_paged_gqa_splitk_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | ja | 8 | TOPK, PAGE_SIZE, PAGE_TABLE_WIDTH, GROUP_SIZE, HEAD_DIM, NUM_QUERY_HEADS, … | 166.4 | V+A |
| `_hc_gate_mix_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, HC, BLOCK_SIZE, launch_pdl | 155.4 | V |
| `fused_sigmoid_gating_delta_rule_update_kernel` | `vllm/third_party/flash_linear_attention/ops/fused_sigmoid_gating.py` | ja | 5 | B, H, HV, K, V, BK, … | 153.7 | V+A |
| `moe_fused_mul_sum_kernel` | `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py` | ja | 1 | has_topk_ids, has_expert_map, has_num_valid, already_weighted, top_k, hidden_size, … | 135.7 | V+A |
| `_qsa_mqa_paged_uniform_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | ja | 4 | PAGE_SIZE, PAGE_TABLE_WIDTH, NUM_HEADS, HEAD_DIM, DECODE_QUERY_LEN, BLOCK_N, … | 74.5 | V+A |
| `kernel_unified_attention` | `vllm/v1/attention/ops/triton_unified_attention.py` | ja | 1 | num_query_heads, num_queries_per_kv, BLOCK_SIZE, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED, … | 51.8 | V+A |
| `layer_norm_fwd_kernel` | `vllm/third_party/flash_linear_attention/ops/layernorm_guard.py` |  | 3 | N, BLOCK_N, ROWS_PER_BLOCK, HAS_BIAS, HAS_Z, NORM_BEFORE_GATE, … | 43.4 | V+A |
| `_fused_post_conv_kernel` | `vllm/third_party/flash_linear_attention/ops/fused_gdn_prefill_post_conv.py` |  | 3 | H, HV, K, V, APPLY_L2NORM, L2NORM_EPS, … | 40.7 | V+A |
| `_causal_conv1d_fwd_kernel` | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |  | 5 | dim, stride_x_dim, stride_w_dim, stride_w_width, stride_istate_seq, stride_istate_dim, … | 40.0 | V+A |
| `_hc_silu_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, HC, launch_pdl | 30.8 | V |
| `_causal_conv1d_update_kernel` | `vllm/model_executor/layers/mamba/ops/causal_conv1d.py` |  | 3 | dim, seqlen, state_len, stride_x_seq, stride_x_dim, stride_w_dim, … | 26.1 | V+A |
| `_fused_qk_rmsnorm_rope_gate_kernel` | `vllm/model_executor/layers/fused_qk_norm_rope.py` |  | 1 | num_q_heads, num_kv_heads, head_dim, rotary_dim, half_rotary, eps, … | 22.1 | V |
| `_masked_softmax` | `vllm/models/qwen4_exp/nvidia/qsa_sm75_prefill.py` | ja | 11 | HEADS, CTX, MASK_STRIDE, WIDTH | 14.9 | V+A |
| `_expand_qsa_indices_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py` | ja | 1 | BLOCK_TOPK, COMPRESS_RATIO, COLUMN_BLOCK | 14.0 | V+A |
| `_qsa_merge_splitk_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | ja | 3 | HEAD_DIM, NUM_QUERY_HEADS, NUM_SPLITS, BLOCK_SPLITS, APPLY_GATE | 13.7 | V+A |
| `_store_qsa_rows_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | ja | 21 | PAGE_SIZE, WIDTH, BLOCK_D | 13.1 | V+A |
| `_triton_mrope_forward` | `vllm/model_executor/layers/rotary_embedding/mrope.py` |  | 9 | n_qh, n_kh, hd, rd, pad_n_qh, pad_n_kh, … | 9.6 | V+A |
| `_dflash2_grouped_conv_kernel` | `vllm/model_executor/models/qwen3_dflash2.py` | ja | 2 | NUM_CHANNELS, BLOCK_SIZE, GROUP_SIZE, TAPS, ELEMENT_BLOCK | 8.0 | V+A |
| `_sm75_residual_norm` | `vllm/model_executor/models/dflash2_sm75.py` | ja | 3 | hidden_size, epsilon, residual_gain, WRITES_STATE, BLOCK | 7.8 | V+A |
| `_compress_qsa_groups_kernel` | `vllm/models/qwen4_exp/nvidia/ops/qsa.py` | ja | 9 | COMPRESSOR_STATE_SIZE, COMPRESS_RATIO, HEAD_DIM, BLOCK_D, LOAD_ROPE_POSITIONS | 7.5 | V+A |
| `_ple_conv_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 3 | C, BLOCK_C, STATE_LEN, DILATION, KERNEL_SIZE, SPEC_QUERY_LEN, … | 7.3 | V+A |
| `_ple_gate_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 1 | H, HC, BLOCK_H, launch_pdl | 6.9 | V |
| `reshape_and_cache_kernel_flash` | `vllm/v1/attention/ops/triton_reshape_and_cache_flash.py` |  | 1 | num_heads, head_size, block_size, x, USE_HEAD_MAJOR_LAYOUT, INTERLEAVED_V_PACK_FACTOR, … | 5.6 | V |
| `_fill_selection_mask` | `vllm/models/qwen4_exp/nvidia/qsa_sm75_prefill.py` | ja | 11 | SELECTION_STRIDE, ENTRIES, CONTEXT, TILE | 3.7 | V+A |
| `_dflash2_score_edges_kernel` | `vllm/model_executor/models/qwen3_dflash2.py` | ja | 1 | NUM_STEPS, TOP_K, RANK, ADD_UNARY, BLOCK_K, BLOCK_R | 3.6 | V |
| `_sm75_encode_mlp_rows` | `vllm/model_executor/models/dflash2_sm75.py` | ja | 1 | intermediate_width, activation_gain, payload_limit, accumulation_limit, BLOCK | 3.5 | V+A |
| `_grouped_gemma_rmsnorm_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | DIM, NUM_GROUPS, W_SHARED, EPS, launch_pdl | 3.4 | V |
| `reduce_segments` | `vllm/v1/attention/ops/triton_unified_attention.py` | ja | 1 | num_query_heads, TILE_SIZE, HEAD_SIZE, HEAD_SIZE_PADDED, BLOCK_Q, NUM_SEGMENTS_PER_SEQ, … | 3.1 | V |
| `precopy_mamba_align_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | COPY_BLOCK_SIZE, CONV_STATE_DIM_FIRST, HAS_IDX_MAPPING, ZERO_TEMPORAL_TOKEN_BIAS, TEMPORAL_TILES | 2.8 | V |
| `_gather_initial_states_kernel` | `vllm/model_executor/layers/mamba/ops/gather_initial_states.py` |  | 4 | row_size, BLOCK_SIZE, launch_pdl | 2.7 | V+A |
| `_scatter_states_kernel` | `vllm/model_executor/layers/mamba/ops/scatter_states.py` |  | 3 | row_size, BLOCK_SIZE, launch_pdl | 2.2 | V+A |
| `_compute_local_logits_stats_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | BLOCK_SIZE, HAS_DRAFT_LOGITS | 2.2 | V+A |
| `_hc_combine_kernel` | `vllm/models/qwen4_exp/nvidia/ops/hc.py` |  | 1 | HC_DIM, HC, BLOCK_SIZE, launch_pdl | 2.0 | V |
| `_sm75_restore_mlp_rows` | `vllm/model_executor/models/dflash2_sm75.py` | ja | 1 | row_width, residual_gain, BLOCK | 1.9 | V+A |
| `_resample_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | BLOCK_SIZE, HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION, CONTEXT_WIDTH, WATERMARK, … | 1.7 | V+A |
| `_rejection_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 2 | PADDED_VOCAB_NUM_BLOCKS, HAS_DRAFT_LOGITS, SYNTHETIC_MODE, USE_BLOCK_VERIFICATION, FLY_WINDOW_SIZE | 1.6 | V+A |
| `_zero_kv_blocks_kernel` | `vllm/v1/worker/utils.py` | ja | 1 | BLOCK_SIZE | 1.5 | V |
| `_gather_block_tables_kernel` | `vllm/v1/worker/gpu/block_table.py` |  | 1 | MASK_SLIDING_WINDOW, BLOCK_SIZE | 1.0 | V |
| `_prepare_dflash_inputs_kernel` | `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` |  | 1 | SAMPLE_FROM_ANCHOR, PAD_SLOT_ID, CP_SIZE, CP_INTERLEAVE, BLOCK_SIZE, NUM_PAD_PROGRAMS | 1.0 | V |
| `_selector_walk_kernel` | `vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py` | ja | 1 | num_steps, top_k, BLOCK_K, SAMPLE_PROBABILISTIC, USE_FP64 | 1.0 | V |
| `_prepare_rope_positions_kernel` | `vllm/v1/worker/gpu/mm/rope.py` |  | 1 | BLOCK_SIZE, NUM_DIMS | 1.0 | V |
| `_post_update_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 2 |  | 1.0 | V+A |
| `_ple_conv_writeback_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 3 | C, BLOCK_C, STATE_LEN, SPEC_QUERY_LEN, STATE_WIDTH, MODE, … | 1.0 | V+A |
| `_gather_draft_sampled_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py` |  | 1 | BLOCK_SIZE | 0.8 | V |
| `_insert_resampled_kernel` | `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py` |  | 1 | PADDED_RESAMPLE_NUM_BLOCKS | 0.8 | V |
| `_combine_sampled_and_draft_tokens_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 1 | BLOCK_SIZE, NUM_NEW_SAMPLED_TOKENS | 0.8 | V |
| `_build_qsa_metadata_kernel` | `vllm/models/qwen4_exp/common/qsa_indexer.py` | ja | 2 | block_table_stride_0, block_table_stride_1, storage_block_size, compress_ratio, circular_buffer_size, num_block_table_columns, … | 0.7 | V+A |
| `_get_num_sampled_and_rejected_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 1 |  | 0.7 | V |
| `_compute_slot_mappings_kernel` | `vllm/v1/worker/gpu/block_table.py` |  | 1 | CP_SIZE, CP_INTERLEAVE, PAD_ID, TRITON_BLOCK_SIZE | 0.7 | V |
| `postprocess_mamba_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | block_size, COPY_BLOCK_SIZE, CONV_STATE_DIM_FIRST, HAS_IDX_MAPPING, PRECOMPUTED_NEW_COMPUTED, SKIP_TEMPORAL_STATE_COPY, … | 0.6 | V |
| `_ple_ngram_ids_kernel` | `vllm/models/qwen4_exp/common/ops/ple.py` |  | 1 | NGRAM_CONTEXT_LEN, HEADS_PER_NGRAM, BLOCK_T, launch_pdl | 0.6 | V+A |
| `preprocess_mamba_align_fused_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 1 | BLOCK_SIZE, MAMBA_BLOCK_SIZE, HAS_IDX_MAPPING | 0.4 | V |
| `get_aligned_state_indices_multi_group_kernel` | `vllm/v1/worker/mamba_utils.py` |  | 2 | seq_lens_stride, state_indices_stride_0, state_indices_stride_1, state_indices_stride_2, CACHE_BLOCK_SIZE, NUM_GROUPS, … | 0.4 | V+A |
| `_prepare_pos_seq_lens_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 1 | BLOCK_SIZE | 0.3 | V |
| `_apply_write_kernel` | `vllm/v1/worker/gpu/buffer_utils.py` |  | 5 | BLOCK_SIZE, MULTI_GROUP | 0.3 | V+A |
| `_mamba_align_block_table_kernel` | `vllm/v1/attention/backends/utils.py` |  | 1 | BLOCK | 0.3 | V |
| `_scatter_num_accepted_kernel` | `vllm/v1/worker/gpu/model_states/mamba_hybrid.py` |  | 1 |  | 0.3 | V |
| `_expand_idx_mapping_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 1 | BLOCK_SIZE | 0.3 | V |
| `_prepare_prefill_inputs_kernel` | `vllm/v1/worker/gpu/input_batch.py` | ja | 1 | BLOCK_SIZE, LOOKAHEAD_BLOCK | 0.1 | V |
| `_gumbel_sample_kernel` | `vllm/v1/worker/gpu/sample/gumbel.py` |  | 2 | BLOCK_SIZE, IS_DRAFTING, APPLY_TEMPERATURE, USE_FP64, PER_TOKEN_COL, HAS_BIAS | 0.1 | V+A |
| `_gumbel_combine_kernel` | `vllm/v1/worker/gpu/sample/gumbel.py` |  | 1 | PADDED_NUM_BLOCKS | 0.0 | V |

## 8. PyTorch-Ops auf dem Hot-Path

105 verschiedene `aten::`-Ops in den Profilfenstern (`fast`, Rang 0). Rechnende Ops und solche, die eigene Kernel starten:

| Gruppe | Ops |
|---|---|
| GEMM (cuBLAS/cuBLASLt) | `mm`, `linear`, `matmul` |
| Elementar | `add`, `sub`, `mul`, `mul_`, `neg`, `sigmoid`, `sigmoid_`, `clamp`, `clamp_min_`, `where`, `masked_fill_`, `remainder`, `floor_divide`, Vergleiche (`eq`, `ne`, `ge`, `gt`, `le`, `lt`), Bitops (`bitwise_and/or/not`, `__and__`, `__or__`, …), `fill_`, `zero_` |
| Reduktion/Scan | `sum`, `max`, `all`, `any`, `cumsum`, `diff` |
| Sortierung/Auswahl | `sort`, `_unique2`, `nonzero` |
| Indizierung/Kopie | `index`, `index_put_`, `_index_put_impl_`, `index_select`, `cat`, `stack`, `repeat`, `roll`, `copy_`, `_to_copy`, `clone`, `contiguous`, `arange`, `full`, `zeros`, `ones_like`, `empty*`, `_pin_memory` |
| Synchronisierend | `item`, `_local_scalar_dense`, `is_nonzero`, `nonzero`, `_unique2` |
| reine Views | `view`, `reshape`, `slice`, `select`, `narrow`, `transpose`, `permute`, `t`, `expand`, `squeeze`, `unsqueeze`, `flatten`, `split`, `chunk`, `unbind`, `unfold`, `movedim`, `as_strided`, `alias`, `detach` … |

Die ATen-Kernel im Trace sind:
- Kopie: `direct_copy_kernel_cuda`
- Elementar: `CUDAFunctor_add<Half/int>`, `BinaryFunctor<float…>`, `sigmoid_kernel_cuda`, `clamp_scalar`, `compare_scalar_kernel`, `bitwise_not_kernel_cuda`, `FillFunctor<…>`
- Reduktion: `reduce_kernel<…ReduceOp<float…>>`
- Indizierung: `index_elementwise_kernel`, `index_put_kernel`, `vectorized_gather_kernel`, Scatter/Gather
- Verkettung: `CatArrayBatchedCopy_vectorized`

Zusammen machen sie je nach Modus und Fenster 1–7 % der Kernelzeit aus. Für die Parität zählen sie trotzdem; die Folgen stehen in [ARCHITECTURE.md](ARCHITECTURE.md), Abschnitt 3.

## 9. GPU-Auslastung und Host-Anteil

Anteil der Zeit, in der mindestens ein Kernel läuft, im Profilfenster (Rang 0 / Rang 1):

| Fenster | `fast` | `aggressive` | `safe` | `normal` |
|---|---|---|---|---|
| p1 4K/128 | 91,2 % / 91,1 % | 94,8 % / 94,8 % | 51,3 % / 60,6 % | 77,8 % / 88,0 % |
| p2 32K/512 | 94,5 % / 94,3 % | 97,1 % / 97,2 % | 84,9 % / 87,5 % (128 Token Decode) | 86,8 % / 94,1 % |
| p3 Decode (1 024 bzw. 256 Token) | 74,9 % / 70,6 % | 81,7 % / 83,8 % | 50,9 % / 28,7 % | 25,2 % / 52,6 % |
| p4 Bild | 20,9 % / 18,7 % | 39,5 % / 46,1 % | 18,4 % / 31,4 % | 27,7 % / 21,2 % |

In `safe` und `normal` zählt das aktive Warten des All-Reduce-Kernels als belegt; die echte Rechenlast liegt dort noch niedriger.

Der Decode-Teil von p3 (ohne die ersten 10 % der Graph-Starts, also ohne Prefill und Profiler-Anlauf), Rang 0, Modus `fast`:

| Größe | Wert |
|---|---|
| GPU-Belegung | 83,8 % |
| Lücken > 200 µs | 233 Stück, zusammen 193 ms = 8,4 % der Spanne, Median 0,90 ms. Sie liegen je eine pro Graph-Start, also zwischen den Forward-Schritten: Host-Arbeit |
| Lücken ≤ 200 µs | 211 958 Stück, zusammen 178 ms = 7,8 %: Abstände zwischen Kernels innerhalb der Graphen, also GPU-seitig |

`aggressive` liefert dieselben Werte (83,9 %, 197 ms, 177 ms).

Ohne volle Decode-Graphen ist der Decode dagegen host-gebunden (Rang 0, Decode-Teil von p3):

| Modus | GPU-Belegung | Lücken > 200 µs | Lücken ≤ 200 µs |
|---|---:|---:|---:|
| `normal` (PIECEWISE) | 41,0 % | 74 ms | 663 ms von 1 249 ms |
| `safe` (eager) | 50,9 %, davon der größte Teil aktives All-Reduce-Warten | 759 ms | 1 780 ms von 5 169 ms |

In diesen Modi kann ein schnellerer Host den Durchsatz deutlich heben. Für die validierte Route im Standardmodus `fast` gilt das nicht.

Die Messmethode nutzt eine synthetische Fortsetzung mit hoher Draft-Akzeptanz (README des Forks: „high-acceptance synthetic continuation“). Wegen `--disable-log-stats` protokolliert der Lauf die Akzeptanz nicht. Im Fenster p3 entfallen 259 CUDA-Graph-Starts auf 1 024 Token.

Die Fork-Dokumentation (`docs/nvfp4-marlin-fp16-overflow.md`) nennt 99,8–100 % Akzeptanz für synthetische Fortsetzungen und 34–46 % für echte Programmieraufgaben. Der Decode-Durchsatz echter Anfragen liegt deshalb deutlich unter den Baseline-Werten. Für die Parität ist das unerheblich, solange beide Seiten dieselbe Last messen.

Folgerung, gerechnet nach Amdahl mit denselben Kerneln:
- Ein vollständig wegfallender Host-Anteil hebt Decode höchstens um ≈ 1/(1 − 0,084) = 1,09×.
- Prefill steigt höchstens um ≈ 1,06–1,10×.

Bild-Anfragen sind host-lastig: GPU-Belegung 21 % bzw. 40 %.

## 10. Nicht abgedeckt

- Nur die Route 2 × 2080 Ti, NVFP4, FP8-KV, 1 × 1M wurde getract. Nicht gemessen, weil auf `ki-rig` nicht ausführbar (zwei GPUs):
  - 2 × T10 INT4
  - 2 × T10 NVFP4-KV
  - 4 × T10 FP8/NVFP4 mit TP4/DCP2

  Deren zusätzliche Pfade (z. B. `qsa_sm75_wmma`, `dcp_direct_a2a_fp32`, NVFP4-KV) sind nur aus dem Quelltext bekannt.
- Nur eine Anfrage zur Zeit (`max_num_seqs=1` auf dieser Route), Temperatur 0. Sampling-Kernel für Temperatur, Penalties, Min-p und Top-k-Logprobs wurden beim Start kompiliert, liefen in den Fenstern aber nicht.
- Tool-Calls und Reasoning-Parser liefen nur im Text-/Bildpfad ohne Werkzeugaufruf.
- Der Trace zeigt pybind11-Aufrufe nicht als CPU-Op. Sie sind über Kernelnamen und Module zugeordnet (5.2).
