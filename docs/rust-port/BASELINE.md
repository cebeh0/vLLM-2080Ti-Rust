<!--
SPDX-License-Identifier: Apache-2.0
Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Python baseline of the reference (Phase 0)

As of: 2026-12-19. Measured on `ki-rig` with the reference `v0.3.5-post8`. These values are the
basis of comparison for the port. Measurement uses the same scripts and the same load.

## 0. Conditions

| Item | Value |
|---|---|
| Hardware | 2 × RTX 2080 Ti 22 GB (CC 7.5), NVLink NV2, driver 580.196.07, 12 CPU cores, 15 GiB RAM, Linux 7.0.0 |
| Power limit | 260 W per card (measured max. 265 W). `llama-swap` stopped, both GPUs < 300 MiB used before the start |
| Reference | production checkout `/opt/ki-server/vLLM-2080Ti-Definitive-0.3.5-post8` (commit `e2682f08c7`), image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (vLLM 0.34.0, torch 2.14.0+cu130) |
| Route | `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, model `Qwen4-35B-A3B-UNCENSORED-NVFP4`, draft `Qwen4-35B-A3B-Dflash2` (n=7), FP8 KV, 1 × 1 048 576 tokens, TP2 |
| Start | `launcher.sh` with `NON_INTERACTIVE=1`, mode `fast` (default), as in production operation |
| Load | `/v1/completions` via streaming following the method of `tools/profile_request.py`. Details: prompt token IDs with `--repeat-text " 1 2 3 4"`, `ignore_eos`, temperature 0, `return_token_ids`, unique prompt variant per request (no prefix cache hit). Image request via `/v1/chat/completions` with a 448 × 224 PNG |
| Metrics | prefill = prompt tokens / TTFT. Decode = (completion tokens − first packet) / delivery time. Server CPU from `/proc/<pid>/stat` of all server processes before and after the request |
| Scripts | `docs/rust-port/phase0/measure.sh`, `bench_client.py`, `analyze.py` |

For context:
- The measurement method produces a synthetic continuation with high draft acceptance. In real tasks decode throughput is clearly lower; the fork documentation states 34–46 % acceptance (see INVENTORY.md, section 9).
- For the parity comparison this applies to reference and port alike.

## 1. Reference values, mode `fast` (run `r1-baseline-fast`, without trace and profiler)

| Load | Prompt / output | n | Prefill tok/s (median, range) | Decode tok/s (median, range) | TTFT (median) | Server CPU per generated token |
|---|---|---:|---|---|---:|---:|
| Warmup | 4 096 / 128 | 1 | 4 142 | 382.0 | 0.989 s | 28.1 ms |
| 4K | 4 096 / 128 | 3 | **6 545** (6 497–6 547) | **416.5** (415.9–416.7) | 0.626 s | 21.9 ms |
| 32K | 32 768 / 512 | 3 | **5 769** (5 717–5 776) | **408.8** (407.3–410.9) | 5.680 s | 40.9 ms |
| short | 128 / 16 | 5 | 1 163 (182–1 167) | **436.8** (436.0–437.1) | 0.110 s | 38.3 ms |
| long | 128 / 2 048 | 1 | 1 087 | **443.8** | 0.118 s | **7.04 ms** |
| Image | 388 / 38 (EOS) | 1 | 630 | 267.5 | **0.406 s** | 38.2 ms |

- All text responses return the expected repetition "1 2 3 4 …".
- The image response names both shapes of the test image correctly.
- The first short request has 182 tok/s prefill; the median leaves this outlier out.

**Repetition:** Run `r6-baseline-fast-rss` (same conditions, additionally RSS sampling) gives:

| Load | Prefill tok/s | Decode tok/s | Further values |
|---|---:|---:|---|
| 4K | 6 521 | 415.8 | |
| 32K | 5 747 | 408.7 | |
| short | | 440.3 | |
| 128 / 2 048 | | 443.0 | 7.04 ms server CPU per token |
| Image | | 206.7 | TTFT 0.532 s |

Start 172.9 s, VRAM peak 21 380 / 21 382 MiB. Text loads and CPU costs reproduce `r1` within 0.4 %. The image load, however, varies clearly: TTFT 0.406 s versus 0.532 s, decode 267.5 versus 206.7 tok/s, at n = 1 per run. Image targets therefore need several repetitions.

**Cross-check:** The CHANGELOG of the fork (`v0.3.5-post4`, community measurement, profile 2 × 512K NVFP4) states:
- 6 261 / 434 tok/s at 4K/128
- 5 710 / 435 tok/s at 32K/512

Our own values (1 × 1M, 260 W) are in the same range.

## 2. Memory

| Quantity | Value | Source |
|---|---|---|
| VRAM peak during the load | 21 380 MiB (GPU 0) / 21 382 MiB (GPU 1) | `nvidia-smi`, 1 s sampling |
| Weights per GPU | 12.85 GiB | server log "Model loading took" |
| KV cache per GPU | 6.66 GiB → 1 130 528 tokens (1.08 × max. context) | server log |
| CUDA graph pool | 0.09 GiB for target and DFlash2 draft together; the estimate before creating the KV cache was 0.12 GiB (corrected on 2026-12-23: both numbers stood here as target and draft) | server log, "CUDA graph pool memory" |
| Host RAM (RSS), sum of the server processes | 5 932 MiB in operation after all loads; peaks (`VmHWM`) see below | run `r6-baseline-fast-rss`, `/proc/<pid>/status` per request |

RSS per server process (run `r6-baseline-fast-rss`, `fast`, processes in the container):

| Process | RSS after warmup | RSS after all loads (image last) | Peak `VmHWM` |
|---|---:|---:|---:|
| API server | 687 MiB | 707 MiB | 1 697 MiB |
| EngineCore | 908 MiB | 913 MiB | 1 099 MiB |
| Worker_TP0 | 2 023 MiB | 2 157 MiB | 4 743 MiB |
| Worker_TP1 | 2 021 MiB | 2 155 MiB | 4 722 MiB |
| resource_tracker | 2 MiB | 2 MiB | 12 MiB |
| **Sum** | 5 641 MiB | 5 934 MiB | 12 273 MiB (sum of the individual peaks) |

The peaks of the workers arise at startup. Loading the weights and profiling run before the first request. The model folder comprises 47.7 GB, that is, a multiple of the RAM.

## 3. Start

| Run | Triton/FlashInfer cache | Python trace | Time to `/health` |
|---|---|---|---:|
| `r1-baseline-fast` (production checkout) | warm | no | **167.0 s** |
| `r2-trace-fast` (copy, first run) | empty | yes | 386.8 s |
| `r3-trace-safe` | warm | yes | 168.4 s |
| `r4-trace-aggressive` | warm | yes | 176.8 s |
| `r5-trace-normal` | warm | yes | 173.3 s |

A cold start without trace was measured afterwards on 2026-12-27: 381, 335 and 332 s, with 64 GB RAM ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §24.5).

Sequence in `r1`, times from container start:

| Section | Duration | Note |
|---|---:|---|
| Container, Python imports up to argument evaluation | 12 s | |
| API server configuration, start of EngineCore | 11 s | |
| Start of the workers, initialization of NCCL, custom AR and FlashInfer IPC | 12 s | |
| Loading the weights | **82.6 s** | 15 GiB RAM; the loaded weights (2 × 12.85 GiB) do not fit completely into the page cache |
| Draft weights, postprocessing | 11 s | "Model loading took … 95.4 s" |
| Profiling, KV cache, Triton warmup, graph capture | 14.6 s | "init engine … 14.62 s" |
| EngineCore after initialization | 10 s | not broken down further in the log; at the beginning warning "Using a slow tokenizer" |
| API server: routes, parsers | 8 s | |
| until `/health` | ≈ 4 s | |

Humming rebuilds its 25 NVRTC cubins on every start, because the cache in the container is under `/tmp`
(INVENTORY.md, section 7). Its share of the startup cannot be separated out from the log.

## 4. Host CPU

Server CPU time of the load 128 / 2 048 (4.73 s wall time):

| Process | CPU time |
|---|---:|
| API server | 0.08 s |
| EngineCore | 4.75 s |
| Worker_TP0 | 4.82 s |
| Worker_TP1 | 4.76 s |
| Sum | 14.41 s = 3.05 cores |

EngineCore and both workers are each at about one full core, although the GPU sets the pace: they wait actively. Per generated
token this costs 7.04 ms of server CPU. How much of it actually slows down the GPU is shown in
INVENTORY.md, section 9: host gaps make up 8.4 % of wall time in decode.

## 5. Modes compared (trace runs)

Measured in the trace runs outside the profiler windows, but with active Python trace
(`sys.monitoring`).

The trace costs throughput. In `fast`, `r2` compares with `r1` as follows:

| Load | `r2` versus `r1` |
|---|---|
| 4K decode | 385.8 instead of 416.5 tok/s |
| Image decode | 208.1 instead of 267.5 tok/s |
| 32K | equal |
| 128 / 2 048 | equal |

The table is therefore suitable for comparing the modes with each other, not as a reference value.

| Mode | 4K prefill | 4K decode | 32K prefill | 32K decode | 128/2048 decode | Image TTFT | Server CPU per token (128/2048) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `fast` (`r2`) | 6 727 | 385.8 | 5 756 | 408.6 | 442.6 | 0.449 s | 7.07 ms |
| `aggressive` (`r4`) | 3 580 | 410.1 | 3 417 | 401.0 | 436.5 | 0.259 s | 7.14 ms |
| `normal` (`r5`) | 3 639 | 281.4 | 3 414 | 305.3 | 303.6 | 0.262 s | 10.17 ms |
| `safe` (`r3`) | 3 635 | 86.2 | 3 398 | 92.6 | 91.7 | 0.279 s | 33.26 ms |

Assessment:
- **Prefill:** Only `fast` reaches the high prefill value. Only there does the launcher switch on the SM75 tuning. With it, own QSA prefill paths of the fork (WMMA CUDA from long contexts on, short Triton path up to 4 096) and a different GDN kernel variant run. The other modes use the general Triton QSA kernel (INVENTORY.md, sections 1 and 6).
- **Decode:** The values follow the graph mode:
  - full decode graphs (`fast`, `aggressive`): ≈ 400–440 tok/s
  - PIECEWISE (`normal`): ≈ 280–305 tok/s
  - eager (`safe`): ≈ 90 tok/s
- **Image TTFT:** `fast` is the slowest here (0.45 s versus 0.26–0.28 s). The cause has not been investigated.

VRAM peak in the trace runs (with profiler): 21 396–21 470 MiB, that is, up to 90 MiB above `r1`.

## 6. Open measurements

`ki-rig` stays at 16 GB RAM (decision of 2026-12-19). The values above therefore remain the reference.

RSS has been measured (section 2, run `r6-baseline-fast-rss`).

Measured afterwards in Phase 6, building block 18 ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §24), by then with 64 GB RAM:
- **Cold start without Python trace** (empty Triton and FlashInfer cache).
- **Image load with several repetitions**, because n = 1 per run varies by 30 %.

Permanently not measurable on this hardware:
- The profile window p3 for `safe` and `normal` stays at 256 instead of 1 024 decode tokens. With 15 GiB RAM, the kernel kills a worker by OOM when exporting longer windows.
- The checkpoint does not fit into the page cache. Loading the weights is therefore always disk-bound, for reference and port alike.
