<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 9 – new GPU kernels: findings

The plan is [PLAN-KERNELS.md](PLAN-KERNELS.md).

## 1. Where the time goes in the port

Building block 1, 2026-12-29. Both main routes on ki-rig (2 × RTX 2080 Ti 22 GB, 260 W), one request at a time, in `fast` with DFlash2, NVFP4 weights and FP8 KV cache:
- Qwen4-35B-A3B, profile `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env`, run `p9-b1-trace-qwen4`;
- Muse Glimmer 1.5 30B, profile `muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`, run `p9-b1-trace-muse`.

"4K" and "32K" are the launcher's benchmark prompts with 4,096 and 32,768 tokens.

### 1.1 The recorder

`rust/parity/trace/recorder.cpp` is a small library on NVIDIA's CUPTI. CUDA loads it by itself when `CUDA_INJECTION64_PATH` names it, so the traced program is the shipped server without any change. It writes start, end, name and number of blocks of every kernel and copy, inside CUDA graphs as well. `run_trace.sh` runs the benchmark with it, `kernels.py` and `groups.py` evaluate it.

- No record was lost in either run: 1,936,416 for Qwen4 and 1,224,555 for Muse Glimmer on rank 0.
- Both cards spend their time alike; a decode step differs by less than 0.1 ms between them. The numbers below are those of rank 0.
- The recorder slows decoding down a little (Muse Glimmer 262 instead of 265 tokens/s at 4K). So the times of the kernels count here, not the throughput.

### 1.2 What a card can do

Measured with `card_limits.py` on card 0, twice, with Humming's own kernel for matrix instructions:

| | Measured | Clock |
|---|---:|---:|
| FP16 matrices, sums in FP32 | 62–64 TFLOPS | 1,850 MHz |
| FP16 matrices, sums in FP16 | 128 TFLOPS | 1,850 MHz |
| INT8 matrices, sums in INT32 | 239 TOPS | 1,840 MHz |
| Reading memory | 546 GB/s | – |

**Sums in FP16 are twice as fast on this card.** The plan had only inferred that. In long prefills of Muse Glimmer card 0 runs at 1,755 MHz because of the 260 W, which makes about 59 TFLOPS with sums in FP32.

### 1.3 Qwen4, decode

A step with 8 tokens, the draft model included, takes **19.6 ms** at 4K (18.6 ms in kernels, 1.0 ms in the short gaps between its 2,270 kernels) and 20.3 ms at 32K. The two long waits that the reference's trace showed do not exist in the port: the card works 95 % of the time.

| What | Time | Gaps | Kernels | Reading its weights at 531 GB/s |
|---|---:|---:|---:|---:|
| Experts, the products in 4 bit (Humming) | 2.81 ms | 0.04 | 78 | – |
| Hyperconnections | 2.58 ms | 0.16 | 474 | 1.28 ms |
| GDN, two large products per layer | 2.19 ms | 0.02 | 58 | 1.83 ms |
| Experts: shared expert, routing, glue | 2.09 ms | 0.21 | 624 | 0.31 ms |
| LM head, twice | 1.91 ms | – | 2 | 1.92 ms |
| QSA, attention | 1.23 ms | 0.01 | 10 | – |
| GDN, small kernels | 1.17 ms | 0.13 | 380 | 0.11 ms |
| QSA, two large products per layer | 0.69 ms | 0.01 | 20 | 0.56 ms |
| GDN, recurrence | 0.67 ms | 0.01 | 29 | – |
| QSA, small kernels | 0.57 ms | 0.07 | 210 | – |
| QSA, choice of the blocks | 0.49 ms, 1.11 ms at 32K | 0.01 | 20 | – |
| Copies to the other card | 0.19 ms | 0.03 | 79 | – |
| Rest: draft model, sampling, embedding | 1.97 ms | 0.32 | 286 | 0.59 ms |

One GDN and one expert block at the start of a step are counted in the rest.

**Different from the plan:**
- The kernels around the experts take more time than the plan assumed, 2.3 instead of 0.7 ms: 16 small kernels per layer for the shared expert and the routing, which read 4 MB of weights. The plan had counted the shared expert's products as large kernels.
- The attention of QSA was not on the list. For 8 tokens it reads about 8 MB of KV cache per layer, which takes 16 µs, but it runs for 123 µs.

### 1.4 Muse Glimmer, decode

A step takes **28.6 ms** at 4K: 22.9 ms for the text model with 8 tokens and 5.7 ms for the draft model. At 32K it is 29.4 ms.

| What | Time | Kernels | Reads weights at |
|---|---:|---:|---:|
| MLP, gate and up | 8.41 ms | 52 | 462 GB/s |
| MLP, down | 4.20 ms | 52 | 463 GB/s |
| Attention: q, k, v / gate / output | 1.42 / 1.32 / 1.17 ms | 156 | 316 / 303 / 342 GB/s |
| Products after the layers | 1.16 ms | 7 | – |
| Norms (`gemma`) | 1.24 ms | 208 | – |
| Attention over the FP8 KV cache | 0.74 ms, 1.38 ms at 32K | 52 | – |
| Sums over both cards | 0.72 ms | 105 | – |
| Other small kernels and gaps | 2.5 ms | about 600 | – |
| **Draft model:** attention | **2.43 ms** | 5 | – |
| **Draft model:** NVFP4 and FP16 products | 2.73 ms | 32 | – |
| **Draft model:** rest | 0.55 ms | 119 | – |

- **The draft model's attention runs on 12 blocks only,** while a card has 68 processors. The reference's kernel can split the context over 16 times as many. For the draft model of Qwen4 it does, and there a call takes 82 instead of 486 µs. For Muse Glimmer the reference's launch code rules this out, because this draft model attends in both directions (`use_3d` in `triton_unified_attention.py`); it gives no reason. The kernel's own bounds and masks cover the case, as far as reading them shows. Nobody has run it that way here yet.
- The large products are close to the memory's limit already. Reading all weights of the text layers once at 531 GB/s takes 13.3 ms, today it is 16.5 ms.

### 1.5 Prefill

**Muse Glimmer.** 2,048 tokens take 1,271 ms, 85 % of that in NVFP4 products. The products of the layers reach 49 TFLOPS, 83 % of what the card can do with sums in FP32 at its clock. So a better kernel with the same sums could bring at most 1.2 × for the products. With sums in FP16 the limit is twice as high.

**First token after an image.** 349 ms, one after the other: 3 ms host, 38 ms image encoder, 281 ms for the 419 new tokens, 27 ms for one more step, because the first token is part of the answer's format. The target of 0.8 means 294 ms. The products take 245 ms of it and would have to become 1.28 × as fast. **With sums in FP32 this is out of reach,** as the limit above shows; with sums in FP16 it is within reach.

**Qwen4.** At 32K a chunk of 2,304 tokens takes 393 ms: attention of QSA 21 %, products of cuBLAS about 22 %, recurrence of GDN 16 %, experts 14 %, communication between the cards 6 %. The attention of QSA reads 2.4 GB per layer, every token its own selection, at 287 GB/s, half of what the memory gives.

### 1.6 The kernels proposed for approval

**All nine were approved on 2026-12-29.** Each still has to pass the tests of the plan's section 3 and to make the whole faster.

"Saves at most" follows one rule: the time of the replaced kernels with their gaps, minus reading their weights or cache once at 531 GB/s, minus 3 µs for every new kernel. It is a limit and no forecast; nothing of it has been tried.

**Qwen4, decode step of 19.6 ms**

| | Kernel | Replaces per step | Saves at most | Answers |
|---|---|---|---:|---|
| K1 | Shared expert in one kernel, routing in another | 624 small kernels | 1.8 ms | last bits differ |
| K2 | One hyperconnection in one kernel | 474 kernels | 1.2 ms | last bits differ |
| K3 | GDN: one kernel before and one after the recurrence | 380 small kernels | 1.0 ms | last bits differ in one small product, otherwise equal |
| K4 | QSA attention for few tokens | 10 kernels | 1.0 ms | last bits differ |
| K5 | QSA: small kernels in three | 210 small kernels | 0.5 ms | can stay equal |
| K6 | The matrix product of the trial for GDN and QSA | 78 products | 0.3 ms | last bits differ |
| | **Together** | | **5.9 ms, 1.43 ×** | |

The target of 1.15 × needs 2.6 ms, less than half of it.

**Muse Glimmer, decode step of 28.6 ms**

| | Kernel | Replaces per step | Saves at most | Answers |
|---|---|---|---:|---|
| M1 | Draft attention on more blocks: the reference's kernel, built in its split form for this draft model | 5 kernels | 2.0 ms | other drafts now and then; the text model checks each one |
| M2 | NVFP4 product for few rows | 260 products | 2.4 ms | last bits differ |
| M3 | Norms in pairs, the small kernels before the attention in one, its gate in one | about 560 small kernels | 1.6 ms | norms alone can stay equal |
| | **Together** | | **6.0 ms, 1.27 ×** | |

For M1 the 82 µs of Qwen4's draft model are the measure instead of the rule. M2 is the least certain: the large products already reach 87 % of 531 GB/s, and unpacking 4 bit costs time on Turing.

**Prefill:** sums in FP16 for Muse Glimmer are building block 4 and approved as a trial. Three kernels for Qwen4 are not proposed yet: attention of QSA for long prompts, recurrence of GDN, own large FP16 products with sums in FP16. The last one depends on what building block 4 shows about the quality.

**Proposed order:** M1 first, because it is no new code for the card, only another build of the reference's kernel. Then K1 to K3, which carry most of Qwen4's target, then K4 to K6, M3 and M2. The plan has no target for the decode of Muse Glimmer; proposed is 1.15 ×, as for Qwen4.
