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

## 2. The three quality tests

Building block 2, 2026-12-29, same machine and routes as in section 1. The original's kernels stay the default. `--new-kernels` of the server, `rustport-engine` and `rustport-score` puts kernels of this port in their place, by name (`draft-attention,...`) or `all`.

### 2.1 The kernel alone

`rust/crates/vllm-model/tests/accuracy.rs` gives today's kernel and the new one the same inputs and compares both with the same computation in FP64. The error is relative to the root mean square of the exact output.

**Limit:** the mean error (root mean square) of a new kernel is at most 1.02 times that of today's, the largest error at most 1.25 times. The plan said "not larger"; the two margins are there because two kernels that add the same numbers up in another order never have the same error to the last digit. They were set on 2026-12-29 before the first new kernel ran.

Today's kernels on recorded hidden states of Qwen4 with 1, 8 and 16 rows, the chains in layers 1, 16 and 31, the single products in the last hyperconnection:

| | Mean error | Largest error |
|---|---:|---:|
| One FP16 product (cuBLAS) | 1.9–2.3 × 10⁻⁴ | 0.7–1.9 × 10⁻³ |
| Mix of a hyperconnection, 5 kernels | 2.6–4.0 × 10⁻⁴ | 2.8–12.0 × 10⁻³ |
| Injection of a hyperconnection | 2.0–3.2 × 10⁻⁴ | 0.4–1.2 × 10⁻³ |
| Shared expert with its gate, 6 kernels | 4.8–7.9 × 10⁻⁴ | 5.1–18.2 × 10⁻³ |

The chains lose more than a single product because every kernel rounds its result to FP16. One kernel for the whole chain leaves these roundings out.

### 2.2 The probabilities of recorded texts

`rustport-score` lets the model read a text and notes the probability of every token of it. It can do so in the steps of a decode, with the text's own tokens as drafts, in steps of one row, or as a prompt. `score_texts.py` made 130 texts per model, which stay the same for all comparisons:

| Kind | Texts | Scored tokens |
|---|---:|---:|
| `answer`: the model's own answers to GSM8K | 100 | Qwen4 19,892, Muse Glimmer 24,292 |
| `english`, `chinese`: documents of the original | 9, 6 | 8,640, 5,760 |
| `python`, `cuda`: sources of the original | 6, 6 | 5,760, 5,760 |
| `long`: 1,024 tokens behind 30,000 | 3 | 3,072 |

The files' SHA-256: Qwen4 `5263567fc6acac9cc4c758eb10dea1986ea929bf9a78f69faa39b29ff3621f52`, Muse Glimmer `cfe7822801ea47723e16406fe2af47eac53fa86d654c080ba52495d7363dff01`.

Only the 30 texts that the model did not write count for the limits. Its answers are the likeliest tokens of the very kernels that wrote them, so every other variant finds them less likely, by 0.0026 nats with Qwen4, without being worse.

**The yardstick:** the original's kernels in variants that all count as valid. 30 texts, 28,962 tokens; "worse" is the mean loss of log probability with its standard error, "apart" the mean distance either way:

| | Worse, nats per token | Apart | Same likeliest token |
|---|---:|---:|---:|
| Qwen4, `fast` twice | 0.0000 | 0.0023 | 99.87 % |
| Qwen4, `fast` and `safe` | −0.0007 ± 0.0008 | 0.0572 | 97.0 % |
| Qwen4, decode steps and prompt | −0.0009 ± 0.0008 | 0.0676 | 96.5 % |
| Qwen4, `safe` and prompt | −0.0002 ± 0.0010 | 0.0685 | 96.4 % |
| Muse Glimmer, `fast` twice | 0 | 0 | 100 % |
| Muse Glimmer, decode steps and prompt | −0.0003 ± 0.0004 | 0.0314 | 98.4 % |
| Muse Glimmer, ordered and unordered Humming kernels | −0.0005 ± 0.0006 | 0.0311 | 98.5 % |
| Muse Glimmer, prompt and unordered | −0.0002 ± 0.0006 | 0.0321 | 98.4 % |

Qwen4 does not repeat itself in the three long texts: above 2,048 tokens the original's choice of attention blocks is not repeatable (deviation A6). All shorter texts repeat bit for bit.

**Limits,** set on 2026-12-29 before a new kernel was judged by them. On the 30 texts, against the original's kernels in the same mode and shape:

- *Apart* at most 0.075 for Qwen4 and 0.035 for Muse Glimmer. That is the largest distance between two valid variants plus a tenth.
- *Worse* plus two standard errors at most 0.003 nats per token, which is 0.3 % in perplexity. Every pair above keeps this in both directions.

**Cross-check, does the test notice a real loss?** The same weights with an NVFP4 KV cache, 4 bit instead of 8: 0.0936 apart, 95.0 % the same likeliest token, −0.0010 ± 0.0012 worse. The distance is over its limit, the mean is not. So the distance is the sharper of the two; the mean finds only a loss that all texts share.

### 2.3 GSM8K

`gsm8k.py` puts the 1,319 test questions to a server, one at a time and greedy, with as little thinking as the model allows.

**Limit,** as planned: at most 1.0 percentage point worse, and no significant difference in the paired comparison (McNemar's exact test, p < 0.05).

With the original's kernels in `fast`: Qwen4 solves 1,275 (96.66 %), Muse Glimmer 1,277 (96.82 %).

## 3. The trial: Rust against C++

Building block 3, 2026-12-29, card 0 of ki-rig at 260 W. One kernel, the same algorithm in CUDA C++ (`rust/parity/kernel_trial/few_rows.cu`) and in Rust with cuda-oxide 0.5.0 (`oxide/src/main.rs`): an FP16 matrix product for 1 to 16 rows that reads every weight once and adds up in FP32. `trial.py` measures both with weights of Qwen4 that come from the card's memory and not from its cache, 200 or 400 calls per size and round, the versions in turns.

**Result with 8 rows.** Microseconds per call, median of all rounds, each version with its best number of warps. The last four columns are Rust's time divided by that of C++ in the same round:

| Matrix (out × in) | cuBLAS | AmaFloat | C++ | Rust, as written | no flags in an array | two turns per loop | all loops written out |
|---|---:|---:|---:|---:|---:|---:|---:|
| Routing, 256 × 2,048 | 8.0 | 17.4 | 5.7 | 0.96–0.97 | 0.96–0.99 | 0.94–0.96 | 0.99–1.01 |
| Shared expert, 512 × 2,048 | 10.1 | 17.9 | 6.7 | **1.06** | **1.04–1.07** | 0.98–0.99 | **1.03–1.05** |
| Hyperconnection down, 256 × 8,192 | 13.7 | 57.3 | 13.6 | 1.00–1.01 | 0.99–1.00 | 1.02 | **1.05** |
| Hyperconnection up, 8,192 × 256 | 11.4 | 15.7 | 10.0 | 0.90–0.91 | 1.01–1.02 | 1.02–1.03 | 1.02 |
| GDN out, 2,048 × 2,048 | 19.1 | 21.9 | 18.1 | 1.00–1.01 | 0.99–1.00 | 0.99–1.00 | 0.99–1.00 |
| GDN in, 6,144 × 2,048 | 50.9 | 59.3 | 49.6 | 1.02 | 1.00 | 1.01 | 1.01 |
| *Worst with 16 rows* | | | | *1.10* | *1.09* | ***3.52*** | *1.07* |

- **Same numbers.** Rust and C++ give the same output bit for bit in all 54 combinations of size, rows and warps, in every round. Their error against FP64 is never above that of cuBLAS (2.0–2.1 × 10⁻⁴ against 2.1–3.2 × 10⁻⁴ with 8 rows).
- **The criterion was "at most 3 % slower than C++ on every size with 8 rows".** The kernel as first written misses it at one size. The third version meets it, but is up to 3.5 times slower with 16 rows. The fourth is good with 16 rows and misses it with 8 at two sizes. Two versions side by side, one for 8 rows and one for 16, would meet it.
- **The limit is finer than the measurement for kernels this short.** The byte-identical C++ kernel takes 11.2 µs for "hyperconnection up" in one program and 10.0 µs in another. Only the other code in the card's memory differs.

**What the way there showed:**

- cuda-oxide's compiler works for these cards. The FP16 matrix instruction, which by its own notes had never been run on such a card, gives the right results.
- What it does not unroll it puts on the card's stack, without a warning. An array of flags cost 2 % on the largest matrix, reading a step of 16 rows in a loop up to a factor of 3.5. `#pragma unroll` has no counterpart, so loops have to be written out by a macro. `build.sh` now refuses a kernel that uses the stack.
- nvcc turns the loop so that the next inputs load while the current ones are multiplied; in Rust this has to be written by hand.
- The Rust kernel has 180 lines of code, the C++ one 105. All of its work is in `unsafe`: five functions and ten blocks. Pointers into the card's memory are as unchecked as in C++.
- Rust needs a compiler of its own next to the port's: 6.8 GB on disk. nvcc is in the build image anyway.

**The new kernel against cuBLAS** (8 rows, C++): 1.4 × for the routing, 1.5 × for the shared expert, 1.13 × for the way up in a hyperconnection, 1.05 × or less for the others. So most of the gain has to come from fusing kernels, as section 1.6 assumes, and not from the product alone. AmaFloat's `df_gemv` is slower than cuBLAS at every size on these cards. attention.rs has no product of this kind; its `moe_gemm.cu` works per expert.

**Decision,** by the user on 2026-12-29: the new kernels are written in CUDA C++. The Rust compiler for the cards and its image are deleted again, as planned; the trial's sources stay in the repository.

## 4. M1: the draft attention of Muse Glimmer in its split form

FlashInfer's attention kernel comes in two forms. The plain one gives every query tile to one block, which walks through all keys alone. The split one gives the keys of a tile to several blocks and adds their sums up in a second kernel. The original rules the split form out for a draft model that attends in both directions, so the five layers of Muse's draft model run on 12 blocks of a card with 68 cores. M1 builds the split form for this model: tiles of 16, 16 segments, 192 blocks. The code for the card is FlashInfer's, unchanged.

**The kernel alone** (test 1, 15 cases from 9 to 5,000 tokens of context and three widths of the attention): mean error equal to the original's or up to 7 % smaller, largest error equal or smaller. Within the limit. The reason is that shorter sums are added up.

**Time.** Traced runs one after the other, card 0, `fast`, 2 × 2080 Ti at 260 W, NVFP4 weights, FP8 KV, drafts of 7 tokens; the same number of steps in both. A trace is not a benchmark, the difference counts:

| | Original | M1 |
|---|---:|---:|
| Draft attention, per call | 499 µs | 136 µs |
| Decode step at 4K | 28.8 ms | 27.2 ms |
| Decode step at 32K | 29.5 ms | 27.8 ms |
| Decode, 2,048 tokens after a short prompt | 27.7 ms | 26.8 ms |
| First token at 4K and 32K | 2.56 s, 22.3 s | 2.56 s, 22.3 s |

So M1 makes the decode 1.06 times as fast at 4K and 32K. It saves 1.6 to 1.7 ms per step; section 1.6 allowed 2.0 ms at most. With a short context there is less to split and less to gain.

**GSM8K** (test 3), 1,319 questions in `fast`, against the original's kernels:

| | Original | M1 |
|---|---:|---:|
| Right answers | 1,277 (96.82 %) | 1,278 (96.89 %) |
| Accepted drafts per step, of 7 | 4.242 | 4.243 |
| Time per step, short contexts | 27.05 ms | 26.81 ms |

1,307 of 1,319 answers are the same token by token. One question changes sides, in favor of M1. The others differ because another number of accepted drafts gives the text model steps of another size, which it rounds differently. Test 2 does not apply: M1 changes the drafts, not the probabilities of the text model.

**Result:** M1 keeps all limits that apply to it and makes the decode faster. It stays behind `--new-kernels draft-attention` until the acceptance of this phase.
