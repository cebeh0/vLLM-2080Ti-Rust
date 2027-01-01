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

Qwen4 does not repeat itself in the three long texts: above 2,048 tokens the original's choice of attention blocks is not repeatable (deviation A6). All shorter texts repeat bit for bit. Since 2027-01-01 the longer ones do too ([FINDINGS-V039](FINDINGS-V039.md) §2).

**Limits,** set on 2026-12-29 before a new kernel was judged by them. On the 30 texts, against the original's kernels in the same mode and shape:

- *Apart* at most 0.075 for Qwen4 and 0.035 for Muse Glimmer. That is the largest distance between two valid variants plus a tenth.
- *Worse* plus two standard errors at most 0.003 nats per token, which is 0.3 % in perplexity. Every pair above keeps this in both directions.

**Cross-check, does the test notice a real loss?** The same weights with an NVFP4 KV cache, 4 bit instead of 8: 0.0936 apart, 95.0 % the same likeliest token, −0.0010 ± 0.0012 worse. The distance is over its limit, the mean is not. So the distance is the sharper of the two; the mean finds only a loss that all texts share.

### 2.3 GSM8K

`gsm8k.py` puts the 1,319 test questions to a server, one at a time and greedy, with as little thinking as the model allows.

**Limit,** as planned: at most 1.0 percentage point worse, and no significant difference in the paired comparison (McNemar's exact test, p < 0.05).

With the original's kernels in `fast`: Qwen4 solves 1,275 (96.66 %), Muse Glimmer 1,277 (96.82 %).

**How far apart two valid runs are:** Qwen4 in `safe`, also with the original's kernels, solves 1,267 (96.06 %). In the paired comparison 19 questions are right only in `fast` and 11 only in `safe`, p = 0.20; 294 of 1,319 answers are the same letter by letter. So a difference of this size says nothing about a kernel.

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

**Result:** M1 keeps all limits that apply to it and makes the decode faster. It stayed behind `--new-kernels draft-attention` until the acceptance of this phase (section 12).

## 5. K1 to K6: the decode of Qwen4

The kernels are in `rust/kernels/qwen4.cu`, 15 in one file of 386 KB. `rust/kernels/build.sh` builds them with nvcc of the reference image; the server loads them from the directory `own` next to that of the Triton kernels. They serve steps of 1 to 16 rows, which are one token, one with seven drafts and two of those; section 11 extends them to 32. Longer steps, a KV cache in another format and every size the kernels are not made for take the original's kernels as before.

### 5.1 What they do

| | Switch | In place of |
|---|---|---|
| K1 | `expert-block` | the shared expert with its gate: 6 kernels in 2; the routing with its softmax and the choice of the experts: up to 5 in the same 2 |
| K2 | `hyper-connection` | the mix of a hyperconnection and the injection before it: up to 6 kernels in 2 |
| K3 | `gated-delta-net` | everything before and after the recurrence: 14 kernels in 2 |
| K4 | `sparse-attention` | the attention to the chosen tokens: 2 kernels in 2, with the cards' matrix instruction |
| K5 | `sparse-attention` | norms, rotation, FP8 cache and index ring between the projection and the choice: 17 kernels in 1 |

They share three ideas:

- **Read every weight once.** With few rows the memory is the limit, not the computation. A block takes 32 inputs of all rows at a time and adds up in FP32.
- **Keep in FP32 what stays inside a kernel.** The original rounds to FP16 between its kernels.
- **Cut the work so that all 68 processors have some.** K4 cuts a row's list of up to 2,051 tokens into 17 parts, 136 blocks for 8 rows; a second kernel joins the parts.

### 5.2 The kernels alone (test 1)

Recorded hidden states and pages of Qwen4, 1, 8 and 16 rows, three layers each; mean error, the range over all cases:

| | Original | New |
|---|---:|---:|
| K1: shared expert with its gate | 4.8–7.9 × 10⁻⁴ | 2.5–3.8 × 10⁻⁴ |
| K1: weights of the chosen experts | 3–7 × 10⁻⁴ | 5 × 10⁻⁷ |
| K2: mix | 2.6–4.0 × 10⁻⁴ | 2.2–2.8 × 10⁻⁴ |
| K2: mix of the sum with the block before | 3.3–3.9 × 10⁻⁴ | 2.2–3.0 × 10⁻⁴ |
| K3: output | 3.9–7.4 × 10⁻⁴ | 3.6–6.3 × 10⁻⁴ |
| K3: state of the recurrence | 2.2–3.1 × 10⁻⁴ | 1.6–2.4 × 10⁻⁴ |
| K4: attention | 2.8–3.3 × 10⁻⁴ | 2.0–2.1 × 10⁻⁴ |
| K5: queries | 2.2–2.4 × 10⁻⁴ | 2.1 × 10⁻⁴ |
| K5: queries of the index | 2.5–2.8 × 10⁻⁴ | 2.1 × 10⁻⁴ |
| K5: compressed keys of the index | 2.9–3.6 × 10⁻⁴ | 2.0–2.2 × 10⁻⁴ |

- All cases keep both limits. The routing chooses the same experts in every row.
- K5 writes the values into the FP8 cache bit for bit as the original does; its keys have the original's error, which is that of FP8 itself. No other byte of the pages changes.
- **The test found three real defects first,** all in K2 and K3: places where a sum lost digits before it was complete. The kernels were changed, the limits were not.

### 5.3 Settings

The number of warps per block, chosen by the time of 200 calls on a free card, median in µs:

| 8 rows (16 rows) | 2 warps | 4 warps | 8 warps |
|---|---:|---:|---:|
| K1, products in | 6.5 (9.1) | **5.9 (7.9)** | 5.7 (8.5) |
| K2, down | 11.9 (15.3) | 12.6 (13.4) | **11.9 (13.7)** |
| K3, before the recurrence | **52.7 (56.1)** | 53.9 (60.8) | 59.0 (75.0) |
| K3, after it | 28.8 (49.6) | **25.3 (34.7)** | 26.0 (39.6) |
| K4, attention and joining | 35.2 | 27.3 | **23.1 (40.5)** |

K1's product out runs with 1 warp (5.0 µs), K2's way up with 4 (13.8 µs). For K4 the original takes 176 µs in the same test with 8 rows, 353 µs with 16 and 38 µs with one.

### 5.4 Not worth a kernel: K6

K6 was the matrix product of the trial for the large products of GDN and QSA. The part of GDN is in K3 now. What is left is the projection into the attention of QSA, which reads its weights at 92 % of what the memory gives already, and the one out of it, which could only be joined with the last kernel of K4. That would save about 0.07 ms per step, 0.4 %. So K6 is not built.

### 5.5 All of them together

**Time.** Traced runs on 2 × 2080 Ti at 260 W, `fast`, NVFP4 weights, FP8 KV, drafts of 7 tokens, one request. A trace is not a benchmark, the ratio counts:

| | Original | K1 to K3 | K1 to K5 | |
|---|---:|---:|---:|---:|
| Kernels per decode step | 2,240 | 1,226 | 1,056 | |
| Decode step at 4K | 19.42 ms | 17.03 ms | 15.37 ms | 1.26 × |
| Decode step at 32K | 20.18 ms | 17.71 ms | 16.12 ms | 1.25 × |
| Decode step, 2,048 tokens after a short prompt | 18.8 ms | – | 15.1 ms | 1.24 × |
| First token at 4K | 615–617 ms | 618–624 ms | 624–625 ms | |
| First token at 32K | 5.71–5.72 s | 5.78–5.81 s | 5.80–5.82 s | |
| Card 0 under load, median | 59 °C, 1,860 MHz | 68 °C, 1,830 MHz | 71 °C, 1,815 MHz | |

- **The target of 1.15 × is met in the trace.** The new kernels save 4.1 ms per step, of the 5.9 ms that section 1.6 gave as the limit.
- K4 takes 20 µs per layer instead of 130. K5 takes 4.3 µs; the 21 small kernels of a QSA layer, 17 of which it replaces, took 57 µs together.
- **The later first token is the card's temperature, not the kernels.** A prompt runs the same kernels, 2,729 per chunk in all three runs. The five that compute most are 1.9 to 2.3 % slower, like the clock (2.4 %); those that wait for the memory take the same time to 0.1 %. The runs were made one after the other, the last one after an hour of load. The measurement for the acceptance has to take turns.

**Probabilities** (test 2), 30 texts against the original's kernels in the same mode and shape:

| | Limit | K1 to K3 | K1 to K5 |
|---|---:|---:|---:|
| Apart | 0.075 | 0.0645 | 0.0650 |
| Worse, plus two standard errors | 0.003 | −0.0003 + 0.0017 | −0.0013 + 0.0020 |
| Same likeliest token | – | 96.7 % | 96.5 % |

**GSM8K** (test 3), 1,319 questions in `fast`, against the original's kernels:

| | Original | K1 to K5 |
|---|---:|---:|
| Right answers | 1,275 (96.66 %) | 1,275 (96.66 %) |
| Right only here | 8 | 8 |
| McNemar's p | | 1.0 |

492 of the answers are the same token by token.

**Result:** K1 to K5 keep the limits of all three tests and make the decode faster. They stayed behind `--new-kernels` until the acceptance of this phase (section 12).

## 6. M2 and M3: a decoder layer of Muse Glimmer

M2 (the NVFP4 product) and M3 (the small kernels around it) became one set of kernels in `rust/kernels/muse.cu`, ten in one file of 376 KB. The switch is `decoder-layer`. They serve steps of 1 to 16 rows, as those of Qwen4 do.

### 6.1 What they do

A layer takes six kernels around the attention itself, where the original has up to 18:

| Kernel | Does |
|---|---|
| `attention_in` | q, k, v and the gate in one product; norm of the heads, factor and rotation; keys and values into the FP8 cache; sigmoid of the gate |
| `attention_out` | gate times attention, and the output product |
| `norms`, twice | norm behind attention or MLP, sum with the hidden states, norm in front of the next product |
| `mlp_in` | gate and up, with their activation |
| `mlp_out` | down |

- **Codes are used as they are.** A 4-bit code (E2M1) becomes FP16 with two bit operations, its FP8 scale with one multiplication; the product of both is exact in FP16. The sums are in FP32, the matrix instruction does the rest.
- **Rows come sorted.** Every kernel writes its result in the order in which the next one reads it. So no kernel turns rows around.
- **Two blocks finish a result together** where it needs both, as gate and up do. The one that comes last computes it, a counter on the card tells which. Nothing waits.
- The weights are those of Humming's packing, so nothing is loaded twice. A weight with a negative scale, which no known checkpoint has, is refused at the start.

### 6.2 The kernels alone (test 1)

Recorded hidden states of layers 1, 26 and 51 (the last without rotation), 1, 8 and 16 rows; mean error, the range over all nine cases:

| Result | Original | New |
|---|---:|---:|
| Sum with the hidden states | 1.06 to 2.04e-4 | 0.97 to 1.90e-4 |
| Norm of the sum | 2.11 to 3.17e-4 | 1.53 to 2.28e-4 |
| Norm in front of the first layer | 1.35 to 2.05e-4 | 1.35 to 2.05e-4 |
| Queries | 3.95 to 5.96e-4 | 1.72 to 2.62e-4 |
| Keys | 2.13 to 2.64e-2 | 2.13 to 2.64e-2 |
| Values | 2.58 to 3.20e-2 | 2.58 to 3.20e-2 |
| Gate | 2.81 to 4.35e-4 | 2.03 to 2.10e-4 |
| Attention, output | 4.08 to 6.68e-4 | 2.87 to 4.43e-4 |
| MLP, gate × up | 3.46 to 6.31e-4 | 1.28 to 2.36e-4 |
| MLP, output | 2.48 to 3.30e-4 | 2.01 to 2.33e-4 |

All cases keep both limits. Keys and values have the original's error, which is that of FP8 itself.

### 6.3 Settings and time

200 calls per setting on a free card, median in µs with 8 rows, in brackets with 16. "Memory" is reading the weights once at 531 GB/s:

| Kernel | 2 warps | 4 warps | 8 warps | 16 warps | Memory | Original, 8 rows |
|---|---:|---:|---:|---:|---:|---:|
| `attention_in` | 63.8 (69.5) | 48.6 (53.8) | **43.2 (54.5)** | 43.5 | 30.7 | 74.9 in 10 kernels |
| `attention_out` | 26.4 (31.7) | **20.1 (24.9)** | 19.7 (29.4) | 23.3 | 14.4 | 24.4 in 2 |
| `mlp_in` | **150.1 (160.1)** | 150.1 (180.7) | 154.0 (185.9) | 159.5 | 140.8 | 163.0 in 2 |
| `mlp_out` | 110.8 (132.8) | 75.2 (78.8) | **73.8 (80.9)** | 77.6 | 70.4 | 81 in 1 |
| `norms`, both | | | | | | 24.4 in 4 |

`norms` runs with 32 warps, one block per row, 5.5 µs per call. The kernels of a layer take 298 µs together instead of 368. The MLP is at 94 to 95 % of what the memory gives, so nothing is left there with these weights.

### 6.4 M1, M2 and M3 together

Traced runs as in section 5.5, with the profile of section 1 for Muse Glimmer:

| Time per decode step | Original | M1 | M1 to M3 | |
|---|---:|---:|---:|---:|
| At 4K | 28.8 ms | 27.1 ms | 23.3 ms | 1.24 × |
| At 32K | 29.6 ms | 27.9 ms | 24.1 ms | 1.23 × |
| 2,048 tokens after a short prompt | 27.8 ms | 26.9 ms | 23.1 ms | 1.21 × |
| Image, 448 × 224 | 27.1 ms | 26.7 ms | 22.8 ms | 1.19 × |

- All three runs take the same number of steps for the same prompt. The first token comes at the same time: 2.54 to 2.56 s at 4K, 22.1 to 22.4 s at 32K, 87 to 88 ms after a short prompt.
- The 1.15 × that section 1.6 proposed for the decode of Muse Glimmer is met in the trace.
- With these kernels the layers of a step do not use Humming's any more. Sums in FP16 (section 7) then change the prompts and the draft model only.

### 6.5 Probabilities (test 2)

30 texts, against the original's kernels in the same mode and shape:

| | Limit | M2 and M3 |
|---|---:|---:|
| Apart | 0.035 | 0.0281 |
| Worse, plus two standard errors | 0.003 | −0.0007 + 0.0009 |
| Same likeliest token | – | 98.5 % |

That is closer to the original than its own variants are to each other (0.031 to 0.032 in section 2.2).

### 6.6 GSM8K (test 3)

1,319 questions in `fast`, against the original's kernels:

| | Original | M1 to M3 |
|---|---:|---:|
| Right answers | 1,277 (96.82 %) | 1,280 (97.04 %) |
| Right only here | 3 | 6 |
| McNemar's p | | 0.51 |
| Accepted drafts per step, of 7 | 4.242 | 4.266 |

808 of the answers are the same token by token.

**Result:** M1 to M3 keep the limits of all three tests and make the decode faster. They stayed behind `--new-kernels` until the acceptance of this phase (section 12).

## 7. Muse Glimmer with sums in FP16

Building block 4, the trial of the plan's proposal 6. It needs no new code: Humming, whose kernels compute the NVFP4 products of the original, has a switch for sums in FP16, `VLLM_HUMMING_USE_F16_ACCUM`. It is off in every recipe of the original. The set of kernels that the port generates with it is bitwise that of the original with its own switch, all 78 of them, if both use the ordered headers of FINDINGS-MUSE.md, section 3 (section 12.2). Everything else is as before; M1 is off.

**Time,** traced runs, no benchmark, one request, `fast`, NVFP4 weights, FP8 KV, drafts of 7 tokens:

| | Sums in FP32 | Sums in FP16 | |
|---|---:|---:|---:|
| First token at 4K | 2.56 s | 1.84 s | 0.72 |
| First token at 32K | 22.2–22.4 s | 16.3–16.4 s | 0.73 |
| First token after a short prompt | 87–88 ms | 64–65 ms | 0.74 |
| First token after an image, 448 × 224 | 352–359 ms | 270 ms | 0.77 |
| Decode at 4K | 259 tokens/s | 267 tokens/s | 1.03 |
| Decode at 32K | 266 tokens/s | 271 tokens/s | 1.02 |

So this is the one change here that makes the prefill faster. The target for the first token after an image, 0.8 of the original's time, is met in the trace.

**Quality.** Test 1 does not apply, because the kernels are the original's with another setting. Test 2 ran in both shapes, each against sums in FP32 in the same shape:

| | Limit | Decode steps | Prompt |
|---|---:|---:|---:|
| Test 2: apart | 0.035 | 0.0343 | **0.0366** |
| Test 2: worse, plus two standard errors | 0.003 | −0.0007 + 0.0011 | +0.0007 + 0.0011 |
| Test 2: same likeliest token | – | 98.1 % | 98.1 % |

| | Limit | Sums in FP32 | Sums in FP16 |
|---|---:|---:|---:|
| Test 3: right answers of 1,319 | ≥ 95.82 % | 1,277 (96.82 %) | 1,280 (97.04 %) |
| Test 3: McNemar's p | ≥ 0.05 | | 0.55 |

- **On prompts the distance is over the limit,** by 0.0016. So sums in FP16 do not pass test 2. The limit stays: it was fixed before, and the prompts are where this setting has its effect.
- **No loss shows.** The mean of test 2 stays within its limit in both shapes. In GSM8K 7 questions are right only with sums in FP16 and 4 only with sums in FP32. The probabilities move a little farther from the original's than those of its own variants do (0.031 to 0.032), in no direction.

**With M1 to M3** the decode steps no longer use these sums, except for the draft model. The gains add up: first token 0.72 to 0.73 of the original's time, after an image 266 to 270 instead of 352 ms (0.76 to 0.77), a decode step at 4K 23.3 instead of 28.8 ms.

**Decision,** by the user on 2026-12-30: an option, off by default (section 12.2).

## 8. Under compute-sanitizer

NVIDIA's compute-sanitizer 13.0.85 watched the tests of sections 5.2 and 6.2 while all 25 new kernels ran:

| Tool | Looks for | Qwen4, 15 kernels | Muse Glimmer, 10 kernels |
|---|---|---:|---:|
| memcheck | reads and writes outside of the buffers | 0 | 0 |
| racecheck | two threads at the same shared memory without order | 0 | 0 |
| synccheck | wrong use of barriers | 0 | 0 |

- **The test of the test:** a copy of `attention_out` that writes 64 numbers behind its place was reported at once, with the block and the thread.
- PyTorch's cache of the cards' memory was off, so every buffer is an allocation of its own and a step over its end is seen.
- The tool also lists calls to the driver that fail. The port reads the sizes of a kernel's parameters by asking until the driver says no; those calls are expected and left out.

## 9. In the product

`build.sh` of the runtime image builds the kernels and packs them into every route, so the one-line setup has them, too. The launcher hands `NEW_KERNELS` on to the server ([LAUNCHER.md](LAUNCHER.md)). All runs of this section went through launcher and image on 2026-12-29, with drafts; the image has all 7 routes, and `check.py` found each of its 112,385 files as it should be.

**All routes** in `fast`, the first 200 questions of GSM8K, with as many at a time as the route allows:

| Route | At a time | Right, original's kernels | Right, new kernels | Only one side right |
|---|---:|---:|---:|---:|
| 2×524K | 2 | 196 | 197 | 1 / 2 |
| 3×300K | 3 | 197 | 196 | 1 / 0 |
| 4×262K | 4 | 197 | 196 | 2 / 1 |
| INT4 | 1 | 197 | 195 | 2 / 0 |
| NVFP4-KV | 1 | 196 | 196 | 1 / 1 |
| **Together** | | **983** | **980** | **7 / 4** |

McNemar's test gives p = 0.55 for all of them together. The two large routes have their full test in sections 5 and 6.

**All modes** with the new kernels, the same 200 questions: Qwen4 1×1M in `safe`, `normal` and `aggressive` 196 each, Muse Glimmer 196 each.

**The same request again.** 50 prompts from a few to 256,000 tokens, asked in two starts of the server, tokens and top-20 log probabilities compared:

| | The same bit for bit |
|---|---|
| Muse Glimmer | all 50 |
| Qwen4, up to 2,048 tokens | all 32 |
| Qwen4, above | none of 18 |

Above 2,048 tokens Qwen4 does not repeat itself with the original's kernels either: `persistent_topk`, which chooses the blocks to attend to, returns them in another order each time (deviation A6). It stays the original's. Since 2027-01-01 a second kernel of the original puts its choice into one order ([FINDINGS-V039](FINDINGS-V039.md) §2).

**A long run** per model (`run_soak.sh`), the same 84 requests again and again:

| | Rounds | Requests | Answers that change after the first round | Card memory at the end | Open files |
|---|---:|---:|---|---:|---:|
| Muse Glimmer, new kernels | 5 in 24 min | 420 | none | 21,286 MiB, since round 2 | 151 throughout |
| Qwen4, new kernels | 11 in 20 min | 924 | the 15 prompts above 2,048 tokens | 20,920 MiB, since round 3 | 163 throughout |
| Qwen4, original's kernels | 3 in 6 min | 252 | the same 15 | 20,900 MiB | 164 throughout |

Every other answer of Qwen4 stays the same bit for bit. The third row is the counter-check: the original's kernels change the same prompts, so the new ones are not the cause. In both models the first round differs in one or two chats with images as well, which FINDINGS-MUSE.md, section 18, explains with the cache of image embeddings.

## 10. Speed at 260 W, and the acceptance

Measured in the night to 2026-12-30 with `run_bench.sh`: 68 runs, those of the port through launcher and image (`rustport:0.1.0` of 2026-12-29), all with drafts. The two large routes ran in four rounds in `fast`, each with the original, the port with the original's kernels and the port with the new ones, in changing order. The other routes, and the other modes of the two large ones, ran in two rounds, new against original kernels. The table of n-grams of Qwen4 was in RAM on every side. All numbers are medians. None of the runs has a failed request.

### 10.1 Against the original

`fast`, tokens per second of the launcher's benchmark:

| | Original | Port, original's kernels | Port, new kernels | New kernels against the original |
|---|---:|---:|---:|---:|
| Qwen4 1×1M, decode 4K | 423.3 | 420.8 | 529.2 | **1.250** |
| Qwen4 1×1M, decode 32K | 411.9 | 409.9 | 511.6 | **1.242** |
| Qwen4 1×1M, prefill 4K | 6,182 | 6,260 | 6,273 | 1.015 |
| Qwen4 1×1M, prefill 32K | 5,640 | 5,688 | 5,671 | 1.005 |
| Muse Glimmer, decode 4K | 254.7 | 265.3 | 320.9 | **1.260** |
| Muse Glimmer, decode 32K | 262.7 | 273.1 | 331.8 | **1.263** |
| Muse Glimmer, prefill 4K | 1,602 | 1,597 | 1,595 | 0.996 |
| Muse Glimmer, prefill 32K | 1,497 | 1,492 | 1,491 | 0.996 |

The first token after an image takes Qwen4 83 instead of 122 ms (0.68) and Muse Glimmer 344 instead of 368 ms (0.94), nearly the same with either set of kernels.

### 10.2 All routes and modes

New kernels divided by the original's, both in the port:

| Route | Mode | Prefill 4K | Prefill 32K | Decode 4K | Decode 32K | Server CPU per token | KV cache |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen4 1×1M | `fast` | 1.002 | 0.997 | 1.258 | 1.248 | 0.79 | 1.002 |
| Qwen4 1×1M | `aggressive` | 1.004 | 1.001 | 1.253 | 1.242 | 0.82 | 1.006 |
| Qwen4 1×1M | `normal` | 1.001 | 1.000 | 1.161 | 1.159 | 0.97 | 1.004 |
| Qwen4 1×1M | `safe` | 1.007 | 1.003 | 1.535 | 1.487 | 0.50 | 1.000 |
| Qwen4 2×524K | `fast` | 1.006 | 1.002 | 1.262 | 1.252 | 0.76 | 1.002 |
| Qwen4 3×300K | `fast` | 1.003 | 1.000 | 1.261 | 1.265 | 0.81 | 1.000 |
| Qwen4 4×262K | `fast` | 1.015 | 0.999 | 1.260 | 1.265 | 0.80 | 1.002 |
| Qwen4 INT4 | `fast` | 0.992 | 1.001 | 1.189 | 1.186 | 0.88 | 1.000 |
| Qwen4 NVFP4-KV | `fast` | 1.006 | 1.001 | 1.132 | 1.129 | 0.83 | 1.000 |
| Muse Glimmer | `fast` | 0.999 | 1.000 | 1.210 | 1.215 | 0.85 | 1.000 |
| Muse Glimmer | `aggressive` | 1.004 | 1.001 | 1.212 | 1.216 | 0.86 | 1.000 |
| Muse Glimmer | `normal` | 0.999 | 1.001 | 1.211 | 1.217 | 0.84 | 1.000 |
| Muse Glimmer | `safe` | 1.005 | 1.001 | 1.210 | 1.214 | 0.51 | 1.000 |

- **The prefill does not change,** because its chunks have more than 16 rows and run on the original's kernels. The 0.992 of INT4 is the spread of two rounds: the single loads of the same runs, six per side, read 6,619 tokens per second with either set.
- **`safe` gains the most with Qwen4.** There the CPU starts every kernel on its own, and a new kernel takes the place of several.
- **With the new kernels `safe` is faster than `normal`** for Qwen4: 516 against 484 tokens per second at 4K. Before it was the other way round, 336 against 417. The reason was not looked for.
- **The time to start** varies from 27 to 94 seconds with what the page cache still holds of the checkpoint, on both sides. The kernels make no difference that could be told from that.

**Several requests at a time,** output of all together in tokens per second:

| Route | At a time | Prompts of 4,096, original's / new | | Short chats, original's / new | |
|---|---:|---:|---:|---:|---:|
| 2×524K | 2 | 152.6 / 159.7 | 1.05 | 280.5 / 326.2 | **1.16** |
| 3×300K | 3 | 155.1 / 155.5 | 1.00 | 345.7 / 349.9 | 1.01 |
| 4×262K | 4 | 150.7 / 151.3 | 1.00 | 395.5 / 405.1 | 1.02 |

A decode step has 8 rows per request, and these kernels take up to 16. So with three or four requests in one step nothing is gained. Section 11 extends them to 32 rows.

### 10.3 Against the acceptance criteria

| Criterion of PLAN-KERNELS.md, section 6 | Result |
|---|---|
| Clippy, fmt and tests green, no stubs | met |
| Original's kernels selected: parity bitwise as before | met, all replay tests of both models |
| New kernels selected: the three tests within their limits | met, sections 5 and 6 |
| The same request gives the same answer again, as before | met, section 9. Qwen4 above 2,048 tokens does not, as before; since 2027-01-01 it does |
| Qwen4 1×1M `fast`, decode at least 1.15 × the port's before | met: 1.258 at 4K, 1.248 at 32K |
| Muse Glimmer, first token after an image at most 0.8 of the original's time | **not met: 0.94.** The user accepted "not slower than the original" for the time being on 2026-12-29. Sums in FP16 reach it, 0.72 in the benchmark (section 13), but miss one limit of test 2 (section 7) |
| No shipped route slower in any mode | met, see 10.2 |
| KV cache not smaller | met |
| Every new kernel once under compute-sanitizer without a finding | met, section 8 |

For the decode of Muse Glimmer the plan had set no number until its trace was made; 1.15 was then named as the target, and 1.21 is reached.

## 11. Three and four requests at a time

K1 to K5 served steps of up to 16 rows, which is two requests with their drafts (section 10.2). The user approved the extension to four requests on 2026-12-29. The kernels of K1 to K3 now exist for 24 and 32 rows as well, 12 more in `qwen4.cu` (27 in one file of 954 KB); K4 and K5 work row by row and needed no change. Muse Glimmer has one request and stays at 16.

### 11.1 The kernels alone (test 1)

Mean error in steps of 24 and 32 rows, the range over all cases:

| | Original | New |
|---|---:|---:|
| K1: shared expert with its gate | 5.2–6.5 × 10⁻⁴ | 2.8–3.0 × 10⁻⁴ |
| K1: weights of the chosen experts | 3–6 × 10⁻⁴ | 3–7 × 10⁻⁷ |
| K2: mix | 2.8–3.9 × 10⁻⁴ | 2.1–2.4 × 10⁻⁴ |
| K2: mix of the sum with the block before | 3.6–3.9 × 10⁻⁴ | 2.1–2.3 × 10⁻⁴ |
| K3: output | 4.1–7.9 × 10⁻⁴ | 3.7–6.1 × 10⁻⁴ |
| K3: state of the recurrence | 3.1–3.6 × 10⁻⁴ | 2.0–2.5 × 10⁻⁴ |
| K4: attention | 2.8–2.9 × 10⁻⁴ | 2.0–2.1 × 10⁻⁴ |
| K5: queries | 2.3–2.4 × 10⁻⁴ | 2.1 × 10⁻⁴ |
| K5: queries of the index | 2.6–2.7 × 10⁻⁴ | 2.0–2.1 × 10⁻⁴ |
| K5: compressed keys of the index | 3.0–3.4 × 10⁻⁴ | 2.0–2.3 × 10⁻⁴ |

- **All cases keep both limits,** but one did not at first: in the mix of layer 1 with 32 rows, one value out of 65,536 was 1.41 times as far off as the original's worst, where 1.25 is allowed. The original makes the very same error at that place when it computes the same rows in a step of 8 instead of 32. Both kernels round the values between their two products to FP16, and there it matters.
- **The kernel was changed, not the limit.** For 24 and 32 rows the way up now takes these values as two FP16 numbers each, the value and what its rounding left out. The largest error fell to 0.78 of the original's, the mean one from 0.69 to 0.62. This costs 2 µs per mix.
- compute-sanitizer: 0 findings in memcheck, racecheck and synccheck with all variants.

### 11.2 Time

200 calls on a free card, in µs:

| | Original, 24 / 32 rows | New, 24 / 32 rows |
|---|---:|---:|
| K1: shared expert, gate and choice of the experts | 115.8 / 115.3 | 24.4 / 24.5 |
| K2: a hyperconnection | 101.4 / 101.1 | 40.9 / 52.4 |
| K3: a gated delta net with its recurrence | 268.5 / 268.7 | at most 180 / 227 |

The numbers of warps that are the fastest for 8 and 16 rows (section 5.3) are so for 24 and 32, too.

**A whole decode step,** from traced runs of the two routes in `fast` with drafts at 260 W, the median from the start of one step to that of the next. A trace is not a benchmark, the ratio counts:

| Requests in the step | Rows | Original's kernels | New kernels | |
|---|---:|---:|---:|---:|
| 1 | 8 | 19.3 ms | 15.0 ms | 1.29 × |
| 2 | 16 | 20.9 ms | 18.0 ms | 1.16 × |
| 3 | 24 | 25.4 ms | 22.6 ms | **1.13 ×** |
| 4 | 32 | 30.0 ms | 26.5 ms | **1.13 ×** |

Before this extension the last two rows had no gain. The benchmark is in section 13.

### 11.3 Probabilities (test 2)

`rustport-score` reads several texts at a time with `--at-once`. With the 30 texts of section 2.2, against the original's kernels on the same route in `fast`:

| | Limit | Three at a time | Four at a time |
|---|---:|---:|---:|
| Apart | 0.075 | 0.0633 | 0.0637 |
| Worse, plus two standard errors | 0.003 | −0.0002 + 0.0018 = 0.0016 | +0.0014 + 0.0018 = **0.0032** |
| Same likeliest token | – | 96.6 % | 96.6 % |

**With four at a time the second limit is missed by 0.0002.** With a standard error of 0.0009, though, two kernels that are equally good miss it in about one of eleven comparisons. 30 texts are too few to decide this. So a second set was made, `score_texts.py --second`: 116 texts of the same kinds with 111,872 tokens, from all files of the original that the first set does not touch. Its make, the unchanged limits and the comparisons to run were fixed before any of its results; and it was put to the kernels for one and two requests as well, which had passed before:

| Second set, 116 texts | Limit | One | Two | Three | Four |
|---|---:|---:|---:|---:|---:|
| Apart | 0.075 | 0.0593 | 0.0595 | 0.0598 | 0.0592 |
| Worse, nats per token | – | +0.0003 | +0.0003 | 0.0000 | +0.0007 |
| Worse, plus two standard errors | 0.003 | 0.0012 | 0.0011 | 0.0011 | 0.0016 |
| Same likeliest token | – | 96.9 % | 96.9 % | 96.7 % | 96.8 % |

- **All four keep both limits,** with half the standard error.
- With four at a time both sets lean the same way, together +0.0009 ± 0.0004. If that is more than chance, it is 0.09 % in perplexity. For comparison, the original's kernels with four texts at a time and with one differ by 0.0006 ± 0.0005 on the second set and are 0.0614 apart.
- The file's SHA-256: `de32981762446c112553fdf6916e61566e64f5b158dce741fdd6567333d8cbf9`.

### 11.4 GSM8K (test 3)

All 1,319 questions, `fast` with drafts:

| | Original's kernels | New kernels | Only one side right | McNemar's p |
|---|---:|---:|---:|---:|
| 3×300K, three at a time | 1,273 (96.51 %) | 1,275 (96.66 %) | 11 / 13 | 0.84 |
| 4×262K, four at a time | 1,274 (96.59 %) | 1,274 (96.59 %) | 8 / 8 | 1.00 |

Both keep the limits: at most 1.0 percentage point worse, p at least 0.05.

The runtime image has these kernels since 2026-12-30 (section 12.3).

## 12. Acceptance, and the new defaults

**The user accepted the phase on 2026-12-30,** with both recommendations: the new kernels become the default, sums in FP16 an option for Muse Glimmer.

### 12.1 The new kernels are the default

- `rustport-server` uses all kernels of the port unless `--new-kernels` says otherwise, on every route and in every mode. Without the directory `own` it ends at the start and says how to build it or do without.
- `NEW_KERNELS=none` in the launcher goes back to the original's kernels, whose answers are bitwise those of before. The scripts in `parity/` ask for `none` unless told otherwise, so all comparisons with the reference stay what they were.
- The launcher's summary names the kernels in use.

### 12.2 Sums in FP16 for Muse Glimmer

`FP16_SUMS=1` (`--fp16-sums`) lets the server take the Humming kernels from the directory `humming-fp16-sums` next to `humming`. The launcher refuses it for Qwen4. It works together with the new kernels, and by itself. Time and quality are those of section 7: prompts in about three quarters of the time, one limit of test 2 missed narrowly, no loss in GSM8K. The benchmark is in section 13.

**The recipe was captured again.** The run for section 7 (c54) had used the unchanged image of v0.3.8 and not the ordered one, which showed when its recipe was built from the repository: 77 of 78 kernels differed from the recorded ones. Run c55 captured them from the ordered image, and all 78 are now bitwise those of the original. The tests of section 7 stay valid: their kernels had been *built* in the ordered image already, and all 78 are the same byte by byte as those of c55, only under other names.

### 12.3 The image, and the last check

`rustport:0.1.0` was built again on 2026-12-30 with this code: all 7 routes, the kernels for up to 32 rows, and `humming-fp16-sums` for Muse Glimmer. `check.py` found each of its 112,543 files as it should be.

**Started as a user does,** with launcher and image, naming only model, draft model and profile:

| | Kernels in the summary | Start and answer |
|---|---|---|
| Qwen4 1×1M | all | right |
| the same with `NEW_KERNELS=none` | none | right |
| Muse Glimmer | all, sums in FP16: 0 | right |
| the same with `FP16_SUMS=1`, in `fast` and in `safe` | all, sums in FP16: 1 | right |

**Compared,** through launcher and image in `fast` with drafts:

| | Result |
|---|---|
| Qwen4 1×1M with `none` against the original's recording, 32 prompts up to 2,048 tokens | 8,532 of 8,532 tokens the same, bitwise, drafts too |
| Muse Glimmer with `none` against the ordered original's recording, 50 prompts up to 256,155 tokens | 13,248 of 13,248 tokens the same, bitwise, drafts too |
| Muse Glimmer with the new kernels and sums in FP16, two starts against each other, the same 50 prompts and 27 requests with images | all the same bit for bit |
| Qwen4 3×300K with the new kernels, three at a time, the first 200 questions of GSM8K | 198 right |

**All tests** with this code: 586 passed, none failed or left out (`vllm-model` 114, `vllm-runner` 121, `vllm-sys` 93, `vllm-server` and `vllm-launcher` 90, the other four crates 168). The replay tests against the original's recordings run with the original's kernels. Clippy and fmt are clean.

## 13. Measured again: three and four requests, and sums in FP16

What sections 7 and 11 knew from traces only, measured on 2026-12-30 with `run_bench.sh` at 260 W: 56 runs, four rounds in changing order, those of the port through launcher and image (`rustport:0.1.0` of that day), all in `fast` with drafts, the table of n-grams of Qwen4 in RAM. Medians, no failed request. The two profiles with NVFP4 KV cache were part of it, their numbers are in [FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §7.

With DFlash2 the KV cache for four requests of full length does not fit, so 4×262K ran with `--allow-tight-kv`, which only the server has. The original does not start there.

**Several requests at a time,** output of all together in tokens per second:

| Route | At a time | | Original | Port, original's kernels | Port, new kernels | against the original's kernels | against the original |
|---|---:|---|---:|---:|---:|---:|---:|
| 3×300K | 3 | short chats, 256 out | 326.6 | 345.4 | 401.1 | **1.16** | **1.23** |
| | | prompts of 4,096, 128 out | 154.3 | 154.9 | 159.7 | 1.03 | 1.03 |
| 4×262K | 4 | short chats, 256 out | – | 396.0 | 440.3 | **1.11** | – |
| | | prompts of 4,096, 128 out | – | 150.6 | 163.5 | 1.09 | – |

Before the extension of section 11 the same chats gave 349.9 and 405.1 with the new kernels (section 10.2). With long prompts most of the time goes into reading them, where nothing has changed.

**One request at a time,** tokens per second of the launcher's benchmark:

| Route | | Original | Port, original's kernels | Port, new kernels | New kernels against the original |
|---|---|---:|---:|---:|---:|
| 3×300K | prefill 4K / 32K | 6,210 / 5,631 | 6,223 / 5,669 | 6,250 / 5,667 | 1.006 / 1.006 |
| | decode 4K / 32K | 428.2 / 422.4 | 425.6 / 419.6 | 537.3 / 531.6 | **1.255 / 1.258** |
| 4×262K | prefill 4K / 32K | – | 6,284 / 5,675 | 6,275 / 5,672 | – |
| | decode 4K / 32K | – | 425.9 / 419.9 | 535.9 / 526.8 | – |

On 3×300K the port holds more RAM than the original in the median, 22.7 against 13.9 GiB. The original's value runs from 8.8 to 25.6 GiB there, probably because a part of its processes was in the swap area ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §7). All other targets are reached on this route.

**Muse Glimmer with sums in FP16,** new kernels in both columns of the port:

| | Original | Port | Port, sums in FP16 | FP16 against the original |
|---|---:|---:|---:|---:|
| Prefill 4K | 1,600 | 1,601 | 2,219 | **1.387** |
| Prefill 32K | 1,496 | 1,493 | 2,014 | **1.346** |
| Decode 4K | 254.9 | 321.1 | 328.0 | 1.287 |
| Decode 32K | 262.7 | 331.9 | 334.4 | 1.273 |
| First token, prompt of 128 tokens | 92 ms | 88 ms | 64 ms | 0.70 |
| First token, prompt of 4,096 tokens | 2,544 ms | 2,540 ms | 1,837 ms | 0.72 |
| First token after an image of 448 × 224 | 369 ms | 344 ms | 264 ms | **0.72** |

- **With sums in FP16 the first token after an image keeps the target of 0.8** that is missed without them (section 10.3). They stay an option for the reason in section 7: one limit of test 2.
- The cards run slower with them, at 1,676 instead of 1,785 MHz, because at 260 W the power is what holds them back. It is still the faster way.
