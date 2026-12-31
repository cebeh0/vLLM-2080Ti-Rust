<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on the profiles with NVFP4 KV cache for 2 × 22 GB

weicj's v0.3.8 brought two profiles of Qwen4-35B-A3B that keep the KV cache in NVFP4 on two cards with 22 GB, contributed by @JohnieBraaf ([weicj/vLLM-2080Ti-Definitive#302](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/302)): one request of 1 048 576 tokens (`dflash2-nvfp4kv-1x1M-text-image`, here `nvfp4kv1x`) or two of 524 288 (`dflash2-nvfp4kv-2x524K-text-image`, here `nvfp4kv2x`). The port had only the profile with NVFP4 KV for T10 cards, 1 × 208 896. As of 2026-12-30 both run in the port and are compared with v0.3.8: up to 2 048 tokens of context the answers are bitwise equal, above that they lie within the original's own spread. They read prompts as fast as the original and write their answers 1.12 times as fast (section 7).

## 1. The two releases

All other profiles of Qwen4 were compared with v0.3.5-post8 first, and with v0.3.8 since 2026-12-31 ([FINDINGS-V038](FINDINGS-V038.md)). These two only exist since v0.3.8, so that release is their reference. For this model the two differ in three things that reach the server:

- **Prefix caching with NVFP4 KV.** v0.3.5-post8 turned it off, v0.3.8 turns it on.
- **The pace of long prompts.** The launcher of v0.3.8 gives every model `--long-prefill-token-threshold 128 --prefill-schedule-interval 4`: while another request decodes, a prompt gets 128 tokens in a step, and only every fourth step. v0.3.5-post8 gave 2 560 tokens with drafts and several requests, in every step.
- **Origins of browser requests:** `[]` instead of `["*"]`.

The kernels are the same, so the recipes were captured with v0.3.5-post8 like those of the other Qwen4 routes. It got a copy of the profiles and prefix caching turned on.

## 2. What was built

- **Prefix caching with a KV pool per group** (`vllm-core`, `kv/coordinator.rs`). With NVFP4 KV the memory is divided by group and not shared: the main cache, the states of the recurrent layers, the draft model. Every group now looks for hits in its own pool. States and sliding windows are cached up to the end of the prompt only; else those of the answer would push out the one state that the next turn of a chat can go on from.
- **A spare block for the states** (`vllm-runner`, `kv_cache`). With prefix caching every pool of states gets one block more than the requests need, so that the cached state has a place. If the memory does not hold it, it is left out, as in the reference.
- **The prefill interval** (`vllm-core`, `sched`), new flag `--prefill-schedule-interval` of the server and `PREFILL_SCHEDULE_INTERVAL` of the launcher. Muse Glimmer's reference had it as well; with one request at a time it never acts, which is why the port could do without it until now.
- **The launcher** knows for every profile which release it follows, and takes that one's defaults ([LAUNCHER.md](LAUNCHER.md#the-profiles-it-accepts)).
- **Kernel recipes** of both routes under `rust/kernels-aot/routes/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2`.

## 3. Memory

Taken from the start of v0.3.8 on the test machine, per card, with `GPU_UTIL` 0.95:

| Profile | KV cache | of 6.66 to 6.67 GiB that are free |
|---|---:|---|
| `nvfp4kv1x` | 3.87 GiB | the rest stays free |
| `nvfp4kv2x` | 4.21 GiB | the rest stays free |

A block has 2 304 tokens. With FP8 KV the same million tokens take 5.64 GiB. That is why this 2 × 524K starts as it is shipped, while the one with FP8 KV starts only in `fast` and `safe`.

## 4. The same requests over HTTP

Port and v0.3.8 as shipped, in `fast` with DFlash2, the port with the original's kernels (`--new-kernels none`). The original answered twice, so that its own spread is known. The criterion is that of [FINDINGS-PHASE5](FINDINGS-PHASE5.md): up to 2 048 tokens of context tokens, log probabilities and drafts are bitwise equal, above that the port lies within the spread of the original's runs.

| Set | `nvfp4kv1x` | `nvfp4kv2x` |
|---|---|---|
| 50 prompts up to 256 100 tokens | 32/32 bitwise equal, above that 18 within the spread | 32/32 bitwise equal, above that 18 within the spread |
| the long ones again | 16 within the spread | 16 within the spread |
| 25 prompts with sampling and seed | 25/25 bitwise equal | 25/25 bitwise equal |
| 52 chats with images | 40/40 bitwise equal, above that 12 within the spread | 40/40 bitwise equal, above that 12 within the spread |
| 12 of them again | within the spread | within the spread |
| 37 chats with images, two at once | – | 37/37 bitwise equal |
| single requests: stop criteria, tools, reasoning, streams, errors | 61 and 27 with images, all equal | 61 and 27 with images, all equal |

## 5. Several requests at a time

The comparisons above send one request after the other, apart from the images in groups. A second set lets requests arrive while others run, once through the original and then, over the same arrivals, through the port's engine.

**It found a gap in the first recipe of `nvfp4kv2x`.** The port ended with "no precompiled variant" for the kernel that scores the blocks of a long prompt. Triton builds a kernel for the arguments it gets, and whether a pointer lies on a multiple of 16 bytes is one of them. The original compiles a missing variant on demand; the port has only what the recipe names, and stops.

- **Cause:** the kernels were captured with the pace of v0.3.5-post8. Its long prompts advance by 2 560 tokens beside another request, those of v0.3.8 by 128 and only every fourth step. So there are far more steps in which a prompt goes on behind the rows of a request that verifies drafts, and their number need not be a multiple of four. The capture had such a start only at multiples of four.
- **What was done:** a new phase `mixed` of the capture's workload (`rust/kernels-aot/capture/workload.py`): prompts of 1 to 9 tokens and prompts that end just behind a chunk or a KV block, each beside a long prompt that is still being read and beside a running decode, and every pair of seven sampling settings. The original ran it at the pace of v0.3.8. The recipe now comes from both captures.
- **What it added:** 11 variants, each byte-identical with the original's when rebuilt. Three are for a prompt that goes on at any row (the block scores, and the convolution of the N-gram layer with its write-back), four for a request with `top_k` beside one without, one for a temperature without `top_k` and `top_p`, and three belong to a length that the recipe's rules had already covered.
- **Not a gap:** a prompt of one token that is not filled up to eight, beside a request that verifies drafts, needs a variant of its own on the routes for three and four requests ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §11.3). It takes a third request that is still in its prompt, so this route cannot get there.
- **The other routes** were tried in the same way, see the end of this section: on no route of Qwen4 did a request miss a variant.

**With the complete recipe** all requests are equal, in the same steps and with the same drafts. For prompts over 2 048 tokens the port takes the block selection that the original recorded, because the original's own order of equal scores changes from run to run ([PHASE-PLAN](PHASE-PLAN.md), deviation A6):

| Route | Requests | Longest prompt | Steps | Drafts | Answers |
|---|---|---|---|---|---|
| `nvfp4kv2x`, two at once | 44 | 1 912 | 1 810, all equal | 7 028 of 23 107 accepted, equal in every step | 44/44 bitwise equal |
| `nvfp4kv2x`, two at once | 84, 5 with a cached prefix | 256 036 | 5 670, all equal | 9 705 of 31 220 accepted, equal in every step | 82/82 bitwise equal |
| `nvfp4kv1x`, one after another | 81, 8 with a cached prefix | 256 036 | 10 813, all equal | 9 717 of 31 073 accepted, equal in every step | 79/79 bitwise equal |

The two requests that are missing in the last two rows have a temperature and no seed; there port and original draw different numbers by design.

**A check for the next recipe.** Whether a recipe is complete shows only when requests meet in many ways. `rust/parity/random_requests.py` sends random lengths, cached prefixes, sampling settings and ends for a minute, one request more at a time than the route runs, and drops some in the middle of the answer. On 2026-12-30 it ran on every route of Qwen4, after 54 special cases (prompts that end behind a chunk or a KV block beside another request, and pairs of sampling settings):

| Route | Special cases | Random requests answered | dropped on purpose | failed |
|---|---:|---:|---:|---:|
| `nvfp4kv1x` | 54 of 54 | 74 | 13 | 0 |
| `nvfp4kv2x` | 54 of 54 | 86 | 13 | 0 |
| `fp8kv1x` | 54 of 54 | 103 | 18 | 0 |
| `fp8kv2x` | 54 of 54 | 135 | 28 | 0 |
| `fp8kv3x` | 54 of 54 | 147 | 30 | 0 |
| `fp8kv4x` | 54 of 54 | 156 | 34 | 0 |
| `nvfp4kv` (T10 profile, on 2080 Ti) | 54 of 54 | 68 | 12 | 0 |
| `int4align` (T10 profile, on 2080 Ti) | 54 of 54 | 79 | 13 | 0 |

The first six ran with the port's kernels, the default, the two T10 profiles with the original's. The routes for two to four requests with FP8 KV had 399 blocks instead of the full length. The counts say nothing about speed: prompts and answers have random lengths.

**Long chats that are compacted.** The random prompts are short, at most about 9,000 tokens. `rust/parity/compaction.py` does what a coding agent does: several chats grow to a part of the context, each goes to the server once more as a whole under another system prompt, to be summarized, and goes on with the summary. Some of these requests are dropped while the prompt is read or in the middle of the answer, and sent again. In the night to 2026-12-31, four minutes per route, one chat more than the route runs at a time, through launcher and image, in `fast` with drafts and the port's kernels:

| Route | Chats answered | Compactions answered | Longest prompt, tokens | dropped on purpose | failed |
|---|---:|---:|---:|---:|---:|
| `fp8kv3x` | 28 | 11 | 90 574 | 5 | 0 |
| `fp8kv2x` | 22 | 7 | 151 370 | 3 | 0 |
| `nvfp4kv2x` | 11 | 5 | 117 973 | 2 | 0 |
| `fp8kv3x`, chats twice as long (`--fill 0.5 --seed 11`) | 27 | 6 | 168 738 | 2 | 0 |

After every run the server still answered, and its log had no error. The waits are long, because a long prompt is read in small pieces while other answers go on: the first token came after at most 36, 51, 78 and 88 seconds, in the order of the table. These are waits under this load, not a benchmark, and the original was not measured beside it.

## 6. Launcher, runtime image and answers

Both profiles started as shipped through the port's launcher and runtime image, with the original's kernels, and ran the part of section 4 that stays within 2 048 tokens: 32 of 32 prompts, 25 of 25 with sampling and 40 of 40 image chats bitwise equal to v0.3.8, 61 and 27 single requests equal.

The port's own kernels round less often, so their answers are not bitwise equal ([FINDINGS-KERNELS](FINDINGS-KERNELS.md)). They are the default here as well. The first 200 questions of GSM8K, in `fast`:

| Route | The original's kernels | The port's kernels |
|---|---:|---:|
| `nvfp4kv1x` | 196 right (98.0 %) | 196 right (98.0 %) |
| `nvfp4kv2x`, two questions at once | 197 right (98.5 %) | 197 right (98.5 %) |

The tests of the four crates that this work changed (`vllm-core`, `vllm-launcher`, `vllm-server`, `vllm-runner`) pass, those with the cards included.

## 7. Speed at 260 W

Measured on 2026-12-30 with `run_bench.sh`, four rounds in changing order: the original (v0.3.8), the port with the original's kernels and with its own, the port through launcher and image. `fast`, drafts of 7 tokens, table of n-grams in RAM on every side. Medians, no failed request. How the other routes were measured in the same evening is in [FINDINGS-KERNELS](FINDINGS-KERNELS.md) §13.

Tokens per second of the launcher's benchmark:

| | | Original | Port, original's kernels | Port, new kernels | New kernels against the original |
|---|---|---:|---:|---:|---:|
| 1×1M | prefill 4K | 6,214 | 6,254 | 6,270 | 1.009 |
| | decode 4K | 405.2 | 403.8 | 456.2 | **1.126** |
| | prefill 32K | 5,996 | 6,018 | 6,014 | 1.003 |
| | decode 32K | 391.9 | 390.0 | 439.1 | **1.120** |
| 2×524K | prefill 4K | 6,180 | 6,322 | 6,279 | 1.016 |
| | decode 4K | 408.6 | 406.0 | 459.1 | **1.123** |
| | prefill 32K | 5,981 | 6,022 | 6,012 | 1.005 |
| | decode 32K | 397.6 | 394.9 | 445.5 | **1.121** |

The new kernels gain less than with an FP8 KV cache (1.25), as on the T10 profile (1.13): reading the NVFP4 cache takes a larger share of a step, and that is left to the original's kernels.

| | Original | Port, new kernels | |
|---|---:|---:|---:|
| First token, prompt of 128 tokens, 1×1M / 2×524K | 94 / 92 ms | 35 / 35 ms | 0.38 |
| First token after an image of 448 × 224 | 121 / 121 ms | 74 / 74 ms | 0.61 |
| CPU time per token, 128 in, 2,048 out | 7.1 / 7.1 ms | 0.4 / 0.4 ms | 0.06 |
| KV cache, tokens | 1,048,576 | 1,048,576 | 1.000 |
| Memory of a card at its peak | 18,570 / 18,940 MiB | 17,931 / 18,326 MiB | 0.97 |

**The RAM** is no fair comparison here. With the table of n-grams in it, the port's processes hold 22.7 GiB in every run, the original's 27.6 GiB in four of its eight. In the other four they hold 15.7 to 24.2 GiB, probably because the system had moved a part of them to the swap area; that was not recorded. The medians, 0.82 on 1×1M and 1.07 on 2×524K, therefore say little. The target of at most 1.0 counts as not met on 2×524K. A check on two other profiles on 2026-12-31 found up to 4 GiB of the original in the swap area; RAM and swap together, it takes about 5 GiB more than the port there ([FINDINGS-V038](FINDINGS-V038.md) §6). These two profiles were not measured that way.

**Two requests at a time on 2×524K,** output of both together in tokens per second:

| | Original | Port, original's kernels | Port, new kernels | New kernels against the original |
|---|---:|---:|---:|---:|
| Prompts of 4,096 tokens, 128 out | 93.3 | 123.4 | 125.0 | **1.34** |
| Short chats, 256 out | 273.8 | 288.3 | 312.0 | **1.14** |

With two long prompts the port is ahead with the same kernels, too. The pace of long prompts (section 1) is the likely reason: beside a request that decodes, a prompt is read in pieces of 128 tokens, and such a short step costs the original about 58 ms more than the port, as the first token of a prompt of 128 tokens shows. That it is this and nothing else was not traced.

## 8. What is open

- **T10.** The profile for these cards, 1 × 208 896, was compared with v0.3.8 on 2026-12-31 ([FINDINGS-V038](FINDINGS-V038.md)), both sides without prefix caching. The port has it off there and keeps it so: the T10 profiles are no longer a focus (the user's decision of 2026-12-31).
