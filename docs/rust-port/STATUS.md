<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# State of the Rust port per profile

As of: 2027-01-01. Phases 7 to 10 are completed. Phase 8 added a second model, Phase 9 [new GPU kernels](#the-ports-own-gpu-kernels), which are the default since. **Everything on this page about equal answers applies to the original's kernels, `NEW_KERNELS=none`.** All six profiles of Qwen4 for two cards are measured against the reference with DFlash2, in `safe` and in the shipped setting `fast` ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §15 and §21), in addition in `normal` and `aggressive` where the profile allows them (§23). The speed is in §24, the acceptance in §25. The page was created in building block 10 ([PLAN-PHASE4.md](PLAN-PHASE4.md) §5). It is updated with every phase.

The scope is the 12 validated profiles of Qwen4-35B-A3B under `profiles/` of the reference v0.3.5-post8 (tag `v0.3.5-post8`; the working tree has those of v0.3.8, which sorts them by model: the four of the section 2 × 2080 Ti are now in `profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/`, with the same content). The assignment named all documented routes; on 2026-12-19 the user chose this family first. The other 53 validated profiles of the tag (Inkling 2 Mini, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.8-Flash-Next) are not ported ([FINDINGS-PHASE7](FINDINGS-PHASE7.md) §20). The READMEs under `profiles/` describe the profiles themselves and their measured values; they apply to the reference, not to the port.

Two more profiles of Qwen4 came with v0.3.8, with an NVFP4 KV cache for [2 × 22 GB](#2--rtx-2080-ti-tp2). They are ported too, and v0.3.8 is their reference ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md)). "The six profiles" below are those of v0.3.5-post8 for two cards.

**These six are compared with v0.3.8 as well** since 2026-12-31, in `fast` with DFlash2: over HTTP with the same results as in the tables below, and at the same speed as v0.3.5-post8 with one request at a time ([FINDINGS-V038](FINDINGS-V038.md)). What the tables say about other modes and about runs without DFlash2 is from v0.3.5-post8.

Phase 8 added a second model: **Muse Glimmer 1.5 30B**, with a profile of the port's own and the reference v0.3.8, and Phase 10 a second profile for it, with INT4 weights. It has [a section of its own](#muse-glimmer-15-30b); everything else on this page is about Qwen4.

## Terms

- **Parity measured:** The port ran on the named hardware against the reference, with the parity set according to deviation A6 from [PHASE-PLAN.md](PHASE-PLAN.md): up to 2 048 tokens of context the same tokens under greedy and logits within dtype tolerance; above that, replay per module and end to end deviating no further than the reference from itself. For INT4 the spread of the reference applies at every length (decided on 2026-12-23, [PLAN-PHASE6.md](PLAN-PHASE6.md) §9). Measured on two cards without DFlash2 in mode `safe`, with DFlash2 in all four modes. The depth per route and mode is in [PLAN-PHASE6.md](PLAN-PHASE6.md) §4. With DFlash2 the accepted drafts of every step must be equal too.
- **built, not validated:** The port has the parts that the profile needs beyond the parity route. They are checked against the reference, with golden tests or a simulated run. A run on the target hardware is missing.
- **not yet built:** The port lacks parts for the profile. The table names the phase that brings them.

## What all profiles still lack

The six profiles for two cards keep parity in the shipped setting too, `fast` with DFlash2. This is measured on 2 × 2080 Ti with a fixed number of blocks. In this setting they are as fast there as the reference. The port runs via the HTTP server `rustport-server`, with text and images and with the same requests as to the reference ([FINDINGS-PHASE5](FINDINGS-PHASE5.md) §17 and §20).

What the server can do:

- `/v1/completions` and `/v1/chat/completions`, whole and as a stream, with reasoning and tool parsers, plus `/tokenize` and `/metrics` ([FINDINGS-PHASE5](FINDINGS-PHASE5.md) §13 to §16);
- several requests at once and prefix caching, as the profile and the launcher set it (§9 to §12);
- images in PNG, JPEG, WebP, GIF and BMP, as `data:` URL or over `http` and `https` (§18, §19);
- at least as many KV blocks as the reference on the four FP8-KV routes, on 1×1M 679 instead of 668; with DFlash2 on all six routes ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24.5). For this it switches on expandable segments in the memory allocator, which the reference does not use on two cards (§23.7).

It rejects beam search and everything that would have to enforce a grammar with HTTP 400 (§16.5), likewise videos and other image formats (§18.5). It also refuses requests with more allowed tokens, token biases, stop tokens or forbidden words than the sampler has room for; the reference accepts them and its engine ends ([FINDINGS-CODE-CHECK](FINDINGS-CODE-CHECK.md) §4).

**Phase 7** is completed, accepted by the user on 2026-12-27 ([FINDINGS-PHASE7](FINDINGS-PHASE7.md) §19). The launcher that reads `profiles/` starts and stops the server in a runtime image without Python ([LAUNCHER.md](LAUNCHER.md), [README](../../rust/README.md#the-runtime-image)). Of the six profiles in four modes, 15 combinations start and answer; the others are refused with the reason: 4×262K always and 2×524K in `normal` and `aggressive` because of the KV cache, NVFP4-KV outside `fast`. The answers through launcher and image are the same as in Phase 6: up to 2 048 tokens bitwise equal to the reference, INT4 within its spread ([FINDINGS-PHASE7](FINDINGS-PHASE7.md) §14, §15). Launcher and image cost no speed (§18, measured on 1×1M in `fast`). The N-gram table can lie in RAM (`PLE_PLACEMENT=ram`, and `auto` as in the reference) or stay in the file (`ssd`); up to 2 048 tokens the answers are bitwise the same ([FINDINGS-PHASE7](FINDINGS-PHASE7.md) §13).

**The status page** at `/dashboard` is an addition of the port. It shows speed, requests, KV cache and the sensors of cards and machine, tried on `fp8kv1x` in `fast`. An open page costs no measurable speed there ([FINDINGS-STATUS-PAGE](FINDINGS-STATUS-PAGE.md) §4).

## The port's own GPU kernels

Phase 9, accepted on 2026-12-30 ([PLAN-KERNELS](PLAN-KERNELS.md), [FINDINGS-KERNELS](FINDINGS-KERNELS.md)). Since then the port writes its answers with kernels of its own, on every profile for two cards and in every mode. Prompts are still read with the original's.

| | |
|---|---|
| Speed | decode in `fast` against the reference: Qwen4 1×1M, 2×524K and 3×300K 1.24 to 1.26 times as fast (4 096/128 and 32 768/512), INT4 1.18, with NVFP4 KV cache 1×1M, 2×524K and 1×208K 1.12 to 1.13, Muse Glimmer 1.26 times. Prefill as before. Against the port with the original's kernels no profile is slower in any mode (§10) |
| Several requests | short chats, output of all together: three at a time on 3×300K and two on 2×524K 1.23 times the reference's, two on 2×524K with NVFP4 KV 1.14 times. Long prompts beside answers: v0.3.8 reads them in smaller pieces than the port does by default ([FINDINGS-V038](FINDINGS-V038.md) §5). Against the original's kernels 1.16 times with two or three requests and 1.11 with four, 1.08 with two on NVFP4 KV (§10.2, §13) |
| Answers | not bitwise equal to the reference, because the kernels round less often. Three tests with limits fixed beforehand: the kernels alone against FP64, the probabilities of recorded texts, GSM8K. All limits kept on 1×1M, 3×300K and 4×262K and with Muse Glimmer (§5, §6, §11); with four requests at a time one of them only in the second, larger set of texts, in the first it was missed by 0.0002. On 2×524K the probabilities and 200 questions, on INT4 and NVFP4-KV only 200 questions (§9, §11) |
| The same request again | as before: Muse Glimmer always the same answer, Qwen4 up to 2 048 tokens (§9) |
| Back to the original's | `NEW_KERNELS=none`. Then everything below applies as measured |
| `FP16_SUMS=1`, Muse Glimmer only | an option, off by default: prompts are read 1.39 and 1.35 times as fast as by the reference, the first token after an image comes in 0.72 of its time (§13). Misses the limit of one test narrowly, no loss shows in GSM8K (§7) |

## Speed

**The tables of this section were measured with the original's kernels.** With the new ones see [above](#the-ports-own-gpu-kernels).


The launcher's benchmark on 2 × 2080 Ti at 260 W, one request at a time, with DFlash2 as shipped, `GPU_UTIL` as in the profile (INT4 0.95 instead of 0.9685), `PLE_PLACEMENT=ssd` on both sides. Median of six runs per side, measured alternately, in tokens/s as prefill / decode ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §24, which also has latency, several requests at once, startup and memory). The benchmark's prompts repeat a short text, and the target model accepts nearly every draft: 512 tokens take 64 to 67 steps of at most 8 tokens. Decode in real tasks is clearly lower on both sides, because fewer drafts are accepted ([BASELINE](BASELINE.md)):

| Route | Mode | 4 096/128 port | reference | 32 768/512 port | reference |
|---|---|---|---|---|---|
| NVFP4, FP8-KV 1×1M | `fast` | 6 185 / 411.5 | 6 198 / 412.1 | 5 638 / 403.8 | 5 600 / 405.3 |
| NVFP4, FP8-KV 2×524K | `fast` | 6 196 / 415.4 | 6 158 / 415.7 | 5 623 / 409.1 | 5 605 / 410.6 |
| NVFP4, FP8-KV 3×300K | `fast` | 6 160 / 416.2 | 6 198 / 417.0 | 5 604 / 412.4 | 5 600 / 413.6 |
| NVFP4, FP8-KV 4×262K | `fast` | 6 228 / 416.4 | 6 171 / 417.0 | 5 611 / 412.6 | 5 597 / 413.8 |
| INT4, FP8-KV 1×420K (T10 profile, measured on 2080 Ti) | `fast` | 6 080 / 459.4 | 6 006 / 460.0 | 5 535 / 454.5 | 5 508 / 455.1 |
| NVFP4, NVFP4-KV 1×208K (T10 profile, measured on 2080 Ti) | `fast` | 6 232 / 399.4 | 6 184 / 400.4 | 5 989 / 388.8 | 5 974 / 391.4 |
| NVFP4, FP8-KV 1×1M | `normal` | 3 426 / 405.6 | 3 437 / 296.3 | 3 347 / 397.8 | 3 364 / 301.6 |
| | `aggressive` | 3 435 / 404.3 | 3 440 / 407.3 | 3 348 / 397.0 | 3 360 / 396.4 |
| | `safe` | 3 420 / 307.9 | 3 439 / 91.8 | 3 357 / 314.1 | 3 360 / 91.8 |

In `fast` the port reaches all host targets from [PHASE-PLAN.md](PHASE-PLAN.md) on all six routes. In `normal`, `aggressive` and `safe`, measured on 1×1M, one is narrowly missed: The first token after an image takes 0.81 to 0.82 of the reference time, the target is 0.8. The user accepted this on 2026-12-27. Without DFlash2 the values are in [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §21; they are from Phase 5 and not measured again.

**With the N-gram table in RAM** (`PLE_PLACEMENT=ram` on both sides), 1×1M in `fast`, the port started with launcher and image, median of six runs per side: 6 257 / 419.9 at 4 096/128 against the reference's 6 157 / 422.2, and 5 685 / 411.9 at 32 768/512 against 5 644 / 415.6. All host targets are reached, the last value narrowly (0.991, target 0.99). The port from the build tree had 0.985 there; the reason is one more draft step in one of six rounds ([FINDINGS-PHASE7](FINDINGS-PHASE7.md) §18).

**The two profiles with NVFP4 KV cache for 2 × 22 GB**, measured on 2026-12-30 against v0.3.8 in the same way, table in RAM, median of four runs per side ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §7). Port with the original's kernels / reference: 1×1M 6 254 / 6 214 and 403.8 / 405.2 at 4 096/128, 6 018 / 5 996 and 390.0 / 391.9 at 32 768/512; 2×524K 6 322 / 6 180 and 406.0 / 408.6, 6 022 / 5 981 and 394.9 / 397.6. All host targets are reached but one: on 2×524K the port holds 1.07 times the original's RAM in the median, whose value varies widely from run to run. The RSS leaves out what the system moved to the swap area; on the two profiles where RAM and swap were counted together the port takes 0.81 to 0.83 of the original's ([FINDINGS-V038](FINDINGS-V038.md) §6).

## 2 × RTX 2080 Ti (TP2)

| Profile | Weights / KV | Requests × context | State | Open for this profile | Evidence |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **Parity measured** on 2 × 2080 Ti: 50 prompts, up to 2 048 tokens 32/32 bitwise equal, above that 18/18 within the spread; sampling with seed likewise. Over HTTP with prefix caching the same result, 56 single requests equal. With images: 57 chats, up to 2 048 tokens 37/37 bitwise equal, above that within the spread; 27 single requests equal. **With DFlash2, in all four modes:** the same 50 prompts and 57 image chats over HTTP, 32/32 and 37/37 bitwise equal including drafts, above that within the spread; sampling with seed 25/25, 61 and 27 single requests equal. Engine, 81 requests one after another: drafts equal, 79/79 bitwise equal, two without seed excepted | – | [FINDINGS-PHASE2](FINDINGS-PHASE2.md) §8, [FINDINGS-PHASE3](FINDINGS-PHASE3.md) §8, [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **Parity measured** on 2 × 2080 Ti. Over HTTP: 50 prompts, up to 2 048 tokens 32/32 bitwise equal, above that 18/18 within the spread; 56 single requests equal. Engine with several requests at once: 84 requests, schedule equal; up to 2 048 tokens 43/43 bitwise equal, above that 39/39 with the reference's block selection, otherwise within the spread. With images: 57 chats, up to 2 048 tokens 37/37 bitwise equal, above that within the spread; several at once 32/32 bitwise equal; 27 single requests equal. **With DFlash2, in `fast`:** the same 50 prompts and 57 image chats over HTTP, 32/32 and 37/37 bitwise equal including drafts, above that within the spread; several image chats at once 32/32 bitwise equal; sampling with seed 25/25, 61 and 27 single requests equal. In `safe`, `normal` and `aggressive` the short set without images, with the same result. Engine, 84 requests at once, in `safe` and `fast`: schedule and drafts equal, 82/82 bitwise equal, two without seed excepted; in `normal` and `aggressive` only the short ones, 43/43 bitwise equal | – | [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §12, §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-3x300K-text-image` | NVFP4 / FP8 | 3 × 300 000 | **Parity measured** on 2 × 2080 Ti. Over HTTP: 50 prompts, up to 2 048 tokens 32/32 bitwise equal, above that 18/18 within the spread; 56 single requests equal. Engine with several requests at once: 84 requests, schedule equal; up to 2 048 tokens 43/43 bitwise equal, above that 39/39 with the reference's block selection, otherwise within the spread. With images: 57 chats, up to 2 048 tokens 37/37 bitwise equal, above that within the spread; several at once 32/32 bitwise equal; 27 single requests equal. **With DFlash2, in `fast`:** the same 50 prompts and 57 image chats over HTTP, 32/32 and 37/37 bitwise equal including drafts, above that within the spread; several image chats at once 32/32 bitwise equal; sampling with seed 25/25, 61 and 27 single requests equal. In `safe`, `normal` and `aggressive` the short set without images, with the same result. Engine, 84 requests at once, in `safe` and `fast`: schedule and drafts equal, 82/82 bitwise equal, two without seed excepted; in `normal` and `aggressive` only the short ones, 43/43 bitwise equal | – | [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §12, §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **Parity measured** on 2 × 2080 Ti. Over HTTP: 50 prompts, up to 2 048 tokens 32/32 bitwise equal, above that 18/18 within the spread; 56 single requests equal. Engine with several requests at once: 84 requests, schedule equal; up to 2 048 tokens 43/43 bitwise equal, above that 39/39 with the reference's block selection, otherwise within the spread. With images: 57 chats, up to 2 048 tokens 37/37 bitwise equal, above that within the spread; several at once 32/32 bitwise equal; 27 single requests equal. **With DFlash2, in all four modes:** the same 50 prompts and 57 image chats over HTTP, 32/32 and 37/37 bitwise equal including drafts, above that within the spread; sampling with seed 25/25, 61 and 27 single requests equal. 37 image chats at once, up to 2 048 tokens 32/32 bitwise equal. Engine, 84 requests at once: schedule and drafts equal, 82/82 bitwise equal, two without seed excepted; with preemption 11/11 | – | [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §12, §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21, §23 |
| `nvfp4/dflash2-nvfp4kv-1x1M-text-image` | NVFP4 / NVFP4 | 1 × 1 048 576 | **Parity measured** on 2 × 2080 Ti against v0.3.8, with DFlash2, in `fast`, the only mode the original allows. Over HTTP: 50 prompts, up to 2 048 tokens 32/32 bitwise equal including drafts, above that 18/18 within the spread; the long ones again within the spread; sampling with seed 25/25; 52 image chats, 40/40 bitwise equal, above that within the spread; 61 and 27 single requests equal. Engine, 81 requests one after another up to 256 036 tokens, taking the reference's block selection: schedule and drafts equal, 79/79 bitwise equal, two without seed excepted | – | [FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) |
| `nvfp4/dflash2-nvfp4kv-2x524K-text-image` | NVFP4 / NVFP4 | 2 × 524 288 | **Parity measured** on 2 × 2080 Ti against v0.3.8, with DFlash2, in `fast`, the only mode the original allows. Over HTTP the same results as on 1×1M, and 37 image chats with two at once bitwise equal. Engine, 84 requests, two at once, up to 256 036 tokens, taking the reference's block selection: schedule and drafts equal, 82/82 bitwise equal, two without seed excepted. Starts as shipped on both sides | – | [FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) |

The three profiles with several requests compute with the same weights and the same KV as the 1×1M profile. A step with several requests, however, needs other kernel specializations and the scheduler. Both are checked since Phase 5, building block 6. All parity runs over HTTP have a fixed number of blocks on both sides: 550 without DFlash2, 399 with it, on 1×1M 510.

**As shipped, with DFlash2, the reference starts these three profiles only in part on the test machine:** The KV cache there does not hold all requests at full length, and the launcher aborts. Only 3×300K in `fast` and `safe` start; 2×524K and 4×262K start in no mode ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §4). The port checks in the same way, with its own number of blocks (decided on 2026-12-24, [PLAN-PHASE6.md](PLAN-PHASE6.md) §9). With DFlash2 it starts on 2×524K in `safe` and `fast`, on 3×300K in all four modes, and rejects 4×262K in every mode ([FINDINGS-PHASE6](FINDINGS-PHASE6.md) §22.4).

## 2 × T10 (TP2)

| Profile | Weights / KV | Requests × context | State | Open for this profile | Evidence |
|---|---|---|---|---|---|
| `nvfp4/dflash2-nvfp4kv-1x208K-text-image` | NVFP4 / NVFP4 | 1 × 208 896 | **Parity measured in `safe` without spec decode on 2 × 2080 Ti**; the reference's launcher does not allow this setting. 49 prompts, up to 2 048 tokens 32/32 bitwise equal, above that 17/17 within the spread; over HTTP the same result, 56 single requests equal. With images: 52 chats, up to 2 048 tokens 40/40 bitwise equal, above that within the spread; 27 single requests equal. **Not validated on 2 × T10**. **With DFlash2, in `fast`:** the same 49 prompts and 52 image chats over HTTP, 32/32 and 40/40 bitwise equal including drafts, above that within the spread; sampling with seed 25/25, 61 and 27 single requests equal. In `safe` the short set without images, with the same result | run on 2 × T10 | [FINDINGS-PHASE3](FINDINGS-PHASE3.md) building block 9, §8, [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21 |
| `int4/dflash2-fp8kv-1x420K-text-image` | INT4 W4A16 / FP8 | 1 × 420 000 | **Parity measured on 2 × 2080 Ti**, according to the criterion for INT4: At every context length the port lies within the spread of the reference, which does not reproduce itself (measured with `GPU_UTIL` 0.95 instead of 0.9685); over HTTP with prefix caching the same result, likewise with 57 image chats. **Not validated on 2 × T10**. **With DFlash2, in `fast`:** 50 prompts, 25 with sampling and 57 image chats within the spread of the reference runs; in `safe`, `normal` and `aggressive` the short set without images likewise | run on 2 × T10 | [FINDINGS-PHASE3](FINDINGS-PHASE3.md) building block 10, §8, [FINDINGS-PHASE5](FINDINGS-PHASE5.md) §17, §20, [FINDINGS-PHASE6](FINDINGS-PHASE6.md) §15, §21, §23 |

## Muse Glimmer 1.5 30B

Phase 8, accepted on 2026-12-29 ([PLAN-MUSE](PLAN-MUSE.md), [FINDINGS-MUSE](FINDINGS-MUSE.md), the acceptance in its §22). The reference is the original's release v0.3.8. Its 18 profiles of this model are all for two or four cards with 16 GB, so the port brings its own for two with 22 GB, in `rust/profiles/`. The second one, with INT4 weights, is Phase 10 ([PLAN-MUSE-INT4](PLAN-MUSE-INT4.md), [FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md)), which is not accepted yet.

| Profile | Weights / KV | Requests × context | State | Evidence |
|---|---|---|---|---|
| `muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **Parity measured** on 2 × 2080 Ti, with DFlash2, over HTTP in all four modes, against the reference with ordered kernels: 50 prompts up to 256 155 tokens, the same from the prefix cache, sampling with seed 20/20, 57 image chats twice, 61 and 27 single requests, all bitwise equal including drafts (`normal` and `aggressive`: the short set). Engine with nearly the full context, 1 047 237 tokens: bitwise equal. Launcher and runtime image in `fast`: equal | [FINDINGS-MUSE](FINDINGS-MUSE.md) §15 to §18, §21 |
| `muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` | INT4 W4A8 / FP8 | 1 × 1 048 576 | **Parity measured** on 2 × 2080 Ti, with DFlash2, over HTTP in all four modes, against the unchanged reference, which repeats itself with these weights: 50 prompts up to 256 155 tokens, the same from the prefix cache, sampling with seed 20/20, 57 image chats twice, 61 and 27 single requests, all bitwise equal including drafts (`normal` and `aggressive`: the short set), except the probabilities of one first token, which are the reference's mistake. With nearly the full context, 1 047 239 tokens: bitwise equal. GSM8K: 1 274 of 1 319 right, with the port's kernels and with the reference's. Launcher and runtime image in `fast`: equal | [FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §8 to §15 |

**Speed** with NVFP4 weights, the launcher's benchmark at 260 W as [above](#speed), against the unchanged v0.3.8, in tokens/s as prefill / decode ([FINDINGS-MUSE](FINDINGS-MUSE.md) §19):

| Mode | Runs per side | 4 096/128 port | reference | 32 768/512 port | reference |
|---|---:|---|---|---|---|
| `fast` | 6 | 1 593 / 265.2 | 1 598 / 254.6 | 1 492 / 273.0 | 1 498 / 262.5 |
| `safe` | 3 | 1 596 / 262.9 | 1 599 / 133.6 | 1 493 / 270.5 | 1 498 / 135.9 |

With INT4 weights, port as shipped with its own kernels, the same benchmark and reference ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §15):

| Mode | Runs per side | 4 096/128 port | reference | 32 768/512 port | reference |
|---|---:|---|---|---|---|
| `fast` | 4 | 3 795 / 319.3 | 3 771 / 266.9 | 3 265 / 322.4 | 3 253 / 269.7 |
| `safe` | 2 | 3 790 / 317.1 | 3 756 / 164.9 | 3 262 / 320.3 | 3 250 / 169.9 |

Decode needs the caveat from above here, too: the benchmark's text takes 7.8 tokens per step, the texts of the parity set 3.7. All host targets are met, one of them a weaker one: the first token after an image takes 0.946 of the reference's time in `fast` and 0.867 in `safe`, with INT4 weights 0.884 and 0.802. The target of 0.8 cannot be reached with these kernels, because the reference prepares an image for this model in a few milliseconds and the rest is the same work on the GPU. For the time being the user set "not slower than the reference" on 2026-12-29.

**Ordered kernels:** With NVFP4 weights the unchanged reference does not repeat its own answers, so nothing can be compared with it bit by bit. The comparison uses v0.3.8 with one more patch of the original, which fixes the order in which partial sums are added ([FINDINGS-MUSE](FINDINGS-MUSE.md) §2, §3). Against the unchanged v0.3.8 the port lies within the spread of three starts, in `fast` and `safe` (§21).

What is not there, beyond the limits above:

- only these two profiles: one request at a time, two cards, `SPECULATIVE_TOKENS=7`, FP8 KV. None of the 18 profiles of the original is ported, and neither are INT8 and FP8 weights or an INT4 and NVFP4 KV;
- the port's kernels for the decode layers and `FP16_SUMS` are for NVFP4 weights only;
- `thinking_token_budget` is refused with HTTP 400, as in the reference;
- videos, which the model could read, are refused with HTTP 400;
- with NVFP4 weights an edited version of the checkpoint is measured. Meta's original starts and gave the same answers as the reference in a short test ([FINDINGS-MUSE](FINDINGS-MUSE.md) §23).

## 4 × T10 (TP4, DCP2)

All six profiles carry the state **built, not validated**. Without four SM75 GPUs with at least 16 GB, none can be measured against a real TP4 reference (decision 1 in PLAN-PHASE4 §7).

What is built for all six profiles and checked against the reference ([FINDINGS-PHASE4](FINDINGS-PHASE4.md) §2–§8):

- weight slices for TP4 in all four ranks, byte-equal to the reference's loaders: NVFP4 with the real checkpoint, FP8 experts on synthetic weights;
- DCP groups and their collectives, bitwise equal to the reference's DCP group;
- QSA attention with DCP2 and the indexer with DCP2, bitwise equal on synthetic data (for the indexer except for ties, which the reference itself does not repeat);
- KV layout, block table and slot mapping, equal to the planner and the slot kernel of the reference;
- Humming kernels and tables of the experts in TP4 shape, for 68 SMs (2080 Ti): NVFP4 bitwise equal, FP8 as far as the reference reproduces itself.

Added from Phase 5, but checked only with two cards: the scheduler with several requests per step and the limit for long prefills, the HTTP server and the vision tower. On four ranks the weights of the tower are compared ([FINDINGS-PHASE5](FINDINGS-PHASE5.md) §19.7). The engine rejects prefix caching together with DCP, and `rustport-server` has no route yet for a profile with four cards.

| Profile | Weights / KV | Requests × context | State | Open for this profile | Evidence |
|---|---|---|---|---|---|
| `nvfp4/dflash2-fp8kv-1x1M-text-image` | NVFP4 / FP8 | 1 × 1 048 576 | **built, not validated.** In addition a simulated run on 2 × 2080 Ti: four ranks on two GPUs against the likewise simulated reference, 32 prompts up to 2 048 tokens, 8 446/8 446 tokens bitwise equal. The run had `max_model_len` 262 144 and 1 GiB KV per rank | run on 4 × T10 (building block 9) | [FINDINGS-PHASE4](FINDINGS-PHASE4.md) §8 |
| `nvfp4/dflash2-fp8kv-2x524K-text-image` | NVFP4 / FP8 | 2 × 524 288 | **built, not validated** (TP4/DCP2 like 1×1M) | several requests per step with TP4 and DCP2; run on 4 × T10 | FINDINGS-PHASE4 §2–§8 |
| `nvfp4/dflash2-fp8kv-4x262K-text-image` | NVFP4 / FP8 | 4 × 262 144 | **built, not validated** (TP4/DCP2 like 1×1M) | several requests per step with TP4 and DCP2, with `LONG_PREFILL_TOKEN_THRESHOLD=1024`; run on 4 × T10 | FINDINGS-PHASE4 §2–§8 |
| `fp8/dflash2-fp8kv-1x850K-text-image` | FP8 / FP8 | 1 × 850 000 | **built, not validated**, checked only kernel by kernel without a checkpoint | FP8 checkpoint (decision 4): loader as a whole, data types and shapes, `architectures`; run on 4 × T10 | [FINDINGS-PHASE3](FINDINGS-PHASE3.md) building block 11, FINDINGS-PHASE4 §2 |
| `fp8/dflash2-fp8kv-2x360K-text-image` | FP8 / FP8 | 2 × 360 000 | **built, not validated**, checked only kernel by kernel without a checkpoint | like 1×850K, plus several requests per step with TP4 and DCP2 | like 1×850K |
| `fp8/dflash2-fp8kv-3x200K-text-image` | FP8 / FP8 | 3 × 200 000 | **built, not validated**, checked only kernel by kernel without a checkpoint | like 1×850K, plus several requests per step with TP4 and DCP2 | like 1×850K |

What can only be checked on 4 × T10 (building block 9; open questions in FINDINGS-PHASE4 §1.10):

- the fp16 all-reduce over NCCL on four PCIe GPUs: Its order determines the bits. The simulated run sums over the host in reference and port;
- Humming kernels and tables for the SM number of the T10;
- number of blocks of the KV cache and whether the extensible KV cache stays on there;
- recording, recipe and tape of a real TP4 reference.

## Experimental profiles

The reference lists the six Qwen4 profiles under `profiles/experimental/` (DCP1 and Looped Qwen4 with AR, 4 × T10 each) as experimental. The port adopts this status and does not build them separately. Nothing is checked for them.
