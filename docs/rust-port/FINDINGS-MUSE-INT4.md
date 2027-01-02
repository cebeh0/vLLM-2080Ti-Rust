<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on Muse Glimmer 1.5 30B with INT4 weights

Results of Phase 10 ([PLAN-MUSE-INT4](PLAN-MUSE-INT4.md)), in the order of its building blocks. Sections 14 and 15 have the merged products and the speed at 260 W, section 16 the acceptance.

The reference is the original's unchanged `v0.3.8` with Meta's INT4 checkpoint and the port's own profile, `rust/profiles/muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env`: FP8 KV, DFlash2 with 7 drafts, one request, 1,048,576 tokens, 94 % of the GPU memory.

## 1. The reference

It starts on 2 × 2080 Ti and answers sensibly.

| Per card | INT4 | NVFP4 ([FINDINGS-MUSE](FINDINGS-MUSE.md) §1) |
|---|---:|---:|
| Weights | 10.02 GiB | 10.68 GiB |
| KV cache in `fast` with drafts | 8.44 GiB, 2,601,213 tokens | 8.16 GiB, 2,512,916 tokens |
| KV cache in `safe` without drafts | 9.71 GiB, 3,078,002 tokens | 9.5 GiB, 3,012,101 tokens |

Section 12 has a prompt near the limit.

**It repeats itself, without a changed image.** With NVFP4 the unchanged original does not ([FINDINGS-MUSE](FINDINGS-MUSE.md) §2). Here two starts in `fast` with drafts agree in every bit:

| Compared | Bitwise equal |
|---|---|
| second start, 50 prompts of up to 256,155 tokens | 50 of 50 |
| second start, 29 of them sent once more | 29 of 29 |
| the same prefill, 17 lengths from 8 to 4,096 tokens, five times in each start | 17 of 17 |
| one start, repeated prompt against its first run | 22 of 29 |

In the last line the second run finds its beginning in the prefix cache, so its prefill is shorter and the work is split another way. The same happens with NVFP4 and the ordered kernels (18 of 29, there without drafts). For parity this means: the port has to give the same bits as the unchanged `v0.3.8`.

## 2. Weights

The port loads the format `fractional_q4`: 4-bit codes, and an FP16 scale and offset for every 256 of them. The head, the layers and the draft model are repacked by the original's library, the embedding stays as it is in the file. The vision tower mixes 4-bit and 8-bit matrices in groups of 32, which are turned into ordinary weights when loading.

Every tensor was compared with the original's after loading, on both cards: 1,344 of the text model with its vision tower and 89 of the draft model. All are bitwise equal (`muse_int4_weights_match_reference` and `muse_int4_draft_weights_match_reference` in `vllm-model/tests/weights.rs`).

## 3. Library

`w4a8.cu` and `w4a8_kernel.h` are built unchanged into `libvllm_sm75_muse.so`. `vllm-sys/tests/muse_ops.rs` compares with `libw4a8.so` of the image:

- **Machine code:** the 13 kernels have the same code, constants and attributes. nvcc puts eight digits into their names that it computes from the path of the source file; the comparison leaves them out.
- **Results:** repacking, the three ways to quantize the inputs, products for 1 to 300 rows, and the two norms that add the other card's part. All are bitwise equal.

## 4. Exchange between the cards

For 128 to 2,048 rows the cards send each other their parts of a product in pieces of 128 rows, and the kernel of the next norm waits for each piece. The port does the same with the same kernels. Three things differ. The first two change no result, the third one does in a rare case (section 9):

- **The numbers of the pieces start again** before they overflow. The original counts on.
- **The buffers are smaller:** nine slots of 2,048 rows in the width of the hidden states, 234 MiB per card, instead of eight in a width of 8,192, 256 MiB.
- **Sent tensors are kept until the copy is done.** The stream that computes waits for the one that copies before their memory is used again. The original does not wait.

The original's library also has a variant that adds the received part to a tensor. It serves products without a norm behind them, which this route does not have for so many rows. The port does not connect it.

## 5. Text model

The original recorded five prompts in `safe` without drafts (run `p10-tape-text`): two with the outputs of all modules, two with the last stages of every step and one with its tokens only. The port gives the same bits on both cards (`muse_int4_text_model_matches_reference_on_both_ranks`):

- 158 tokens and a short text: 720 outputs per step and card, over a prefill and three decode steps each. The first goes through the exchange of section 4, the short one does not.
- 9,281 tokens: five prefill steps of up to 2,048 tokens, in which the MLP runs in pieces of 256 rows, and two decode steps.

The attention, the KV cache and the sampler are those of the NVFP4 route.

## 6. Draft model and images

- **Draft model:** 14 steps of one request with 1,448 recorded outputs per card, with rejected drafts and a window that has moved on (run `p10-tape-draft`). All are bitwise equal.
- **Vision tower:** 17 chats with up to five images, one with the outputs of all modules (run `p10-tape-images`). All are bitwise equal.
- **Engine:** the same 17 chats through the port's engine, from the image to the tokens (`engine_answers_the_chats_with_images_of_muse_int4`).

The tests of the NVFP4 route were run again, because both formats share the code. They are green.

## 7. Server and launcher

The route is `museint4`. The original's launcher was recorded with the profile and 485 combinations of options, variables, cards and models (`p10-launcher-museint4`). Port and original agree in 297 launches and both refuse 136. Without `QUANTIZATION`, in 3 launches, the port reads the format from the checkpoint, as for NVFP4. The port alone refuses 49, for reasons listed in `vllm-launcher/tests/reference.rs`. New with INT4 are:

- **`MODEL_VARIANT`** other than `int4`. The original ignores it here, the port finds the route by it.
- **Models of the other format.** The original starts with an NVFP4 checkpoint or draft model in this profile, and the server fails later.

**The sampler differs from the NVFP4 route.** The original turns FlashInfer's sampler off for Muse with NVFP4 weights only (`muse_runtime_options` in `tools/docker_runtime.sh`), so with INT4 weights it is on. The port does the same. The comparison of the launchers showed this; greedy answers do not depend on it.

## 8. Answers over HTTP

Port and original got the same requests in the same order with DFlash2, 40,000 blocks of KV cache and the original's kernels on both sides (runs `p10-http-<mode>-ref` and `-port`). Unlike with NVFP4, the original repeats itself: a second start in `fast` and in `safe` gave the same bits. So everything here is compared bit by bit, without a spread.

| Part | Requests | `fast` | `safe` | `normal`, `aggressive` |
|---|---:|---|---|---|
| Prompts up to 256,155 tokens | 50 | equal | equal | equal |
| The same from the prefix cache | 48 | equal | equal | not run |
| Sampling with seed | 20 | equal | equal | not run |
| Chats with images | 57 | equal | equal except one value | equal except one value |
| The same from the prefix cache | 57 | equal | equal | not run |
| Single requests, without and with images | 61 and 27 | equal | equal | not run |

"Equal" means the same tokens, the same probabilities and the same accepted drafts. The exception is the chat `text-100k`, a picture and 100,723 tokens in all: the probabilities of its first token differ, the token itself and everything after it do not. Section 9 shows where this comes from.

**Runs are comparable only with the same requests before them.** After the short set (`normal`, `aggressive`) a chat finds other blocks in the prefix cache than after the full one (`fast`, `safe`), and then the original gives other bits as well.

## 9. The original lets go of a product too early

For the first token of `text-100k` the original gives values that depend on the mode, each of them the same at every start:

| | Most likely tokens after 328, as logarithm of the probability |
|---|---|
| Original, `fast` | 290: -13.8, 38: -14.5 |
| Original, `safe` | 3371: -6.8, 8198: -8.1 |
| Port, `fast` and `safe` | 290: -13.8, 38: -14.5 |
| Original, `normal` and `aggressive` | 12346: -5.7, 23103: -6.7 |
| Port, `normal` and `aggressive` | 290: -14.0, 12346: -15.2 |

**Cause:** the cards send each other their parts of a product with a copy on a stream of its own (`run_fused` in `w4a8.py`). PyTorch does not know of that stream. When the computing stream is done with the product, its memory goes to the next tensor, although the last rows may still have to be copied. The other card then adds up something else. The original's other way, `run`, does not have this: its last kernel waits for the own copy, too. In the last layer only the row of the first token is lost, because nothing after it reads the others. That fits what is seen: every later token is right.

**Tests** with the original in `normal`, for which `rust/parity/probes/rp_keep_sent.py` steps in between. "Late" means that the copying stream has to copy 40 times 16 MiB first, in the last step of a prompt only:

| The copy of the last layer's product | The product | Result |
|---|---|---|
| as it is | as it is | `text-100k` wrong, bit by bit as before |
| as it is | kept until it is copied | all equal to the port; in `safe`, too, with every part of section 8 |
| as it is | as it is, but with the probe in between | `text-100k` right as well |
| late on card 0 | as it is | 38 of 57 chats wrong in the same way: the probabilities of the first token, nothing else |
| late on card 1 | as it is | the first token itself wrong in the first four chats, and with it the answers; one answer ended at once, which stopped the test |
| late on card 0 | kept until it is copied | all right |
| late on card 1 | kept until it is copied | all right |

The third line, a single run, fits a race: the little time that the probe itself takes was enough for the copy.

**What it means:** without a delay the original lost this race in `safe`, `normal` and `aggressive` for one chat of 57, in `fast` for none, and for none of the 50 prompts. Only the probabilities were off. A wrong first token has not been seen there, but it is possible. The port waits for the copy and is not affected. In the original's `v0.3.9` this way of sending is off unless `VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED` is set; its code still does not wait. The release `v0.3.8` sends this way in every prefill step of 128 to 2,048 tokens.

## 10. Launcher, runtime image and the port's own kernels

The same requests in `fast` to the port as a user starts it, with `rustport-launcher` and the runtime image, against the original (runs `p10-http-fast-launcher` and `-all`):

- **With the original's kernels** (`NEW_KERNELS=none`) all parts of section 8 are bitwise equal.
- **With the port's kernels**, the default, one thing changes for INT4 weights: the attention of the draft model (M1 in [FINDINGS-KERNELS](FINDINGS-KERNELS.md) §4). It proposes other drafts now and then, so the text model computes in steps of another size, which it rounds differently in a long context.

How much that is, for the 50 prompts of the first part, beside what the original does itself when it answers the same prompts from the prefix cache:

| | Port's kernels against the original's | Original from the prefix cache against itself |
|---|---:|---:|
| Prompts with any difference | 10 of 50 | 27 of 48 |
| Prompts with another text | 7 | 16 |
| Largest difference for a token with a probability above 0.1, as logarithm | 0.69 | 0.85 |
| Shortest prompt with a difference | 1,911 tokens | 952 tokens |
| Accepted drafts | 9,595 of 25,039 | 9,603 of 25,018 without the cache |

**Random requests:** two minutes of prompts of random length with random settings, two at a time (`random_requests.py`): 137 were answered, 28 cut off on purpose by the client, none failed.

## 11. Where the time goes

Traced runs of the port in `fast` (`p10-trace-none` with the original's kernels, `p10-trace-all` with the port's), with the requests and the script of [FINDINGS-KERNELS](FINDINGS-KERNELS.md) §1 (`groups.py museint4`). A trace slows a run down, so these times serve to compare kernels, not to state a speed.

| Time per pass, first card | INT4 | NVFP4 |
|---|---:|---:|
| 2,048 tokens of a prompt | 527 ms | 1,272 ms |
| Decode step after 4,096 tokens, original's kernels: text and draft model | 21.9 + 6.2 = 28.1 ms | 28.8 ms |
| The same with the port's kernels | 22.0 + 4.5 = 26.5 ms | 23.3 ms |

- **Prompts:** with INT4 a prompt is read in 41 % of the time. The products of the layers take 397 ms, 75 % of a pass.
- **Answers:** with the original's kernels a step takes about as long as with NVFP4. The port's kernels for the decode layers (M2 and M3) exist for NVFP4 only, so with INT4 only the draft model gets faster.

The products of a decode step with 8 rows, 52 layers:

| Product | Blocks | One call | Reading its weights at 531 GB/s |
|---|---:|---:|---:|
| q, k, v | 36 | 41.4 µs | 14.9 µs |
| Gate of the attention | 32 | 41.2 µs | 13.2 µs |
| Output of the attention | 104 | 17.3 µs | 13.2 µs |
| MLP, gate and up | 312 | 131.4 µs | 129.1 µs |
| MLP, down | 104 | 75.0 µs | 64.5 µs |

The MLP is close to what the memory gives. The two products in front of the attention are not: a block computes 64 outputs from the whole input, so with 36 and 32 blocks half of the card's 68 units have nothing to do. Both take the same input.

**Both in one call.** 36 and 32 blocks are 68 together, as many as the card has units. If the weights of both products lie in one matrix, the original's kernel computes them in one call. Tried with the original's library, random weights and 300 calls, median with the time of the measurement itself:

| Rows | q, k, v, then the gate | In one call | |
|---:|---:|---:|---:|
| 1 | 100.6 µs | 53.8 µs | 0.53 × |
| 8 | 100.2 µs | 53.5 µs | 0.53 × |
| 16 | 131.2 µs | 68.4 µs | 0.52 × |
| 256 | 175.5 µs | 94.5 µs | 0.54 × |
| 2,048 | 923.6 µs | 843.5 µs | 0.91 × |

The results are bitwise the same, because every output is computed as before. For a decode step that would be 47 µs in each of 52 layers, 2.4 of 26.5 ms, so a decode about 1.1 times as fast (inferred here, built and traced in section 14). The original computes both products one after the other, in `v0.3.9` too. No new kernel is needed: the steps behind take q, k and v out of one result already, and the gate can be taken the same way.

## 12. Nearly the full context

One request with 1,047,239 tokens of text and 64 tokens of answer, in `fast` with drafts, the KV cache as large as the profile makes it (runs `p10-full-int4-port` and `-ref`). The port ran in its image with its own kernels, the original unchanged.

| | Port | Original |
|---|---:|---:|
| Tokens and probabilities | all 64 bitwise equal | |
| Time | 31.3 min | 31.3 min |
| Most memory per card | 20,794 MiB | 21,328 MiB |

In an earlier run in `safe` without drafts the original also read a prompt of 1,048,512 tokens.

**The profile for NVFP4 weights** went through the same request with the unchanged original, too (run `p10-full-nvfp4-ref`): 37.4 minutes, 21,086 MiB per card, and the same 64 tokens as the port and the original with ordered kernels had given in Phase 8. Until then only those two had been tried with it.

**Large images.** Someone reported to weicj that one large image crashes the original's profile with INT4 KV for 3×1M on 2 × 22 GB, at 90 % of the GPU memory ([weicj/vLLM-2080Ti-Definitive#409](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/409)). That profile skips the start-up measurement with the largest image, the port's two do not. The unchanged original took these requests with both, the KV cache as large as the profile makes it, without running out of memory: one image of 1,792 × 1,792 and one of 4,096 × 4,096 pixels, 4 and 16 of 1,792 × 1,792, and two of them behind a text, 123,896 tokens together. The most memory per card was 21,764 MiB with INT4 weights and 21,348 MiB with NVFP4 weights. The colours in the images were named rightly, except with 16 of them: there the answer left out one with INT4 and three with NVFP4. The port was not tried with these requests.

**With v0.3.10 the original no longer takes them with the INT4 profile** (2027-01-02). At `GPU_UTIL=0.94`, as the profile then said, the first image of 1,792 × 1,792 pixels ended the server in two of two starts: the vision tower asked for 280 MiB, and 274 MiB were free. So little was missing that one release passed and the next did not. Each value on a fresh server, with the same requests as above:

| Server | Weights | `GPU_UTIL` | KV cache, tokens | Most memory per card | Large images |
|---|---|---:|---:|---:|---|
| Original, v0.3.10 | INT4 | 0.94 | 2,581,965 | — | the first one ends the server |
| Original, v0.3.10 | INT4 | 0.92 | 2,449,549 | 21,586 MiB | all answered |
| Original, v0.3.10 | INT4 | 0.90 | 2,317,194 | 21,146 MiB | all answered |
| Original, v0.3.10 | NVFP4 | 0.94 | 2,514,138 | 21,426 MiB | all answered |
| Port | INT4 | 0.94 | 2,659,447 | 21,238 MiB | all answered |
| Port | NVFP4 | 0.94 | 2,559,539 | 21,264 MiB | all answered |

- **The profile for INT4 weights now says `GPU_UTIL=0.90`.** The port did not need it. It runs with the same file as the original, though, and the cache still holds more than twice the longest request. With 0.90 the original also answered one with 1,047,239 tokens (run `p13-full090-museint4-ref`: 31.5 minutes, 20,788 MiB per card).
- The port's rows are those with its own kernels. With the original's, INT4 needed the same memory.
- The comparisons in this document ran with the old value. They give the number of KV blocks themselves, so it plays no part there.

## 13. GSM8K

The 1,319 test questions with `gsm8k.py`, as in [FINDINGS-KERNELS](FINDINGS-KERNELS.md) §2.3: one at a time, greedy, in `fast` with drafts, on the port. With the original's kernels the port's answers over HTTP are those of the original (section 8).

| Weights | Kernels | Right |
|---|---|---:|
| INT4 (run `p10-g8k-int4-none`) | the original's | 1,274 (96.59 %) |
| INT4 (run `p10-g8k-int4-all`) | the port's | 1,274 (96.59 %) |
| NVFP4 (run `p9-g8k-orig-muse`) | the original's | 1,277 (96.82 %) |
| NVFP4 (run `p9-g8k-m123-muse`) | the port's | 1,280 (97.04 %) |

- **The port's kernels against the original's, INT4:** the same questions are right, and 1,299 of the 1,319 answers are the same token for token.
- **INT4 against NVFP4:** with the original's kernels 7 questions are right only with INT4 and 10 only with NVFP4 (McNemar's p 0.63), with the port's 4 and 10 (p 0.18). No difference is shown. The NVFP4 weights are the edited checkpoint by Bzzimmy, the INT4 weights Meta's own, so this does not compare the formats alone.

## 14. The two products before the attention in one call

Built after the measurement in section 11. The loader puts the rows of the gate behind those of q, k and v (`self_attn.qkv_gate_proj`, a name of the port's own), and the model takes both out of one result. The kernel is the original's, so this also holds with `NEW_KERNELS=none`. The draft model has nothing to put together: its q, k and v are one product already, and it has no gate.

**The bits stay the same:**

| Check | Result |
|---|---|
| Weights against the original's, both cards | all 1,344 tensors per card equal, the merged ones taken apart again |
| Text model, images, draft model against the recorded runs (sections 5 and 6) | equal |
| HTTP in `fast`, original's kernels, against the original (section 8) | equal |
| HTTP in `fast`, port's kernels, against the port before | equal |
| HTTP in `safe`, `normal` and `aggressive`, against the port before | equal |

**The time** in a trace like that of section 11, port's kernels, first card (run `p10b-trace-all`):

| | Before | In one call |
|---|---:|---:|
| q, k, v and the gate, per layer | 41.4 + 41.2 µs | 44.2 µs |
| Decode step after 4,096 tokens: text and draft model | 22.0 + 4.5 = 26.5 ms | 20.1 + 4.5 = 24.6 ms |
| 2,048 tokens of a prompt | 527 ms | 525 ms |

A decode step gets 1.9 ms shorter, 7 %. That is less than the 2.4 ms inferred, because in the model the two calls had taken 83 µs, not the 100 µs of the measurement alone.

## 15. Speed

Measured in the night of 2026-12-31 to 2027-01-01 at 260 W with `rust/parity/run_bench.sh`: the launcher's benchmark, single requests, images and long answers, prefix caching and DFlash2 as in the profile, each side with its own number of KV blocks. The reference is the unchanged `v0.3.8`, the port runs as shipped, from launcher and image with its own kernels and the call of section 14. In `fast` four rounds with three starts each, in changing order: reference, port, and in the first two rounds the port with NVFP4 weights. In `safe` two rounds. All 14 runs are complete (`p10-bench-*`).

Median in tokens/s, smallest and largest value in brackets:

| Mode | Side | Prefill 4,096 | Decode 4,096/128 | Prefill 32,768 | Decode 32,768/512 |
|---|---|---:|---:|---:|---:|
| `fast` | Reference | 3,771 (3,732–3,806) | 266.9 (266.4–267.5) | 3,253 (3,252–3,258) | 269.7 (269.2–269.9) |
| | Port | 3,795 (3,773–3,851) | 319.3 (317.9–319.5) | 3,265 (3,258–3,266) | 322.4 (322.2–322.6) |
| | Port, NVFP4 weights | 1,603 (1,598–1,605) | 322.1 (321.9–322.4) | 1,500 (1,500–1,501) | 332.7 (332.6–332.7) |
| `safe` | Reference | 3,756 (3,718–3,816) | 164.9 (161.5–168.2) | 3,250 (3,248–3,252) | 169.9 (166.4–173.3) |
| | Port | 3,790 (3,763–3,844) | 317.1 (316.5–317.4) | 3,262 (3,262–3,263) | 320.3 (319.7–320.9) |

- **Against the original:** prompts equally fast, answers 1.20 times as fast in `fast` and 1.9 times in `safe`.
- **Against NVFP4 weights, on the port:** prompts 2.37 and 2.18 times as fast, answers 0.99 and 0.97 times. The plan had inferred 2,700 to 3,500 tokens/s for the prompts.
- **These decode rates need a text that repeats itself,** as with NVFP4 ([FINDINGS-MUSE](FINDINGS-MUSE.md) §19): nearly every draft is accepted. Real chats are slower on both sides.
- `normal` and `aggressive` were not measured. For Muse Glimmer both take the path of `fast`.
- The port with the original's kernels was not measured either, so the share of its own draft kernels and of the merged call in the 1.20 is known from the trace only: together 28.1 to 24.6 ms per step.

**The host targets,** port divided by reference, medians:

| Target of [PHASE-PLAN](PHASE-PLAN.md) | `fast` | `safe` |
|---|---:|---:|
| Prefill 4,096 and 32,768 (≥ 0.99, in `fast`) | 1.006, 1.004 | 1.009, 1.004 |
| Decode 4,096/128 and 32,768/512 (≥ 0.99, in `fast`) | 1.196, 1.196 | 1.923, 1.885 |
| First token, 4,096 tokens (≤ 1.0) | 0.992 (1,055 / 1,063 ms) | 0.993 (1,055 / 1,063 ms) |
| First token, image 448 × 224 (≤ 1.0 for the time being, see [FINDINGS-MUSE](FINDINGS-MUSE.md) §19.2) | 0.884 (188 / 213 ms) | 0.802 (188 / 235 ms) |
| Server CPU per token, 128/2,048 (≤ 0.5) | 0.053 (0.6 / 10.7 ms) | 0.175 (3.2 / 18.1 ms) |
| Start with warm caches (≤ 0.8) | 0.283 (21.4 / 75.7 s) | 0.307 (21.4 / 69.5 s) |
| Host memory, all processes (≤ 1.0) | 0.362 (3,598 / 9,927 MiB) | 0.367 (3,581 / 9,757 MiB) |
| GPU memory per card, highest value (≤ 1.0) | 0.975 (20,796 / 21,328 MiB) | 0.976 (20,800 / 21,318 MiB) |
| KV cache in tokens (≥ 1.0) | 1.022 (2,659,447 / 2,602,374) | 1.017 (2,675,824 / 2,631,889) |

All are met.

**Own kernels for the decode** (section 6 of the plan): not worth it for now. A step takes 24.6 ms in the trace, with NVFP4 and its own kernels M2 and M3 23.3 ms. If a set of its own brought INT4 to the same value, a decode would be 1.05 times as fast (inferred).

## 16. Acceptance

**The user accepted the phase on 2027-01-01.**

| Criterion (section 7 of the plan) | Result |
|---|---|
| clippy, format and tests green, no stub | met: every test file of every crate, 603 tests, none failed and none ignored |
| Parity up to 2 048 tokens | bitwise equal in every mode, text and images, and at every other length of the set up to 256,155 tokens. One value differs, in a chat of 100,723 tokens, where the original lets go of a product too early (sections 8 and 9) |
| Speed in `fast`, at most 1 % below the original | prefill 1.006 and 1.004, decode 1.196 and 1.196 times the original's (section 15) |
| Host targets | all met (section 15) |
| Runtime without Python | start, answers and stop through launcher and image (section 10) |
| Muse Glimmer with NVFP4 and Qwen4 unchanged | with the original's kernels in `fast`, 50 prompts each: Muse Glimmer answers all of them bit for bit as before this phase (run `p10-main-muse` against `p9-b11-muse-none`), Qwen4 1×1M all 32 up to 2 048 tokens (`p10-main-fp8kv1x` against `p12t-fp8kv1x-port`). Above that its block selection is not repeatable (deviation A6) |

- **NVFP4 stays the default for Muse Glimmer;** INT4 is offered beside it (`--route museint4` in the setup). It reads prompts more than twice as fast and writes answers 1 to 3 % slower.
- **No decode kernels of its own for INT4** for now, see the end of section 15.
