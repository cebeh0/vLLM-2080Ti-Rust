<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings on releases v0.3.9 and v0.3.10 of the original

v0.3.9 came out on 2026-12-31, v0.3.10 a day later. Both are merged here since 2027-01-01, without a conflict, and every file of the original is unchanged. This page says what they change for the port's two models, what the port has taken over, and how the two compare.

State on 2027-01-02: all eight profiles give the answers of v0.3.10 bit for bit with the original's kernels (section 7), and seven of them were measured against it at 260 W (section 8). All 601 tests pass, 316 of them on the cards. The runtime image built from this state gave the same answers through the launcher on three profiles (`fp8kv1x`, `muse`, `museint4`).

## 1. What the releases change for the port's models

| Change | Concerns | In the port |
|---|---|---|
| **v0.3.9:** the block selection of the sparse attention is put into one fixed order | Qwen4, above 2 048 tokens | taken over, section 2 |
| New kernel for products with INT4 weights | Muse Glimmer, INT4 | taken over, section 3 |
| Scales for the FP8 KV cache from a file | Qwen4 with FP8 KV | taken over, section 4 |
| Rejection sampling works out probabilities more exactly (from [vllm-project/vllm#65176](https://github.com/vllm-project/vllm/pull/65176)) | both, with drafts and a temperature | taken over, section 6. The mistake it fixes needs drafts drawn at random; on the port's profiles the draft model always proposes its best token, so only last bits change |
| The fixed order of Humming's partial sums is in the image of every model | both | taken over, section 6 |
| The attention kernel for short steps is built without `--use_fast_math` | Qwen4 with FP8 KV | taken over, section 6 |
| `MODE` is a name for a set of four new settings (`SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, `QWEN4_SM75_TUNING`, `QWEN4_HC_SP`) | launcher | `MODE` works as before; the settings are taken over as far as the port has modes for them, section 5 |
| **v0.3.10:** files with scales for three checkpoints of Qwen4, used without being told | Qwen4 with FP8 KV | taken over, section 4 |
| The profiles no longer say what the weights are; the checkpoint does | launcher | taken over, section 5 |
| A second kernel for the selection's scores while decoding, off unless asked for (`QWEN4_QSA_INDEXER_DECODE_WMMA`) | Qwen4 | not taken over: no profile turns it on. The launcher refuses it and says why |

Of no effect on the port's profiles: FP16 KV cache for Qwen4, attention kernels for long prompts on four cards, INT8 kernels, the prefix cache on disk, and the faster sums over PCIe, for which the port has its own way.

v0.3.9 has 127 profiles. In both releases those the port runs are the same as in v0.3.8, apart from the lines on the weights that v0.3.10 took out.

## 2. A repeatable block selection for Qwen4

Above 2 048 tokens Qwen4's sparse attention picks the blocks of the context a token looks at. PyTorch's `persistent_topk` picks them, and it fills the rows in the order in which its threads finish. So the same prompt could give another answer from one run to the next, in the original and in the port alike ([PHASE-PLAN](PHASE-PLAN.md), deviation A6).

v0.3.9 adds a second kernel behind it, `qsa_det_topk.cu`. It puts the chosen blocks in ascending order, and of blocks with the same score it takes those with the lowest numbers. The port builds it from the original's unchanged source and calls it at the same place, after `persistent_topk`.

`vllm-sys/tests/det_topk.rs` checks it:

- **Machine code:** the same as that of the extension built by the original's recipe.
- **Results:** in 15 cases the same as that extension's, among them equal scores, scores of minus infinity, and rows that see fewer blocks than are picked. They also agree with the definition, worked out on the CPU.
- **Repeatable:** 50 runs over the same scores give one result with the second kernel. Without it they do not.

**Whole answers repeat now.** The server was started twice, in `fast` with drafts, and answered the same 50 prompts of the parity set each time. Compared were the tokens, their probabilities, and how many drafts were accepted:

| Two starts compared | up to 2 048 tokens | above, up to 256 036 tokens |
|---|---:|---:|
| FP8 KV (`fp8kv1x`) without the second kernel (2026-12-29) | 32 of 32 equal | 0 of 18 equal |
| the same with it | 32 of 32 | 18 of 18 |
| the same with the original's kernels (`NEW_KERNELS=none`) | 32 of 32 | 18 of 18 |
| 17 of these prompts sent once more, from the prefix cache | | 17 of 17 |
| NVFP4 KV (`nvfp4kv1x`) | 33 of 33 | 17 of 17 |
| the same, chats with images | 40 of 40 | 12 of 12 |

**Up to 2 048 tokens nothing has changed.** The 32 short answers are bit for bit those from before the merge, with the original's kernels (run `p12t-fp8kv1x-port`) and with the port's (`v39-fp8kv1x-before`, from the runtime image built before). Above, the 18 answers differ from the earlier ones, as they did among those before.

On the profiles for several requests at a time the answers also depend on which requests share a step. With the same steps they are the original's bit for bit there, too (section 7).

So the comparison with the original no longer needs deviation A6 if its reference is v0.3.9 or later (section 7). With v0.3.8 and older as reference it stays as it was, because there the original still picks another way each time. The tests that replay a recorded selection do not call the second kernel.

## 3. The INT4 kernel of Muse Glimmer

`w4a8.cu` is new in v0.3.9: for few rows it splits the work another way, and it checks more of what it is given. The port builds it unchanged. `vllm-sys/tests/muse_ops.rs` checks it:

- **Machine code:** all 17 kernels are the same as in the library built by the original's recipe.
- **Results:** for 1 to 65, 129 and 300 rows the same bits as the library of v0.3.8. So the comparisons of [FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) still hold for the products.

**Adding the two cards' parts.** v0.3.8 adds them inside the norm that follows. v0.3.9 no longer does so by default and adds them in a kernel of their own first. Both ways give the same bits, which the same test checks. The port keeps the first way. The new kernel refuses it unless `VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED=1` is set, so the port sets the variable itself. It can, because it keeps what it sends until the copy is done. The original lacked that wait ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §9).

**Speed.** The original writes answers with INT4 weights at 273 tokens/s, where v0.3.8 had 267 ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §15), and at 276 instead of 270 after long prompts. The port has 321 and 324, before 319 and 322. So the lead shrinks from 1.20 to 1.17 times. How much of this the new kernel does was not measured on its own.

## 4. Scales for the FP8 KV cache

Qwen4's checkpoints hold no scales for an FP8 KV cache. Keys and values go into it as they are, and FP8 keeps few digits of small numbers. v0.3.9 warns of this and can read scales from a file, one pair per layer of sparse attention.

The port reads the same file through the same variables, `VLLM_SM75_KV_SCALE_FILE` and `VLLM_SM75_KV_SCALE_EXPECT_LAYERS`. The launcher hands them on, except in the mode `safe`, like the original's. A file that is damaged, lacks a layer, or is given for a route without an FP8 KV cache of Qwen4 is refused with a message. Without the variables nothing changes.

Checked are the reading of the file, and that after loading every layer of both cards holds its scales and every other tensor is as before (`vllm-model/tests/weights.rs`). **Not checked** is what scales do to the answers: there is no file for the checkpoint in use here, and the scales belong to one checkpoint each.

**v0.3.10 brings files for three checkpoints** ([weicj/vLLM-2080Ti-Definitive#401](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/401)) and uses them without being told. It knows a checkpoint by the SHA-256 of its `config.json` or by the name of its directory. The port's launcher does the same ([LAUNCHER](LAUNCHER.md#scales-for-the-fp8-kv-cache)). The checkpoint used here is none of the three, so both sides run it without scales.

## 5. The launcher's new fields

v0.3.9 takes the modes apart into `SAFETY_DIAGNOSTICS`, `GRAPH_POLICY`, `QWEN4_SM75_TUNING` and `QWEN4_HC_SP`; `MODE` remains as a name for a value of each. Its launcher was asked for the server's command line with the profiles 1×1M of Qwen4 and 1×900K of Muse Glimmer (`--print-config`, which starts nothing):

| Given | Qwen4: graphs, `--enable-hc-sp` | Muse Glimmer: graphs |
|---|---|---|
| `MODE=fast`, or nothing | `FULL_DECODE_ONLY`, yes | `FULL_DECODE_ONLY` |
| `MODE=aggressive` | `FULL_DECODE_ONLY`, yes | error |
| `MODE=normal` | `PIECEWISE`, no | `FULL_DECODE_ONLY` |
| `MODE=safe` | none, no | none |
| `GRAPH_POLICY=full_decode_only` | `FULL_DECODE_ONLY`, yes | `FULL_DECODE_ONLY` |
| `GRAPH_POLICY=default` | `PIECEWISE`, yes | `FULL_DECODE_ONLY` |
| `GRAPH_POLICY=piecewise` | `PIECEWISE`, yes | `PIECEWISE` |
| `GRAPH_POLICY=eager` | none, yes | none |

The port translates the fields into its modes and refuses combinations for which it has none ([LAUNCHER](LAUNCHER.md#the-fields-of-v039)). Beside `MODE=safe` the original does not look at the other three fields, and neither does the port. `SAFETY_DIAGNOSTICS=1` needs an FP16 KV cache, which the port does not have, and is refused. `LIVE_METRICS`, a fifth new field, is the opposite of `DISABLE_LOG_STATS`. Two consequences for the comparison:

- **`aggressive` has no reference there any more.** Its full and broken graphs together exist up to v0.3.8 only, and the port's `aggressive` stays compared with that.
- **`safe` is another thing there:** an FP16 KV cache and no drafts. The port's `safe` corresponds to `GRAPH_POLICY=eager QWEN4_SM75_TUNING=0 QWEN4_HC_SP=0`.

**What the weights are** v0.3.10 reads from the checkpoint, and so does the port. Its launcher was recorded with the port's profiles of Qwen4 and Muse Glimmer in many combinations of options, 2,113 launches in all. `vllm-launcher/tests/reference.rs` compares the port's command line with each of them.

## 6. One image for everything

Until now the port was built in the image of v0.3.5-post8 and the kernels of Muse Glimmer in two images of v0.3.8, one of them with an extra patch of the original. **With v0.3.10 one image does for both models,** and the setup has two steps less for Muse Glimmer.

What was checked before the change:

- **Libraries:** the 40 libraries in the port's runtime image have the same SHA-256 in v0.3.10 as before.
- **Triton's kernels:** compared with the earlier sets by their machine code, for five of the ten routes. Only the two kernels of the new rejection sampling have other code. Up to 12,000 other variants of a route have the same.
- **Humming's kernels:** those of Qwen4 are now built with the patch for a fixed order of the partial sums. 20 of the 25 kernels for NVFP4 weights and 53 of the 59 for INT4 weights have other machine code than before.
- **The attention kernel for short steps** is built without `--use_fast_math`, and is the same code as the extension in the image.

**What changes in the results.** Without fast math that kernel gives other last bits: behind the first layer that uses it 1,124 of 405,504 numbers of one step on the first card, by at most 0.00024. From there the difference grows through the model. So the recordings of v0.3.5-post8 no longer fit the steps in `fast`, and three of them and one of the kernel alone were made anew with v0.3.10. The port gives the same bits as these.

The rejection sampling was recorded with v0.3.10 as well, and the port's results are bit for bit the same with the kernels of six routes (`vllm-model/tests/rejection.rs`).

## 7. The comparison

On 2027-01-01 the eight profiles for two cards with 22 GB answered the same requests in the same order, once from the port and once from the unchanged v0.3.10: in `fast` with DFlash2, over HTTP, with prefix caching, the port with the original's kernels (`NEW_KERNELS=none`, runs `p13-<route>-port` and `-refe`). Compared were the tokens, their probabilities, the texts, and how many drafts were accepted.

**Everything is equal, bit for bit, at every length:**

| Profile | Texts, up to 2 048 tokens / above | again, from the cache | Sampling with a seed | Chats with images, first / again | Single requests, text / image | Several chats with images at a time |
|---|---:|---:|---:|---:|---:|---:|
| Qwen4, FP8 KV, 1×1M (`fp8kv1x`) | 32 / 18 | 17 | 25 | 57 / 19 | 61 / 27 | – |
| 2×524K (`fp8kv2x`) ¹ | 32 / 18 | 17 | 25 | 57 / 19 | 61 / 27 | 37 |
| 3×300K (`fp8kv3x`) | 32 / 18 | 17 | 25 | 57 / 19 | 61 / 27 | 37 |
| 4×262K (`fp8kv4x`) ¹ | 32 / 18 | 17 | 25 | 57 / 19 | 61 / 27 | 37 |
| Qwen4, NVFP4 KV, 1×1M (`nvfp4kv1x`) | 32 / 18 | 17 | 25 | 52 / 12 | 61 / 27 | – |
| 2×524K (`nvfp4kv2x`) | 32 / 18 | 17 | 25 | 52 / 12 | 61 / 27 | 37 |
| Muse Glimmer, NVFP4 weights (`muse`) | 30 / 20 | 48 | 20 | 57 / 57 | 61 / 27 | – |
| Muse Glimmer, INT4 weights (`museint4`) | 30 / 20 | 48 | 20 | 57 / 57 | 61 / 27 | – |

The numbers are those of the requests, and all of them are equal. ¹ Both sides were told to start although the KV cache cannot hold all requests at full length.

**This is more than any comparison before could show.** With v0.3.8 Qwen4 could only be compared bit by bit up to 2 048 tokens, and Muse Glimmer with NVFP4 weights only with an image that had one more patch. v0.3.10 needs neither exception: deviation A6 and the ordered image belong to the older releases.

**From the prefix cache** the second answer to a prompt can still be another one than the first, with Muse Glimmer and at a few images with Qwen4. That is the same on both sides, request by request.

**Several requests at a time.** On the four profiles for more than one request, the engine got 84 requests of 1 to 256 025 prompt tokens at once, 45 of them with up to 2 048, and then 43 short ones alone (runs `p13e-<route>-main` and `-short`). Requests, steps, drafts and answers were recorded and compared:

| Profile | Steps | Requests in one step | Drafts accepted | Requests equal bit by bit |
|---|---:|---:|---:|---:|
| `fp8kv2x` | 5 479 / 1 721 | up to 2 | 9 722 / 6 965 | 82 / 43 |
| `fp8kv3x` | 3 811 / 1 159 | up to 3 | 9 659 / 6 742 | 82 / 43 |
| `fp8kv4x` | 2 906 / 945 | up to 4 | 9 580 / 6 848 | 82 / 43 |
| `nvfp4kv2x` | 5 591 / 1 741 | up to 2 | 9 573 / 6 858 | 82 / 43 |

Before the line stands the long run, behind it the short one. The schedule is the same in every step, and so are the accepted drafts. The two requests that are missing to 84 have no seed, so they roll other numbers on each side; they are equal up to there. Both sides read long prompts at the pace of v0.3.8 and later here, which the port takes for the comparison only.

**Random requests.** Each of the eight profiles got one minute of random and partly broken off requests over HTTP, as many at a time as it serves, once with the original's kernels and once with the port's own. 1 450 were answered, 262 were broken off by the client, none failed, and no kernel was missing.

## 8. Speed at 260 W

Measured in the night to 2027-01-02 with `run_bench.sh`: four rounds in changing order, `fast`, DFlash2 with 7 draft tokens, Qwen4's table of n-grams in RAM on both sides, the original as its launcher starts it, the port through launcher and image `rustport:0.1.0` with its own kernels (runs `p13-<route>-ref-<n>` and `-port-<n>`). Medians, no failed request. Muse Glimmer with INT4 weights ran with `GPU_UTIL=0.90` on both sides ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §12), everything else as in the profiles.

Tokens per second of the launcher's benchmark, original → port:

| Profile | Prefill 4K | Decode 4K | Prefill 32K | Decode 32K | Decode, port against original |
|---|---:|---:|---:|---:|---:|
| Qwen4, FP8 KV, 1×1M | 6 514 → 6 551 | 421.6 → 526.2 | 5 652 → 5 673 | 409.6 → 507.1 | **1.248** / **1.238** |
| 2×524K ¹ | 6 506 → 6 550 | 424.8 → 531.9 | 5 648 → 5 675 | 415.8 → 517.2 | **1.252** / **1.244** |
| 3×300K | 6 514 → 6 567 | 426.8 → 534.1 | 5 641 → 5 675 | 420.0 → 522.7 | **1.251** / **1.245** |
| Qwen4, NVFP4 KV, 1×1M | 6 520 → 6 556 | 402.9 → 453.1 | 5 990 → 6 017 | 386.8 → 432.8 | **1.125** / **1.119** |
| 2×524K | 6 535 → 6 544 | 407.4 → 456.3 | 5 992 → 6 004 | 392.7 → 438.9 | **1.120** / **1.118** |
| Muse Glimmer, NVFP4 weights | 1 606 → 1 601 | 258.7 → 320.7 | 1 490 → 1 487 | 266.7 → 331.7 | **1.240** / **1.244** |
| Muse Glimmer, INT4 weights | 3 759 → 3 785 | 273.3 → 321.0 | 3 242 → 3 250 | 275.5 → 323.7 | **1.175** / **1.175** |

¹ As shipped the original does not start this profile with drafts on the test machine, for v0.3.10 as little as before: its KV cache holds 1 033 098 of 1 048 576 tokens. Its check was taken out for the benchmark. 4×262K starts on neither side and was not measured.

**Against the earlier measurements** ([FINDINGS-V038](FINDINGS-V038.md) §6, [FINDINGS-KERNELS](FINDINGS-KERNELS.md) §10) the lead with one request at a time is the same, but for INT4 weights (section 3). Qwen4 reads 4K prompts 4 to 6 % faster here than there, on both sides. That is not the release: only the launcher's benchmark shows it, while the other requests of 4 096 tokens in the same runs get their first token after 616 and 611 ms on 1×1M, as in the night to 2026-12-31. The cause was not looked for.

**Several requests at a time,** tokens per second of all together:

| Profile | Load | Original | Port | |
|---|---|---:|---:|---:|
| FP8 KV, 2×524K ¹ | two short chats | 282.8 | 328.5 | **1.16** |
| | two prompts of 4 096 tokens | 93.0 | 158.6 | **1.71** |
| FP8 KV, 3×300K | three short chats | 332.1 | 407.8 | **1.23** |
| | three prompts of 4 096 tokens | 102.7 | 159.1 | **1.55** |
| NVFP4 KV, 2×524K | two short chats | 253.4 | 309.7 | **1.22** |
| | two prompts of 4 096 tokens | 93.9 | 124.5 | **1.33** |

Two short chats vary more from night to night than one request does: on FP8 KV the original gave 264 in the night to 2026-12-31 and 283 now, on NVFP4 KV 274 on 2026-12-30 and 253 now; the port gave 325 and 329, 312 and 310. Why was not looked for.

With prompts of 4 096 tokens the port's larger pieces do most of it, not its kernels ([FINDINGS-V038](FINDINGS-V038.md) §5). On NVFP4 KV the port keeps to the original's small pieces.

**The other targets,** port divided by original:

| | Target | FP8 KV 1×1M | 2×524K | 3×300K | NVFP4 KV 1×1M | 2×524K | Muse, NVFP4 | Muse, INT4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First token, 4 096 tokens | ≤ 1.0 | 0.991 | 0.991 | 0.991 | 0.993 | 0.993 | 1.000 | 0.993 |
| First token after an image | ≤ 0.8 ² | 0.689 | 0.682 | 0.680 | 0.609 | 0.614 | 0.938 | 0.852 |
| CPU time per token | ≤ 0.5 | 0.052 | 0.050 | 0.051 | 0.055 | 0.056 | 0.044 | 0.054 |
| Start | ≤ 0.8 | 0.326 | 0.411 | 0.338 | 0.407 | 0.307 | 0.279 | 0.384 |
| KV cache | ≥ 1.0 | 1.022 | 1.022 | 1.023 | 1.000 | 1.000 | 1.018 | 1.033 |
| Memory of a card at its peak | ≤ 1.0 | 0.976 | 0.983 | 0.982 | 0.964 | 0.967 | 0.983 | 0.958 |
| RAM and swap taken from the system | ≤ 1.0 | 0.800 | 0.846 | 0.797 | 0.840 | 0.812 | 0.374 | 0.388 |

² For Muse Glimmer "not slower than the original", as the user set on 2026-12-29. **All targets are met.**

- **Start:** the models took turns, so their files were only partly in the page cache. The port was ready after 34 to 73 s, the original after 95 to 212 s.
- **RAM:** the port takes 22.5 GiB with Qwen4 and 3 GiB with Muse Glimmer, the original 26.6 to 28.3 and 7.8 GiB. The RSS of Qwen4 is not a fair measure ([FINDINGS-V038](FINDINGS-V038.md) §6): the original's lies between 6 and 28 GiB from run to run.

**Large images.** Because the original ran out of memory at a large image with the INT4 profile of Muse Glimmer ([FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md) §12), the port as shipped got the same requests on Qwen4's profiles, each on a fresh server: 1, 4 and 16 images of 1 792 × 1 792 pixels, one of 4 096 × 4 096, and two behind a text of 128 000 to 130 000 tokens. All were answered, and no kernel or copy ran out of memory:

| Profile | Most memory per card |
|---|---:|
| FP8 KV, 1×1M | 21 166 MiB |
| 2×524K | 21 130 MiB |
| 3×300K | 21 116 MiB |
| NVFP4 KV, 1×1M ³ | 17 914 MiB |
| 2×524K ³ | 18 276 MiB |

³ These two allow four images per request, as in the original, and refuse 16 with HTTP 400. 4×262K does not start as shipped.
