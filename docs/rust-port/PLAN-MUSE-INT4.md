<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 10 – Muse Glimmer 1.5 30B with INT4 weights: plan

As of: 2026-12-31. **Approved by the user on 2026-12-31 with all five proposals of section 9, and completed on 2027-01-01.** Results are in [FINDINGS-MUSE-INT4](FINDINGS-MUSE-INT4.md). The plan was written without GPU runs, model downloads or builds. It is based on:
- the original at `v0.3.8`: `docker/sm75/runtime/muse/`, `docker/sm75/patches/muse/`, `profiles/muse15-30b/` and `docs/muse-glimmer-benchmarks.md`;
- the public file lists, configurations and tensor names of Meta's INT4 release;
- the port at `32c59cc429` with its measurements of Muse Glimmer.

Whatever is only inferred is marked "inferred". Speeds of the original with INT4 are its own numbers from 2 × T10. This project has none yet.

## 1. Goal and scope

The port serves Muse Glimmer 1.5 30B with Meta's INT4 weights on 2 × 2080 Ti 22 GB, text and images, with the DFlash2 draft model, with the same answers as the original and at most 1 % below its speed. The NVFP4 route and Qwen4 keep working unchanged.

**One route:** INT4 weights (W4A8), FP8 KV cache, DFlash2 with 7 drafts, TP2, one request with up to 1 048 576 tokens. Apart from the weights that is the NVFP4 route the port has.

**Not in this phase:**
- The INT4 KV cache (`int4_group32`). The original needs it to fit 1M tokens on cards with 16 GB. With 22 GB the FP8 KV cache of the NVFP4 route already holds 2.5M tokens, and according to the original FP8 decodes 7 to 9 % faster. It would need an attention path of its own.
- Several requests at once, four cards, the T10 profiles, INT8 and FP8 weights.
- Own kernels for the decode. They are a decision of their own after the first trace (section 6).

## 2. What it brings

Muse Glimmer reads prompts slowly: 1,600 tokens per second, so 2.5 seconds for 4,096 tokens. INT4 changes exactly that, because the card multiplies INT8 inputs with integer instructions instead of FP16 numbers.

| Tokens per second, one request | Prefill 4K / 32K | Decode 4K / 32K |
|---|---:|---:|
| 2 × T10, original, NVFP4 weights, FP8 KV | 1,092 / 1,104 and 1,311 / 1,311 | 192 / 192 and 192 / 196 |
| 2 × T10, original, INT4 weights, FP8 KV | 2,396 / 2,475 and 2,297 / 2,418 | 196 / 190 and 198 / 199 |
| 2 × 2080 Ti, original, NVFP4 | 1,600 / 1,496 | 255 / 263 |
| 2 × 2080 Ti, port, NVFP4 | 1,601 / 1,493 | 321 / 332 |
| 2 × 2080 Ti, port, NVFP4 with `FP16_SUMS=1` | 2,219 / 2,014 | 328 / 334 |
| 2 × 2080 Ti, original, INT4 (inferred from the ratios above) | 2,700 to 3,500 | 255 to 270 |

The two pairs of the T10 rows are the original's table and its later repeat on other cards of the same kind.

- **Prefill:** 1.75 to 2.2 times that of NVFP4, about 1.25 to 1.65 times that with sums in FP16. The first token after 4,096 tokens would come after 1.2 to 1.5 instead of 2.5 seconds (inferred).
- **Decode: at first slower than what the port has today.** The original decodes INT4 about as fast as NVFP4. The port's own kernels for the decode layers (M2 and M3, FINDINGS-KERNELS §6) are made for NVFP4 and do not fit. Only M1, the draft model's attention, does not depend on the weights. So about 270 to 295 instead of 321 and 332 tokens per second are to be expected (inferred), until there are own kernels for INT4 as well.
- **Quality:** Meta names an average loss of accuracy of 2.0 % for INT4 and 1.3 % for NVFP4 against the full model.

So INT4 is an additional choice for long prompts and not a replacement. NVFP4 stays the default.

## 3. What is there today

### 3.1 The checkpoint

| | Text model | Vision tower | Draft model |
|---|---|---|---|
| Format | `fractional_q4`: 4-bit codes, FP16 scale and fractional offset per 256 values | 200 matrices INT4, 100 INT8, groups of 32 | like the text model; convolutions and candidate selector BF16 |
| Original at run time | INT8 inputs with one scale per token (W4A8) | turned into ordinary weights when loading | W4A8 like the text model, although Meta trained it with 16-bit inputs |

- **Shapes and sizes of the model are those of the NVFP4 release.** Chat template, tokenizer, image processor and generation settings are byte for byte those of the NVFP4 checkpoint on ki-rig. Text front end, image processor and parsers therefore need no change.
- **Size:** 16.0 GB and 1.75 GB for the draft model, a little less than NVFP4.

### 3.2 What the original does with it

One CUDA library, `libw4a8.so`, from one source file, with a plain C interface and without PyTorch. It brings:
- rearranging the weights when loading;
- quantizing the inputs, alone or together with the norm or the activation in front;
- the product, in one version for up to 32 rows and one for more;
- for prompts, a way around the ordinary sum over both cards: the product runs in pieces of 128 rows, a finished piece goes to the other card at once, and the next kernel adds the two halves while it computes the norm. From 512 rows on, if their number divides by 256, the MLP works in pieces of 256 rows as well.

Attention, KV cache, sampler, draft attention and vision tower are those of the NVFP4 route. **Humming is not used at all for TP2** (inferred: every matrix meets the conditions of the own library).

That has two pleasant consequences, both inferred and to be checked first:
- **The original should repeat its answers** without a changed image. What makes NVFP4 differ from start to start are Humming's FP16 partial sums; here the sums are integers and one block computes a value alone.
- **Hardly any kernels to generate ahead of time.** The 78 Humming kernels fall away; the library is built once.

### 3.3 What the port can keep using

- **Unchanged:** text front end, images, scheduler, KV cache, attention, sampler, draft procedure, server, status page, launcher, runtime image.
- **To be opened up:** model and draft model take NVFP4 weights in fixed places (`Nvfp4Linear`). They need a second kind of weight. The check of the checkpoint, the routes of the launcher and `setup.sh` need a second variant of the family.
- **New:** the loader for the format, the connection to `libw4a8.so`, and the exchange of pieces between the cards. The port already maps memory of the other card for its all-reduce, so the procedure is known.

## 4. Design

- **A second kind of weight, not a second model.** The layer asks its weights which path to take. The NVFP4 path stays bit for bit what it is.
- **The library is built unchanged** from `docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu` with the original's compiler and compared by machine code, like `norm.cu` and `embed.cu`.
- **Own profile** in `rust/profiles/muse15-30b/int4_w4a8/2x22G/tp2/`, because `profiles/` stays unchanged and the original's INT4 profiles are for 16 GB. It follows the port's NVFP4 profile.
- **Reference** is the unchanged `v0.3.8` with this profile. The image is on ki-rig.
- **No new crates.**

## 5. Building blocks

Each ends with green tests, its own commits and a section in `FINDINGS-MUSE-INT4.md`.

1. **Reference.** Download, first start on 2 × 2080 Ti, settle the profile. Does it repeat its answers, from start to start and in all modes? Record tokens, KV size, kernels and calls. This decides which criterion of section 7 applies.
2. **Weights.** Configuration, text model, embedding, head, vision tower and draft model, split over two cards; every tensor compared with the original's.
3. **Library.** Build, connection, each function against recorded inputs and outputs.
4. **Exchange between the cards** for prompts, with its buffers (256 MiB per card), which the size of the KV cache has to account for.
5. **Text model** in `safe` without drafts: one layer, all layers, tokens.
6. **Draft model, graphs and all four modes,** prefix caching, long prompts up to the limit, images.
7. **Server, launcher, runtime image, `setup.sh`.**
8. **Trace and quality.** Where the time goes; GSM8K with INT4 beside the values measured for NVFP4. Those are from the edited checkpoint "Uncensored", so the difference is not that of the formats alone.
9. **Speed** at 260 W, only after approval.
10. **Documentation and acceptance:** README with its table of gains, wiki, STATUS, changelog.

After building block 5 there is a first point to look at the result.

## 6. Own kernels for the decode

What M2 and M3 are for NVFP4, a set for INT4 could be: product, norms and activation of a decode layer together, for up to 16 rows. A card has to read about as many bytes of weights per step as with NVFP4, so about the same speed should be possible, 320 tokens per second (inferred). The library already has a product for few rows and merged norms, so the gain may be smaller than the 1.16 × that M2 and M3 brought in the trace.

Proposal: decide after the trace of building block 8, with numbers.

## 7. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub.
- **Parity:** up to 2 048 tokens bitwise equal to `v0.3.8`, greedy and with a seed, text and images, in every mode in which it repeats itself. Where it does not, within its own spread.
- **Speed** in `fast` at 4 096/128 and 32 768/512: prefill and decode at most 1 % below the original with the same weights on the same cards.
- **Host targets** as for the NVFP4 route (FINDINGS-MUSE §19.1).
- **Runtime without Python,** start and stop through launcher and image.
- **Unchanged:** the parity sets of Muse Glimmer with NVFP4 and of Qwen4 1×1M.

## 8. Risks

1. **The original names no such route for 2 × 22 GB.** Its INT4 profiles are tested on T10. If it does not start or answers wrongly, I stop after building block 1 and report.
2. **The gain is smaller here than on the T10.** The 260 W limit slowed the long NVFP4 products down (FINDINGS-KERNELS §1); how integer products behave is unknown. Building block 1 shows it roughly, before any code is written.
3. **The cards wait for each other inside the kernels,** without a time limit. If one rank stops, the other hangs. The port's all-reduce has the same property and its handling.
4. **The library ends the process** when a CUDA call fails in it, instead of returning an error. The port can check sizes and shapes beforehand, but not catch that.

## 9. Questions for approval

1. **Download** from Hugging Face to `~/rustport/models/` on ki-rig, 17.8 GB together, 151 GB are free. Both are public and under Apache-2.0:
   - [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), revision `a40eef96`, 16.05 GB;
   - [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant), revision `1966a87a`, 1.75 GB.
2. **Checkpoint.** Proposal: Meta's own, which the original names in its profiles. There is an edited version without refusals in the same format, as far as sizes and data types show ([electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored](https://huggingface.co/electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored)). Trying it afterwards would be another download of 16 GB.
3. **Route.** Proposal: FP8 KV cache and 1×1M, without the INT4 KV cache.
4. **Own kernels for the decode.** Proposal: decide after the trace.
5. **Default.** Proposal: NVFP4 stays the default for Muse Glimmer, INT4 is offered beside it.
