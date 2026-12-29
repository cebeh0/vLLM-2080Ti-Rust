<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 8 – Muse Glimmer 1.5 30B, basic version: plan

As of: 2026-12-28. **Approved on 2026-12-28 with all five proposals of section 8.** Written without GPU runs, downloads or builds. It is based on:
- the fork at `v0.3.8` (`501f8c90a1`): Dockerfile, patches, launcher, `profiles/muse15-30b/` and the notes on them;
- the Python files of Muse in the image `0.3.7-post3` on ki-rig (model, parsers, image processor);
- the two checkpoints on ki-rig, their headers and configuration, and the log of one start with them on 2026-12-24;
- the port at `dca3cdeeb3`.

**State:** completed and accepted by the user on 2026-12-29, all twelve building blocks are done. The evidence for the criteria of section 5 is in [FINDINGS-MUSE.md](FINDINGS-MUSE.md) §22. This page is the plan as it was approved; what turned out differently is in the findings.

Whatever is only inferred is marked "inferred". Speeds of the fork are the fork's own numbers from 2 × T10. When the plan was written, this project had no measurement for Muse.

## 1. Goal and scope

The port serves Muse Glimmer 1.5 30B on 2 × 2080 Ti 22 GB, text and images, with the DFlash2 draft model, with the same answers as the reference and at most 1 % below its speed. Qwen4 keeps working unchanged.

**One route:** NVFP4 weights, FP8 KV cache, DFlash2 with 7 draft tokens, TP2, one request with up to 1 048 576 tokens.

**Not in the basic version:**
- INT4 weights (W4A8). According to the fork their prefill is about twice as fast as with NVFP4: 2 290 tokens/s with INT4 KV against 1 109 with NVFP4 KV (1×1M, DFlash2/7, 4K/128, 2 × T10, prefix caching off). They need another checkpoint (about 17 GB) and further kernels. This is the natural next step.
- NVFP4 and INT4 KV cache, several requests at once, four cards, FP8 and INT8 weights.
- Activation steering, the disk KV cache, video, new GPU kernels.
- Tool choices that have to be forced on the model. The port refuses them for Qwen4 as well, because it has no grammar for the sampler.

## 2. What is there today

### 2.1 The model

| Part | Muse Glimmer 1.5 30B | Compared with Qwen4-35B-A3B in the port |
|---|---|---|
| Text | dense, 52 layers, width 6 656, MLP 19 968, 32 heads, 2 KV heads | new. No experts, GDN, QSA, N-gram table or hyperconnections |
| Attention | 13 layers over the full context without RoPE, 39 over a window of 2 048 tokens with RoPE | new, through FlashInfer. The port has only the block management for windows |
| Extras per layer | normalized queries and keys, a sigmoid gate on the output, four RMSNorms | new |
| Linear layers, embedding, LM head | all NVFP4 (4 bit) | Humming is connected, but NVFP4 only for experts and not for dense layers |
| Vision | 50 layers, width 1 536, mostly window attention, FP8 and NVFP4 weights that become FP16 when loading | new |
| Draft | DFlash2, 5 layers, NVFP4 | procedure present, but only with BF16 weights and Qwen4's shapes |
| Tokenizer | `tokenizer.json`, 200 000 tokens and 2 048 special tokens | new reader; Qwen4 uses `tiktoken.model` |
| Chat | Jinja template of 17 KB, own markup for reasoning and tool calls | new |

### 2.2 What the port can keep using

- **Unchanged or nearly so:** scheduler, block management of the KV cache with window groups and prefix caching, sampler, communication between the cards, CUDA graph handling, HTTP server, status page, start and stop in the launcher, build of the runtime image.
- **As a procedure:** building Triton and Humming kernels ahead of time, FlashInfer libraries through TVM-FFI, recording the reference and comparing token by token.
- **To be opened up:** runner, model, text and launcher assume Qwen4 today. They need a second model family next to it.

### 2.3 The reference

The fork published `v0.3.8` on 2026-12-28. For Muse it differs from the `0.3.7-post3` image on ki-rig in points that matter for this route:
- a fix for the NVFP4 draft: an overflow in FP16 could produce impossible tokens ([weicj/vLLM-2080Ti-Definitive#343](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/343));
- the MLPs of the vision tower are split across the cards: 10.68 instead of 12.09 GiB of weights per card;
- another tile size in FlashInfer when drafts are checked, according to the fork 1.6 to 2.9 % more decode;
- the size of the KV cache is computed instead of fixed.

Both have the same vLLM 0.34.0 and the same base image. The fork's numbers for the nearest profile (NVFP4, FP8 KV, DFlash2/7, 1×900K, 2 × T10, prefix caching off): 1 092 / 192 tokens/s prefill/decode at 4K/128 and 1 104 / 192 at 32K/512.

**There is no profile of the fork for 2 × 2080 Ti.** Its two-card profiles are tested on 2 × T10 with 16 GB. An open report says that such a profile does not work with drafts on 2 × 22 GB ([weicj/vLLM-2080Ti-Definitive#344](https://github.com/weicj/vLLM-2080Ti-Definitive/issues/344)). On ki-rig the route started with `0.3.7-post3` and answered requests, with a fixed KV cache of 5 GiB per card and prefix caching on; for `v0.3.8` this is open.

### 2.4 On ki-rig

- **Checkpoint:** an edited version ("Uncensored") of Meta's NVFP4 release, 17.4 GB, and the matching NVFP4 draft, 1.9 GB. The format is that of the original (inferred). Parity will be shown for this checkpoint; the original stays "not tried".
- **Own profile** `1×1M` with FP8 KV, made for `0.3.7-post3`.
- **Free:** 87 GB on the disk. The `v0.3.8` image shares its base with the existing ones and should add a few GB at most (inferred).

## 3. Design

- **A second model family, no general framework.** Runner, server and launcher choose between Qwen4 and Muse at one place each. What both need stays shared.
- **Two references.** Muse is compared with `v0.3.8`, Qwen4 stays with `v0.3.5-post8`. Every recording names its image. Building block 1 found that `v0.3.8` does not repeat itself, because Humming's kernels add FP16 partial sums in no fixed order. Parity therefore counts against the same version with that order fixed (`rust/parity/ordered/`), and the unchanged one is compared within its spread ([FINDINGS-MUSE.md](FINDINGS-MUSE.md), sections 2 and 3).
- **Own profile.** It lies under `rust/profiles/`, because `profiles/` stays unchanged. It follows the fork's 1×900K profile and the one on ki-rig; building block 1 measures the values for 22 GB. The fork's 1×900K profile is accepted as well if it needs no further kernels.
- **Kernels** stay those of the reference: Humming for the NVFP4 layers, FlashInfer for attention and norms, the fork's two small Muse kernels (embedding, norm), Triton for the draft. They are built ahead of time with the reference's compilers and checked by hash. Nothing is replaced.
- **Chat template** as Rust code, checked against the reference's Jinja output. The port has no Jinja engine, so it compares the hash of the checkpoint's template and refuses an unknown one instead of answering with a wrong format.
- **No new crates.**

## 4. Building blocks

Every building block ends with green tests, its own commits and a section in `FINDINGS-MUSE.md`. Qwen4's tests run along.

1. **Reference.** Build the `v0.3.8` image, start the route on 2 × 2080 Ti, set the profile. Compare the reference with itself: are the tokens reproducible, in which modes? Record tokens, KV sizes, kernels and calls. This decides whether the bitwise criterion of section 5 holds.
2. **Text front end.** Tokenizer, chat template, reasoning and tool parsers, complete and streamed. No GPU.
3. **Second model family.** Configuration, checkpoint, choice of the family in the runner. Qwen4 must stay bitwise the same.
4. **Kernels.** Humming for dense NVFP4 layers, FlashInfer attention with FP8 KV, embedding and norm; each one against recorded inputs and outputs.
5. **Text model** in `safe` without drafts: first one layer, then all, then tokens on two cards.
6. **KV cache and scheduler.** Full and window groups, prefix caching, automatic size, long prompts up to the limit of the route.
7. **Draft model** in NVFP4 with the fix from #343.
8. **CUDA graphs and modes.** `fast`, then `normal` and `aggressive`; memory and long runs.
9. **Images.** Resizing with Lanczos like the reference, vision tower, embeddings in the prompt.
10. **Server, launcher, runtime image.** Options, checks before the start, guided start, status page, Muse kernels in the image.
11. **Speed.** Trace, comparison with the reference, host targets. Measurements at 260 W only after approval.
12. **Documentation and acceptance.** Quick start, STATUS, limits.

After building block 5 there is a first point to look at the result, after building block 8 the text route is complete.

## 5. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub.
- **Parity:** up to 2 048 tokens bitwise equal to `v0.3.8`, greedy and with a seed, text and images, in every mode in which the reference reproduces itself. Where it does not, the port has to lie within the reference's own spread, as for INT4 with Qwen4.
- **Speed** in `fast` at 4 096/128 and 32 768/512: prefill and decode at most 1 % below the reference on the same cards.
- **Host targets** as in [PHASE-PLAN.md](PHASE-PLAN.md).
- **Runtime without Python**, start and stop through launcher and image as in Phase 7.
- **Qwen4:** all six routes start, the parity set on 1×1M is unchanged and its speed is not lower.

## 6. Hardware

Everything runs on 2 × 2080 Ti 22 GB. Nothing is claimed for 2 × T10. Parity runs and recordings do not need the 260 W limit; speed measurements do and get their own approval.

## 7. Risks

1. **The reference does not start or fails with drafts on 2 × 22 GB** (#344). Then I stop after building block 1 and report; the way out would be `0.3.7-post3` or a changed profile.
2. **The reference is not reproducible.** Then the bitwise criterion falls and the spread counts, which makes errors harder to find. Building block 1 shows this first.
3. **FlashInfer attention is the largest new piece.** The library plans on the host and computes on the GPU, and it has to work inside CUDA graphs. The port knows only smaller functions of it so far.
4. **Dense NVFP4 layers.** The checkpoint also has input scales for 4-bit activations. Which of them the reference uses has to come from its calls and not from the names.
5. **Tokenizer.** `tokenizer.json` has a switch that looks a word up before merging. Texts with rare characters must be in the comparison.
6. **The fork moves on.** `v0.3.8` stays fixed as the reference for this phase, even if a newer version appears.

## 8. Questions for approval

1. **Reference.** Proposal: `v0.3.8` for Muse. The alternative `0.3.7-post3` is already on ki-rig, but has the draft error and needs more memory.
2. **Building the image on ki-rig.** It needs downloads that the fork's Dockerfile pins by checksum: three source archives from GitHub (vLLM, the GGUF plugin, the Inkling port; the server does not state their size) and four small files of together 0.6 MB, one of them the Humming package from PyPI. Proposal: allow it.
3. **Route.** Proposal: NVFP4 weights with FP8 KV and 1×1M. The files are on ki-rig and it is closest to what the port has. INT4 with the faster prefill follows as a step of its own. Starting with INT4 would mean a download of about 17 GB and more new kernels at once.
4. **Images.** Proposal: part of the basic version, but only after the text route is complete. Without them building block 9 falls away.
5. **Merging `v0.3.8` into the fork's `main`.** A trial merge has no conflicts, but the fork has renamed the Qwen4 profiles, so launcher and documentation would have to follow. Proposal: not in this phase, but afterwards as a step of its own.
