<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 9 – new GPU kernels: plan

As of: 2026-12-29. **Approved on 2026-12-29 with all seven proposals of section 9, the phase accepted on 2026-12-30** ([FINDINGS-KERNELS.md](FINDINGS-KERNELS.md), section 12). Written without GPU runs, downloads or builds. It is based on:
- the traces of the *reference* with Qwen4 from Phase 0 (`r2-trace-fast`, rank 0), evaluated again for this plan;
- the speeds of Muse Glimmer in [FINDINGS-MUSE.md](FINDINGS-MUSE.md) §19 and the sizes in the headers of its checkpoint;
- the source of Humming and vLLM in the image of `v0.3.8`, and the tools present in the build image;
- the documentation of cuda-oxide and NVIDIA's list of matrix instructions.

What was agreed before, and what was read in other projects, is in [PHASE-PLAN.md](PHASE-PLAN.md), "Phase 9 – new GPU kernels". Whatever is only inferred is marked "inferred". There is no trace of the port itself and none of Muse Glimmer; building block 1 makes both.

## 1. Goal and scope

The port gets faster than the original on the two 2080 Ti, by kernels of its own. The answers may differ from the original's in the last bits, but must not get worse, and that is measured.

| Goal | Today | Target |
|---|---|---|
| Qwen4 1×1M `fast`, decode at 4 096/128 and 32 768/512 | on par with the reference | at least 1.15 × today's port |
| Muse Glimmer 1×1M `fast`, first token after an image of 448 × 224 | 0.95 of the reference's time | at most 0.8 |
| Prefill of both models | on par | not slower; faster where a kernel for it is approved |

If a target turns out to be out of reach, the work stops there and the numbers are reported.

**In scope:** kernels for the two shipped main routes, Qwen4 1×1M and Muse Glimmer 1×1M. The other Qwen4 routes use a new kernel only where it fits without extra work.

**Not in scope:**
- weights in fewer bits (the FP16 rest of Qwen4 in 4 bit, the INT4 variant of Muse Glimmer): new checkpoints, other answers;
- longer drafts or a tree of drafts for Muse Glimmer: a step of its own, see question 7;
- `persistent_topk`, which stays as it is; Marlin; four cards; cards other than the 2080 Ti.

## 2. Where the time goes

### 2.1 Qwen4, decode

The pass of the model over 8 tokens, without the draft model's own pass, takes 17.2 ms in the trace (median of 129 passes). It launches 2,064 kernels, and 1,486 of them run for 5 µs or less.

"Large" means the matrix products, the recurrence of GDN, the attention of QSA and the experts.

| Part | Time per pass | of that in large kernels | Rest: small kernels and gaps |
|---|---:|---:|---:|
| 30 GDN blocks | 4.5 ms | 3.1 ms | 1.4 ms |
| 40 expert blocks | 4.3 ms | 3.6 ms | 0.7 ms |
| 79 hyperconnections | 2.9 ms | 1.9 ms, two matrix products each | 0.9 ms |
| 10 QSA blocks | 2.2 ms (3.8 ms at 32K) | 1.5 ms (3.1 ms at 32K) | 0.7 ms |
| Two long waits | 1.8 ms | – | one follows the lookup of the n-gram ids (0.6 ms), the cause of the other (1.1 ms) is not examined |

The remainder is the LM head, sampling and the start of the pass. Whether the port has the two waits as well is open.

What could be saved per decode step of 18.7 ms (inferred):

| Change | Saves | Answers |
|---|---:|---|
| One kernel per hyperconnection instead of six | 1.0–1.5 ms | last bits differ |
| Own matrix product for few rows for the other FP16 matrices, without the LM head | 0.6–1.1 ms | last bits differ |
| Fusing the small kernels around GDN, QSA and the experts | 1.3–2.0 ms | can stay bitwise equal |
| **Together** | **2.9–4.6 ms, that is 1.18–1.33 ×** | |

The upper ends assume that small matrices are read at the 531 GB/s that the LM head reaches today; now most of them get 200 to 490.

### 2.2 Prefill: the matrix products are near their limit

Turing multiplies FP16 matrices at two speeds. For the 2080 Ti NVIDIA states 53.8 TFLOPS when the sums are kept in FP32 and 107.6 when they are kept in FP16, both at the nominal clock ([table at Tom's Hardware](https://www.tomshardware.com/reviews/nvidia-turing-gpu-architecture-explored,5801.html)).

- **Qwen4:** the large products of cuBLAS reach 55 to 61 TFLOPS in the prefill. That is the limit for sums in FP32 (inferred; the cards clock above nominal). A new kernel of the same kind gains nothing there. What is left are QSA (25 % of the kernel time at 32K) and GDN (16 %).
- **Muse Glimmer:** 4,096 tokens need about 103 TFLOP per card in the text layers. At 53.8 TFLOPS that alone is 1.9 of the 2.54 s until the first token (inferred). So about three quarters of the prefill are products that run at or near the limit for FP32 sums.

**This means:** new kernels alone will hardly bring the 0.8 for the first token after an image. Sums in FP16 could: the prefill has to become 1.2 × as fast, for which the products need to become about 1.3 × as fast, and the hardware would allow up to 2 ×.

**The reference already has the switch for this.** `VLLM_HUMMING_USE_F16_ACCUM` lets Humming add up in FP16. It is off by default, no route of the fork uses it, and by its source Humming accepts it for the dense layers of Muse Glimmer on this card. Trying it needs no new kernel, only another set of Humming kernels. The price is accuracy: a sum over up to 6,656 products is rounded to 11 bits after every step of 8 products. If that costs too much, a kernel of its own could add up short stretches in FP16 and the stretches in FP32.

### 2.3 Muse Glimmer, decode

Not known yet. In the benchmark a step takes about 29 ms and yields 7.8 tokens; reading the text model's weights once takes about 12 ms at the card's 616 GB/s. So there is room, but where the rest goes only a trace can show.

## 3. What replaces "bitwise equal"

Until now the comparison was bitwise wherever the reference repeats itself. That stays the tool for everything except the new kernels themselves:

- **The original's kernels stay in the port**, selectable with one option. With them the port must still give the reference's tokens bit for bit. This way a mistake elsewhere cannot hide behind "the new kernels round differently".
- **Kernels that only fuse small steps** (copies, sums, norms, activations) keep the rounding and are tested bitwise as before.

For the others three tests count. Building block 2 builds them, applies them to today's kernels first and fixes the limits **before** the first new kernel is judged:

1. **The kernel alone.** Recorded inputs, compared with the same computation in FP64. The error may not be larger than that of today's kernel. Sums in FP16 will fail this by nature; for them the next two decide.
2. **The model's probabilities.** Both kernel sets read the same recorded texts token by token, and the probabilities of the known next token are compared. This finds small shifts long before answers change. The yardstick is what the reference itself shows between variants that count as valid, such as its modes and the ordered against the unordered Humming kernels. Which of them differ enough to serve as a yardstick is the first thing to find out.
3. **Tasks with a right answer.** The 1,319 test questions of GSM8K (arithmetic word problems, MIT license), greedy, each kernel set once per model. Proposed limit: at most 1.0 percentage point worse and no significant difference in the paired comparison. To be honest about it: if 5 % of the questions change sides, chance alone gives about ± 1.2 points, so this test only finds clear damage. Test 2 is the sharp one.

## 4. The trial: Rust against C++

Agreed on 2026-12-28: one kernel, the same algorithm, once in Rust with cuda-oxide and once in CUDA C++. If Rust is as fast, the new kernels are written in Rust, otherwise in C++.

**The kernel:** an FP16 matrix product for 1 to 16 rows that reads every weight once and adds up in FP32. Qwen4 multiplies 8 rows in every decode step, one token and seven drafts. It is the core of the hyperconnection kernel, uses the matrix instruction, and has a clear opponent in cuBLAS.

**Compared:** six sizes of Qwen4, from 256 × 2,048 to 2,048 × 6,144, with 1, 8 and 16 rows; time per call, error against FP64, and how much of the code had to be `unsafe` or written around the compiler. "As fast" means: at most 3 % slower than C++ on every size with 8 rows.

**What cuda-oxide needs** (release 0.5.0 of 2026-12-01):
- It supports Turing with driver 580, which is what ki-rig has. Without a given target it builds for newer cards, so SM75 has to be set.
- The CUDA Toolkit 13 it asks for is already in the build image (13.0.88, with the headers it wants). The download planned for that falls away.
- Missing are Rust 1.99.1 with its compiler parts and Clang 21, see section 7.
- It stays a build tool: it writes PTX, `ptxas` from the build image makes a cubin, and the port loads that like today's Triton kernels. Neither the port's own toolchain nor the runtime image changes.
- By its own notes the FP16 instruction for Turing has never been run on a card. If it does not work, the trial ends with C++ and a report.

**Other candidates in the same measurement**, if question 4 is approved: the matching kernels of attention.rs (MIT) and `df_gemv` of AmaFloat (Apache-2.0). If one is faster, it becomes the starting point, with origin and license note.

## 5. Building blocks

Every building block ends with green tests, its own commits and a section in a new `FINDINGS-KERNELS.md`.

1. **Trace of the port.** A small recorder on NVIDIA's CUPTI, which is in the build image, only for test builds. Qwen4 and Muse Glimmer: decode, prefill at 4K and 32K, a short prompt with an image. In addition a probe of what the cards really do: FP16 products with sums in FP16 and in FP32, reading memory. Result: time and limit per kernel, for Muse Glimmer for the first time. **Stop:** the list of kernels with the expected gain goes to the user, who approves each one.
2. **The tests of section 3**, applied to today's kernels, with fixed limits. At the end the option that selects the original's kernels.
3. **The trial** of section 4. **Stop:** decision on the language.
4. **Sums in FP16 for Muse Glimmer.** Humming kernels with the reference's switch, speed and tests 2 and 3. **Stop:** the user decides with the numbers whether it becomes the default, an option, or a reason for a kernel of its own.
5. **Hyperconnections of Qwen4** in one kernel, then the other FP16 matrices with the kernel of the trial.
6. **Small kernels fused**, bitwise equal: GDN, then QSA and the experts.
7. **Prefill and attention**, as far as approved after building block 1: QSA and GDN for Qwen4, attention with FP8 KV for Muse Glimmer.
8. **Into the product:** kernels in the runtime image and in the one-line setup, option in the launcher, all routes and modes, memory, a long run.
9. **Speed and acceptance.** Measurement at 260 W against the reference and against today's port, documentation.

Each kernel of 5 to 7 is kept only if it makes the whole faster. Building blocks 5 to 7 may change places after the trace.

## 6. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub. `unsafe` stays in `vllm-sys` and in the kernels.
- **Original kernels selected:** the parity sets of Qwen4 and Muse Glimmer are bitwise as today.
- **New kernels selected:** the tests of section 3 within the limits fixed in building block 2; the same request gives the same answer when repeated, as today.
- **Speed:** the targets of section 1. No shipped route is slower than today in any mode.
- **Memory:** the KV cache is not smaller than today.
- **Every new kernel** ran once under NVIDIA's compute-sanitizer without a finding, if question 3 is approved.

## 7. Hardware and downloads

Everything runs on ki-rig, 2 × 2080 Ti 22 GB. Traces, tests and the comparison of single kernels do not need the 260 W limit. Two measurements do and get their own approval: one after the trial for the first kernel in the whole model, one at the end.

39 GB are free on ki-rig. Sizes as the servers state them:

| Download | Size | For |
|---|---:|---|
| Rust 1.99.1 with `rustc-dev`, `rust-src`, `llvm-tools` and the other parts it pins | 316 MB | trial |
| Sources of cuda-rust at 0.5.0 (Apache-2.0) | 47 MB | trial |
| Clang 21 with its headers and libraries | about 75 MB | trial |
| Rust packages cuda-oxide depends on, from crates.io | not determined | trial |
| Sources of attention.rs (MIT) and AmaFloat (Apache-2.0) | 2 MB and 23 MB | trial, optional |
| GSM8K, test questions (MIT) | 0.4 MB | building block 2 |
| compute-sanitizer 13.0 from NVIDIA | 11 MB | building blocks 3 to 7 |

The size for Clang is that of Ubuntu 26.04's packages. The build image is based on Ubuntu 24.04, where Clang 21 comes from LLVM's own package source.

The C++ side, the recorder for the traces and the Humming kernels need no download. The new compiler gets a folder and an image of its own and does not touch the port's toolchain. If Rust loses the trial, both are deleted.

## 8. Risks

1. **The numbers of section 2 come from the reference.** The port runs the same kernels, but not with the same host. Building block 1 may change the order and the expected gain.
2. **Sums in FP16 cost quality.** Then the goal for the image is probably out of reach with NVFP4 weights, and the way to a faster prefill would be the INT4 variant of Muse Glimmer.
3. **cuda-oxide is young.** It calls itself early-stage, and its FP16 instruction for Turing is untested. The trial is limited to one kernel for this reason.
4. **Without the bitwise comparison mistakes are harder to find.** Against this stand the selectable original kernels and tests whose limits are fixed beforehand.
5. **More of our own to maintain.** A fused kernel fits one model. New versions of the original bring kernels that then have to be compared again.
6. **The cards hang.** This happened once, on 2026-12-28, in the reference. If it happens again, the work stops and the user is told.

## 9. Questions for approval

1. **Goal.** Proposal: the targets of section 1, at least 1.15 × decode for Qwen4 and 0.8 for the first token after an image with Muse Glimmer.
2. **Criterion.** Proposal: the three tests of section 3 instead of bitwise equality for new kernels, the original's kernels stay selectable. After acceptance the new kernels are the default; until then the original's.
3. **Downloads for the trial and the tests.** Proposal: allow Rust 1.99.1, cuda-rust, Clang 21, the packages from crates.io, GSM8K and compute-sanitizer, about 450 MB plus the packages.
4. **Kernels of other projects.** Proposal: allow the sources of attention.rs and AmaFloat, 25 MB, and measure their matching kernels in the trial.
5. **The kernel of the trial.** Proposal: the matrix product for few rows, written in both languages. This is the approval for this one kernel; all others are asked for after building block 1.
6. **Sums in FP16.** Proposal: try the reference's switch for Muse Glimmer in building block 4 and decide with the numbers.
7. **Longer drafts for Muse Glimmer.** Proposal: not in this phase. By count they save at most 12 % of the steps in the parity texts; a tree of drafts may bring more, but needs an attention kernel that is easier to write after this phase.
