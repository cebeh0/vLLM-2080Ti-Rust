<!--
SPDX-License-Identifier: Apache-2.0
Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
based on upstream vLLM (github.com/vllm-project/vllm, Apache-2.0).
-->

# Phase plan (approved on 2026-12-19)

As of: 2026-12-19. Basis: [INVENTORY.md](INVENTORY.md), [ARCHITECTURE.md](ARCHITECTURE.md),
[BASELINE.md](BASELINE.md). The plan follows the phases of the assignment. Where the measurement does not
allow a phase in that form, the deviation is justified and marked as a question for approval.

## Deviations from the assignment that the findings force

| # | Assignment | Finding | Proposal |
|---|---|---|---|
| A1 | Phase 2: single GPU, greedy | Qwen4-35B-A3B NVFP4 occupies 12.85 GiB per GPU at TP2 (target plus draft), together about 25.7 GiB. That does not fit on a 22 GB card. There is no smaller Qwen4 variant in the profiles; other model families are out of scope | **Phase 2 runs directly with TP2 on both cards.** TP4/DCP2 stays Phase 4 |
| A2 | Parity with the reference in Phase 2, spec decode only in Phase 6 | The validated route uses DFlash2 (n=7). With spec decode the target model checks 8 tokens per forward. Other GEMM shapes mean other cuBLAS algorithms, so logits and with them tokens can differ | **Parity reference for Phase 2–5:** the same route in the same image, without spec decode, in mode `safe` (eager). From Phase 6 the reference is the validated route with DFlash2 in the respective mode. The derived reference is not a validated route and is not listed as one |
| A3 | Host targets after `nsys` | `nsys`/`ncu` are missing in the image and on the host. It was measured with the Torch profiler (CUPTI) and `/proc` | Targets below from this measurement. A follow-up measurement with `nsys` is optional and needs an installation on `ki-rig` |
| A4 | Precompile or rewrite Triton kernels per kernel | Two fork kernels have the context length as `constexpr` (up to 4096 variants) | Precompile with enumeration; rewrite only after a separate approval per kernel |
| A5 | No Python runtime dependency | The ahead-of-time build of the Triton and Humming kernels needs Python, Triton 3.8.0 and NVRTC 13.0 | Python only as a **build** dependency (container build), not at runtime |
| A6 | Phase 2: token IDs exact over 50 prompts | The parity reference is bitwise equal against itself only up to 2 048 tokens of context. Above that, `torch.ops._C.persistent_topk` selects the QSA blocks non-deterministically on SM75. With a fixed selection it is bitwise equal over all 50 prompts ([FINDINGS-PHASE2.md](FINDINGS-PHASE2.md), section 1) | **Chosen on 2026-12-19 (option A):** up to 2 048 tokens of context the criterion stays unchanged. Above that a replay test per module with the recorded block selection of the reference checks, plus an end-to-end comparison against the measured spread of reference against reference. Reference and port keep `persistent_topk`. **INT4 (decided on 2026-12-23):** the spread applies at every length, because the reference does not repeat itself there even below 2 048 tokens. **Since 2027-01-01** the port has the original's second kernel of v0.3.9 behind `persistent_topk` and repeats itself at every length ([FINDINGS-V039.md](FINDINGS-V039.md) §2). A6 stays for comparisons with v0.3.8 and older; with v0.3.10 all eight profiles are bitwise equal without it (§7) |

## Host targets (proposal)

The basis is the reference `fast` on `ki-rig` at 260 W (run `r1-baseline-fast`). The targets apply per route and mode. For throughput, the yardstick since 2026-12-23 is the reference of the same day, measured alternately, with at most 1 % distance in the median ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9, question 5).

`ki-rig` stays at 16 GB RAM (15 GiB usable, decision of 2026-12-19). The numbers below therefore apply to this hardware. Addendum of 2026-12-27: since the evening of 2026-12-19 it has been 64 GB. Port and reference have been measured anew on it, including the cold start without trace, and the comparison with the targets is in [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §24.

| Quantity | Reference | Target |
|---|---|---|
| Decode tok/s (4K/128, 32K/512) | 416.5 / 408.8 | ≥ reference |
| Prefill tok/s (4K/128, 32K/512) | 6 545 / 5 769 | ≥ reference |
| TTFT text (4K) | 0.626 s | ≤ reference |
| TTFT image (448 × 224) | 0.406 s (`r1`) / 0.532 s (`r6`), n = 1 per run | ≤ 0.8 × reference, measured as the median over several repetitions of both sides. In `normal`, `aggressive` and `safe` with DFlash2 the user accepted 0.81 to 0.82 on 2026-12-27 ([FINDINGS-PHASE6.md](FINDINGS-PHASE6.md) §24.4). For Muse Glimmer the target is ≤ reference for the time being, set by the user on 2026-12-29: with the reference's kernels 0.8 cannot be reached there ([FINDINGS-MUSE.md](FINDINGS-MUSE.md) §19.2). It stays a goal of the phase with new kernels |
| Server CPU per generated token (128/2048) | 7.04 ms (≈ 3 cores permanently busy) | ≤ 0.5 × reference |
| Startup time to `/health`, warm cache | 167 s | ≤ 0.8 × reference |
| Startup time to `/health`, cold cache | 387 s (measured only with Python trace, run `r2`; measure anew without trace) | equal to the warm value, because there is no JIT |
| KV capacity at `gpu_memory_utilization 0.95` | 1 130 528 tokens | ≥ reference |
| VRAM peak per GPU | 21 380 MiB | ≤ reference |
| Host RAM (RSS), sum of all server processes | 5 934 MiB in operation, 12 273 MiB sum of the individual peaks (run `r6`) | ≤ reference |

Upper bound for throughput gains with the same kernels, measured:
- Decode ≈ 1.09×
- Prefill ≤ 1.1×

Targets above that cannot be reached without other kernels and are therefore not part of the plan.

## Phases

Every phase ends green:
- `cargo clippy -- -D warnings`, `cargo fmt --check`, `cargo test`
- no `todo!`/`unimplemented!`/stub
- proof of parity or benchmark with the same scripts as the reference

There are small commits per work step on a branch of its own.

### Phase 1 – foundation: workspace, build, FFI

- Cargo workspace under `rust/`, crates as in [ARCHITECTURE.md](ARCHITECTURE.md) section 4.
- `vllm-sys`: `build.rs` calls CMake. It links against libtorch 2.14.0+cu130 from the reference wheel.
- **Loaded from the image**, not rebuilt (decision of 2026-12-19): vLLM `_C` and `_moe_C` (including custom all-reduce) as well as the Humming launcher.
  - These libraries need no Python. Their only Python symbol `PyModule_Create2` is never called.
  - The kernels are thus bitwise equal to the reference.
- Also loaded from the image (clarification of 2026-12-19, after checking the symbol tables): the fork libraries `qwen4_sm75_qsa_wmma`, `qwen4_sm75_dcp_direct_fp32` and `_vllm_sm75_nvfp4_marlin`. They register their operators via `TORCH_LIBRARY` and have not a single Python symbol.
- Built from source are:
  - Fork extensions GDN (`gdn_checkpoints.cu`) and QSA paged (`qsa_sm75_paged.cu`), without pybind block. Only these two image versions are pybind11 modules and need Python.
  - FlashInfer 0.7.3 modules `norm`, `sampling`, `topk`, `pcie_ipc_comm` as AOT
  - Cubin loader via the driver API
- NCCL comes as `libnccl.so.2` from the image.
- `kernels-aot`: build recipe for all Triton variants of the route (variant space enumerated per kernel) and the Humming cubins, with manifest.
- Proofs:
  - SHA-256 of the loaded image libraries equal to the files in the image
  - Machine code comparison of the self-built libraries against those of the image. The image contains no `nvdisasm`, so `cuobjdump -sass` does not work. Instead, the cubins extracted with `cuobjdump -xelf` are compared byte by byte.
  - Cubin hashes against the Triton and Humming caches of the reference
  - Load test of all kernels from a Rust test binary
- Output: list of the Triton kernels that cannot be precompiled completely, with size and time measurement → **approval** per kernel.

### Phase 2 – greedy with TP2, eager (deviation A1, A2, A6)

Completed on 2026-12-20. Result, deviation in the replay test and carry-over into later phases: [FINDINGS-PHASE2.md](FINDINGS-PHASE2.md), section 8.

- Loader (safetensors NVFP4/FP8 with the same reshaping as the reference), Qwen4 forward in Rust: GDN, QSA, HC, MoE/Humming, PLE/Engram with `disk_offload`, without draft for now.
- TP2 via custom all-reduce, FlashInfer PCIe IPC and NCCL as in the reference.
- Parity over 50 prompts against the derived reference (`safe`, without spec decode, without prefix caching):
  - Up to 2 048 tokens of context: token IDs exact under greedy, logits within the FP16 tolerance
  - Above that (A6): replay test per module with the recorded block selection, exact against the module outputs of the reference; end to end not differing more than reference against reference
- First: check reference against reference (determinism). If the reference differs from itself, I stop and document it. Checked on 2026-12-19, result and decision in [FINDINGS-PHASE2.md](FINDINGS-PHASE2.md), section 1.

### Phase 3 – sampling, KV variants, quant routes

Completed on 2026-12-21. Result, open confirmations and carry-over into later phases: [FINDINGS-PHASE3.md](FINDINGS-PHASE3.md), section 8.

- Sampling parameters and stop criteria as in the reference, including the Gumbel/top-k/top-p kernel path.
- FP8 KV (this route). Built, but validated only where the hardware is present:
  - NVFP4 KV (2 × T10)
  - INT4 W4A16 (2 × T10)
  - FP8 weights (4 × T10)
- Routes without target hardware keep the status "not validated".
- Since 2027-01-01 the three are no longer in the port ([the decision](#only-two-rtx-2080-ti-with-nvlink)).

### Phase 4 – TP4 / DCP2

Completed on 2026-12-21 with the status "built, not validated". Result, open items and carry-over into later phases: [FINDINGS-PHASE4.md](FINDINGS-PHASE4.md), section 10.

Plan approved on 2026-12-21: [PLAN-PHASE4.md](PLAN-PHASE4.md). Without four GPUs, building blocks 1 to 8 and 10 are built; building block 9 (parity on 4 × T10) follows with the hardware. Findings: [FINDINGS-PHASE4.md](FINDINGS-PHASE4.md). State per profile, across all phases: [STATUS.md](STATUS.md).

- Only with access to 4 × T10. Without this hardware the phase is built and listed as "not validated".
- Since 2027-01-01 it is no longer in the port ([the decision](#only-two-rtx-2080-ti-with-nvlink)), and building block 9 is dropped.

### Phase 5 – scheduler and HTTP server

Completed on 2026-12-23; the reservation for INT4 has been lifted since 2026-12-23 ([PLAN-PHASE6.md](PLAN-PHASE6.md) §9, question 6). Result and open items: [FINDINGS-PHASE5.md](FINDINGS-PHASE5.md), section 24; criteria and carry-over into later phases: section 22.

Plan approved on 2026-12-21, with all proposals: [PLAN-PHASE5.md](PLAN-PHASE5.md). Part A (engine), part B (text frontend), part C (images and vision tower). Findings: [FINDINGS-PHASE5.md](FINDINGS-PHASE5.md).

- Continuous batching, KV block manager with prefix caching and GDN state cache (`align`), `max_num_seqs`/`max_num_batched_tokens` from the profiles.
- OpenAI server (tokio/axum) based on `vllm-frontend-rs`, Qwen4 parser, image preprocessing pixel-identical to PIL.
- Benchmarks with `tools/profile_request.py` (method of the launcher).

### Phase 6 – spec decode, CUDA graphs, start modes

Completed for two cards on 2026-12-27. Acceptance and carry-over into Phase 7: [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md), section 25. Part E (TP4 with DCP2) was not started and is dropped ([the decision](#only-two-rtx-2080-ti-with-nvlink)).

Plan approved on 2026-12-23, with all proposals: [PLAN-PHASE6.md](PLAN-PHASE6.md). Part A (DFlash2 in `safe`), part B (`fast`), part C (`normal`, `aggressive`), part D (wrap-up for two cards), part E (TP4 with DCP2, only at the user's request). Findings: [FINDINGS-PHASE6.md](FINDINGS-PHASE6.md), building blocks 1 to 19 are done.

- DFlash2 (n=7), graphs via `at::cuda::CUDAGraph`:
  - `fast`: FULL_DECODE_ONLY
  - `normal`: PIECEWISE
  - `aggressive`: FULL_AND_PIECEWISE (upstream default)
  - `safe`: eager
- Parity and throughput against the validated route per mode.
- Demonstrate the host targets.

### Phase 7 – launcher, profiles, documentation

Plan approved on 2026-12-27, with all proposals: [PLAN-PHASE7.md](PLAN-PHASE7.md). Findings: [FINDINGS-PHASE7.md](FINDINGS-PHASE7.md), completed and accepted on 2026-12-27, see section 19.

- Launcher with `MODEL_DIR`, `PROFILE`, `MODE`, `GPU_DEVICES`, `TP_SIZE`, `NON_INTERACTIVE`. Reads `profiles/` unchanged.
- Documentation in English only (decided on 2026-12-27; the port has no Simplified Chinese versions). Benchmark numbers with model, KV, MTP, context and method.

### After Phase 7 – status page

Agreed on 2026-12-27 as a building block of its own, after the acceptance of Phase 7. Completed on 2026-12-28: [FINDINGS-STATUS-PAGE.md](FINDINGS-STATUS-PAGE.md). An open page costs no measurable speed. The reference's server has no such page; it is an addition of the port.

- One page of the server at `/dashboard`, on the server's port: no further service, nothing loaded from the internet. On by default, `DASHBOARD=0` turns it off.
- **Per card:** temperature, fan, power and power limit, clocks, load, memory, reason for throttling, all from NVML. **Machine:** CPU load, RAM, and the CPU temperature if it can be read in the container. **Server:** tokens per second, running and waiting requests, KV cache usage, prefix cache hits, acceptance rate of the draft model.
- Display only: no control of limits or fans, no text of requests or answers. Reachable like the API: only locally without the LAN setting, and with an API key the data needs the key.
- The sensors are read only while a page is open. A measurement has to show that this does not cost throughput.
- `/metrics` stays as in the reference, so the sensor values are not in it. Long-term history and alerts are not part of this; Prometheus can read `/metrics`.

### Phase 8 – Muse Glimmer 1.5 30B, basic version

Plan of 2026-12-28, approved the same day: [PLAN-MUSE.md](PLAN-MUSE.md). One route on 2 × 2080 Ti 22 GB: NVFP4 weights, FP8 KV, DFlash2, text and images, compared with the fork's `v0.3.8`. Qwen4 stays unchanged. Completed and accepted on 2026-12-29. Results: [FINDINGS-MUSE.md](FINDINGS-MUSE.md), the criteria against the evidence in its §22.

### Setup in one line

Agreed on 2026-12-28, done on 2026-12-29: [`rust/setup.sh`](../../rust/setup.sh), described in [`rust/README.md`](../../rust/README.md#setup-in-one-line). It asks for the model and its directories and then starts the server with the launcher's defaults, so the launcher does not ask again. It offers the profiles of the two NVFP4 checkpoints that start on two 2080 Ti: 1×1M, 2×524K and 3×300K for Qwen4, and the one of Muse Glimmer. INT4 and NVFP4 KV stay with the steps by hand. There is still no ready-made image of the port, because it would hold NVIDIA's libraries.

Tried on ki-rig, piped like `curl | bash`, but for the published line with the repository from a local copy, the checkpoints already there and the build caches of Docker in place:

| Run | Result |
|---|---|
| Muse Glimmer with Meta's checkpoint, empty directory, the image built here | server runs after 6:41 min |
| Qwen4 1×1M, empty directory, the image weicj publishes, own Rust and CMake, draft model downloaded | first try stopped at the kernels, see below; the second one went on and the server ran after 10:16 min |
| The same again while the server runs | 2 s, builds nothing, says that a server is running |
| Muse Glimmer on top, with the image weicj publishes | server runs after 2:48 min, the image holds both routes |
| The published line with its address on GitHub, Muse Glimmer, empty directory, the image built here | server runs after 5:31 min |
| Downloads: continued, damaged, wrong checksum | go on, are loaded again, are refused |

**Found on the way:** with any other build of the reference image than the one on ki-rig, `kernels.sh` refused its own kernels, because ptxas writes the dates of the source files into them ([FINDINGS-PHASE1](FINDINGS-PHASE1.md) §7). The version published on 2026-12-28 had this error until the push of 2026-12-29: its quick start worked only with the image from the test machine. All machine code is the same, and the comparison now leaves the dates out.

Not tried: a machine without Docker images (the whole 10 GB), the download of a whole checkpoint, another distribution.

**Extended on 2026-12-30, at the user's wish:** on Ubuntu the setup also installs what the system lacks, from git to the driver. It shows the commands and asks first; `--install` is the yes in advance. How it behaves is in the [wiki](wiki/Installation.md#a-new-ubuntu).

| Tried | Result |
|---|---|
| [`test_setup.py`](../../rust/scripts/test_setup.py): pretended machines, 8 tests, part of `check.py` | pass |
| A fresh Ubuntu 26.04 in a container, piped like `curl \| bash`, with a user who needs a password for sudo; answer `n` | changes nothing |
| The same with `y` | git, Docker 29.10.2 and the NVIDIA runtime 1.20.3 installed in half a minute, the repository fetched, and the setup goes on in the new group `docker` up to the question before the downloads |
| A second call with `--check` | finds everything there |
| Without a driver, `--check` | offers the driver and says that a reboot is needed |

The first try found an error that the pretended machines had not: Ubuntu's own package lists mention `docker-ce` without having it, so the setup took Docker's source for known and left it out. It now asks for a version that can be installed, and a test covers it.

**Found while preparing version 0.1.0:** with an installation already there, the setup went on with it even if another version was asked for, and said nothing. It now stops and names the commands that change the version. After the installation of a version the documented `git pull` failed as well; `git pull origin main` works in both cases. A test does all of this with a real repository.

**Not tried: the driver on a newly installed machine, with the reboot.** The container shares the kernel of the test machine and its Docker service, so starting Docker for the first time is not tried either. Ubuntu recommends driver 620 for the cards today; its installation was only simulated, and the port has not run with it.

### Later – the wiki

Wished by the user on 2026-12-30: a wiki on GitHub that is brought up to date with every push. Its twelve pages are in [`wiki/`](wiki/README.md), and `rust/scripts/wiki.py` checks and publishes them together with `main`. It stays with this script and is no GitHub Action, so that no program on GitHub gets the right to write.

### Later – new releases of the original

**v0.3.8 is merged** since 2026-12-30, 263 commits without a conflict; every file of the original is unchanged. The port changed only where the release moved something:

- **Profiles** are sorted by model and no longer by cards. The six of Qwen4 the port has kernels for are the same byte for byte. The port uses the new names, and the launcher still takes the old ones, as the original's does.
- **Kernel sources** of Qwen4 are now in `docker/sm75/runtime/qwen4`, also the same byte for byte.

Checked on the test machine the same day: the kernels of the moved recipe `fp8kv1x` came out identical (305 of 305), all tests that touch the changed code pass (server and launcher, `vllm-sys`, the draft and multi-request tests of `vllm-runner`, the four crates for the CPU), the new runtime image starts Qwen4 under its new and its old profile name and Muse Glimmer, and with `NEW_KERNELS=none` it gives the original's 8 532 tokens of the 32 short prompts bit for bit. The tests of `vllm-model` and the long ones of `vllm-runner` were not repeated, because nothing they run on has changed.

**The release's two new profiles of Qwen4 are ported** the same day: NVFP4 KV cache for 2 × 22 GB, 1×1M and 2×524K ([FINDINGS-NVFP4KV.md](FINDINGS-NVFP4KV.md)). Their reference is v0.3.8. Measured at 260 W the same evening they write their answers 1.12 times as fast as the original. New in the release and not in the port, as far as it concerns its models: activation steering, and for Muse Glimmer the kernels for INT4 weights, `VLLM_DFLASH_PREP_SEQ_LENS` and `VLLM_SWA_NEXT_TURN_RETENTION`.

**The other six profiles of Qwen4 are compared with v0.3.8** since 2026-12-31 ([FINDINGS-V038.md](FINDINGS-V038.md)): the release gives the same answers as v0.3.5-post8, at the same speed with one request at a time, and the port matches it. Two defaults of the release the port does not take over for them, as the user decided on 2026-12-31. It keeps its own pace of long prompts beside other answers, which gives more output in all. And prefix caching on the T10 profile with NVFP4 KV stays off: the T10 profiles are no longer a focus, and the two that run stay as they are.

**How further releases are handled:** every new release of weicj's fork is looked through for what concerns the port's models: kernels, bug fixes, new models. Only that is taken over. As the user decided on 2027-01-01, comparisons and tests are repeated only for the models for which the release can actually change something.

**v0.3.9 is merged** since 2027-01-01, without a conflict ([FINDINGS-V039.md](FINDINGS-V039.md)). Taken over: the repeatable block selection of Qwen4, the new INT4 kernel of Muse Glimmer, and scales for the FP8 KV cache from a file.

**v0.3.10 is merged** since the same day; it came in the place of the announced `v0.3.9-post1`. With its image came the rest: the new rejection sampling, the attention kernel without fast math, and one image to build both models from. All eight profiles for two cards with 22 GB were compared with it and are bitwise equal at every length, so deviation A6 is not needed with this reference. Measured at 260 W in the night to 2027-01-02, answers are written 1.24 to 1.25 times as fast as by v0.3.10 with an FP8 KV cache of Qwen4, 1.12 times with an NVFP4 KV cache, and with Muse Glimmer 1.24 times (NVFP4 weights) and 1.17 times (INT4 weights).

### Phase 9 – new GPU kernels

**Completed, accepted by the user on 2026-12-30** ([FINDINGS-KERNELS.md](FINDINGS-KERNELS.md), section 12). Agreed on 2026-12-27 as a phase of its own, after the basic version of Muse Glimmer 1.5 30B. The plan is in [PLAN-KERNELS.md](PLAN-KERNELS.md), approved on 2026-12-29 with all seven proposals; building block 1 is done ([FINDINGS-KERNELS.md](FINDINGS-KERNELS.md)), all nine kernels of its list approved the same day. Building blocks 2 (quality tests with their limits) and 3 (trial Rust against C++) are done as well. On 2026-12-29 the user decided that the kernels are written in CUDA C++. All but one of the nine are built (K6 is not worth it), keep the limits of all three quality tests and are the default since the acceptance; the original's kernels stay selectable (`NEW_KERNELS=none`) and with them the answers are bitwise those of before. Measured at 260 W on 2026-12-30, the decode in `fast` is 1.25 times as fast as the reference's with Qwen4 and 1.26 times with Muse Glimmer; no route is slower in any mode. The first token after an image of Muse Glimmer stays at 0.94 of the reference's time. The extension of the Qwen4 kernels to three and four requests at a time, approved on 2026-12-29, is built and keeps the limits; it makes such a decode step 1.13 times as fast in the trace. Sums in FP16 for Muse Glimmer, which read prompts in about three quarters of the time but miss one limit narrowly, are an option that is off by default (`FP16_SUMS=1`). The rest of this section holds what was agreed and read before the phase.

**What is to be expected for Qwen4** (1×1M in `fast`, computed from the trace `r2-trace-fast` of Phase 0, not measured with new kernels):

| Step | Decode, estimate | Decode, bound | Answers |
|---|---:|---:|---|
| New kernels, same weights | 1.15–1.3× | 2.2× | close, no longer bitwise equal |
| In addition the remaining FP16 weights in 4 bit | 1.5–1.8× | about 4× | change; quality has to be checked, needs a new checkpoint |
| Only the LM head in 4 bit | about 1.08× | – | change slightly |

The bound counts only the reading of the FP16 weights at the card's 616 GB/s and today's time of the experts. For the prefill the rough estimate is 1.2–1.5×, at best about 2×.

**Where a decode step of 18.7 ms goes** (8 tokens, one rank):

| Part | Time | Remark |
|---|---:|---|
| FP16 matrices through cuBLAS | 8.1 ms | 3.57 GB of weights; the LM head reaches 531 GB/s, small matrices 200 to 370 GB/s |
| Small kernels (glue of the hyperconnections, copies, GDN, QSA) | 5.1 ms | about 2 200 kernels per step in total, many of 2 to 3 µs; fusing them is the main lever without changing weights |
| Experts (Humming) | 2.7 ms | |
| Gaps between kernels inside the graphs | 1.4 ms | |

The rest is communication and host. In the prefill of 32 768 tokens QSA takes 25 % of the kernel time, the FP16 matrices 24 %, GDN 16 % and the experts 14 %.

**In which language.** Agreed on 2026-12-28: before the other kernels, one important kernel is written twice, in Rust with cuda-oxide and in CUDA C++, with the same algorithm, and both are measured on the two 2080 Ti. If Rust is as fast, the new kernels are written in Rust, otherwise in C++. The assignment had ruled out kernels in Rust; this trial is an exception from that for new kernels only. Which kernel it is follows from the new trace; a matrix product in FP16 for a few rows is the obvious candidate, as it has the largest share above.

[cuda-oxide](https://github.com/NVIDIA/cuda-rust) is the part of NVIDIA's CUDA Rust that compiles Rust to PTX. Read on 2026-12-28 at release 0.5, nothing of it tried:

- It supports SM75 with driver 580. Its catalog has the matrix instructions that Turing knows: FP16 `m16n8k8`, INT8 `m8n8k16`, INT4 `m8n8k32`. The overview in its book names the FP16 instruction `m16n8k16` for Turing, too; the source requires SM80 for it.
- The source marks the FP16 instructions for `m16n8k8` as not yet executed on a card (`runtime_validation = "unexecuted"`), and there are no measurements on Turing.
- It calls itself an early-stage research project. It pins Rust 1.99.1 with a compiler backend of its own and needs the CUDA Toolkit 13 and Clang 21, so it can only be a build tool next to the port's toolchain. The toolkit is already in the build image (13.0.88, looked up on 2026-12-29); the other downloads need an approval.
- The other half, cutile-rs, requires SM80 and is of no use here.

**Projects to learn from.** All three were found on 2026-12-29 and only read, in part; nothing was built or measured.

[attention.rs](https://github.com/guoqingbao/attention.rs) (MIT, named by the user) is a library of CUDA kernels for Rust and the closest one of the three. The server built on it, [xInfer](https://github.com/guoqingbao/xinfer), lists Qwen4-35B-A3B with DFlash2 and Muse Glimmer 1.5 30B among its models.

- It names SM75 as supported, with FP16 and the matrix instruction `m16n8k8`. The cards it lists as tested are V100, A100, Hopper and RTX 5090, no Turing card.
- It has kernels for the hyperconnections and QSA of Qwen4 and for GDN, attention over an FP8 KV cache, and NVFP4 matrix products with a path for cards before SM80. The hyperconnection kernel does norm, projections and mixing in one step and also takes FP16; its faster variants for single tokens take BF16 only.
- It adds up in FP32 where the reference uses cuBLAS or rounds in between, so its results will not be bitwise equal.
- Its attention for FP8 KV on SM75 is of interest for the prefill of Muse Glimmer.

**Proposed, not decided:** before a kernel is written, the matching one from attention.rs is built for SM75 and measured on the 2080 Ti against the present one. If it is faster, it is the starting point, also as the C++ side of the trial above. This needs a download of its sources, about 2 MB.

[pegainfer](https://github.com/pegainfer-project/pegainfer) is an inference engine in Rust and CUDA without PyTorch and Python (Apache-2.0, found through awesome-rust). It has kernels of its own for Qwen3.8-Flash-Next, whose architecture has the parts of Qwen4-35B-A3B that cost time above: hyperconnections, QSA with its block selection, the routing of the experts, the n-gram layer. Only the headers of these files and part of its report were read, nothing was built:

- Several steps are fused into one kernel that rounds at the same places as the original. Where that works here, a new kernel could stay bitwise equal to the reference, and the comparison would not be lost.
- They are written for BF16 and cards from SM80 on. Turing has no BF16, so nothing runs here as it is. Most of them state that they use only plain instructions and would have to be rewritten for FP16; the grouped matrix product of the experts uses CUTLASS with an SM80 setting and is no candidate.
- Its speeds are from newer cards and say nothing about the 2080 Ti.
- Code that is taken over keeps its origin and license note.

[AmaFloat](https://github.com/AmaLS367/AmaFloat) (Apache-2.0, named by the user) keeps BF16 weights losslessly compressed on the card and unpacks them while computing. It reports speeds on a Tesla T4, which is SM75 like the 2080 Ti:

- The compression itself is of no use for the speed here: where a model also fits uncompressed, the T4 is 10 to 23 % slower with it by the project's own numbers, because Turing has little compute per byte read. The experts are in 4 bit already.
- One small kernel is of interest, `df_gemv` in `crates/amafloat-engine/kernels/dflash.cu`: a matrix product for a few rows that reads every weight once. The project replaced cuBLAS with it on the T4 for products with 8 rows, and a draft went from 78 to 18 ms. That factor does not carry over: its cuBLAS calls were in BF16 and reached 30 to 55 GB/s, those of the port are in FP16 and reach 200 to 370 GB/s for small matrices. But the shape is that of the largest item in the table above. If all FP16 matrices reached the 531 GB/s of the LM head, a step of Qwen4 would take about 17.3 instead of 18.7 ms. The kernel adds up in FP32, so the results would not be bitwise equal.

**More from the draft model of Muse Glimmer.** Proposed on 2026-12-29, not decided. The idea comes from [glimmer-rs-5090](https://github.com/jbrower95/glimmer-rs-5090), a Rust and CUDA server for this one model on one RTX 5090, named by the user. It names no license, so no code can be taken from it, and its kernels need instructions that only the newest cards have. What does not depend on the card is how it uses the draft model:

- **Longer drafts.** The draft model of Muse Glimmer is made for blocks of 16, that is up to 15 drafts per step. The original sets 7 on every DFlash2 route, and so does the port; the draft model of Qwen4 cannot do more. Counted in the reference's recordings (`fast`, 50 texts, greedy): 19 % of the steps accept all seven drafts, and only there more of them can help. At best that saves 12 % of the steps, 25 % for the group with the longest runs and 7 % with sampling, while every step gets more expensive. Texts that repeat, like the benchmark's, would gain more.
- **A tree instead of a chain.** 45 % of the steps accept one draft or none. There glimmer-rs-5090 lets the model check several alternatives at once, 31 guesses in one step up to 32,768 tokens of context. This aims at the most frequent case, but it needs an attention kernel in which every row sees only its own branch. The gain is not estimated.
- **Longer only where it pays.** [RustingStrata](https://github.com/RustingStudio/RustingStrata), a server in Rust for GGUF models, named by the user, changes the length while it runs: the block doubles after a full match and shrinks after misses. Counted in the same recordings with 15 drafts only in the step after a full one: 7 % fewer steps, 4 % with sampling, 1 % with images. Only 13 % of the steps are long ones, and it pays as long as such a step takes less than 1.56 times as long as a normal one; with 15 drafts in every step the limit is 1.13 times. This assumes that the longer draft guesses as well as two short ones, so it is an upper bound. RustingStrata's license asks that copies keep that license, so only the idea can be used, no code.
- All three change the shape of a step and with it the rounding, so the answers are no longer bitwise those of the reference. The speeds of glimmer-rs-5090 are from an RTX 5090 and say nothing about the 2080 Ti.

**Conditions:**

- Every kernel needs the user's approval before it is written.
- With new kernels the bitwise comparison with the reference is lost, except where a kernel only fuses steps and keeps their rounding. For the others the phase needs another criterion first, for example the spread of the reference plus a quality test.
- A goal for Muse Glimmer is the first token after an image in 0.8 of the reference's time, which this phase takes over from Phase 8. Today it is 0.95 in `fast`. Roughly estimated the prefill of a short prompt has to become 1.2 times as fast for that; whether it can is not examined.
- The first step is a new trace of the port itself, for Muse as well. For the INT4 variant of Muse the fork has a proposal with a new attention kernel ([weicj/vLLM-2080Ti-Definitive#345](https://github.com/weicj/vLLM-2080Ti-Definitive/pull/345)); its author reports 111 instead of 18 tokens/s at 132K context on 2 × 2080 Ti. This is not checked here.

### Phase 10 – Muse Glimmer 1.5 30B with INT4 weights

**Completed, accepted by the user on 2027-01-01.** Chosen on 2026-12-31, and the plan approved the same day: [PLAN-MUSE-INT4.md](PLAN-MUSE-INT4.md), results in [FINDINGS-MUSE-INT4.md](FINDINGS-MUSE-INT4.md). It is about faster prompts; the decode was expected to be slower at first than what the port has with NVFP4.

**Result:** the answers are those of the original bit for bit with its kernels. Prompts are read 2.2 to 2.4 times as fast as with NVFP4 weights, as quickly as by the original, and answers are written 1.20 times as fast as by the original, 1 to 3 % slower than with NVFP4 weights.

### Only two RTX 2080 Ti with NVLink

**Decided by the user on 2027-01-01:** the repository is adapted so that its focus is two RTX 2080 Ti with NVLink and nothing else. Done the same day:

- **Taken out of the port:** the code for four cards (TP4, DCP2, FP8 weights of Qwen4's experts, the simulated run), the T10 profile with NVFP4 KV (1×208K) and the one with INT4 weights of Qwen4 (1×420K), with their kernels, tests and recordings' recipes. One commit each, so that one alone can come back. What was known about them is in [STATUS.md](STATUS.md#what-is-no-longer-in-the-port).
- **Not touched:** the original's own files, among them its profiles for other cards, so that new releases can be merged without conflicts; and the findings and plans of earlier phases, which are records.
- **Qwen4 with INT4 weights** could come back as a profile of the port's own for 2 × 22 GB. That is not planned.

### Later – NVFP4 checkpoints of Qwen4 in another packing

Planned by the user on 2027-01-01 for the time after v0.3.10 is done; not started, nothing downloaded. The occasion is [Agent-Venus-35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B), a finetune of Qwen4-35B-A3B for agents, whose `config.json` has the sizes of the base model. What is known is from the model cards and configurations only:

- The original checkpoint is not quantized and has 113.6 GB, too much for the two cards. [IteraCompute/Agent-Venus-35BA3B-NVFP4](https://huggingface.co/IteraCompute/Agent-Venus-35BA3B-NVFP4) (46.9 GB) has the routed experts in NVFP4 and the N-gram table in FP8, like the checkpoint in use here, but packed as `compressed-tensors` (`nvfp4-pack-quantized`).
- Launcher and loader know NVFP4 for Qwen4 as written by ModelOpt only. They would have to learn the other packing; its tensor names were not looked at yet.
- There is no DFlash2 draft model of its own for the original's format. The one for the base model should run, with how many accepted drafts has to be measured.

### Later – more checks of the code

On 2026-12-29 the user asked to take [rustoria](https://github.com/uswuth/rustoria) into account, a collection of rules and checklists for Rust code written by AI agents (MIT, release of October 2026). It is guidance and no library, so nothing of it is copied or installed. Its lists for unsafe code, audits, production, tests and performance were compared with the port:

- **Already so:** unsafe code only in `vllm-sys`, one operation per block with its reason, enforced by lints; no `todo!`; blocking work off the async threads; few dependencies, each approved. The places outside of tests that panic on purpose (`expect`, `unreachable!`, `panic!`) were looked through in server, parsers and image code: they rest on a check shortly before them, and none was found that a request reaches. Indexing and arithmetic were not looked at then; since 2027-01-01 the runs with damaged input cover them.
- **Done on 2026-12-29, right after Muse Glimmer:** the first check of the 94 foreign packages in `Cargo.lock`, 74 of which end up in the two programs.
  - **Known vulnerabilities: none.** cargo-audit 0.23.0 with the RustSec database of that day (1,699 entries) reports no vulnerability and no warning, for example about packages that are no longer maintained. As a counter-check it does report an old `rustls` and an old `time`.
  - **Origin:** all come from crates.io. None was withdrawn, and all checksums are those of the index.
  - **Licenses:** all are permissive: MIT, Apache-2.0, BSD, ISC, Zlib, Unlicense or Unicode-3.0, often to choose from. None demands that the port's own code gets another license. The runtime image holds the texts of all 74.
  - **Newer versions** of the same series exist for ten packages. None of them fixes a known vulnerability, so nothing was updated.
  - **Not covered:** errors nobody has reported yet, and everything that is no Rust package, above all libtorch, NVIDIA's libraries and the system libraries in the runtime image. The check counts for this day; it has to be repeated before a release and when `Cargo.lock` changes.
  - **Repeated on 2026-12-30 for version 0.1.0,** with the database of that evening (1,712 entries): no known vulnerability, no warning, nothing withdrawn, all checksums as in the index. `Cargo.lock` holds the same 94 packages.
- **Done on 2026-12-30:** a check on GitHub for formatting and the tests that need neither cards nor models ([`check.py`](../../rust/scripts/check.py)). It also runs before every push to `main`. The user turned Actions on the same day.
- **Done on 2027-01-01, chosen by the user:** random and damaged input for everything that reads foreign data, from JSON to the running server, and the list for unsafe code. Nine errors were found and fixed; the one that matters is that a single request could end the server, in the original as well. The port now refuses such requests, a deliberate deviation. Results in [FINDINGS-CODE-CHECK](FINDINGS-CODE-CHECK.md). No tools were needed for it.
- **Missing, proposed:**
  1. deliberate errors in the code that the tests have to notice (cargo-mutants);
  2. new kernels run once under NVIDIA's compute-sanitizer, which finds wrong memory accesses and races on the card. The idea comes from [CuRust](https://github.com/hasheramin5-cyber/CuRust), a library the user named on 2026-12-29, which does the memory part on two T4, cards of the same generation. The tool belongs to the CUDA Toolkit and was not found in the usual places of the reference's image. CuRust itself is of no further use here: its only kernels add vectors.
- **Not taken over:** more crates for logging, errors and secrets, and compiler settings for speed. The server needs a twentieth of the reference's CPU time, and the cards decide the rest.

The tools for both are downloads and need an approval. [awesome-rust](https://github.com/rust-unofficial/awesome-rust), a list of Rust projects the user named the same day, was searched for more: the tools for this section are in it, and one project that matters for the new kernels, see above.

### Version 0.1.0

Prepared in the night to 2026-12-31, after the steps in [`rust/README.md`](../../rust/README.md#a-new-version). What was checked on the state that becomes the version; after the tests only the setup, two tools and documents changed:

| | |
|---|---|
| All tests, with the cards one after another | 592 passed, none failed or left out: `vllm-sys` 93, `vllm-model` 114, `vllm-runner` 122, `vllm-server` 59, `vllm-launcher` 33, the other four crates 171 |
| Foreign packages | no known vulnerability, see above |
| Long chats that are compacted, several at a time | no request failed on 3×300K, 2×524K and 2×524K with NVFP4 KV ([FINDINGS-NVFP4KV](FINDINGS-NVFP4KV.md) §5). Tried because a user reported a crash in this situation, without saying whether it was the original or the port |
| The setup with a tag | a wrong version on an old installation is refused, the way to change it works, see above |

The version has no file to download. The runtime image is built on the user's machine, because it holds NVIDIA's libraries.

## Questions for approval

1. Tensor layer (a): libtorch 2.14.0+cu130 via our own C ABI layer, no tch-rs, no cudarc.
2. Deviations A1–A5, in particular the derived parity reference without spec decode for Phase 2–5.
3. Host targets as proposed.
4. Procedure for runtime kernels: ahead-of-time build with the reference compiler; rewrite only after individual approval.
5. Frontend: reuse `vllm-frontend-rs` from upstream, port the Qwen4 parser.
