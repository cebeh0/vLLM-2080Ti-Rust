# Rust port – Phase 0: findings and approval questions

As of: 2026-12-19 · branch `rust-port/phase0-inventory` · checkout: tag `v0.3.6`
(`9417cabcc7`, default branch `0.3.x`) · reference for measurement and trace:
`v0.3.5-post8` (section 7)

The basis of this project is vLLM (Apache-2.0) and
`vLLM 2080 Ti Definitive Edition` by `github.com/weicj`. License and
copyright notices of both are retained in all derived files.

## Status

The approval questions are answered (section 7). Phase 0 was at first
**stopped**, according to the working rule "if an acceptance criterion is not
achievable: stop, document the finding with measured values, ask".
After the decisions, the measurement ran on `ki-rig` (section 9).

| Phase 0 step | Status | Result |
| --- | --- | --- |
| 1. Read docs, profiles, scripts | done | – |
| 2. `INVENTORY.md` by trace | done | [INVENTORY.md](INVENTORY.md) |
| 3. `ARCHITECTURE.md` | done, approved | [ARCHITECTURE.md](ARCHITECTURE.md) |
| 4. Measure baseline | done (route 2 × 2080 Ti) | [BASELINE.md](BASELINE.md) |
| 5. Submission for approval | approved on 2026-12-19 | [PHASE-PLAN.md](PHASE-PLAN.md) |

## 1. Starting situation in the work folder

`D:\vllm-rust` was empty (only `.claude`), no Git checkout. I checked out the
fork there: remote `origin` = `github.com/weicj/vLLM-2080Ti-Definitive`,
default branch `0.3.x`, HEAD = tag `v0.3.6` of 2026-12-18. Work is done on
`rust-port/phase0-inventory`.

## 2. Deviation 1: The repo structure from the assignment exists only on `0.2.x`

| Named in the assignment | `0.3.x` / v0.3.6 (default, current) | `0.2.x` / v0.2.2-post3 and `dev` |
| --- | --- | --- |
| `vllm/` | missing | present, 3 082 files |
| `csrc/`, `cmake/`, `CMakeLists.txt` | missing | present, `csrc/` 238 files |
| `rust/`, `build_rust.sh`, `rust-toolchain.toml` | missing | present, `rust/` 458 files |
| `benchmarks/` | missing | present |
| Build | Docker overlay | native build |
| Last commit | 2026-12-18 | 2026-10-01 (`dev`: 2026-09-27) |

**How `0.3.x` is built.** `build.sh` only calls `docker build`.
`docker/sm75/Dockerfile` takes the official image
`vllm/vllm-openai` nightly `0.36.0rc1.dev217` (digest pinned in
`PROJECT_RELEASE.env`, upstream commit `124544149d`) and patches its
`site-packages`:

- 17 numbered patches in `docker/sm75/patches/` (FlashQLA, FlashInfer,
  TurboQuant, Marlin FP8 W8A16, DFlash, Humming NVFP4 and others),
- model-specific overlays `qwen4/`, `nemo/`, `inkling/`, `qwen-flash/`,
  `deepseek-v41/`, `marlin/`,
- FlashQLA-SM75 (`tools/flashqla_sm75_patches/gdn_forward.cu`), compiled at
  build time via `torch.utils.cpp_extension`,
- Inkling sources from `lvb-s/vllm-inkling-sm75` and the GGUF plugin are
  downloaded at build time.

In total, `docker/sm75/` and `tools/flashqla_sm75_patches/` comprise about
21 000 lines. The actual Python and C++ source code of the reference for
`0.3.x` is therefore **not in the repo** but in the image: upstream commit plus
these overlays. An inventory for `0.3.x` must be built against the image
content.

**`rust/` on `0.2.x` does not belong to the fork.** It is upstream vLLM's
`vllm-frontend-rs` (Apache-2.0): an OpenAI-compatible axum server with chat
templates (minijinja), tokenizer and incremental detokenizer as well as
reasoning and tool parsers. It talks to the Python engine core via ZMQ and
MessagePack and is activated with `VLLM_USE_RUST_FRONTEND=1`. So for the
scope item "HTTP server, tokenizer, chat templates" a Rust implementation
already exists that can be taken over. I have not checked whether the v0.3.6
image ships `vllm-rs`.

## 3. Deviation 2: The available hardware is not target hardware

Measured on 2026-12-19 with `nvidia-smi`, `wsl` and `Get-Command`:

| Feature | Available | Required (README, profiles) |
| --- | --- | --- |
| GPU | 1 × GeForce RTX 3080 | 2/4/8 × Turing: 2080 Ti 22G, T10 16G, … |
| Compute capability | 8.6 (Ampere) | 7.5 (Turing) |
| VRAM | 10 240 MiB | 16 or 22 GiB per card |
| Driver | 621.47, CUDA UMD 13.5, WDDM | compatible with CUDA 13.2 |
| Operating system | Windows 11 Pro 26300; WSL2 Ubuntu (kernel 5.15.167.4) sees the same GPU | Linux, Docker, NVIDIA Container Toolkit |
| Software | nvcc 12.9 (Windows), Docker Desktop (stopped); no cargo/rustc, cmake, ninja; no PyTorch in WSL | the image provides PyTorch and CUDA 13.2 |

What follows from this:

- **No documented route fits into 10 GiB.** The smallest configuration
  is 2 × T10 with 32 GiB together.
- **SM86 is not SM75.** According to `AGENTS.md`, the SM75 patches are limited
  to SM75. On SM86, vLLM selects other kernels and backends. A trace there
  does not show the hot path of the documented routes. It would be a
  presumption that only looks like a measurement.
- **TP2 and TP4 are not possible with one GPU.**
- Therefore the trace for `INVENTORY.md`, the baseline and later the
  parity tests cannot be carried out on this machine.

## 4. Deviation 3: The 300 % target is above the physical limit

**Principle.** According to the scope, the kernels (Marlin, CUTLASS, FlashInfer,
FlashQLA, SM75 patches) stay unchanged, and the results must be identical.
So the GPU work per step stays the same. A Rust host can only shrink the
gaps between kernels. It follows:

> Speedup ≤ wall time / GPU busy time of the reference. For 300 %, the GPU
> in the reference would have to be idle at least 2/3 of the time.

In decode, the reference already uses FULL_AND_PIECEWISE CUDA graphs (README,
v0.3.6). These remove the largest part of the host overhead already today.

**Decode upper bound for Qwen3.8-27B (dense).** The assumptions are
deliberately chosen in favor of the port:

- only weight reads are counted: no FP16 `lm_head`, no KV cache,
  no draft model, no all-reduce;
- theoretical bandwidth according to the README;
- 100 % acceptance, that is, 8 tokens per target forward with DFlash2 with `n=7`.

NVFP4 computes with 4.5 bits per weight (E2M1 plus one FP8 scale per 16 values).
The 2 × 2080 Ti profile `qwen38-27b/w4a16/dflash2-fp8kv-1x262K-text-image.env`
sets `MODEL_VARIANT=nvfp4`, matching the README.

| Route (README) | Reference decode | Bytes per forward ≥ | Bandwidth | Forwards/s ≤ | Upper bound tok/s | Upper bound / reference | 3 × reference |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 × 2080 Ti, NVFP4, 1 × 262K | 220 | 15.19 GB | 1 232 GB/s | 81.1 | 649 | **2.95 ×** | 660 |
| 4 × T10, NVFP4, concurrency 1 | 304 | 15.19 GB | 1 613 GB/s | 106.2 | 850 | **2.80 ×** | 912 |
| 4 × T10, FP8, 1 × 262K | 211 | 27.00 GB | 1 613 GB/s | 59.7 | 478 | **2.27 ×** | 633 |

Even under these unrealistically favorable assumptions, 3 × is above the
bandwidth limit on all three dense routes. Real effects such as `lm_head`,
KV reads, draft costs, acceptance below 100 % and achievable instead of
theoretical bandwidth lower the limit further.

**Prefill.** 2 × 2080 Ti with 1 370 tok/s at 4K means at least
2 × 27 · 10⁹ FLOP per token, that is, 74 TFLOPS. That is 32.5 % of the
227.7 TFLOPS named in the README, which apply to FP16 accumulation. 3 × would
be 222 TFLOPS, that is, 97.5 % of the theoretical peak. If the GEMMs
accumulate in FP32, GeForce Turing computes at only half rate; 3 × would then
be at 195 %. On 4 × T10 (Tesla, without halving), 3 × would correspond to
about 67 % of the peak. That is not ruled out by the arithmetic, but it
requires the reference to be idle two thirds of the time in prefill, although
large GEMMs run there.

**MoE routes** (Qwen4-35B-A3B, Qwen3.6-35B-A3B, Inkling 2 Mini, NemoChonk,
Flash Next): No limit can be drawn from README data alone, because the
expert activation during verify is not documented. The host share there is
presumably higher because of the small active parameter count. This must be
measured with `nsys` on target hardware: GPU busy share per decode step.

**Conclusion:** For the dense Qwen3.8-27B routes, "at least 300 % throughput"
with identical kernels is physically not achievable. The acceptance criterion
cannot be met in this form.

**Additional risk with exact token parity.** The reference uses
`torch.compile` and Inductor. The Triton fusion kernels generated there are
created at runtime and would be replaced in the port. A deviation of just
1 ULP can flip the argmax with greedy over long sequences. Exact token
equality over 50 prompts is only realistic if these kernels are taken over
bitwise equal, for example as cubins exported in advance. This belongs in the
inventory.

## 5. Extent of the validated routes (`0.3.x`)

Counted from `profiles/**/*.env`:

- **71 validated and 11 experimental profiles.** Hardware: 2 × 2080 Ti (29),
  2 × T10 (13), 4 × T10 (28), 8 × T10 (1).
- **6 model families:** Inkling 2 Mini (25), Qwen3.8-27B (25),
  Qwen4-35B-A3B (12), NemoChonk-Nano-95B-A7B (6), Qwen3.6-35B-A3B (2),
  Qwen3.8-Flash-Next (1). Experimental: DeepSeek V4.1 GGUF, Flash Next GGUF,
  Loop, DCP1, MoE top-K.
- **Speculative decoding:** DFlash/DFlash2 (41), MTP (17), DSpark (9),
  none (15). DSpark is missing from the scope list of the assignment.
- **KV formats:** FP8 (58), FP16 (9), NVFP4 KV (7), `fp8_ds_mla` (2),
  `nvfp4_ds_mla` (1), TurboQuant `turboquant_4bit_nc` (2) and
  `turboquant_k8v4` (3). There is no pure INT8 KV; TurboQuant here is
  4 bit or K 8 bit / V 4 bit.
- **Weights:** NVFP4, FP8, W4A16 (INT4, AutoRound/compressed-tensors),
  W8A16, MXFP8 + MXFP4 (NemoChonk), `inkling2`'s own format, GGUF
  (experimental).
- **Parallelism:** TP2, TP4, TP8 (Flash Next), PP4 (all NemoChonk profiles),
  DCP (Qwen4). The assignment names only TP2 and TP4. With that, Flash Next
  and NemoChonk would drop out.
- **Multimodal:** 59 of 82 profiles have text and image as input. The
  vision encoders therefore belong to the hot path.
- **Runtime code generation:** about 80 `@triton.jit` kernels in the
  fork overlays (22 files), about 643 in upstream vLLM (counted in the `0.2.x`
  tree, 237 files), plus Inductor kernels from `torch.compile`. FlashInfer
  also compiles at runtime via JIT. That is also a category
  "generated at runtime".
- **Start modes** (`launcher.sh`, `apply_mode`): `normal`, `fast` and
  `aggressive` set `ENFORCE_EAGER=0`, `safe` sets `ENFORCE_EAGER=1`.
  Further mode-dependent switches are not fully recorded yet.

## 6. Questions for approval

1. **Reference line:** Does `0.3.x` / v0.3.6 apply (current, Docker overlay on
   upstream nightly) or `0.2.x` / v0.2.2-post3? The structure from the
   assignment matches `0.2.x`. Models and routes differ between the lines.
2. **Target hardware:** Through which machine do I get access to the
   documented GPUs, for example via SSH? Without it there is no trace,
   no baseline and no parity tests.
3. **300 % criterion:** How should it be restated? Proposals:
   - (a) Throughput at least equal to the reference. In addition, measurable
     targets for host CPU per token, startup time, TTFT and memory overhead,
     whose values are set after the `nsys` measurement.
   - (b) 300 % only for routes whose measured GPU idle time is at least
     2/3.
   - (c) Do not continue the project.
4. **Scope:** Which route should be started with? Proposal: one family
   all the way through, for example Qwen3.8-27B NVFP4 with TP2. Are TP8, PP4
   (and with them NemoChonk and Flash Next) and DSpark out? Should the existing
   upstream `vllm-frontend-rs` be taken over instead of written anew?

## 7. Decisions (2026-12-19)

| Question | Decision |
| --- | --- |
| Reference line | `0.3.x` / v0.3.6 chosen at first. The v0.3.6 image does not exist in the registry ("manifest unknown"). Therefore changed to `v0.3.5-post8`, which is on the target machine as image `vllm-2080ti:0.3.5-post8-vllm0.34.0` (vLLM 0.34.0, torch 2.14.0+cu130, Triton 3.8.0, CUDA 13.0) |
| Target hardware | `ki-rig`: 2 × RTX 2080 Ti 22 GB (CC 7.5, NVLink), driver 580.196.07, 12 CPU cores, 15 GiB RAM |
| Checkpoint | existing `Qwen4-35B-A3B-UNCENSORED-NVFP4` with draft `Qwen4-35B-A3B-Dflash2`, no download |
| Power limit | 260 W per card during the measurement (default; in operation the host sets 170 W) |
| Throughput target | Replaces "≥ 300 %": throughput per route at least equal to the reference (parity). In addition, targets for host CPU time per token, startup time, TTFT and memory overhead; their values are set after the `nsys` measurement |
| First scope | Qwen4-35B-A3B |
| Phase plan | approved on 2026-12-19, all five approval questions as proposed |
| Host RAM | `ki-rig` stays at 16 GB (15 GiB usable), no upgrade. All measurements and builds run with this limit |
| Kernel libraries | vLLM `_C`/`_moe_C` and the Humming launcher are loaded from the image instead of rebuilt (bitwise equal, no Python needed). Rust stable and CMake may be installed in `~/rustport/toolchain` on `ki-rig`, crates from crates.io |
| GPU use | `llama-swap` runs in operation and occupies both GPUs. Measurements and GPU tests only in approved time windows, at 260 W and with `llama-swap` stopped |

**Qwen4-35B-A3B routes** (12 profiles, all DFlash2 with `n=7`):

| Hardware | Weights | KV | Parallelism | Profiles |
| --- | --- | --- | --- | ---: |
| 2 × 2080 Ti | NVFP4 (`modelopt_mixed`) | FP8 | TP2 | 4 (1 × 1M … 4 × 262K) |
| 2 × T10 | INT4 W4A16 (`compressed-tensors`) | FP8 | TP2 | 1 (1 × 420K) |
| 2 × T10 | NVFP4 (`modelopt_mixed`) | NVFP4 | TP2 | 1 (1 × 208K) |
| 4 × T10 | FP8 | FP8 | TP4, DCP2 | 3 (1 × 850K … 3 × 200K) |
| 4 × T10 | NVFP4 (`modelopt_mixed`) | FP8 | TP4, DCP2 | 3 (1 × 1M … 4 × 262K) |

Which TP2 route comes first depends on the GPU equipment of the target
machine. The 4 × T10 routes additionally need Decode Context Parallelism
(DCP2). According to the overlay files in `docker/sm75/qwen4/`, Qwen4 also
involves QSA attention, the Engram table (placement in RAM or on SSD),
GDN/FlashQLA, Humming NVFP4 MoE and a vision encoder. Only the trace confirms
or refutes this.

Whether the upstream `vllm-frontend-rs` is taken over is not decided.
The proposal is in [ARCHITECTURE.md](ARCHITECTURE.md), section 4.
The route 2 × 2080 Ti, NVFP4, FP8 KV, 1 × 1M was measured. The trace results
confirm QSA, Engram (`disk_offload`), GDN/FlashQLA, Humming NVFP4 MoE and the
vision encoder ([INVENTORY.md](INVENTORY.md)).

## 8. What is possible without target hardware

- `ARCHITECTURE.md`: comparison of tch-rs, cudarc with an own tensor layer
  and candle by the criteria of the assignment. An important point here: the
  existing kernels are PyTorch extensions with `at::Tensor` interfaces
  (`TORCH_LIBRARY`). Without libtorch, every kernel needs a C shim.
- Static inventory from source code and image content, clearly marked as
  "not confirmed by trace", plus tracing and measurement procedures that only
  need to be executed on the target hardware.

## 9. Addendum after the measurement on `ki-rig`

The measurement replaces two assumptions from section 4:

1. **Graph mode.** In the default mode `fast`, the route uses `FULL_DECODE_ONLY`, not
   FULL_AND_PIECEWISE. Prefill runs eager. The complete mapping of mode to graphs,
   compilation and SM75 tuning is in [INVENTORY.md](INVENTORY.md), section 1.
2. **Reference throughput.** Measured on 2 × 2080 Ti, NVFP4, FP8 KV, 1 × 1M, DFlash2 n=7, 260 W:
   - decode 416.5 tok/s (4K/128), 408.8 tok/s (32K/512) and 443.8 tok/s (128/2048)
   - prefill 6 545 tok/s (4K) and 5 769 tok/s (32K)

   The bandwidth upper bound from section 4 (649 tok/s) is therefore only 1.46 × above the
   reference, not 2.95 ×.

3. **torch.compile.** The reference compiles with torch.compile in no mode. The engine reports
   `CompilationMode.NONE`, and no run generates Inductor kernels. `aggressive` uses
   FULL_AND_PIECEWISE graphs without compilation.

   The parity risk through Inductor fusion kernels from section 4 therefore does not apply to this
   route. For the handwritten Triton kernels it remains: 63 kernels, proposal per kernel in
   [INVENTORY.md](INVENTORY.md), section 7.3.

The host share in decode is measured directly:
- GPU gaps between the forward steps: 8.4 % of wall time
- With the same kernels at most ≈ 1.09 × decode gain
- Prefill: GPU 91–97 % busy

The decision for parity plus host targets (section 7) is therefore backed by measured values.
The proposed target values are in [PHASE-PLAN.md](PHASE-PLAN.md).

Measurement condition: `ki-rig` had 15 GiB RAM for this measurement. In modes `safe` and `normal`,
the kernel killed one worker each by OOM when exporting the profile window p3 (1 024 decode
tokens). The repetition ran with 256 tokens in p3; the aborted runs are kept as
`failed-*-oom` next to the valid ones.
