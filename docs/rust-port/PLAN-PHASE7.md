<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Phase 7 – launcher, runtime image, documentation: plan

As of: 2026-12-27. The user approved the plan with all six proposals on 2026-12-27 (section 8). It was written without GPU runs. It is based on:
- `launcher.sh` (7 220 lines, 252 functions), `tools/docker_runtime.sh`, `tools/ple_placement.py`, `tools/recommend_gpu_topology.py` and `profiles/` at the tag `v0.3.5-post8`. The working tree is newer and does not count;
- the server's command line (`rust/crates/vllm-server/src/args.rs`) and its route table (`rust/crates/vllm-runner/src/route.rs`);
- the libraries, kernels and images on ki-rig, read without a GPU.

The line references come from my own reading; building block 1 checked them. Whatever is only inferred is marked "inferred".

**State:** completed and accepted by the user on 2026-12-27; the evidence is in [FINDINGS-PHASE7.md](FINDINGS-PHASE7.md) §19, the launcher is described in [LAUNCHER.md](LAUNCHER.md).

## 1. Scope

According to [PHASE-PLAN.md](PHASE-PLAN.md) and the task:
- a launcher with `MODEL_DIR`, `PROFILE`, `MODE`, `GPU_DEVICES`, `TP_SIZE` and `NON_INTERACTIVE`, modes `safe`, `normal`, `fast` and `aggressive`;
- it reads `profiles/` unchanged;
- documentation in English.

Carried over from earlier phases:
- **Phase 5:** translating or refusing the settings that the port does not need or does not have (FINDINGS-PHASE5 §16.6).
- **Phase 6:** passing `VLLM_QWEN4_SM75_GDN_WARPS` on to the server (FINDINGS-PHASE6 §24.9).
- **New, found while writing this plan:** `PLE_PLACEMENT=ram` (section 2.4).

Not in Phase 7:
- the other 70 of the 76 profiles. Six belong to TP4 (part E of Phase 6, not started), the others to other models or to experimental variants. The launcher refuses them and names the reason;
- downloads. The reference can fetch a draft model from Hugging Face by its name; the port takes local directories only;
- the disk KV cache, Looped Qwen4, other chat templates and tool parser plugins. The port has no counterpart to them.

## 2. What is there today

### 2.1 The reference's launcher

- **Order of precedence:** command line, then environment, then profile, then default. Every known key also works as an option (`--gpu-devices` for `GPU_DEVICES`), others through `--set KEY=VALUE` (`launcher.sh:1019-1240`).
- **Profiles** are files with `KEY=VALUE`. 23 keys are allowed; duplicates, other keys and other syntax are errors (`:1249-1360`).
- **Non-interactive** it runs with `NON_INTERACTIVE=1`, with any configuration option or without a terminal on stdin. Otherwise the menu with ten entries appears (`:7195-7215`). `--print-config` shows the settings and ends.
- **Start:** check settings, write the log file, start the container, wait for `/health`, check the KV cache for all requests, send one short chat, report addresses, PID file and log (`:6165-6384`). With a terminal it then offers a benchmark. The server keeps running after the launcher ends.
- **Stopping** exists only in the menu.
- **It needs Python** on the host, among others for `config.json`, the speculative config, the GPU order and the test chat.

### 2.2 What it derives for the six profiles

| Setting | Value | Port today |
|---|---|---|
| `MODE` | `fast`; the old names `stable` and `speed` mean `safe` and `normal` | `--mode`, default `safe` |
| Statistics | off except in `safe` | `--disable-log-stats` |
| Drafts | DFlash2, 7 tokens, `TRITON_ATTN`, KV `float16`, `greedy`, metrics `detailed`; the draft directory must be given | `--speculative-config`, `--per-request-spec-decode-metrics` |
| Long prefills | 2 560 tokens from two requests on, with DFlash2 | `--long-prefill-token-threshold` |
| Prefix caching | on with `align` for FP8 KV, off for NVFP4 KV | part of the route |
| Images | at most 64, with NVFP4 KV 4 at a fixed 224 × 224 pixels and without a trial run | `--limit-mm-per-prompt`, `--mm-processor-kwargs`, `--skip-mm-profiling` |
| Reasoning and tools | parser `qwen4`; tools only with `ENABLE_AUTO_TOOL_CHOICE=1`, then strict | `--reasoning-parser`, `--tool-call-parser` |
| Address | `127.0.0.1`, with `SERVICE_SCOPE=lan` `0.0.0.0`, port 8000 | `--host`, `--port` |
| `GPU_UTIL` | from the profile | `--gpu-memory-utilization` |

So the server already has a switch for everything that these profiles set. Missing are the program that sets them and `ram` from section 2.4.

### 2.3 How the port starts today

`rustport-server` runs through `cargo run` in the reference image. Three things stand between that and a finished start:

1. **The image.** The reference image has 36.3 GB and contains Python. The server and the kernel libraries of the reference load 32 libraries with together 2.9 GB, and `libpython` is not among them. I read this with `ldd` from the server's C++ layer and five of the kernel libraries; what is opened only at run time does not show up there.
2. **The kernels.** Per profile there are 353 to 595 MB of prebuilt kernels, 2.4 GB for all six. They lie in different directories, some of them under `target/`.
3. **A fixed path.** The kernel library that the port builds itself is loaded from its build directory (`SM75_FORK_LIBRARY` in `vllm-sys/src/library.rs`).

### 2.4 `PLE_PLACEMENT`

The N-gram table of the checkpoint has 19.07 GiB. The reference can read its rows from the file (`ssd`) or hold it in RAM (`ram`). For Qwen4 the default is `auto`: RAM if at least 32 GiB then remain available (`launcher.sh:6519-6527`, `tools/ple_placement.py`).

- **On ki-rig `auto` chooses `ram`** since the upgrade to 64 GB: 58.3 GiB were available when I ran the script.
- **All comparisons so far ran with `ssd`** on both sides, as the production start on ki-rig sets it ([INVENTORY.md](INVENTORY.md)). So the speed and host targets of Phase 6 hold against `ssd`. Against `ram` nothing is measured.
- **The port has only `ssd`.** The page cache keeps rows that were read once. New text is slower the first time (FINDINGS-PHASE6 §24.6).
- The tokens do not depend on it (inferred: the same rows from another place).

### 2.5 What cannot be changed freely

**The kernels depend on the context length.** Between 1×1M and 2×524K, 120 kernel variants are extra and 352 are missing, between 3×300K and 2×524K 92 and 42. The build fixes them. Another `MAX_MODEL_LEN`, `MAX_NUM_SEQS` or `MAX_BATCHED_TOKENS` than in the profile therefore needs its own capture and its own kernels.

**On 2 × 2080 Ti not every profile starts as shipped.** With DFlash2 the port starts 1×1M and 3×300K in all modes, 2×524K in `safe` and `fast`, 4×262K in no mode, because the KV cache does not hold all requests at full length. The reference starts even fewer ([STATUS.md](STATUS.md)). The launcher does not change this.

**The INT4 profile sets `GPU_UTIL=0.9685`,** sized for 2 × T10. On 2 × 2080 Ti the reference ran out of memory with it, in `safe` without drafts; all runs here used 0.95. The launcher takes the profile's value, as the reference does. Building block 6 shows whether the port starts and computes with it.

## 3. Design

### 3.1 The program

A new crate `vllm-launcher` with the program `rustport-launcher`:
- It runs on the host and needs only Docker and `nvidia-smi`, no Python and no libtorch. It does not depend on `vllm-sys`.
- It is linked statically, so the glibc of the host does not matter (build: 2.39, ki-rig: 2.43). The image has the static glibc for this; no download is needed.
- It uses crates that are already in `Cargo.lock`.
- `launcher.sh` stays unchanged and keeps starting the reference.

```bash
rustport-launcher --model-dir … --speculative-model … \
    --profile 2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env \
    --mode fast --gpu-devices 0,1 --tp-size 2
```

Names, precedence and meaning of the options are those of the reference, likewise `--set`, `--unset`, `--print-config` and `--non-interactive`.

**Every key of the reference falls into one of three groups:**
- *used*: it has the same effect as in the reference;
- *without effect*: the port behaves that way anyway, for example `ENFORCE_EAGER=0` in `fast`. The launcher accepts exactly this value;
- *refused*: the port has no counterpart. The launcher ends with a message that names key and value.

No key is ignored silently. Building block 1 writes the list.

**From the profile to the route:** the launcher reads the file, checks it like the reference and looks for the route with exactly these values. The file name does not matter; a copy of a profile works. A test compares the launcher's table with that of `vllm-runner`, so that they cannot drift apart.

### 3.2 The runtime image

`rustport:<version>`, built locally with `docker build` from the reference image: an empty image into which only the server, its libraries, the kernel libraries, the kernels of the six profiles and the license texts are copied. No Python, no compiler, no shell. Nothing is downloaded.

- The server gets the paths of its kernel libraries at run time instead of from the build. The check of their SHA-256 stays.
- Kernels that several profiles share are stored once if that is possible without changing the server's lookup; building block 3 measures the gain.
- The image contains NVIDIA's CUDA libraries. It is meant for the own machine and is not published.

### 3.3 Start and operation

- **Before the start:** local directories exist, `config.json` matches the profile (family, weight format), the draft is a DFlash2 model, two different cards with compute capability 7.5, `TP_SIZE=2`, the port is free, the image exists.
- **Start** like the reference: log file, container in the background, waiting for `/health` with a time limit, test chat, addresses. Ctrl-C while waiting stops the container.
- **On failure:** the last lines of the log, the container is removed, exit code other than 0.
- **New compared with the reference:** `--status` and `--stop`, because without a menu there is otherwise no way to stop the server. `--stop` touches only the container that the launcher started.
- **Environment:** passed on are the variables that the port reads (`VLLM_API_KEY`, `VLLM_ENFORCE_STRICT_TOOL_CALLING`, `VLLM_QWEN4_SM75_GDN_WARPS`, the limits for images, `PYTORCH_ALLOC_CONF`, `PYTORCH_CUDA_ALLOC_CONF`, `CUDA_DEVICE_ORDER`). The API key goes by name and does not appear in the command line.
- **GPU connection:** the reference checks the peer access in a container of its own and otherwise falls back to NCCL. The port checks this in the server at startup and falls back there. Building block 4 shows whether `fast` starts then too or is refused.

## 4. Building blocks

Every building block ends with green tests and its own commits.

1. **Check the plan and record the reference.** Open all line references. List of all keys with their group (section 3.1). Record from the unchanged launcher, for the six profiles in all modes and with a set of overrides, the output of `--print-config` and of `DRY_RUN=1` with the server's command line. No GPU time.
2. **Settings:** the crate, options, environment, profiles, derived values, `--print-config`. Test against the recordings of building block 1; all 76 profiles: 6 accepted, 70 refused with a reason.
3. **Runtime image:** build script, paths at run time, start without Python. Check that the container has no Python and that the server loads only libraries whose SHA-256 is known.
4. **Start and operation:** section 3.3 with `--status` and `--stop`. Tests of the error cases: wrong directory, occupied port, too small KV cache, server that ends during startup, Ctrl-C.
5. **`PLE_PLACEMENT`** (decision on question 5): `ram` and `auto` as in the reference, bitwise the same rows as from the file.
6. **Runs on ki-rig through the launcher:** every profile in every mode either starts and answers or is refused with the reason from section 2.5. On 1×1M the parity set up to 2 048 tokens against the existing recordings in all modes, on the other five profiles in `fast`. 4×262K does not start as shipped, so its set runs with `--allow-tight-kv` past the launcher.
7. **Speed in the new image:** short comparison with the build tree, to show that the image costs nothing; with `ram` against the reference with `ram`. At 260 W, only after approval.
8. **Documentation and acceptance:** quick start, all options, limits, building the image; STATUS.

## 5. Acceptance

- `cargo clippy -- -D warnings`, `cargo fmt --check` and `cargo test` are green. No `todo!`, `unimplemented!` or stub.
- **Settings:** for the six profiles in all modes, every setting that the reference's launcher derives is either the same in the port or in the list with its reason.
- **No silent deviation:** every key is used, accepted as without effect or refused.
- **Runtime without Python:** neither the launcher nor the container starts or contains Python.
- **From the image to the chat:** one command starts the server, one stops it. Afterwards no container is left and the memory of the cards is free.
- **Parity** through launcher and image as in Phase 6: up to 2 048 tokens bitwise equal, INT4 within the spread.
- `profiles/` and `launcher.sh` are unchanged.

## 6. Hardware

Everything runs on 2 × 2080 Ti. The two T10 profiles stay "not validated on 2 × T10". Nothing here changes the state of TP4.

## 7. Risks

1. **Libraries that are opened only at run time** do not appear in `ldd`, for example in NCCL. An image that is too small might fail only under load. Hence the parity runs in the new image and not only a start.
2. **An empty image** has no `ldconfig` and no certificates. The NVIDIA runtime and image URLs over `https` need them. Way out: copy both from the reference image.
3. **`ram` takes 19 GiB.** If each of the two processes held its own copy, it would be 38 GiB. Building block 5 first looks at how the reference does it.
4. **Disk space on ki-rig:** 111 GB are free. The new image needs about 5 GB, inferred from the sizes in section 2.3.
5. **Derived values depend on the order** in which the reference sets them. The recordings of building block 1 cover this, but only for the overrides that I choose.

## 8. Questions for approval and decisions

On 2026-12-27 the user decided all six questions as proposed. The speed measurement of building block 7 at 260 W got its own approval on the same day.

1. **Form.** Proposal: a program of its own in Rust, `rustport-launcher`, next to the unchanged `launcher.sh`. The alternative, a switch in `launcher.sh`, would be less work, but would keep Python on the host and change an upstream file.
2. **Runtime image.** Proposal: an own image without Python, built locally, not published. The alternative is to keep running in the reference image: no work, but Python and 36 GB stay.
3. **Interactive start.** Proposal: a short guided start in the terminal. It asks for model, draft, profile and mode, shows the summary and starts. Only the profiles that the port runs are offered. The reference's menu with its editors for every setting is not rebuilt.
4. **Other sizes than in the profiles.** Proposal: refuse them, because every size needs its own kernels and its own evidence. If you want a size that uses 2 × 2080 Ti with four requests, that is a separate piece of work after Phase 7.
5. **N-gram table in RAM.** Proposal: build it (building block 5), because the reference uses it by default on your machine. Without it the launcher would treat `auto` as `ssd`, say so, and refuse `ram`.
6. **Benchmark after the start.** Proposal: leave it out. `tools/profile_request.py` remains the measuring tool and already runs unchanged against the port.
