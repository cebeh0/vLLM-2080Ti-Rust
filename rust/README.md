<!-- SPDX-License-Identifier: Apache-2.0 -->

# Rust port: Cargo workspace

Rust port of **vLLM 2080 Ti Definitive Edition** (github.com/weicj/vLLM-2080Ti-Definitive). It is based on upstream vLLM (github.com/vllm-project/vllm), license Apache-2.0.

Plan and architecture are in [`docs/rust-port/`](../docs/rust-port/), above all in `PHASE-PLAN.md` and `ARCHITECTURE.md`. Which profile of the reference the port covers, and how far, is in [`STATUS.md`](../docs/rust-port/STATUS.md).

## Crates

| Crate | Content |
|---|---|
| `vllm-sys` | C ABI to libtorch 2.14.0+cu130 (CMake shim `cpp/`) and to the kernel libraries of the reference image. **Only crate with `unsafe`**; every block has a `SAFETY` comment. |
| `vllm-loader` | Access to checkpoints: safetensors, name index over a checkpoint directory, whole and sliced reads (the TP slices of vLLM's loaders). |
| `vllm-model` | The models on one TP rank: configuration, weights, forward, sampler. Qwen4-35B-A3B with its vision tower, and Muse Glimmer 1.5 30B with its vision encoder in `src/muse/`. |
| `vllm-runner` | The model runner of the parity routes: KV cache, inputs per step, generation with the sampler, the engine loop, the parity tools `rustport-parity` and `rustport-engine`. |
| `vllm-core` | The scheduler side of the engine: requests, KV block manager with prefix caching, bookkeeping of the encoder cache, scheduler. CPU only. |
| `vllm-text` | The text side of the server: tokenizer, chat encoding of both models, length check of the prompts, detokenizer with stop strings, logprobs and `usage` in the format of the API, parsers for reasoning and tool calls. CPU only. |
| `vllm-media` | The images of a request: loading from `data:`, `http` and `https` URLs, decoders for PNG, JPEG, WebP, GIF and BMP, scaling and patches like the checkpoint's image processor. CPU only. |
| `vllm-server` | The HTTP server on axum: validation of the requests, the OpenAI routes with and without streaming, `/tokenize`, `/metrics`, the status page `/dashboard`, the program `rustport-server`. |
| `vllm-launcher` | The launcher `rustport-launcher`: settings, profiles, starting and stopping the server's container. Depends on none of the others. |

`vllm-sys` loads vLLM `_C`, `_moe_C` and the Humming launcher from the reference image `vllm-2080ti:0.3.5-post8-vllm0.34.0`, for both models. Python is not needed for this. A library is loaded only if its SHA-256 matches the value in `src/library.rs`.

## Setup in one line

```bash
curl -fsSL https://raw.githubusercontent.com/cebeh0/vLLM-2080Ti-Rust/main/rust/setup.sh | bash
```

[`setup.sh`](setup.sh) does all steps of the [quick start](#quick-start), for Qwen4-35B-A3B or Muse Glimmer 1.5 30B, and ends with the running server. In a checkout it is `rust/setup.sh`.

- **It checks first and says what is missing:** two connected 2080 Ti with 22 GB, the driver, Docker with the NVIDIA runtime, and the disk. `--check` does only this.
- **What the system lacks it installs only if you say yes,** and only on Ubuntu: git, the driver, Docker and its NVIDIA runtime, from the package sources of Ubuntu, Docker and NVIDIA. It shows the commands, asks, and runs just those with sudo; `--install` is the yes in advance. After a new driver it asks for a reboot, and the same line goes on from there. Without a yes, and on other systems, it names what to do, uses no sudo and changes nothing.
- **It asks for the model and its two directories.** Without a directory it downloads the checkpoint. Then it shows what it will download and how much disk that needs, and asks once more.
- **Everything of its own goes into `~/rustport`** (`--home` for another place), apart from the Docker images: the repository, Rust and CMake, the kernels, the models. The images are the original's, which weicj publishes, and the port's own.
- **What it downloads for the port has a fixed version and a checksum:** the original's image by its digest, Rust, CMake, the packages of `Cargo.lock` and every file of the models ([`models/`](models/)).
- **Another run goes on where the last one stopped.** What is there is left alone, half a file is continued. With another `--model` it adds that model. To update, `git pull origin main` in the checkout and run it again. A certain version is installed as the [changelog](CHANGELOG.md) says.
- `--yes` asks nothing and takes the defaults, `--help` shows the other options.

## Quick start

The same by hand, from the checkout to the first chat, on a machine with two connected RTX 2080 Ti of 22 GB each and Docker with the NVIDIA runtime. The commands run in the repository's root. Every step but the last two is needed once.

**What has to be there first:**

- **The reference image** `vllm-2080ti:0.3.5-post8-vllm0.34.0`, 36 GB. Exactly this release: the port checks its libraries by SHA-256. Either build it with `./build.sh` from a checkout of the original's tag `v0.3.5-post8` (not from this branch, which has a later release), or take the image that weicj publishes and give it the name the scripts expect:

  ```bash
  docker pull ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post8
  docker tag ghcr.io/weicj/vllm-2080ti-definitive:v0.3.5-post8 vllm-2080ti:0.3.5-post8-vllm0.34.0
  ```

  Everything here was measured with an image from `build.sh`. With the published one the kernels have the same machine code, and the server starts and answers.
- **The checkpoint,** 48 GB. Measured is [Qwen4-35B-A3B-UNCENSORED-NVFP4](https://huggingface.co/dealignai/Qwen4-35B-A3B-UNCENSORED-NVFP4) by DealignAI. The profiles of the original name [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4), which has not been tried with the port.
- **The draft model** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2), 0.8 GB.

The scripts may note that a cache and a checkpoint under `/opt/ki-server` were not found. These are paths of the test machine; the quick start does not need them.

```bash
# 1. The toolchain: the block "Set up once" below.

# 2. The crates. Apart from step 1 nothing else is downloaded.
rust/scripts/cargo-in-reference.sh fetch --locked

# 3. The kernels of Qwen4's eight routes, from the recipes in kernels-aot/routes. It notes that
#    those of Muse Glimmer are left out: they need another reference image.
rust/image/kernels.sh

# 4. The runtime image and the launcher.
rust/image/build.sh
rust/scripts/cargo-in-reference.sh rustc -p vllm-launcher --release --bin rustport-launcher -- -C target-feature=+crt-static

# 5. Start. MODEL and DRAFT are the directories of the checkpoint and of the DFlash2 draft model.
rust/target/release/rustport-launcher --model-dir "$MODEL" --speculative-model "$DRAFT" \
    --profile qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image --served-name qwen4

# 6. A chat, and the end.
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"qwen4","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":200}'
rust/target/release/rustport-launcher --stop
```

On a Ryzen 5 5600X the kernels take about 40 minutes and the image 6. The kernels need 3.5 GB, the image 6.7 GB in Docker. A start takes about a minute. Which profile starts on which cards is in [`STATUS.md`](../docs/rust-port/STATUS.md), every setting in [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md).

### Muse Glimmer 1.5 30B

The second model takes the same steps, with other files:

- **A second reference image.** The libraries of both models come from the image above. The kernels of Muse are built with the original's release `v0.3.8`, in an image with one more of its own patches, so that the same requests give the same bits after every start ([FINDINGS-MUSE](../docs/rust-port/FINDINGS-MUSE.md) §2 and §3). In a checkout of the tag `v0.3.8`, here in `../vllm-0.3.8`:

  ```bash
  (cd ../vllm-0.3.8 && ./build.sh)    # vllm-2080ti:0.3.8-vllm0.34.0
  rust/parity/ordered/build.sh        # vllm-2080ti-ordered:0.3.8-vllm0.34.0
  ```

  Or take the published `ghcr.io/weicj/vllm-2080ti-definitive:v0.3.8` and name it like the first line's image. It shares its large layers with the image above and needs only about 60 MB more.

- **The checkpoint,** 17 GB. Measured is [Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored), an edited version of Meta's [meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), which starts and gave the same answers as the original in a short test ([FINDINGS-MUSE](../docs/rust-port/FINDINGS-MUSE.md) §23).
- **The draft model** [meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant), 1.8 GB.

With the second image there, step 3 builds the kernels of both models. For Muse alone it is `rust/image/kernels.sh ~/rustport/kernels muse`. After step 4 the start is:

```bash
rust/target/release/rustport-launcher --model-dir "$MODEL" --speculative-model "$DRAFT" \
    --profile muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image --served-name muse \
    --enable-auto-tool-choice
```

The last option lets the model call tools; without it the server refuses requests with `"tool_choice": "auto"`. The profile is the port's own and lies in `rust/profiles/`. It serves one request at a time with up to 1,048,576 tokens.

**With INT4 weights** it is another profile, and three things differ:

- **The checkpoint** is Meta's [meta-models/Muse-Glimmer-1.5-30B-INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4), 16 GB, with its own draft model [meta-models/Muse-Glimmer-1.5-30B-INT4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant), 1.8 GB. The draft models of the two formats cannot be swapped.
- **The kernels** come from the unchanged `vllm-2080ti:0.3.8-vllm0.34.0`; the image with ordered sums is not needed. For this route alone: `rust/image/kernels.sh ~/rustport/kernels museint4`.
- **The profile** is `muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image`.

## Building and checking

The build happens in the reference image. It provides libtorch, CUDA 13.0, gcc and ninja. Rust and CMake are outside the image in a toolchain directory and are mounted (default: `~/rustport/toolchain`).

Set up once, without sudo:

```bash
T=~/rustport/toolchain; mkdir -p "$T"
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$T/rustup-init.sh"
RUSTUP_HOME=$T/rustup CARGO_HOME=$T/cargo sh "$T/rustup-init.sh" -y --no-modify-path \
    --profile minimal --default-toolchain stable -c clippy -c rustfmt
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$T:/toolchain" \
    --entrypoint pip vllm-2080ti:0.3.5-post8-vllm0.34.0 \
    install --target /toolchain/py 'cmake>=3.26,<4'
```

**Without a graphics card** a part can be checked in under a minute: scripts, links, licenses, formatting, clippy and unit tests of the crates without CUDA. GitHub runs the same for every push ([`rust-port.yml`](../.github/workflows/rust-port.yml)):

```bash
python3 rust/scripts/check.py           # with Rust on this machine
RUSTPORT_CHECK_HOST=NAME python3 rust/scripts/check.py   # the Rust part on another one, by ssh
```

**With the cards,** the same gates as in acceptance:

```bash
rust/scripts/cargo-in-reference.sh fmt --check
rust/scripts/cargo-in-reference.sh clippy --all-targets -- -D warnings
export RUSTPORT_AOT_MULTI=~/rustport/aot
rust/scripts/cargo-in-reference.sh test --release -- --test-threads=1
```

One test needs the very image the port was developed with: `fork_ops` in `vllm-sys` compares with extensions that the reference compiles while its image is built, and nvcc puts process ids into them. With another build of the image their checksums differ. The server does not load them.

The tests need the GPUs of the reference host. There is no CPU fallback. They have to run one at a time (`--test-threads=1`): side by side, two tests that load the model do not fit onto the cards, and a graph capture fails and waits for the other rank forever. `RUSTPORT_AOT_MULTI` names the directory with the kernels of the routes for several requests (`route-<size>/`). They occupy the GPUs for the better part of an hour. As long as `llama-swap` uses the GPUs, they should still not run. `RUSTPORT_GPUS` changes the GPU selection (value for `docker --gpus`), `RUSTPORT_JOBS` the number of compile jobs (default 8; ki-rig has 12 cores and 64 GB RAM).

### Damaged input

The files `tests/damaged.rs` of `vllm-text`, `vllm-media`, `vllm-loader` and `vllm-server` give the port random and damaged input, without the cards. With the other tests each runs for about a second, with the same cases every time. For a longer run with other cases, with every overflow reported:

```bash
export RUSTPORT_GPUS=none RUSTPORT_DAMAGE_SECONDS=600 RUSTPORT_DAMAGE_SEED=2
rust/scripts/cargo-in-reference.sh test --release \
  --config profile.release.overflow-checks=true --config profile.release.debug-assertions=true \
  -p vllm-server --test damaged -- --nocapture
```

An error is reported with the number of its first case. `RUSTPORT_DAMAGE_CASE` repeats this one alone and prints it, `RUSTPORT_DAMAGE_THREADS` leaves cores free. The comparison with the original can get other cases as well: `GOLDEN_SEED` sets the seed of the scripts in `kernels-aot/golden/`, and with `RUSTPORT_DAMAGE_GOLDENS=1` the tests accept recordings with other numbers of cases. What came of it is in [`FINDINGS-CODE-CHECK.md`](../docs/rust-port/FINDINGS-CODE-CHECK.md).

## Starting the server

`rustport-server` serves one route with the precompiled kernels that `kernels-aot` has generated for it. What it can and cannot do is in [`FINDINGS-PHASE5.md`](../docs/rust-port/FINDINGS-PHASE5.md) §16 to §19. Routes are `fp8kv1x`, `fp8kv2x`, `fp8kv3x`, `fp8kv4x`, `nvfp4kv1x`, `nvfp4kv2x`, `int4align` and `nvfp4kv` for Qwen4-35B-A3B and `muse` (NVFP4 weights) and `museint4` (INT4 weights) for Muse Glimmer 1.5 30B.

```bash
export RUSTPORT_NETWORK=host
export RUSTPORT_TRITON_AOT=~/rustport/aot/route-4x262K/triton
export RUSTPORT_HUMMING_AOT=~/rustport/aot/route-4x262K/humming
rust/scripts/cargo-in-reference.sh run --release -p vllm-server --bin rustport-server -- \
    --route fp8kv4x --host 127.0.0.1 --port 8000 --served-model-name qwen4 \
    --gpu-memory-utilization 0.95 --reasoning-parser qwen4 --enable-prompt-tokens-details \
    --limit-mm-per-prompt '{"image":64,"video":0,"audio":0}' \
    --mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}'
```

On the routes for several requests it starts only if the KV cache holds all of them at full length, like the reference's launcher. The two image settings in the example are those of the launcher. Without them the memory profile plans with larger images, and on 4×262K the rest is not enough. `--allow-tight-kv` starts anyway.

`--engram-config '{"cpu_offload":true,"disk_offload":false}'` holds the N-gram table of the checkpoint (19 GiB) in RAM, page-locked, half of it in each rank. With `'{"disk_offload":true}'` or without the option the server reads the rows of every step from the file. (Without the option the reference takes the RAM.)

**With DFlash2** the switches that the launcher writes are added. `RUSTPORT_MODEL_DIR_DRAFT` names the draft model so that it is in the container:

```bash
    --speculative-config '{"method":"dflash","num_speculative_tokens":7,"model":"…/Qwen4-35B-A3B-Dflash2",
        "attention_backend":"TRITON_ATTN","kv_cache_dtype":"float16","draft_sample_method":"greedy"}' \
    --per-request-spec-decode-metrics detailed
```

On 4×262K this does not fit into memory on two 2080 Ti.

**`--mode` selects the launcher's mode** (default `safe`). All except `safe` need DFlash2. For Qwen4:

| `--mode` | CUDA graphs | Prefill and all-reduce |
|---|---|---|
| `safe` | none | as in Phase 5 |
| `fast` | full ones for steps in which every request verifies its drafts, and for the draft | paths of `QWEN4_SM75_TUNING=1`, sequence parallelism, all-reduce over PCIe IPC |
| `normal` | piecewise ones for steps with few tokens, the draft without | as `safe` |
| `aggressive` | full ones as in `fast`, piecewise ones for the remaining steps with few tokens | as `safe` |

For Muse the reference starts the server with the same settings in `fast`, `normal` and `aggressive`, so the port does the same work in all three: full CUDA graphs for the steps that verify drafts, and for the draft. `safe` has no graphs.

What is measured against the reference in which mode is in [`STATUS.md`](../docs/rust-port/STATUS.md).

Messages may contain images (PNG, JPEG, WebP, GIF, BMP), as a `data:` URL or over `http` and `https`. `--limit-mm-per-prompt` limits their number, `--mm-processor-kwargs` their size, `--allowed-media-domains` the servers it loads from. `--limit-mm-per-prompt '{"image":0,"video":0,"audio":0}'` switches them off and saves the memory of the vision tower; `--skip-mm-profiling` omits only its trial run at startup. **Without `--allowed-media-domains` it loads, like the reference, from any address that a request names, including from the own network.** Time limit, retries and size limits are in the same variables as there (`VLLM_IMAGE_FETCH_TIMEOUT`, `VLLM_MEDIA_FETCH_MAX_RETRIES`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS`, `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`, `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB`, `VLLM_MAX_IMAGE_PIXELS`, `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES`, `VLLM_MEDIA_LOADING_THREAD_COUNT`).

The server switches on the expandable segments of the memory allocator on its own and reports this at startup (`expandable segments on`). A setting of your own in `PYTORCH_ALLOC_CONF` or `PYTORCH_CUDA_ALLOC_CONF` takes precedence; `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` switches them off ([`FINDINGS-PHASE5.md`](../docs/rust-port/FINDINGS-PHASE5.md) §23.7).

**The status page** is at `/dashboard`, on the server's port. It shows the speed, the requests, the KV cache, the cards' and the machine's sensors, and their history while it is open. It only displays, contains no text of requests or answers and loads nothing from elsewhere. If the server has an API key, the page asks for it. The reference has no such page; `/metrics` is the same as there. `--disable-dashboard` leaves it out ([`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md#the-status-page)).

`--help` lists all switches. SIGTERM or Ctrl-C stops the server.

## The launcher

`rustport-launcher` starts the server in the runtime image from a file in `profiles/`, waits until it answers, and stops it again. Without options it asks for checkpoint, draft model, profile and mode. All settings: [`LAUNCHER.md`](../docs/rust-port/LAUNCHER.md).

```bash
rust/scripts/cargo-in-reference.sh rustc -p vllm-launcher --release --bin rustport-launcher -- -C target-feature=+crt-static
rust/target/release/rustport-launcher --model-dir "$MODEL" --speculative-model "$DRAFT" \
    --profile qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
rust/target/release/rustport-launcher --stop
```

## The runtime image

`image/build.sh` builds `rustport:<version>`: the server, its libraries and the kernels of the routes in an image without a base, so without Python, compiler and shell. Everything comes from the reference image and from the build; nothing is downloaded. **It holds NVIDIA's CUDA libraries: it is for your own machine, do not publish it.**

```bash
rust/image/kernels.sh ~/rustport/kernels    # the kernels, one directory per route
rust/image/build.sh ~/rustport/kernels      # the image with them
```

`kernels.sh` leaves a route alone that is there already. A link to an output of `kernels-aot/build.sh` counts, too. Without further arguments it builds every route whose reference image is there, and `build.sh` takes every route it finds; both take route names after the directory, for example `rust/image/kernels.sh ~/rustport/kernels fp8kv1x`. A server without the kernels of its route says so and ends. The port's own kernels ([`kernels/`](kernels/)) are the same for all routes; `build.sh` compiles them itself. The server uses them by default; the launcher's `--new-kernels none` goes back to the original's, whose answers are the same as before bit for bit.

The first build takes a few minutes. After a change to the server only its layer is new. The image has about 4 GB; Docker shows more because it keeps the compressed layers, too.

`RUSTPORT_LIBRARIES` and `RUSTPORT_KERNELS` tell the server where its libraries and kernels are; the image sets both. `--route` then finds its kernels by itself. The checkpoint is mounted; the launcher does this, by hand it is:

```bash
docker run --rm --init --network host --ipc=host --gpus '"device=0,1"' --user "$(id -u):$(id -g)" \
    -v "$MODEL:$MODEL:ro" rustport:0.1.0 --route fp8kv1x --model "$MODEL" --host 127.0.0.1
```

`image/check.py image rustport:0.1.0` compares every file with the SHA-256 noted at the build and looks for Python and further programs. `image/check.py container NAME` does the same for what the processes of a running container have loaded. What is in the image and why is in [`FINDINGS-PHASE7.md`](../docs/rust-port/FINDINGS-PHASE7.md) §7 to §9.

## Parity and benchmarks over HTTP

The scripts in `parity/` send the same requests to the reference in the container and to `rustport-server`. They run on the GPU host and need both cards for themselves. `RUSTPORT_ROUTE` selects the route.

```bash
cd rust/parity
RUSTPORT_ROUTE=fp8kv4x bash run_http.sh reference ref-4x     # record the reference's outputs
RUSTPORT_ROUTE=fp8kv4x bash run_http.sh port port-4x         # the same requests to the port
bash http_report.sh port-4x ref-4x                           # compare; further reference runs show their spread

export RUSTPORT_ROUTE=fp8kv1x RUSTPORT_REF_MODE=fast RUSTPORT_REF_DRAFT=1   # as shipped
bash run_bench.sh port bench-port --lanes
bash run_bench.sh reference bench-ref --lanes
python3 -I bench_report.py ~/rustport/bench/bench-*
```

- Without further arguments, `run_http.sh` runs four steps: prompts with text, once more from the prefix cache, single requests and the launcher's startup checks. `http_report.sh` names a run that is missing steps. If there are several runs of both sides, `permutation.py` checks whether they differ above 2 048 tokens, with `--answers` the same for the single requests. A third argument selects the steps; `5678` are those with images, `9` is sampling with seed. `RUSTPORT_DEPTH=short` leaves out all prompts above 2 048 tokens.
- `RUSTPORT_REF_DRAFT=1` makes `run_http.sh` run with DFlash2 on both sides. The port then always starts with `--allow-tight-kv`; the reference needs `RUSTPORT_ALLOW_TIGHT_KV=1` with several requests. The accepted drafts of every step are then compared too. `RUSTPORT_REF_MODE` sets the mode of both sides.
- `RUSTPORT_REF_RELEASE=0.3.8` or `0.3.5-post8` picks the release of the original for a route of Qwen4, and the port then reads long prompts at the pace of that release. Without it, a route has the release its launcher defaults come from. `RUSTPORT_CLIENT_IMAGE` names the image that the prompts quote their sources from; runs that are compared need the same one. `RUSTPORT_PACE` sets the pace of the side `launcher` alone.
- `RUSTPORT_PLE_PLACEMENT=ram` puts the N-gram table into RAM on both sides; without it, both read its rows from the file.
- `run_http.sh launcher <run>` starts the port with `rustport-launcher` and the runtime image instead of `cargo run`. The KV cache is then as large as the profile makes it, and the launcher decides where the N-gram table lies unless `RUSTPORT_PLE_PLACEMENT` says so. `RUSTPORT_ALLOW_TIGHT_KV=1` starts the container with the launcher's command line plus `--allow-tight-kv`.
- `run_engine.sh` and `run_engine_port.sh` compare the engine without HTTP: the port admits every request at the same point as the reference, and schedule, drafts, tokens and logprobs must be the same. Above 2 048 tokens this works only with the recorded block selection (`RUSTPORT_TOPK=1` when recording, `--topk` for the port).
- `run_bench.sh` runs the launcher's benchmark, with `--lanes` also the loads from Phase 0. It requires 260 W per card (`RP_POWER_LIMIT_W`). Its sides are `reference`, `port` and `launcher`, as for `run_http.sh`. `RUSTPORT_REF_MODE` sets the mode of both sides (default `safe`), `RUSTPORT_REF_DRAFT=1` leaves DFlash2 on. On routes with several requests, `--lanes` also measures the throughput with all slots occupied (`bench_parallel.py`). `RUSTPORT_COLD=1` first removes all files of both sides from the page cache (`cold_cache.py`) and thus measures the cold start. How many drafts the model accepts depends on the text: runs that are compared need the same `RUSTPORT_BENCH_ROUND`.
- **Quality of new GPU kernels.** `rustport-server --new-kernels <names>` says which kernels of this port take the place of the original's, by default all. The scripts in `parity/` give it `none` unless `RUSTPORT_NEW_KERNELS` says otherwise, because only the original's kernels give the reference's numbers. `kernels/build.sh <dir>` builds them into `<dir>/own`; the server looks for them in the directory `own` next to that of the Triton kernels. They are not bitwise equal, so three tests compare them with the original's: `tests/accuracy.rs` and `tests/accuracy_muse.rs` of `vllm-model` measure both against the same computation in FP64, `run_http.sh port <run> g` asks the 1,319 test questions of GSM8K, and `run_scores.sh <run> <texts>` gives every token of recorded texts its probability. `quality.py` compares two runs. The limits are in [FINDINGS-KERNELS.md](../docs/rust-port/FINDINGS-KERNELS.md), section 2.
- `RUSTPORT_FP16_SUMS=1` gives the port `--fp16-sums` (launcher: `FP16_SUMS=1`), for Muse Glimmer with NVFP4 weights only: its matrix products add up in FP16, with the kernels in the directory `humming-fp16-sums` next to `humming`.
- `run_texts.sh` measures the time to first token with real texts, once right after the checkpoint has left the page cache and once afterwards (`text_ttft.py`). The prompts of the benchmark repeat themselves and therefore need hardly any rows of the N-gram table.
- `load_time.sh` measures how long `rustport-server` including libtorch takes to load, without a GPU.
- `cpu_profile.py` measures on a running server the CPU time of every thread per step and per token.
- `trace/run_trace.sh <run>` runs the benchmark with a recorder for every kernel and copy on the cards (`trace/recorder.cpp`, on NVIDIA's CUPTI; the server itself stays unchanged). `trace/kernels.py` lists the kernels of a request, `trace/groups.py` adds them up by their part in the model, and `trace/card_limits.py` measures what a card can do at most. Results are in [`FINDINGS-KERNELS.md`](../docs/rust-port/FINDINGS-KERNELS.md).

Results are in [`FINDINGS-PHASE5.md`](../docs/rust-port/FINDINGS-PHASE5.md) §17, §20 and §21, with DFlash2 in [`FINDINGS-PHASE6.md`](../docs/rust-port/FINDINGS-PHASE6.md) §15, §21, §23 and §24, against v0.3.8 in [`FINDINGS-V038.md`](../docs/rust-port/FINDINGS-V038.md).

## The wiki

The [wiki](https://github.com/cebeh0/vLLM-2080Ti-Rust/wiki) is written from [`docs/rust-port/wiki/`](../docs/rust-port/wiki/README.md), and what other documents say already is included from them. `main` is pushed with the script that also publishes it, so both always have the same state:

```bash
python3 rust/scripts/wiki.py check    # after every change to a document
python3 rust/scripts/wiki.py push     # check.py --push, push HEAD to main, publish the wiki
```

`check.py --push` also looks at the commits that `main` does not have yet: they must not name a private mail address, a home directory or an address of a local network, and `main` must not have to be overwritten.

## A new version

1. The section in [`CHANGELOG.md`](CHANGELOG.md) and the version in `Cargo.toml`; `check.py` wants both to agree.
2. The foreign packages against the list of known vulnerabilities, `cargo audit`.
3. All tests with the cards, then `main` as above.
4. On GitHub a release with the tag `rust-v` and the version on this commit, its text is the section of the changelog, as `scripts/wiki.py release` prints it. Nothing is attached: the runtime image holds NVIDIA's libraries. The original's workflow `publish-image.yml` runs on every release and has to be disabled in the Actions tab before.

## Test data

The tests of `vllm-loader` read the checkpoint of the route. `cargo-in-reference.sh` mounts it read-only; the default is the Qwen4-35B-A3B-NVFP4 checkpoint under `/opt/ki-server/models`, another one via `RUSTPORT_MODEL_DIR`. The parity results from `rust/parity` (default `~/rustport/parity`, otherwise `RUSTPORT_PARITY_DIR`) are mounted read-only as well, plus the Triton output of `kernels-aot` (default `rust/target/aot-route/triton`, the output of `kernels-aot/build.sh`, otherwise `RUSTPORT_TRITON_AOT`), against which `tests/triton_cache.rs` checks the variant selection.
