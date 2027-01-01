<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# The launcher of the port

`rustport-launcher` takes the settings of the reference's `launcher.sh` under their names, reads the same files in `profiles/` and the port's own in `rust/profiles/`, starts `rustport-server` in the runtime image and returns when it answers. It needs Docker with the NVIDIA runtime and `nvidia-smi`, but neither Python nor libtorch.

```bash
# The launcher and the image, once. It is linked statically and runs on the host.
rust/scripts/cargo-in-reference.sh rustc -p vllm-launcher --release --bin rustport-launcher -- -C target-feature=+crt-static
rust/image/build.sh

rust/target/release/rustport-launcher \
    --model-dir …/Qwen4-35B-A3B-NVFP4 --speculative-model …/Qwen4-35B-A3B-Dflash2 \
    --profile qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
rust/target/release/rustport-launcher --status
rust/target/release/rustport-launcher --stop
```

## Starting and stopping

**Before the start** the launcher checks the directories, the checkpoint, the draft model, the cards, the image and whether the port is free. It says how much memory other programs hold on the cards.

**The start** makes a container `rustport-PORT` in the background, writes what the server says to `LOG_DIR/rustport-MODEL-TIME.log`, waits for `/health` and sends a test chat (`SKIP_STARTUP_SMOKE=1` leaves it out). Then it shows the addresses and ends with 0. The server goes on.

**If the start fails** it shows why and the last lines of the log, removes the container and ends with 1. Reasons are, for example, a server that ends or does not answer within `START_TIMEOUT` seconds. The log stays. Ctrl-C and SIGTERM do the same and end with 130 and 143.

- **A KV cache that is too small** for all requests at full length ends the start, as in the reference. The server's message names its option `--allow-tight-kv`; the launcher does not have it.
- **`--status`** shows the launcher's servers, running or ended. It ends with 0 if there is one and all of them answer, else with 1.
- **`--stop`** ends the server (after 10 seconds by force) and removes its container. If several run, `--port` chooses one. It touches only containers with the launcher's label. With nothing to stop it ends with 0.
- **If a server runs on the same port or cards,** a start is refused. The guided start asks whether to replace it.
- **After a restart of the machine** the server does not come back by itself. The next start on the same port removes the old container.
- **`--image NAME`** or `RUSTPORT_RUNTIME_IMAGE` takes another image than `rustport:VERSION`.

**Guided start:** without any option and in a terminal, the launcher asks for checkpoint, draft model, profile and mode, shows the settings and asks whether to start. It offers only the port's profiles that fit the checkpoint. Variables of the environment are the suggestions; all other settings have their defaults or come from the environment.

**The container** runs as the user who starts it, without further rights and with a read-only file system. It sees the two cards only, and the models read-only. The network is the host's: with `SERVICE_SCOPE=local` the server answers this machine only.

**With `VLLM_API_KEY`** the test chat sends the key. It is handed to Docker by name, so it is neither in the command line nor in the log. `docker inspect` shows it to everybody who may use Docker.

## The status page

`http://127.0.0.1:PORT/dashboard` shows what the server and the machine do. It is an addition of the port; `DASHBOARD=0` starts the server without it.

- **Server:** tokens per second of decode and prefill, running and waiting requests, use of the KV cache, the share of the prompts that came from the prefix cache, the share of the draft tokens that were accepted.
- **Cards:** temperature, fan, power and its limit, load, memory as `nvidia-smi` counts it, clocks, and what holds a card back (power limit, temperature, power supply, hardware).
- **Machine:** CPU load, CPU temperature where the kernel shows it, RAM.
- **History:** charts and a table over 1, 5 or 15 minutes. It begins when the page is opened and stays in the page.

**Tokens per second** count the time in which the engine works, not the pauses between requests. For the prefill it is the time of the steps that read a prompt. The numbers are those of all requests together.

**Who can see it:** whoever reaches the server, so with `SERVICE_SCOPE=local` this machine only. With an API key the page asks for the key and keeps it in the browser tab until that is closed; without it, the page is empty. It shows no text of requests or answers and changes nothing.

The sensors are read only while a page is open, at most twice a second for all pages together.

## How settings are given

- **Order:** an option goes before the environment, the environment before the profile, the profile before the default.
- **Options** are the names in lower case with dashes: `GPU_UTIL` is `--gpu-util 0.9` or `--gpu-util=0.9`. `--set GPU_UTIL=0.9` works for every setting.
- **Switches** need no value: `--enable-auto-tool-choice` means `1`.
- **`--unset GPU_UTIL`** takes a setting back, the profile's value, too. A variable that is set and empty does the same.
- **Nothing is dropped without a word.** What the port cannot do ends the launch with a message that names setting and value. All problems are shown at once. For variables `VLLM_…` that nothing reads there is a note.

## The profiles it accepts

A profile is found by its values, not by its name; a copy works. The port has kernels for these ten:

| Profile | `--route` of the server |
|---|---|
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` | `fp8kv1x` |
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image` | `fp8kv2x` |
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image` | `fp8kv3x` |
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image` | `fp8kv4x` |
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image` | `nvfp4kv1x`, only `fast` with drafts |
| `qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image` | `nvfp4kv2x`, only `fast` with drafts |
| `qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image` | `int4align` |
| `qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image` | `nvfp4kv`, only `fast` with drafts |
| `muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` | `muse` |
| `muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image` | `museint4` |

The last two are for Muse Glimmer 1.5 30B, with NVFP4 weights or with Meta's INT4 ones, and lie in `rust/profiles/`; the others are for Qwen4-35B-A3B. The names are those of the original since v0.3.8, which sorts its profiles by model; the names before that, like `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image`, still work. Which of them start on 2 × 2080 Ti, and what is measured, is in [STATUS.md](STATUS.md).

## The two models

The launcher reads from the checkpoint which model it is; `MODEL_FAMILY` and the profile have to fit. They differ in this:

| | Qwen4-35B-A3B | Muse Glimmer 1.5 30B |
|---|---|---|
| Parser for reasoning and tools | `qwen4` | `muse_glimmer` |
| `VLLM_KV_CACHE_LAYOUT` | `BLNHC` | `BLHNC` |
| `PLE_PLACEMENT` | `auto`, `ssd`, `ram` | only `auto`: the model has no N-gram table |
| `MAMBA_CACHE_MODE` | `align` with prefix caching | none: the model has no Mamba states |

The launcher takes the defaults of one release of the original: `v0.3.8` for Muse and for the two profiles of Qwen4 that came with it (`nvfp4kv1x`, `nvfp4kv2x`), `v0.3.5-post8` for the others, which were ported from it. In these four lines `v0.3.10` is like `v0.3.8`:

| Without a value | `v0.3.5-post8` | `v0.3.8` to `v0.3.10` |
|---|---|---|
| `API_ALLOWED_ORIGINS` | `["*"]` | `[]`, with `SERVICE_SCOPE=lan` `["*"]` |
| `LONG_PREFILL_TOKEN_THRESHOLD` | 2560 with drafts and several requests, else none | 128 |
| `PREFILL_SCHEDULE_INTERVAL` | 1: it has no such setting | 4 |
| Prefix caching with NVFP4 KV | off | on |

The second and third line say how a long prompt is read while other requests are answered. With `LONG_PREFILL_TOKEN_THRESHOLD=128 PREFILL_SCHEDULE_INTERVAL=4` a profile for several requests works like `v0.3.8`: answers that are being written go on 1.4 to 2.5 times as fast beside long prompts, a new long prompt waits 1.5 to 1.8 times as long for its first token, and all together get about a fifth less output (measured on 2×524K and 3×300K with an FP8 KV cache, [FINDINGS-V038](FINDINGS-V038.md) §5). With one request at a time and with short chats nothing changes.

Each checkpoint of Muse has its own draft model: NVFP4 weights go with an NVFP4 draft model, Meta's INT4 weights (`fractional_q4` in its `config.json`) with the INT4 one. The launcher refuses the other pairs, because a route has the kernels for one of the two formats. `FP16_SUMS` is for NVFP4 weights only: the INT4 ones are added up in integers.

For Muse the port differs from the reference on purpose in one place: `ENABLE_AUTO_TOOL_CHOICE=1` alone takes the parser `muse_glimmer`. The reference takes `qwen3_xml`, which is not the format of this model.

**What the weights are** the checkpoint says, in its `config.json`, as in v0.3.10. The profiles do not name it any more; if one does, the checkpoint goes before it. An option or a variable (`MODEL_FAMILY`, `MODEL_VARIANT`, `QUANTIZATION`) goes before both. If the profile is for other weights than the checkpoint has, the launcher says so and starts nothing. One of the three set to nothing (`MODEL_VARIANT=`) asks the checkpoint, too; the reference then starts Muse without the route's kernels.

### The fields of v0.3.9

In v0.3.9 a mode is a short name for a value of each of four fields, and a field that is given wins over the mode. `MODE` works in the port as before. Three of the fields are understood too, in the combinations the port has modes for:

| `GRAPH_POLICY` | `QWEN4_SM75_TUNING`, `QWEN4_HC_SP` | Qwen4 | Muse |
|---|---|---|---|
| `auto`, `full_decode_only` | `auto` or `1`, both | `fast` | `fast` |
| `default` | `0`, both | `normal` | `normal` |
| `piecewise` | `0`, both | `normal` | refused |
| `eager` | `0`, both | `safe` | `safe` |

For Muse the two fields of Qwen4 play no part, and `1` is refused, as in the original. For Qwen4 the original also takes other combinations, for example `GRAPH_POLICY=eager` alone, which keeps the faster kernels. The port refuses them and names those it has.

Four things differ from v0.3.9 and v0.3.10:

- **`MODE=aggressive`** stays what it was up to v0.3.8. In v0.3.9 it is the same as `fast` for Qwen4, and an error for Muse. Together with one of the fields the port reads it as v0.3.9 does.
- **`MODE=safe`** keeps the KV cache of the profile, and its drafts unless they are turned off. In v0.3.9 it also takes an FP16 KV cache and no drafts; that is `SAFETY_DIAGNOSTICS=1`, which the port does not have. As there, the three fields do not count beside `MODE=safe`, unless `SAFETY_DIAGNOSTICS=0` is given with it; the launcher says so.
- **Statistics in the log** are off without being told, in v0.3.9 on (`LIVE_METRICS`).
- **Variables count for every setting.** v0.3.9 takes some that belong to the mode from options only, for example `PER_REQUEST_SPEC_DECODE_METRICS`, and drops them without a word if they come from the environment.

### Scales for the FP8 KV cache

Since v0.3.10 the original has files with measured scales for the FP8 KV cache of some checkpoints of Qwen4-35B-A3B, in `docker/sm75/runtime/qwen4/kv_scales/`, and uses them without being told. The port does the same:

- **Which file:** the one whose `config_sha256` in `manifest.json` is that of the checkpoint's `config.json`, else the one that names the checkpoint's directory and its format. For any other checkpoint there are none, and the launcher shows `KV scales: none`. That goes for `Qwen4-35B-A3B-UNCENSORED-NVFP4`, with which the port was measured.
- **Your own file:** `VLLM_SM75_KV_SCALE_FILE`, a path from the root on this machine. The launcher gives the container that one file, read-only. With `VLLM_SM75_KV_SCALE_EXPECT_LAYERS` the server checks how many layers it has.
- **None at all:** `QWEN4_SM75_DEFAULT_KV_SCALES=0`.
- **`safe`** never has any, and a KV cache in NVFP4 has none. The profile with INT4 weights for T10 takes a file, but gets none without being told, unlike in v0.3.10: it stays as it was compared.

Making such a file is a matter for the original (`tools/build_qwen4_kv_scales.py`).

## Settings

A test keeps these four lists the same as the program's table (`vllm-launcher/src/keys.rs`).

### Used

| Setting | Values | Default | Given as |
|---|---|---|---|
| `MODEL_DIR` | the directory of the checkpoint | required | option |
| `SPECULATIVE_MODEL` | the directory of the DFlash2 draft model; a relative name may be one next to `MODEL_DIR`. Each model has a draft model of its own: that of another one is refused | required with `SPECULATIVE_METHOD=dflash` | option, profile |
| `PROFILE` | a file below `PROFILE_DIR`, with or without `.env` | required | option |
| `PROFILE_FILE` | any other profile file; goes before `PROFILE` | none | option |
| `PROFILE_DIR` | where the profiles are | `profiles/` and `rust/profiles/` in the repository, or `profiles/` next to the program or above it | option |
| `MODE` | `fast`, `normal`, `aggressive`, `safe`; `stable` means `safe`, `speed` means `normal` | `fast` | option, profile |
| `GRAPH_POLICY` | a field of v0.3.9, see [below](#the-fields-of-v039): `auto`, `full_decode_only`, `default`, `piecewise`, `eager` | as the mode has it | option, profile |
| `QWEN4_SM75_TUNING` | the same, for Qwen4: `auto`, `1`, `0` | as the mode has it | option, profile |
| `QWEN4_HC_SP` | the same, for Qwen4: `auto`, `1`, `0` | as the mode has it | option, profile |
| `GPU_DEVICES` | two cards as `nvidia-smi` counts them, `0,1` | the first two 2080 Ti, else `CUDA_VISIBLE_DEVICES`, else `0,1` | option |
| `CUDA_VISIBLE_DEVICES` | read only without `GPU_DEVICES` and without two 2080 Ti | none | option |
| `TP_SIZE` | `2` | `2` | option |
| `SERVED_NAME` | the model's name in the API | the name of `MODEL_DIR` | option |
| `PORT` | 1 to 65535 | `8000` | option |
| `SERVICE_SCOPE` | `local` answers this machine, `lan` others, too | `local` | option |
| `API_ALLOWED_ORIGINS` | JSON array for CORS | as the model has it | option |
| `MODEL_FAMILY` | `qwen4_moe`, `muse_glimmer` | from the profile, else the checkpoint's | option, profile |
| `MODEL_VARIANT` | `nvfp4`, `w4a16`, `int4` | the checkpoint's, else from the profile | option, profile |
| `QUANTIZATION` | `modelopt_mixed`, `compressed-tensors`, `fractional_q4` | the checkpoint's, else from the profile | option, profile |
| `KV_CACHE_DTYPE` | as in the profile | from the profile | option, profile |
| `MAX_MODEL_LEN` | as in the profile: the kernels are built for it | from the profile | option, profile |
| `MAX_BATCHED_TOKENS` | as in the profile: the kernels are built for it | from the profile, else 2048 | option, profile |
| `MAX_NUM_SEQS` | as in the profile: the kernels are built for it | from the profile, else 1 | option, profile |
| `GPU_UTIL` | share of each card's memory, more than 0 and at most 1 | from the profile, else 0.90 | option, profile |
| `LONG_PREFILL_TOKEN_THRESHOLD` | tokens of a prompt per step while other requests run or wait | as the release has it | option, profile |
| `PREFILL_SCHEDULE_INTERVAL` | while another request decodes, only every so many steps compute prompts; `1`: every step | as the release has it | option |
| `SPECULATIVE_METHOD` | `dflash` (or `dflash2`), `none`; without drafts only `safe` | from the profile | option, profile |
| `SPECULATIVE_TOKENS` | `7` | `7` | option, profile |
| `SPECULATIVE_DRAFT_SAMPLE_METHOD` | `greedy` | `greedy` | option, profile |
| `PER_REQUEST_SPEC_DECODE_METRICS` | `none`, `summary`, `detailed` | `detailed` | option |
| `PLE_PLACEMENT` | Qwen4: where the N-gram table of the checkpoint (19 GiB) lies: `ssd` reads its rows from the file, `ram` holds it in memory, `auto` takes `ram` if 32 GiB then remain available | `auto` | option |
| `MESSAGE_TYPE` | `text+image` | from the profile | option, profile |
| `MM_IMAGE_LIMIT` | images per request | 64, with NVFP4 KV 4 | option |
| `MM_LIMIT_JSON` | the limits as JSON; instead of `MM_IMAGE_LIMIT` | none | option |
| `MM_PROCESSOR_KWARGS` | JSON for the image processor; fixed with NVFP4 KV | from the profile | option, profile |
| `SKIP_MM_PROFILING` | `1` leaves the vision tower out of the memory profile; fixed with NVFP4 KV | `0`, with NVFP4 KV `1` | `--set` |
| `REASONING_PARSER` | the model's, `off` | the model's | option |
| `DEFAULT_CHAT_TEMPLATE_KWARGS` | JSON, for example `{"enable_thinking":false}` | none | option |
| `ENABLE_AUTO_TOOL_CHOICE` | `1` turns tool calling on | `0` | option |
| `TOOL_CALL_PARSER` | the model's | the model's with `ENABLE_AUTO_TOOL_CHOICE=1` | option |
| `ENABLE_PREFIX_CACHING` | on, only with the profile `1x208K` for NVFP4 KV off; another value is refused | as the profile needs it | option |
| `DISABLE_PREFIX_CACHING` | the opposite | as the profile needs it | option |
| `MAMBA_CACHE_MODE` | Qwen4: `align` with prefix caching; another value is refused | as the profile needs it | option |
| `ENABLE_PROMPT_TOKENS_DETAILS` | cached tokens in the usage | `1` | option |
| `DISABLE_LOG_STATS` | `1`: no lines with statistics in the log | `1`, in `safe` `0` | option |
| `LIVE_METRICS` | the opposite, as v0.3.9 names it | `0`, in `safe` `1` | option, profile |
| `QWEN4_SM75_DEFAULT_KV_SCALES` | `0`: without the original's scales for the FP8 KV cache, see [above](#scales-for-the-fp8-kv-cache) | `1` | option, profile |
| `DASHBOARD` | `0`: without the status page at `/dashboard`; not in the reference | `1` | option |
| `NEW_KERNELS` | `all`, `none` or names with commas between them: GPU kernels of the port in the place of the original's ([`FINDINGS-KERNELS.md`](FINDINGS-KERNELS.md)). They are faster and round differently; `none` gives the original's answers bit for bit; not in the reference | `all` | option |
| `FP16_SUMS` | Muse Glimmer with NVFP4 weights: `1` adds up in FP16 in its matrix products. Prompts are read in about three quarters of the time, a little less exactly ([`FINDINGS-KERNELS.md`](FINDINGS-KERNELS.md), section 7); not in the reference | `0` | option |
| `ENFORCE_EAGER` | `1` in `safe`, else `0`; another value is refused | as the mode has it | option |
| `LOG_DIR` | the directory of the logs | `run-logs/` next to `profiles/` | option |
| `START_TIMEOUT` | seconds until the server has to answer | `900` | option |
| `NON_INTERACTIVE` | `1`: ask nothing; any option sets it, too | `0` | option |
| `PRINT_CONFIG` | `1`: show the settings, start nothing | `0` | option |
| `DRY_RUN` | the same | `0` | `--set` |
| `SKIP_STARTUP_SMOKE` | `1`: no test chat after the start | `0` | `--set` |
| `LOG_TAIL_LINES` | lines of the log to show after a failed start | `120` | `--set` |

### Handed to the server

The server reads these from its environment. The launcher shows their names, not their values, because one of them is the API key.

| Setting | Given as |
|---|---|
| `VLLM_ENFORCE_STRICT_TOOL_CALLING` | option |
| `VLLM_API_KEY` | `--set` |
| `VLLM_QWEN4_SM75_GDN_WARPS` | `--set` |
| `VLLM_SM75_KV_SCALE_FILE` | `--set`; not in the mode `safe`. Scales for the FP8 KV cache of Qwen4, a file on this machine, see [above](#scales-for-the-fp8-kv-cache) |
| `VLLM_SM75_KV_SCALE_EXPECT_LAYERS` | `--set`; not in the mode `safe`. The number of layers that file has to have |
| `VLLM_IMAGE_FETCH_TIMEOUT` | `--set` |
| `VLLM_MEDIA_FETCH_MAX_RETRIES` | `--set` |
| `VLLM_MEDIA_URL_ALLOW_REDIRECTS` | `--set` |
| `VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB` | `--set` |
| `VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB` | `--set` |
| `VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` | `--set` |
| `VLLM_MAX_IMAGE_PIXELS` | `--set` |
| `VLLM_MEDIA_LOADING_THREAD_COUNT` | `--set` |
| `NCCL_DEBUG` | `--set` |
| `NCCL_DEBUG_SUBSYS` | `--set` |
| `PYTORCH_ALLOC_CONF` | `--set` |
| `PYTORCH_CUDA_ALLOC_CONF` | `--set` |

### Only one value

The port behaves like this anyway. The launcher accepts the value and refuses any other.

| Setting | Value | Reason |
|---|---|---|
| `VLLM_KV_CACHE_LAYOUT` | `BLNHC` | the KV pages have this layout; those of Muse `BLHNC` |
| `SAFETY_DIAGNOSTICS` | `0` | it needs an FP16 KV cache, which the port does not have; GRAPH_POLICY=eager or MODE=safe runs without graphs |
| `QWEN4_QSA_INDEXER_DECODE_WMMA` | `0` | the port does not have this kernel, which the reference has as an option |
| `VLLM_SM75_QSA_INDEXER_DECODE_WMMA` | `0` | the port does not have this kernel, which the reference has as an option |
| `ENABLE_YARN` | `0` | the port does not stretch the context |
| `NO_ASYNC_SCHEDULING` | `0` | the port schedules as the asynchronous way does |
| `QWEN4_LOOP` | `0` | the port does not have Looped Qwen4 |
| `PP_SIZE` | `1` | the port has no pipeline parallelism |
| `CUSTOM_ALL_REDUCE_MODE` | `auto` | the port picks the way between the cards itself |
| `CUDA_DEVICE_ORDER` | `PCI_BUS_ID` | GPU_DEVICES counts as nvidia-smi does |
| `LANGUAGE_MODEL_ONLY` | `0` | the routes have the vision tower |
| `DISABLE_HYBRID_KV_CACHE_MANAGER` | `0` | the port has no such switch |
| `DISABLE_CUSTOM_ALL_REDUCE` | `0` | the port picks the way between the cards itself |
| `SPECULATIVE_ATTENTION_BACKEND` | `TRITON_ATTN` | the port has one way to draft, the launcher's for DFlash2 |
| `SPECULATIVE_KV_CACHE_DTYPE` | `float16` | the port has one way to draft, the launcher's for DFlash2 |
| `SPECULATIVE_DRAFT_TP_SIZE` | `2` | the draft model runs on both cards |
| `SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH` | `0` | the port has one way to draft, the launcher's for DFlash2 |
| `SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION` | `0` | the port has one way to draft, the launcher's for DFlash2 |
| `MTP_K` | `0` | the port has one way to draft, the launcher's for DFlash2 |
| `GENERATION_CONFIG` | `auto` | the defaults come from the checkpoint |
| `VLLM_RUNTIME_BACKEND` | `docker` | the server runs in a container |
| `NCCL_P2P_DISABLE` | `0` | the port picks the way between the cards itself |
| `VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC` | `1` | the port picks the way between the cards itself |
| `VLLM_SM75_PREFER_HUMMING` | `1` | the routes have Humming kernels |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `32` | the kernels are built for it |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `0` | the port does not stretch the context |
| `VLLM_INT8KV_FA_CASCADE_DEQUANT` | `0` | the port has no such switch |
| `VLLM_INT8KV_FA_CONTINUATION_DEQUANT` | `0` | the port has no such switch |
| `VLLM_INT8KV_FA_PREFILL` | `0` | the port has no such switch |

### Refused

| Setting | Reason |
|---|---|
| `KV_CACHE_MIB` | GPU_UTIL sets the KV cache |
| `DECODE_CONTEXT_PARALLEL_SIZE` | routes on four cards are not in the port |
| `QWEN4_MOE_TOP_K` | the port routes as the checkpoint says |
| `QWEN4_MOE_NORM_CALIBRATION` | the port routes as the checkpoint says |
| `REASONING_MODE` | use DEFAULT_CHAT_TEMPLATE_KWARGS |
| `REASONING_BUDGET` | set thinking_token_budget per request (Qwen4 only) |
| `TOOL_PARSER_PLUGIN` | the port has no parser plugins |
| `RUNTIME_ROOT` | the port has no caches on disk |
| `STATE_FILE` | the port keeps no state of a menu |
| `CHAT_TEMPLATE_FILE` | the port has the checkpoint's own chat format only |
| `CHAT_TEMPLATE_PRESET` | the port has the checkpoint's own chat format only |
| `TEMPLATE_DIR` | the port has the checkpoint's own chat format only |
| `KV_DISK_CACHE_DIR` | the port has no disk KV cache |
| `KV_DISK_CPU_BYTES` | the port has no disk KV cache |
| `QWEN4_LOOP_ADAPTER` | the port does not have Looped Qwen4 |
| `GGUF_FILE` | the port has no counterpart to this model |
| `GGUF_MM_PROJ` | the port has no counterpart to this model |
| `GGUF_QSA_CPU_GIB` | the port has no counterpart to this model |
| `GGUF_QSA_GPU_MIB` | the port has no counterpart to this model |
| `GGUF_EXPERT_CPU_GIB` | the port has no counterpart to this model |
| `GGUF_EXPERT_CACHE_SLOTS` | the port has no counterpart to this model |
| `SPECULATIVE_CONFIG` | use SPECULATIVE_MODEL and the profile |
| `SPECULATIVE_MAX_MODEL_LEN` | the port has one way to draft, the launcher's for DFlash2 |
| `ATTENTION_BACKEND` | the port has no such configuration |
| `ADDITIONAL_CONFIG_JSON` | the port has no such configuration |
| `COMPILATION_CONFIG_JSON` | the mode decides this |
| `HF_OVERRIDES_JSON` | the port has no such configuration |
| `DEEPSEEK_MARLIN` | the port has no counterpart to this model |
| `NCCL_P2P_LEVEL` | the port picks the way between the cards itself |
| `VLLM_SM75_QSA_INDEXER_CUBLAS` | the mode decides this |
| `VLLM_SM75_QSA_ATTN_CUDA` | the mode decides this |
| `VLLM_SM75_KV_CALIBRATE_OUT` | the port reads scales, it does not make them: the reference does |
| `VLLM_QWEN4_SM75_TUNING` | the mode decides this |
| `VLLM_QWEN4_NVFP4_KV` | KV_CACHE_DTYPE decides this |
| `VLLM_QWEN_AUDIT_COMPACT_KV` | KV_CACHE_DTYPE decides this |
| `VLLM_USE_FLASHINFER_SAMPLER` | KV_CACHE_DTYPE decides this |
| `VLLM_DISABLE_TILELANG` | the port has no such switch |
| `VLLM_COMPILE_PREWARM` | the kernels are built beforehand |
| `VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE` | the port has no counterpart to this model |

The variables of the reference for downloads (`HF_…`), for its menu and for its container (`VLLM_DOCKER_…`) are not settings of the port. `RUSTPORT_RUNTIME_IMAGE` is one of the port only.
