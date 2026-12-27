<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# The launcher of the port

`rustport-launcher` takes the settings of the reference's `launcher.sh` under their names and derives the command line of `rustport-server` from them. It reads the same files in `profiles/`. It needs neither Python nor libtorch, only `nvidia-smi`.

**So far it only shows the settings** (`--print-config`, `DRY_RUN=1`). Starting and stopping the server follow with building block 4 of [PLAN-PHASE7.md](PLAN-PHASE7.md).

```bash
rust/scripts/cargo-in-reference.sh rustc -p vllm-launcher --release --bin rustport-launcher -- -C target-feature=+crt-static

rust/target/release/rustport-launcher --print-config \
    --model-dir …/Qwen4-35B-A3B-NVFP4 --speculative-model …/Qwen4-35B-A3B-Dflash2 \
    --profile 2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image
```

## How settings are given

- **Order:** an option goes before the environment, the environment before the profile, the profile before the default.
- **Options** are the names in lower case with dashes: `GPU_UTIL` is `--gpu-util 0.9` or `--gpu-util=0.9`. `--set GPU_UTIL=0.9` works for every setting.
- **Switches** need no value: `--enable-auto-tool-choice` means `1`.
- **`--unset GPU_UTIL`** takes a setting back, the profile's value, too. A variable that is set and empty does the same.
- **Nothing is dropped without a word.** What the port cannot do ends the launch with a message that names setting and value. All problems are shown at once. For variables `VLLM_…` that nothing reads there is a note.

## The profiles it accepts

A profile is found by its values, not by its name; a copy works. The port has kernels for these six:

| Profile | `--route` of the server |
|---|---|
| `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image` | `fp8kv1x` |
| `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image` | `fp8kv2x` |
| `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image` | `fp8kv3x` |
| `2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image` | `fp8kv4x` |
| `2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image` | `int4align` |
| `2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image` | `nvfp4kv`, only `fast` with drafts |

Which of them start on 2 × 2080 Ti, and what is measured, is in [STATUS.md](STATUS.md).

## Settings

A test keeps these four lists the same as the program's table (`vllm-launcher/src/keys.rs`).

### Used

| Setting | Values | Default | Given as |
|---|---|---|---|
| `MODEL_DIR` | the directory of the checkpoint | required | option |
| `SPECULATIVE_MODEL` | the directory of the DFlash2 draft model | required with `SPECULATIVE_METHOD=dflash` | option |
| `PROFILE` | a file below `PROFILE_DIR`, with or without `.env` | required | option |
| `PROFILE_FILE` | any other profile file; goes before `PROFILE` | none | option |
| `PROFILE_DIR` | where the profiles are | `profiles/` next to the program or above it | option |
| `MODE` | `fast`, `normal`, `aggressive`, `safe`; `stable` means `safe`, `speed` means `normal` | `fast` | option, profile |
| `GPU_DEVICES` | two cards as `nvidia-smi` counts them, `0,1` | the first two 2080 Ti, else `CUDA_VISIBLE_DEVICES`, else `0,1` | option |
| `CUDA_VISIBLE_DEVICES` | read only without `GPU_DEVICES` and without two 2080 Ti | none | option |
| `TP_SIZE` | `2` | `2` | option |
| `SERVED_NAME` | the model's name in the API | the name of `MODEL_DIR` | option |
| `PORT` | 1 to 65535 | `8000` | option |
| `SERVICE_SCOPE` | `local` answers this machine, `lan` others, too | `local` | option |
| `API_ALLOWED_ORIGINS` | JSON array for CORS | `["*"]` (the server's) | option |
| `MODEL_FAMILY` | `qwen4_moe` | from the profile | option, profile |
| `MODEL_VARIANT` | as in the profile | from the profile | option, profile |
| `QUANTIZATION` | as in the profile | from the profile, else the checkpoint's | option, profile |
| `KV_CACHE_DTYPE` | as in the profile | from the profile | option, profile |
| `MAX_MODEL_LEN` | as in the profile: the kernels are built for it | from the profile | option, profile |
| `MAX_BATCHED_TOKENS` | as in the profile: the kernels are built for it | from the profile, else 2048 | option, profile |
| `MAX_NUM_SEQS` | as in the profile: the kernels are built for it | from the profile, else 1 | option, profile |
| `GPU_UTIL` | share of each card's memory, more than 0 and at most 1 | from the profile, else 0.90 | option, profile |
| `LONG_PREFILL_TOKEN_THRESHOLD` | tokens of a prompt per step | 2560 with drafts and several requests, else none | option, profile |
| `SPECULATIVE_METHOD` | `dflash` (or `dflash2`), `none`; without drafts only `safe` | from the profile | option, profile |
| `SPECULATIVE_TOKENS` | `7` | `7` | option, profile |
| `SPECULATIVE_DRAFT_SAMPLE_METHOD` | `greedy` | `greedy` | option, profile |
| `PER_REQUEST_SPEC_DECODE_METRICS` | `none`, `summary`, `detailed` | `detailed` | option |
| `PLE_PLACEMENT` | `auto`, `ssd`; `ram` is refused so far | `auto`, which means `ssd` so far | option |
| `MESSAGE_TYPE` | `text+image` | from the profile | option, profile |
| `MM_IMAGE_LIMIT` | images per request | 64, with NVFP4 KV 4 | option |
| `MM_LIMIT_JSON` | the limits as JSON; instead of `MM_IMAGE_LIMIT` | none | option |
| `MM_PROCESSOR_KWARGS` | JSON for the image processor; fixed with NVFP4 KV | from the profile | option, profile |
| `SKIP_MM_PROFILING` | `1` leaves the vision tower out of the memory profile; fixed with NVFP4 KV | `0`, with NVFP4 KV `1` | `--set` |
| `REASONING_PARSER` | `qwen4`, `off` | `qwen4` | option |
| `DEFAULT_CHAT_TEMPLATE_KWARGS` | JSON, for example `{"enable_thinking":false}` | none | option |
| `ENABLE_AUTO_TOOL_CHOICE` | `1` turns tool calling on | `0` | option |
| `TOOL_CALL_PARSER` | `qwen4` | `qwen4` with `ENABLE_AUTO_TOOL_CHOICE=1` | option |
| `ENABLE_PREFIX_CACHING` | on with FP8 KV, off with NVFP4 KV; another value is refused | as the profile needs it | option |
| `DISABLE_PREFIX_CACHING` | the opposite | as the profile needs it | option |
| `MAMBA_CACHE_MODE` | `align` with FP8 KV; another value is refused | as the profile needs it | option |
| `ENABLE_PROMPT_TOKENS_DETAILS` | cached tokens in the usage | `1` | option |
| `DISABLE_LOG_STATS` | `1`: no lines with statistics in the log | `1`, in `safe` `0` | option |
| `ENFORCE_EAGER` | `1` in `safe`, else `0`; another value is refused | as the mode has it | option |
| `LOG_DIR` | the directory of the logs | `run-logs/` next to `profiles/` | option |
| `START_TIMEOUT` | seconds until the server has to answer | `900` | option |
| `NON_INTERACTIVE` | `1`: ask nothing; any option sets it, too | `0` | option |
| `PRINT_CONFIG` | `1`: show the settings, start nothing | `0` | option |
| `DRY_RUN` | the same | `0` | `--set` |

### Handed to the server

The server reads these from its environment. The launcher shows their names, not their values, because one of them is the API key.

| Setting | Given as |
|---|---|
| `VLLM_ENFORCE_STRICT_TOOL_CALLING` | option |
| `VLLM_API_KEY` | `--set` |
| `VLLM_QWEN4_SM75_GDN_WARPS` | `--set` |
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
| `VLLM_KV_CACHE_LAYOUT` | `BLNHC` | the KV pages have this layout |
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
| `VLLM_SM75_PREFER_HUMMING` | `1` | the experts run in Humming kernels |
| `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB` | `32` | the kernels are built for it |
| `VLLM_ALLOW_LONG_MAX_MODEL_LEN` | `0` | the port does not stretch the context |
| `VLLM_INT8KV_FA_CASCADE_DEQUANT` | `0` | the port has no such switch |
| `VLLM_INT8KV_FA_CONTINUATION_DEQUANT` | `0` | the port has no such switch |
| `VLLM_INT8KV_FA_PREFILL` | `0` | the port has no such switch |

### Refused

| Setting | Reason |
|---|---|
| `KV_CACHE_MIB` | the reference does not use it for this model either; GPU_UTIL sets the KV cache |
| `DECODE_CONTEXT_PARALLEL_SIZE` | routes on four cards are not in the port |
| `QWEN4_MOE_TOP_K` | the port routes as the checkpoint says |
| `QWEN4_MOE_NORM_CALIBRATION` | the port routes as the checkpoint says |
| `REASONING_MODE` | use DEFAULT_CHAT_TEMPLATE_KWARGS |
| `REASONING_BUDGET` | set thinking_token_budget per request |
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
| `VLLM_QWEN4_SM75_TUNING` | the mode decides this |
| `VLLM_QWEN4_NVFP4_KV` | KV_CACHE_DTYPE decides this |
| `VLLM_QWEN_AUDIT_COMPACT_KV` | KV_CACHE_DTYPE decides this |
| `VLLM_USE_FLASHINFER_SAMPLER` | KV_CACHE_DTYPE decides this |
| `VLLM_DISABLE_TILELANG` | the port has no such switch |
| `VLLM_COMPILE_PREWARM` | the kernels are built beforehand |
| `VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE` | the port has no counterpart to this model |

The variables of the reference for downloads (`HF_…`), for its menu and for its container (`VLLM_DOCKER_…`) are not settings of the port.
