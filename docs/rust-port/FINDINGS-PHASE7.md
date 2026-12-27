<!-- SPDX-License-Identifier: Apache-2.0 -->
<!-- Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM (github.com/vllm-project/vllm). -->

# Findings phase 7 – launcher, runtime image

As of: 2026-12-27. Building block 1 (recording of the reference) is in §1 to §3, building block 2 (settings) in §4 to §6. Plan: [PLAN-PHASE7.md](PLAN-PHASE7.md). User documentation with all settings: [LAUNCHER.md](LAUNCHER.md).

## 1. Line references of the plan

Checked against `launcher.sh` of the tag `v0.3.5-post8` (7 220 lines, 252 functions). All ranges cover the functions the plan means: `normalize_config_key` to `parse_launcher_args` (1019–1239), `profile_key_is_allowed` to `validate_profile_keys_for_launcher` (1249–1360), `launch_server` (6165–6384), `requested_ple_placement` (6519–6527) and `main` (7195–7216).

One statement of the plan does not hold: "other syntax" in a profile is not an error in the reference (§3).

## 2. The recording

`rust/kernels-aot/golden/launcher.sh` runs the unmodified launcher of the tag on ki-rig. It checks the SHA-256 of `launcher.sh` and `tools/docker_runtime.sh` first. For every case the functions of the reference parse the options, derive the settings and build the two command lines, of the server and of the container. Nothing is started; `nvidia-smi` is a stand-in with seven sets of cards. A run takes about 100 seconds, and two runs were bytewise equal.

1 404 cases, of which the reference would start 1 147 and refuses 257:

| Group | What varies |
|---|---|
| `mode`, `nodraft`, `cards` | the six profiles in all modes, without a draft model and on other cards |
| `set`, `export` | values of single settings, by option on three profiles and through the environment on one |
| `unset`, `unset-export`, `option` | every setting taken back; every one as an option of its own |
| `profile`, `model`, `draft` | files with mistakes, other models, broken `config.json` |
| `gpus`, `tp`, `tp4`, `both`, `line` | lists of cards, sizes, profiles for four cards, combinations, malformed command lines |

The run is `golden/p7-launcher`. It holds local paths and stays on ki-rig.

## 3. Findings about the reference

These are left as they are. Where the port does something else, §5 says so.

- **An unknown mode starts.** `MODE=turbo` prints "ERROR: MODE must be safe, normal, fast, or aggressive." and goes on; the real `--print-config` ends with exit code 0. The same holds for `PER_REQUEST_SPEC_DECODE_METRICS=full`.
- **The syntax check of profiles never fires.** Its `sed -nE` prints nothing. Lines such as `export GPU_UTIL=0.9` or indented settings are left out without a message.
- **Without a profile** it ends with "KV_CACHE_DTYPE: unbound variable".
- **`fast` loses its tuning in silence** if `GPU_DEVICES` has a blank or a trailing comma (`0, 1`), if the cards have no direct access to each other, or without a draft model.
- **The tuning of the INT4 route depends on the path** of the profile below `2xT10/qwen4-35b-a3b/int4/`. A copy elsewhere is not tuned.
- **`GPU_DEVICES` with a card that does not exist** ends with exit code 1 and no message.
- **Values that go through unchecked:** `SERVICE_SCOPE=wan` counts as `local`, `PORT=http` and `GPU_UTIL=high` fail in the server, `SKIP_MM_PROFILING=true` counts as off, `REASONING_MODE` and `KV_CACHE_MIB` do nothing for this model.
- **`ENABLE_AUTO_TOOL_CHOICE=1` sets `VLLM_ENFORCE_STRICT_TOOL_CALLING=1`, but does not hand it on:** the variable is not exported and does not reach the container. It changes nothing, because vLLM has it on by default. FINDINGS-PHASE5 describes this as if it reached the server.

## 4. The crate `vllm-launcher`

`rustport-launcher` is linked statically and runs on the host. It depends on `serde_json` only. `--print-config` shows the settings and the server's command line; starting follows with building block 4.

- **Table of settings:** `keys.rs` has 126 settings, among them the 72 options of the reference. 47 are used, 15 are handed to the server, 26 have exactly one value, 38 are refused. A test compares the table with the lists in [LAUNCHER.md](LAUNCHER.md).
- **Routes** are found by the values of the profile. A test compares them with the table of `vllm-runner`.
- **Checks before the start:** both directories exist, `config.json` is of this model and has the profile's weight format, the draft is a DFlash2 model, two different cards with compute capability 7.5 and direct access to each other.

## 5. Comparison with the reference

The test translates the reference's command line into the port's, flag by flag. A flag it does not know fails the test. Both have to agree on the server's arguments, the variables handed on, the cards and the lines both summaries have.

| 1 404 cases | |
|---|---|
| same settings | 783 |
| refused by both | 257 |
| started by the reference, no counterpart in the port, refused | 275 |
| started by the reference, refused by the port as stricter | 89 |

- The server's own parser takes all 783 command lines.
- In all refused cases that vary one setting, the message names it.
- **All six profiles have the same settings in every mode** the reference allows. The one difference is `PLE_PLACEMENT=auto`: the reference takes `ram` on ki-rig, the port `ssd` until building block 5.
- **Of the 76 profiles of the tag, 6 are accepted and 70 refused**, each with a reason: another model (56), four cards with context parallelism (3), another top-k (2), sizes or formats without kernels (9). The working tree has six more, for another model.
- On ki-rig, `--print-config` of both launchers with the real `nvidia-smi` agrees in 25 of the 27 lines they share (4×262K, `fast`). The other two are the N-gram table and the port's line on the tool parser.
- I inserted 26 faults, one at a time: the tests found 24. For the other two I added tests, which find them.

## 6. Where the port differs on purpose

**Stricter.** The 89 cases, and what the port says to them:

| Setting | Reason |
|---|---|
| `KV_CACHE_MIB`, `KV_DISK_CPU_BYTES`, `REASONING_MODE` | without effect in the reference |
| unknown names with `--set` or `--unset` | the reference takes any; a typing error would go unnoticed |
| `PORT`, `GPU_UTIL`, `SERVICE_SCOPE`, `API_ALLOWED_ORIGINS`, `SKIP_MM_PROFILING` | values that no server starts with or that mean something else than they say |
| `MODEL_VARIANT` | part of what a route is found by |
| `SPECULATIVE_TOKENS` | the port drafts 7 tokens; the reference corrects other values without a word |
| `CUDA_DEVICE_ORDER` other than `PCI_BUS_ID` | the numbers of the cards would no longer be those of `nvidia-smi` |
| `LANGUAGE_MODEL_ONLY=1`, `MTP_K=3` from the environment | the reference overwrites them without a word |
| `MM_IMAGE_LIMIT` together with `MM_LIMIT_JSON`, image settings with NVFP4 KV | the reference drops one of them |
| another checkpoint or draft model | fails later in the server |

**In addition:**
- An unknown mode, an unknown level of metrics and lines in a profile that are no settings end the launch (§3).
- `GPU_DEVICES="0, 1"` and a copy of the INT4 profile keep the tuning of `fast`.
- `fast`, `normal` and `aggressive` without a draft model are refused; without one the port has `safe` only.
- **Cards without direct access to each other are refused in every mode.** The server has a way through NCCL, but no machine was at hand to run it, so there is no evidence that it works.
- `TP_SIZE=4` and the profiles for four cards are refused (part E of Phase 6).
