#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# One launch of the reference's launcher up to the point where it would
# create the container (Phase 7, building block 1): main(), run_start_flow()
# and launch_server() of launcher.sh without what touches Docker, then what
# they set. Started by launcher.py.
#
# Usage: launcher_probe.sh <reference directory> <output prefix> [launcher options...]
#
# Writes <prefix>.vars (NAME\0value\0...), <prefix>.args (the server's
# arguments) and <prefix>.docker (the options of docker create), both
# separated by \0. LOG_DIR and RUNTIME_ROOT are plain shell variables here,
# as in a launch without them: exported ones would count as given.
set -euo pipefail
reference=$1 prefix=$2
shift 2
LOG_DIR=$prefix.logs
RUNTIME_ROOT=$prefix.runtime
HF_HOME=$prefix.hf
mkdir -p "$LOG_DIR" "$RUNTIME_ROOT"

# shellcheck source=/dev/null
source "$reference/launcher.sh"

cd "$MANAGER_ROOT"
parse_launcher_args "$@"
register_env_config_overrides
apply_launcher_path_defaults
NON_INTERACTIVE=$(normalize_bool "${NON_INTERACTIVE:-0}")
PRINT_CONFIG=$(normalize_bool "${PRINT_CONFIG:-0}")

collect_config_env
apply_mode
set_sm75_runtime_env
START_TIMEOUT=${START_TIMEOUT:-900}
print_review

host_arg=127.0.0.1
[[ "$SERVICE_SCOPE" != lan ]] || host_arg=0.0.0.0
build_args "$host_arg"
docker_server_options

init_config_registry
{
  for name in "${!CONFIG_KNOWN_KEYS[@]}" "${NON_INTERACTIVE_BOOLEAN_KEYS[@]}" \
    MTP_K SPECULATIVE_CONFIG SPECULATIVE_DRAFT_TP_SIZE SPECULATIVE_MAX_MODEL_LEN \
    SPECULATIVE_ATTENTION_BACKEND SPECULATIVE_KV_CACHE_DTYPE ADDITIONAL_CONFIG_JSON \
    ATTENTION_BACKEND COMPILATION_CONFIG_JSON HF_OVERRIDES_JSON GENERATION_CONFIG \
    RESOLVED_PLE_PLACEMENT QWEN4_SM75_TUNING QWEN_SM75_PREFER_HUMMING NON_INTERACTIVE; do
    [[ -v $name ]] || continue
    printf '%s\0%s\0' "$name" "${!name}"
  done
} >"$prefix.vars"
printf '%s\0' "${VLLM_ARGS[@]}" >"$prefix.args"
printf '%s\0' "${DOCKER_RUNTIME_OPTIONS[@]}" >"$prefix.docker"
