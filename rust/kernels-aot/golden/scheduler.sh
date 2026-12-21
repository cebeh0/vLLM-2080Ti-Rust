#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Scheduler goldens (scheduler.py): as kv_manager.sh, per route one container
# that builds the route's KV-cache config and records the reference
# scheduler's step sequences under synthetic loads.
#
# Usage: scheduler.sh <run-name> <gpu> <model-dir> <quantization> <route-spec>...
#   route-spec: name:max_model_len:max_num_seqs:num_blocks:prefix_caching[:only]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GOLDEN_SCRIPT=scheduler.py exec bash "$HERE/kv_manager.sh" "$@"
