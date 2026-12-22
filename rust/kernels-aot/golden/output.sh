#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Detokenizer and output goldens (output.py): as text.sh, one container per
# part, side by side. No GPU, no network.
#
# Usage: output.sh <run-name> <model-dir> [part...]     (default: all parts)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GOLDEN_SCRIPT=output.py exec bash "$HERE/text.sh" "$@"
