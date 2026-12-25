#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Goldens of the HTTP server (http_server.py): as text.sh, one container per
# part, side by side. No network. The reference builds its configuration only
# where it sees a GPU; it uses none. The part serve-drafts needs GOLDEN_DRAFT
# and is not among the default ones.
#
# Usage: http_server.sh <run-name> <model-dir> [part...]     (default: all parts)
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
GOLDEN_GPUS=all GOLDEN_SCRIPT=http_server.py exec bash "$HERE/text.sh" "$@"
