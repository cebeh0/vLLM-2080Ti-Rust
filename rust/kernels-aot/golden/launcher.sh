#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Goldens of the launcher (launcher.py). Runs on the host with the unmodified
# launcher.sh, tools/ and profiles/ of the tag v0.3.5-post8, for example from
#   git archive v0.3.5-post8 launcher.sh tools profiles PROJECT_RELEASE.env VERSION
# Starts no container and uses no GPU: nvidia-smi is a stand-in.
#
# Usage: launcher.sh <run-name> <reference directory> [case-name-prefix]
#
# Environment: RUSTPORT_BASE (default ~/rustport), RUSTPORT_MODEL_DIR,
# RUSTPORT_MODEL_DIR_INT4 and RUSTPORT_MODEL_DIR_DRAFT as in
# scripts/cargo-in-reference.sh.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$1 reference=$(realpath "$2")
out=${RUSTPORT_BASE:-$HOME/rustport}/golden/$run/out

# launcher.sh and tools/docker_runtime.sh of the tag, without our opt-ins.
sha256sum --quiet -c <<SUMS
0817d5e1e66d12ace0404d5587e34127ac0fc2cf784084097aa3c5fe821218b2  $reference/launcher.sh
efeea456a8444da62ed0c6f0ee96802a38d7b34f3778a6d9a9062cf128d90eeb  $reference/tools/docker_runtime.sh
SUMS

mkdir -p "$out"
exec python3 -I "$HERE/launcher.py" --reference "$reference" --out "$out" \
  --model "${RUSTPORT_MODEL_DIR:-/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4}" \
  --int4 "${RUSTPORT_MODEL_DIR_INT4:-$HOME/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound}" \
  --draft "${RUSTPORT_MODEL_DIR_DRAFT:-/opt/ki-server/models/Qwen4-35B-A3B-Dflash2}" \
  ${3:+--only "$3"}
