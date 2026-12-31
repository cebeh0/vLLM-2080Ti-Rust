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
# scripts/cargo-in-reference.sh. GOLDEN_FAMILY=muse (Phase 8) takes the tag
# v0.3.8 and launches Muse Glimmer with the port's own profile, which it copies
# into the reference directory; RUSTPORT_MODEL_DIR_MUSE and
# RUSTPORT_MODEL_DIR_MUSE_DRAFT are its models. GOLDEN_FAMILY=museint4 (Phase
# 10) does the same with the profile for INT4 weights,
# RUSTPORT_MODEL_DIR_MUSE_INT4 and RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT.
# GOLDEN_FAMILY=nvfp4kv takes v0.3.8, too, and launches Qwen4 with its two
# profiles with NVFP4 KV for 2 x 22 GB.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
run=$1 reference=$(realpath "$2")
out=${RUSTPORT_BASE:-$HOME/rustport}/golden/$run/out

mkdir -p "$out"
more=(${3:+--only "$3"})
if [[ ${GOLDEN_FAMILY:-qwen4} == @(muse|museint4|nvfp4kv) ]]; then
  sha256sum --quiet -c <<SUMS
02d638714979da4777b81b9c6f765066ee47cd457e01e4401757481d231aab98  $reference/launcher.sh
b622e93fe444e5ae8d23d961915ef032df180435517357710dd045556d32ebd0  $reference/tools/docker_runtime.sh
SUMS
fi
if [[ ${GOLDEN_FAMILY:-qwen4} == muse* ]]; then
  profile=nvfp4_w4a16
  model=${RUSTPORT_MODEL_DIR_MUSE:-/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-Uncensored}
  draft=${RUSTPORT_MODEL_DIR_MUSE_DRAFT:-/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}
  if [[ $GOLDEN_FAMILY == museint4 ]]; then
    more+=(--other-format "$model" "$draft")
    profile=int4_w4a8
    model=${RUSTPORT_MODEL_DIR_MUSE_INT4:-$HOME/rustport/models/Muse-Glimmer-1.5-30B-INT4}
    draft=${RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT:-$HOME/rustport/models/Muse-Glimmer-1.5-30B-INT4-assistant}
  fi
  exec python3 -I "$HERE/launcher.py" --reference "$reference" --out "$out" \
    --muse "muse15-30b/$profile/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env" \
    --model "$model" --draft "$draft" \
    --int4 "${RUSTPORT_MODEL_DIR:-/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4}" \
    "${more[@]}"
fi

if [[ ${GOLDEN_FAMILY:-qwen4} == nvfp4kv ]]; then
  more+=(--nvfp4kv)
else
  # launcher.sh and tools/docker_runtime.sh of the tag, without our opt-ins.
  sha256sum --quiet -c <<SUMS
0817d5e1e66d12ace0404d5587e34127ac0fc2cf784084097aa3c5fe821218b2  $reference/launcher.sh
efeea456a8444da62ed0c6f0ee96802a38d7b34f3778a6d9a9062cf128d90eeb  $reference/tools/docker_runtime.sh
SUMS
fi

exec python3 -I "$HERE/launcher.py" --reference "$reference" --out "$out" \
  --model "${RUSTPORT_MODEL_DIR:-/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4}" \
  --int4 "${RUSTPORT_MODEL_DIR_INT4:-$HOME/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound}" \
  --draft "${RUSTPORT_MODEL_DIR_DRAFT:-/opt/ki-server/models/Qwen4-35B-A3B-Dflash2}" \
  "${more[@]}"
