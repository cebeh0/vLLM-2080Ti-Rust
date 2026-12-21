#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# KV-cache plans and slot mappings of faked tensor-parallel ranks with DCP
# (kv_dcp.py), one container per rank, one after the other on one GPU,
# without test hooks.
#
# Usage: kv_dcp.sh <run-name> <gpu> <model-dir> <quantization> <world> <dcp> \
#                  <max-model-len> <available-memory> <rank>...
# Writes $RUSTPORT_BASE/golden/<run-name> (default base ~/rustport):
#   env.txt, w<world>d<dcp>r<rank>.log, out/w<world>d<dcp>r<rank>/plan.json
set -euo pipefail
RUN=$1 GPU=$2 MODEL=$3 QUANT=$4 WORLD=$5 DCP=$6 MAX_LEN=$7 MEMORY=$8
shift 8
(( $# > 0 )) || { echo "no ranks given" >&2; exit 64; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
OUT=$BASE/golden/$RUN
[[ -d "$MODEL" ]] || { echo "no model $MODEL" >&2; exit 64; }
mkdir -p "$OUT/out"
{
  date -Is
  echo "run=$RUN gpu=$GPU model=$MODEL quantization=$QUANT world=$WORLD dcp=$DCP max_model_len=$MAX_LEN available_memory=$MEMORY ranks=$*"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  nvidia-smi --id="$GPU" --query-gpu=index,name,driver_version --format=csv
} >>"$OUT/env.txt" 2>&1

for RANK in "$@"; do
  # Nothing else may use the GPU.
  if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
  used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  (( used < 300 )) || { echo "GPU $GPU busy (${used} MiB)" >&2; exit 3; }
  TAG=w${WORLD}d${DCP}r${RANK}
  docker run --rm --gpus "\"device=$GPU\"" --ipc=host --network host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e VLLM_SM75_PREFER_HUMMING=1 -e VLLM_KV_CACHE_LAYOUT=BLNHC \
    --mount "type=bind,source=$HERE,target=/rp-golden,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    --mount "type=bind,source=$OUT,target=$OUT" \
    --entrypoint python3 "$IMAGE" /rp-golden/kv_dcp.py \
    --out "$OUT/out/$TAG" --model "$MODEL" --quantization "$QUANT" --world "$WORLD" --dcp "$DCP" \
    --rank "$RANK" --max-model-len "$MAX_LEN" --available-memory "$MEMORY" \
    --port $((29500 + 10 * GPU + RANK)) \
    >"$OUT/$TAG.log" 2>&1 || { echo "rank $RANK failed, see $OUT/$TAG.log" >&2; exit 1; }
  tail -n 1 "$OUT/$TAG.log"
done
echo "done: $OUT"
