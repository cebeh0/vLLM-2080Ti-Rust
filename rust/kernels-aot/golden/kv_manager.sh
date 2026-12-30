#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# KV-cache manager goldens (kv_manager.py): per route one container that
# builds the reference model as rank 0 of two on one GPU (dummy weights),
# plans the KV cache and drives the reference scheduler and manager on the
# CPU with synthetic requests.
#
# Usage: kv_manager.sh <run-name> <gpu> <model-dir> <quantization> <route-spec>...
#   route-spec: name:max_model_len:max_num_seqs:num_blocks:prefix_caching[:only]
#   e.g. 4x262K:262144:4:667:1
#   GOLDEN_KV_DTYPE=nvfp4 plans the cache of the NVFP4-KV route (a pool per
#   group; num_blocks is not used), with the environment docker_runtime.sh
#   sets for it and its chunks of 2,048 tokens.
#   GOLDEN_DRAFT=<dir> plans and runs with DFlash2 and this draft model;
#   routes of more than one sequence get the long-prefill threshold of
#   v0.3.5-post8's launcher, 2,560 tokens.
#   GOLDEN_BATCH=<tokens> replaces the route's token budget of a step.
#   GOLDEN_FAMILY=muse (Phase 8) takes the image and the settings of weicj's v0.3.8
#   for Muse Glimmer.
#   GOLDEN_IMAGE=<image> records with another image: weicj's v0.3.8 for the two
#   NVFP4-KV profiles that came with it. Its launcher sets a threshold of 128
#   tokens and a prefill interval of 4 steps for every model.
#   GOLDEN_SCRIPT=scheduler.py runs the scheduler goldens instead (scheduler.sh),
#   with GOLDEN_IMAGES=1 its loads of requests with images.
# Writes $RUSTPORT_BASE/golden/<run-name> (default base ~/rustport):
#   env.txt, <route>.log, out/<route>/{config.json,<scenario>.json}
set -euo pipefail
RUN=$1 GPU=$2 MODEL=$3 QUANT=$4
shift 4
(( $# > 0 )) || { echo "no routes given" >&2; exit 64; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
FAMILY=${GOLDEN_FAMILY:-qwen4}
FAMILY_ENV=(-e VLLM_SM75_PREFER_HUMMING=1 -e VLLM_KV_CACHE_LAYOUT=BLNHC)
case $FAMILY in
  qwen4) ;;
  muse)
    IMAGE=vllm-2080ti:0.3.8-vllm0.34.0
    FAMILY_ENV=(-e SM75_MUSE_TP2=1 -e VLLM_KV_CACHE_LAYOUT=BLHNC -e VLLM_USE_FLASHINFER_SAMPLER=0)
    : "${GOLDEN_BATCH:=2048}" ;;
  *) echo "no family $FAMILY" >&2; exit 64 ;;
esac
IMAGE=${GOLDEN_IMAGE:-$IMAGE}
OUT=$BASE/golden/$RUN
[[ -d "$MODEL" ]] || { echo "no model $MODEL" >&2; exit 64; }
KV_DTYPE=${GOLDEN_KV_DTYPE:-fp8}
KV_ENV=() KV_ARGS=(--kv-cache-dtype "$KV_DTYPE")
if [[ $KV_DTYPE == nvfp4 ]]; then
  KV_ENV=(-e VLLM_QWEN4_NVFP4_KV=1 -e VLLM_QWEN_AUDIT_COMPACT_KV=1
    -e VLLM_USE_V2_MODEL_RUNNER=1 -e VLLM_USE_FLASHINFER_SAMPLER=0)
  KV_ARGS+=(--max-num-batched-tokens 2048)
fi
[[ -z ${GOLDEN_BATCH:-} ]] || KV_ARGS+=(--max-num-batched-tokens "$GOLDEN_BATCH")
DRAFT=${GOLDEN_DRAFT:-} DRAFT_MOUNT=()
if [[ -n $DRAFT ]]; then
  [[ -d "$DRAFT" ]] || { echo "no draft model $DRAFT" >&2; exit 64; }
  DRAFT_MOUNT=(--mount "type=bind,source=$DRAFT,target=$DRAFT,readonly")
fi
mkdir -p "$OUT/out"
{
  date -Is
  echo "run=$RUN family=$FAMILY gpu=$GPU model=$MODEL quantization=$QUANT kv=$KV_DTYPE draft=${DRAFT:-none} batch=${GOLDEN_BATCH:-default} routes=$*"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  nvidia-smi --id="$GPU" --query-gpu=index,name,driver_version --format=csv
} >>"$OUT/env.txt" 2>&1

for SPEC in "$@"; do
  IFS=: read -r ROUTE MAX_LEN SEQS BLOCKS CACHING ONLY <<<"$SPEC"
  # Nothing else may use the GPU.
  if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
  used=$(nvidia-smi --id="$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  (( used < 300 )) || { echo "GPU $GPU busy (${used} MiB)" >&2; exit 3; }
  DRAFT_ARGS=()
  [[ -z $DRAFT ]] || DRAFT_ARGS=(--draft "$DRAFT")
  if [[ $IMAGE == *:0.3.8-* ]]; then
    DRAFT_ARGS+=(--long-prefill-token-threshold 128 --prefill-schedule-interval 4)
  elif [[ -n $DRAFT ]] && (( SEQS > 1 )); then
    DRAFT_ARGS+=(--long-prefill-token-threshold 2560)
  fi
  docker run --rm --gpus "\"device=$GPU\"" --ipc=host --network host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e GOLDEN_IMAGES="${GOLDEN_IMAGES:-0}" "${FAMILY_ENV[@]}" \
    ${KV_ENV[@]+"${KV_ENV[@]}"} \
    --mount "type=bind,source=$HERE,target=/rp-golden,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    ${DRAFT_MOUNT[@]+"${DRAFT_MOUNT[@]}"} \
    --mount "type=bind,source=$OUT,target=$OUT" \
    --entrypoint python3 "$IMAGE" "/rp-golden/${GOLDEN_SCRIPT:-kv_manager.py}" \
    --out "$OUT/out/$ROUTE" --model "$MODEL" --quantization "$QUANT" --route "$ROUTE" \
    --max-model-len "$MAX_LEN" --max-num-seqs "$SEQS" --num-blocks "$BLOCKS" \
    --prefix-caching "$CACHING" "${KV_ARGS[@]}" ${DRAFT_ARGS[@]+"${DRAFT_ARGS[@]}"} --only "${ONLY:-}" --port $((29530 + GPU)) \
    >"$OUT/$ROUTE.log" 2>&1 || { echo "route $ROUTE failed, see $OUT/$ROUTE.log" >&2; exit 1; }
  grep -E "^$ROUTE" "$OUT/$ROUTE.log" || true
done
echo "done: $OUT"
