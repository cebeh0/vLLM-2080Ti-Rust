#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Tokenizer and chat-encoding goldens (text.py): the reference's classes on
# the CPU, one container per part, side by side. No GPU, no network.
#
# Usage: text.sh <run-name> <model-dir> [part...]     (default: all parts)
#   GOLDEN_SCRIPT=output.py runs the output goldens instead (output.sh),
#   GOLDEN_SCRIPT=chat_parser.py the parser goldens (chat_parser.sh),
#   GOLDEN_SCRIPT=http_server.py the server goldens (http_server.sh),
#   GOLDEN_SCRIPT=image.py the image goldens (image.sh),
#   GOLDEN_SCRIPT=muse_text.py the text goldens of Muse, muse_output.py its
#   output goldens, muse_parser.py its parser goldens and muse_image.py those of
#   its image processor, all from the image of its reference (v0.3.8).
#   GOLDEN_GPUS=all lets the containers see the GPUs (no part uses their memory).
#   GOLDEN_DRAFT=<dir> is the draft model, for the part serve-drafts.
#   GOLDEN_SEED=<number> makes other random cases than those of the tests; of
#   http_server.py and image.py only in the parts check-*, broken and urls, and
#   most of the requests are damaged then. The tests take them with
#   RUSTPORT_GOLDEN_DIR and RUSTPORT_DAMAGE_GOLDENS=1.
# Writes $RUSTPORT_BASE/golden/<run-name> (default base ~/rustport):
#   env.txt, <part>.log, out/
set -euo pipefail
RUN=$1 MODEL=$2
shift 2
PARTS=("$@")
SCRIPT=${GOLDEN_SCRIPT:-text.py}
case $SCRIPT in
  text.py) ALL=(tokens encode chat json) ;;
  output.py) ALL=(text stop logprobs words) ;;
  chat_parser.py) ALL=(full stream lag args request) ;;
  http_server.py) ALL=(schema numbers check-chat check-chat2 check-completion check-tokenize check-detokenize
                       serve-launcher serve-tools serve-plain long misc images) ;;
  image.py) ALL=(files broken jpeg webp exif sizes resize urls fetch positions edges strips) ;;
  muse_text.py) ALL=(tokens encode chat) ;;
  muse_output.py) ALL=(text stop logprobs words) ;;
  muse_parser.py) ALL=(full stream lag request) ;;
  muse_image.py) ALL=(resize batch values) ;;
  *) echo "unknown script $SCRIPT" >&2; exit 64 ;;
esac
(( ${#PARTS[@]} > 0 )) || PARTS=("${ALL[@]}")
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
FILES=(tiktoken.model tokenizer_config.json tokenization_qwen4.py encoding_qwen4.py)
if [[ $SCRIPT == muse_* ]]; then
  IMAGE=vllm-2080ti:0.3.8-vllm0.34.0
  FILES=(tokenizer.json tokenizer_config.json chat_template.jinja processor_config.json)
fi
OUT=$BASE/golden/$RUN
[[ -d "$MODEL" ]] || { echo "no model $MODEL" >&2; exit 64; }
mkdir -p "$OUT/out"
{
  date -Is
  echo "run=$RUN model=$MODEL parts=${PARTS[*]}"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  (cd "$MODEL" && sha256sum "${FILES[@]}")
} >>"$OUT/env.txt" 2>&1

DRAFT=()
DRAFT_ARG=()
if [[ -n "${GOLDEN_DRAFT:-}" ]]; then
  DRAFT=(--mount "type=bind,source=$GOLDEN_DRAFT,target=$GOLDEN_DRAFT,readonly")
  DRAFT_ARG=(--draft "$GOLDEN_DRAFT")
fi
GPUS=()
[[ -z "${GOLDEN_GPUS:-}" ]] || GPUS=(--gpus "$GOLDEN_GPUS")
SEED=()
[[ -z "${GOLDEN_SEED:-}" ]] || SEED=(-e GOLDEN_SEED="$GOLDEN_SEED")
pids=()
for PART in "${PARTS[@]}"; do
  docker run --rm "${GPUS[@]}" "${SEED[@]}" --network none --user "$(id -u):$(id -g)" -e HOME=/tmp \
    --mount "type=bind,source=$HERE,target=/rp-golden,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    --mount "type=bind,source=$OUT,target=$OUT" "${DRAFT[@]}" \
    --entrypoint python3 "$IMAGE" "/rp-golden/$SCRIPT" \
    --part "$PART" --model "$MODEL" --out "$OUT/out" "${DRAFT_ARG[@]}" >"$OUT/$PART.log" 2>&1 &
  pids+=($!)
done
failed=0
for i in "${!PARTS[@]}"; do
  if wait "${pids[$i]}"; then
    grep -E "cases$|written$|differ|^long run|^finish" "$OUT/${PARTS[$i]}.log" || true
  else
    echo "part ${PARTS[$i]} failed, see $OUT/${PARTS[$i]}.log" >&2
    failed=1
  fi
done
exit "$failed"
