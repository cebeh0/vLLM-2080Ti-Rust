#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Scores recorded texts with the port (rustport-score, Phase 9, building block
# 2): the probability the model gives each of their tokens. Writes
# $RUSTPORT_BASE/quality/<run-name>.jsonl and .log. Compare two runs with
# quality.py scores. The texts are those of score_texts.py.
#
# Usage: run_scores.sh <run-name> <texts.jsonl> [rustport-score args...]
#   --shape prompt  read the texts as prompts and not in the steps of a decode
#   --first N       only the first N texts
#   --at-once N     so many texts at a time, on a route for several requests
#   --new-kernels L kernels of this port in the place of the original's
# Environment:
#   RUSTPORT_ROUTE      route of routes.sh (default fp8kv1x)
#   RUSTPORT_REF_MODE   safe (default), normal, fast or aggressive
#   RUSTPORT_REF_DRAFT  1 loads the draft model: the steps then read eight tokens
#                       and not one. The drafts are the text's own tokens
#   RUSTPORT_SERVER_AOT the port's kernels (default: see aot_dir in port.sh)
#   RUSTPORT_NEW_KERNELS
#                       the new kernels to use (--new-kernels; default: none)
set -euo pipefail
RUN=$1 TEXTS=$(realpath "$2")
shift 2
export RUSTPORT_ROUTE=${RUSTPORT_ROUTE:-fp8kv1x}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
OUT=$BASE/quality/$RUN
[[ ! -e "$OUT.jsonl" ]] || { echo "run exists: $OUT.jsonl" >&2; exit 1; }
mkdir -p "$BASE/quality"
# The container sees the repository only.
WORK=target/quality
mkdir -p "$HERE/../$WORK"
cp "$TEXTS" "$HERE/../$WORK/$RUN.texts"
trap 'rm -f "$HERE/../$WORK/$RUN".{texts,jsonl}' EXIT
DRAFT=()
if [[ ${RUSTPORT_REF_DRAFT:-0} == 1 ]]; then
  export RUSTPORT_MODEL_DIR_DRAFT=$DRAFT_MODEL
  DRAFT=(--draft-model-dir "$DRAFT_MODEL")
fi
[[ -z ${RUSTPORT_NEW_KERNELS:-} ]] || DRAFT+=(--new-kernels "$RUSTPORT_NEW_KERNELS")
wait_free_gpus
{
  echo "run=$RUN route=$ROUTE mode=${RUSTPORT_REF_MODE:-safe} draft=${RUSTPORT_REF_DRAFT:-0} args=$*"
  echo "kernels=$(realpath "${RUSTPORT_SERVER_AOT:-$(aot_dir)}") new=${RUSTPORT_NEW_KERNELS:-none} texts=$(sha256sum <"$TEXTS")"
} | tee "$OUT.log"
# port_cargo ends in exec.
(port_cargo run --release -p vllm-runner --bin rustport-score -- --route "$ROUTE" --mode "${RUSTPORT_REF_MODE:-safe}" \
  --model-dir "$MODEL" --texts "/repo/rust/$WORK/$RUN.texts" --out "/repo/rust/$WORK/$RUN.jsonl" "${DRAFT[@]}" "$@") 2>&1 |
  tee -a "$OUT.log"
mv "$HERE/../$WORK/$RUN.jsonl" "$OUT.jsonl"
