#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Repeats an engine parity run of the reference (run_engine.sh) with the port's
# engine (rustport-engine, crates/vllm-runner) in the reference image and
# compares the two (engine_compare.py). Writes $RUSTPORT_BASE/parity/<name>/:
# requests.jsonl, schedule/port.jsonl, with speculative decoding
# spec/port.jsonl, port.log, compare.log.
#
# Usage: run_engine_port.sh <name> <run> [--topk]
#   --topk  take the run's recorded QSA block selections (deviation A6); every
#           request must then be equal, not only those within the indexer budget
#
# The port runs in the mode of the run. A run with speculative decoding (Phase 6)
# gets the draft model of server.sh.
# With several requests at a time it can only be equal with --topk or if all of
# its requests stay within the indexer budget (FINDINGS-PHASE6.md section 3.4).
#
# Muse has no block selections: there every request must be equal.
#
# RUSTPORT_AOT_MULTI  the routes' kernels (default $RUSTPORT_BASE/aot)
set -euo pipefail
NAME=$1 RUN=$2 TOPK=${3:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
SRC=$BASE/parity/$RUN OUT=$BASE/parity/$NAME
[[ -f "$SRC/requests.jsonl" ]] || { echo "no run $SRC" >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
[[ -z $TOPK || $TOPK == --topk ]] || { echo "unknown argument $TOPK" >&2; exit 64; }
ROUTE=$(sed -n 's/^engine route=//p' "$SRC/env.txt")
case $ROUTE in
  fp8kv1x) SIZE=1x1M ;;
  fp8kv2x) SIZE=2x524K ;;
  fp8kv3x) SIZE=3x300K ;;
  fp8kv4x) SIZE=4x262K ;;
  nvfp4kv1x) SIZE=nvfp4kv-1x1M ;;
  nvfp4kv2x) SIZE=nvfp4kv-2x524K ;;
  muse | museint4) SIZE=$ROUTE ;;
  *) echo "no route of an engine run in $SRC/env.txt" >&2; exit 1 ;;
esac
MODEL=()
EXACT=${TOPK:+--exact}
DRAFT_MODEL=/opt/ki-server/models/Qwen4-35B-A3B-Dflash2  # routes.sh
if [[ $ROUTE == muse* ]]; then
  [[ -z $TOPK ]] || { echo "Muse has no block selections" >&2; exit 64; }
  EXACT=--exact
  DRAFT_MODEL=/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
  MODEL=(--model-dir "${RUSTPORT_MODEL_DIR_MUSE:-/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-Uncensored}")
  if [[ $ROUTE == museint4 ]]; then
    DRAFT_MODEL=$BASE/models/Muse-Glimmer-1.5-30B-INT4-assistant
    MODEL=(--model-dir "${RUSTPORT_MODEL_DIR_MUSE_INT4:-$BASE/models/Muse-Glimmer-1.5-30B-INT4}")
  fi
fi
# Runs before Phase 6 have no such line: safe, without drafts.
LAUNCH=$(sed -n 's/^engine launch=//p' "$SRC/env.txt")
DRAFT=()
case ${LAUNCH:=safe draft=0} in
  "safe draft=0") ;;
  "safe draft=1" | "fast draft=1" | "normal draft=1" | "aggressive draft=1") DRAFT=(--draft-model-dir "$DRAFT_MODEL") ;;
  *) echo "the port has no mode $LAUNCH" >&2; exit 1 ;;
esac
MODE=${LAUNCH% draft=*}
export RUSTPORT_MODEL_DIR_DRAFT=$DRAFT_MODEL
export RUSTPORT_AOT_MULTI=${RUSTPORT_AOT_MULTI:-$BASE/aot}
export RUSTPORT_TRITON_AOT=$RUSTPORT_AOT_MULTI/route-$SIZE/triton
export RUSTPORT_HUMMING_AOT=$RUSTPORT_AOT_MULTI/route-$SIZE/humming
if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
# A server that just stopped may take a moment to hand its memory back.
for try in $(seq 1 30); do
  USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sort -n | tail -1)
  (( USED >= 300 )) || break
  [[ $try != 30 ]] || { echo "GPU busy (${USED} MiB)" >&2; exit 3; }
  sleep 1
done
mkdir -p "$OUT"
# The parity directory is mounted read-only; the program writes to target/.
WORK=target/parity/$NAME
cd "$HERE/.."
rm -rf "$WORK"
mkdir -p "$WORK"
RC=0
scripts/cargo-in-reference.sh run --release -p vllm-runner --bin rustport-engine -- \
  --run "$SRC" --out "$WORK" --route "$ROUTE" --mode "$MODE" "${MODEL[@]}" "${DRAFT[@]}" ${TOPK:+"$TOPK"} >"$OUT/port.log" 2>&1 || RC=$?
cp -r "$WORK"/. "$OUT/"
rm -rf "$WORK"
echo "port status $RC: $OUT"
[[ $RC == 0 ]] || { tail -n 20 "$OUT/port.log"; exit "$RC"; }
python3 -I "$HERE/engine_compare.py" "$OUT" "$SRC" --unseeded ${EXACT:+"$EXACT"} 2>&1 | tee "$OUT/compare.log" || RC=$?
exit "$RC"
