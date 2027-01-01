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
# Usage: run_engine_port.sh <name> <run> [--topk|--exact]
#   --topk   take the run's recorded QSA block selections (deviation A6); every
#            request must then be equal, not only those within the indexer budget
#   --exact  every request must be equal without that: for a run of v0.3.9 or
#            later, which selects in a fixed order
#
# The port runs in the mode of the run. A run with speculative decoding (Phase 6)
# gets the draft model of server.sh.
# With several requests at a time and a run of v0.3.8 or older it can only be
# equal with --topk or if all of its requests stay within the indexer budget
# (FINDINGS-PHASE6.md section 3.4).
#
# Muse has no block selections: there every request must be equal.
#
# RUSTPORT_SERVER_AOT  the route's kernels (default $RUSTPORT_BASE/kernels/<route>)
set -euo pipefail
NAME=$1 RUN=$2 TOPK=${3:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
SRC=$BASE/parity/$RUN OUT=$BASE/parity/$NAME
[[ -f "$SRC/requests.jsonl" ]] || { echo "no run $SRC" >&2; exit 1; }
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
[[ -z $TOPK || $TOPK == --topk || $TOPK == --exact ]] || { echo "unknown argument $TOPK" >&2; exit 64; }
EXACT=${TOPK:+--exact}
[[ $TOPK != --exact ]] || TOPK=
ROUTE=$(sed -n 's/^engine route=//p' "$SRC/env.txt")
case $ROUTE in
  fp8kv[1-4]x | nvfp4kv[12]x | muse | museint4) ;;
  *) echo "no route of an engine run in $SRC/env.txt" >&2; exit 1 ;;
esac
MODEL=()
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
AOT=${RUSTPORT_SERVER_AOT:-$BASE/kernels/$ROUTE}
export RUSTPORT_TRITON_AOT=$AOT/triton RUSTPORT_HUMMING_AOT=$AOT/humming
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
