#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Parity over HTTP (Phase 5, building block 11): starts the parity reference
# (server.sh) or the port's rustport-server on the same route and puts the
# same requests to it, in the same order:
#   1. reference.py with the whole parity set         pass-1.jsonl
#   2. on a route with prefix caching, reference.py again with the prompts that
#      fill at least one KV block (2,112 tokens): they come from the cache now
#                                                     pass-2.jsonl
#   3. http_answers.py                                answers.jsonl
#   4. the launcher's start-up checks (launcher_checks.sh)
#                                                     launcher-checks.txt
# After each step it keeps the /metrics page (metrics-<step>.txt). Writes
# $RUSTPORT_BASE/parity/<run>/. Compare two runs with http_report.sh.
#
# Usage: run_http.sh <reference|port> <run-name> [steps, default 1234]
#
# RUSTPORT_ROUTE      a route of routes.sh: fp8kv1x to fp8kv4x, int4align, nvfp4kv
# RUSTPORT_KV_BLOCKS  the KV cache's block count on both sides (decision 5 of
#                     PLAN-PHASE5.md), default 550. Without effect on nvfp4kv,
#                     whose plan fixes the blocks of every group.
# RUSTPORT_SERVER_AOT the port's kernels (default: see aot_dir)
set -euo pipefail
SIDE=$1 RUN=$2 STEPS=${3:-1234}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=launcher_checks.sh
source "$HERE/launcher_checks.sh"
OUT=$BASE/parity/$RUN
[[ $SIDE == reference || $SIDE == port ]] || { echo "reference or port, not $SIDE" >&2; exit 64; }
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
BLOCKS=${RUSTPORT_KV_BLOCKS:-550}
[[ $BLOCKS =~ ^[0-9]+$ ]] || { echo "bad block count $BLOCKS" >&2; exit 64; }
# Bytes of a block of the FP8-KV routes on TP2 (the port's KvLayout::page_bytes),
# and half a block more: the count is the size divided by a block, rounded down.
KV_ARGS=(--kv-cache-memory-bytes $((BLOCKS * 12165120 + 12165120 / 2)))
[[ $ROUTE != nvfp4kv ]] || KV_ARGS=()

aot_dir() {
  local target=$HERE/../target
  case $ROUTE in
    fp8kv1x) echo "$target/aot-route" ;;
    fp8kv2x) echo "$BASE/aot/route-2x524K" ;;
    fp8kv3x) echo "$BASE/aot/route-3x300K" ;;
    fp8kv4x) echo "$BASE/aot/route-4x262K" ;;
    int4align) echo "$target/aot-int4" ;;
    nvfp4kv) echo "$target/aot-nvfp4kv" ;;
    *) echo "rustport-server has no route $ROUTE" >&2; return 1 ;;
  esac
}

PORT_PID=""
stop_port() {
  [[ -n $PORT_PID ]] || return 0
  kill -TERM "$PORT_PID" 2>/dev/null || true
  wait "$PORT_PID" || echo "the port's server ended with status $?"
  PORT_PID=""
}

start_port() {
  local aot
  aot=$(realpath "${RUSTPORT_SERVER_AOT:-$(aot_dir)}")
  echo "port kernels=$aot" >>"$OUT/env.txt"
  # A process substitution keeps the PID that of cargo-in-reference.sh, which
  # becomes docker run and hands SIGTERM on to the server.
  RUSTPORT_TRITON_AOT=$aot/triton RUSTPORT_HUMMING_AOT=$aot/humming \
    RUSTPORT_NETWORK=host RUSTPORT_MODEL_DIR=$MODEL \
    "$HERE/../scripts/cargo-in-reference.sh" run --release -p vllm-server --bin rustport-server -- \
    --route "$ROUTE" --model "$MODEL" --served-model-name "$SERVED" \
    --host 127.0.0.1 --port 8000 --reasoning-parser qwen4 \
    --tool-call-parser qwen4 --enable-auto-tool-choice --enable-prompt-tokens-details \
    "${KV_ARGS[@]}" >"$OUT/port.log" 2>&1 </dev/null &
  PORT_PID=$!
  local _
  for _ in $(seq 1 900); do
    curl -fsS -o /dev/null http://127.0.0.1:8000/health 2>/dev/null && return 0
    kill -0 "$PORT_PID" 2>/dev/null || break
    sleep 1
  done
  echo "the port's server did not start" >&2
  tail -n 20 "$OUT/port.log" >&2
  return 4
}

metrics() {
  curl -fsS http://127.0.0.1:8000/metrics >"$OUT/metrics-$1.txt"
}

# The ids of the prompts whose cached blocks a second pass can read.
filling_a_block() {
  python3 -I -c '
import json, sys
print(",".join(r["id"] for r in map(json.loads, open(sys.argv[1])) if len(r["prompt_token_ids"]) > 2112))' \
    "$OUT/pass-1.jsonl"
}

if [[ $SIDE == reference ]] && (( ${#KV_ARGS[@]} )); then
  export RUSTPORT_VLLM_EXTRA="${KV_ARGS[*]}"
fi
# A server that just stopped may take a moment to hand its memory back.
for try in $(seq 1 30); do
  ! require_free_gpus 2>/dev/null || break
  sleep 1
done
require_free_gpus
mkdir -p "$OUT"
write_env "$OUT" "run=$RUN http side=$SIDE steps=$STEPS"
echo "http route=$ROUTE kv args=${KV_ARGS[*]:-<none>}" >>"$OUT/env.txt"
trap 'stop_port; stop_server "$OUT"' EXIT
if [[ $SIDE == reference ]]; then start_server "$OUT"; else start_port; fi
echo "server up after $SECONDS s"
RC=0
if [[ $STEPS == *1* ]]; then
  client "$OUT" reference.py --out "$OUT/pass-1.jsonl" --max-model-len "$MAX_MODEL_LEN" 2>&1 |
    tee "$OUT/client-1.log"
  metrics pass-1
fi
if [[ $STEPS == *2* ]] && (( ${#PARITY_PREFIX_SETS[@]} == 0 )); then
  client "$OUT" reference.py --out "$OUT/pass-2.jsonl" --max-model-len "$MAX_MODEL_LEN" \
    --only "$(filling_a_block)" 2>&1 | tee "$OUT/client-2.log"
  metrics pass-2
fi
if [[ $STEPS == *3* ]]; then
  client "$OUT" http_answers.py --out "$OUT/answers.jsonl" --max-model-len "$MAX_MODEL_LEN" 2>&1 |
    tee "$OUT/client-3.log"
  metrics answers
fi
if [[ $STEPS == *4* ]]; then
  launcher_checks "$OUT" 2>&1 | tee "$OUT/launcher-checks.txt" || RC=$?
  metrics launcher
fi
echo "done: $OUT (status $RC, $SECONDS s)"
exit "$RC"
