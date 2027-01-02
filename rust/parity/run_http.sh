#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Parity over HTTP (Phase 5, building blocks 11 and 14): starts the parity
# reference (server.sh) or the port's rustport-server on the same route and puts
# the same requests to it, in the same order:
#   1. reference.py with the whole parity set         pass-1.jsonl
#   2. on a route with prefix caching, reference.py again with the prompts that
#      fill at least one KV block (2,112 tokens, with drafts 2,304): they come
#      from the cache now
#                                                     pass-2.jsonl
#   3. http_answers.py                                answers.jsonl
#   4. the launcher's start-up checks (launcher_checks.sh)
#                                                     launcher-checks.txt
# and with images (building block 14), only if the steps are given:
#   5. image_set.py with the whole set                images-1.jsonl
#   6. on a route with prefix caching, image_set.py again with the chats that
#      fill at least one KV block                     images-2.jsonl
#   7. on a route for several requests at a time, image_groups.py
#                                                     image-groups.jsonl
#   8. http_image_answers.py                          image-answers.jsonl
# and, only if the step is given:
#   9. sampling.py, the seeded requests up to the QSA indexer budget; with
#      drafts without the two settings the reference refuses then (min_p,
#      logit_bias), for Muse without the thinking budget, which it refuses
#      always                                         sampling.jsonl
#   g. gsm8k.py, the 1,319 test questions of GSM8K (Phase 9): the quality test
#      of new kernels. Compare two runs with quality.py. It needs the questions
#      in RUSTPORT_GSM8K, of which it asks the first RUSTPORT_GSM8K_FIRST
#      if that is set, RUSTPORT_GSM8K_AT_ONCE at a time (default 1)
#                                          gsm8k.jsonl, dashboard.json (port)
# The steps run in this order. With drafts every record of a single request
# holds the accepted drafts of each of its steps.
# After each step it keeps the /metrics page (metrics-<step>.txt). Writes
# $RUSTPORT_BASE/parity/<run>/. Compare two runs with http_report.sh.
#
# Usage: run_http.sh <reference|port|launcher> <run-name> [steps, default 1234]
#   launcher  the port as a user starts it, with rustport-launcher and the
#             runtime image (launched.sh). RUSTPORT_KV_BLOCKS has no effect: the
#             KV cache is as large as the profile makes it.
#
# RUSTPORT_ROUTE      a route of routes.sh: fp8kv1x to fp8kv4x,
#                     nvfp4kv1x, nvfp4kv2x, muse, museint4
# RUSTPORT_KV_BLOCKS  the KV cache's block count on both sides (decision 5 of
#                     PLAN-PHASE5.md), default 550, with drafts 510 on fp8kv1x
#                     and 399 elsewhere, for Muse 41,000, with INT4 weights 40,000.
#                     Without effect with NVFP4 KV, whose
#                     plan fixes the blocks of every group.
# RUSTPORT_REF_DRAFT  1 runs both sides with DFlash2 (Phase 6). With several
#                     requests at a time such a pool holds fewer than all of
#                     them at full length: the port starts with
#                     --allow-tight-kv, the reference needs
#                     RUSTPORT_ALLOW_TIGHT_KV=1 (allow_tight_kv.sh).
# RUSTPORT_REF_MODE   the launcher's mode on both sides (default safe)
# RUSTPORT_PLE_PLACEMENT  where the N-gram table lies: ssd or ram, with the side
#                     launcher also auto (default: ssd, launcher auto)
# RUSTPORT_DEPTH      "short" keeps steps 1 and 5 to the prompts whose context
#                     stays within the QSA indexer budget of 2,048 tokens, up to
#                     which the runs must agree bitwise ("kurz" in
#                     PLAN-PHASE6.md section 4); default "full"
# RUSTPORT_SERVER_AOT the port's kernels (default: see aot_dir)
# RUSTPORT_GSM8K      test.jsonl of github.com/openai/grade-school-math (default
#                     $RUSTPORT_BASE/gsm8k/test.jsonl)
set -euo pipefail
SIDE=$1 RUN=$2 STEPS=${3:-1234}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
# shellcheck source=launched.sh
source "$HERE/launched.sh"
# shellcheck source=launcher_checks.sh
source "$HERE/launcher_checks.sh"
OUT=$BASE/parity/$RUN
[[ $SIDE =~ ^(reference|port|launcher)$ ]] ||
  { echo "reference, port or launcher, not $SIDE" >&2; exit 64; }
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
# Tokens and bytes of a block of the FP8-KV routes on TP2 (the port's
# KvLayout::page_bytes), here of Qwen4.
BLOCK_TOKENS=2112 BLOCK_BYTES=12165120 BLOCKS=550
if [[ ${RUSTPORT_REF_DRAFT:-0} == 1 ]]; then
  BLOCK_TOKENS=2304 BLOCK_BYTES=13271040 BLOCKS=399
  [[ $ROUTE != fp8kv1x ]] || BLOCKS=510
fi
END="<|im_end|>"
if [[ $ROUTE == muse* ]]; then
  # Muse Glimmer: small blocks, the same with and without drafts, and nearly as
  # many as the profile makes with them (41,124; with INT4 weights 40,643 as
  # long as that profile said GPU_UTIL=0.94).
  BLOCK_TOKENS=64 BLOCK_BYTES=212992 BLOCKS=41000
  [[ $ROUTE != museint4 ]] || BLOCKS=40000
  END="<|eot|>"
fi
BUDGET=2048
LONGEST=$MAX_MODEL_LEN
case ${RUSTPORT_DEPTH:-full} in
  full) ;;
  short) LONGEST=$BUDGET ;;
  *) echo "full or short, not $RUSTPORT_DEPTH" >&2; exit 64 ;;
esac
BLOCKS=${RUSTPORT_KV_BLOCKS:-$BLOCKS}
[[ $BLOCKS =~ ^[0-9]+$ ]] || { echo "bad block count $BLOCKS" >&2; exit 64; }
# Half a block more: the count is the size divided by a block, rounded down.
KV_ARGS=(--kv-cache-memory-bytes $((BLOCKS * BLOCK_BYTES + BLOCK_BYTES / 2)))
[[ $ROUTE != nvfp4kv* && $SIDE != launcher ]] || KV_ARGS=()
PORT_ARGS=("${KV_ARGS[@]}" --allow-tight-kv)

metrics() {
  curl -fsS http://127.0.0.1:8000/metrics >"$OUT/metrics-$1.txt"
}

# image_client <script> <recording> <log> [args...]
image_client() {
  local script=$1 recording=$2 log=$3
  shift 3
  client "$OUT" "$script" --out "$OUT/$recording.jsonl" --image-limit "$IMAGE_LIMIT" "$@" 2>&1 |
    tee "$OUT/$log.log"
  metrics "$recording"
}

# The ids of the prompts whose cached blocks a second pass can read.
filling_a_block() {
  python3 -I -c '
import json, sys
print(",".join(r["id"] for r in map(json.loads, open(sys.argv[1])) if len(r["prompt_token_ids"]) > int(sys.argv[2])))' \
    "$OUT/pass-1.jsonl" "$BLOCK_TOKENS"
}

if [[ $SIDE == reference ]] && (( ${#KV_ARGS[@]} )); then
  export RUSTPORT_VLLM_EXTRA="${KV_ARGS[*]}"
fi
wait_free_gpus
[[ $SIDE != launcher ]] || RUSTPORT_PLE_PLACEMENT=${RUSTPORT_PLE_PLACEMENT:-auto}
mkdir -p "$OUT"
[[ $STEPS != *g* ]] || cp "${RUSTPORT_GSM8K:-$BASE/gsm8k/test.jsonl}" "$OUT/questions.jsonl"
write_env "$OUT" "run=$RUN http side=$SIDE steps=$STEPS depth=${RUSTPORT_DEPTH:-full}"
echo "http route=$ROUTE kv args=${KV_ARGS[*]:-<none>}" >>"$OUT/env.txt"
trap 'stop_launched "$OUT"; stop_port; stop_server "$OUT"' EXIT
case $SIDE in
  reference) start_server "$OUT" ;;
  port) start_port "$OUT" "${PORT_ARGS[@]}" ;;
  launcher) start_launched "$OUT" ;;
esac
echo "server up after $SECONDS s"
RC=0
if [[ $STEPS == *1* ]]; then
  client "$OUT" reference.py --out "$OUT/pass-1.jsonl" --max-model-len "$LONGEST" 2>&1 |
    tee "$OUT/client-1.log"
  metrics pass-1
fi
if [[ $STEPS == *2* ]] && (( ${#PARITY_PREFIX_SETS[@]} == 0 )); then
  client "$OUT" reference.py --out "$OUT/pass-2.jsonl" --max-model-len "$MAX_MODEL_LEN" \
    --only "$(filling_a_block)" 2>&1 | tee "$OUT/client-2.log"
  metrics pass-2
fi
if [[ $STEPS == *3* ]]; then
  client "$OUT" http_answers.py --out "$OUT/answers.jsonl" --max-model-len "$MAX_MODEL_LEN" --end "$END" 2>&1 |
    tee "$OUT/client-3.log"
  metrics answers
fi
if [[ $STEPS == *4* ]]; then
  launcher_checks "$OUT" 2>&1 | tee "$OUT/launcher-checks.txt" || RC=$?
  metrics launcher
fi
if [[ $STEPS == *5* ]]; then
  image_client image_set.py images-1 client-5 --max-model-len "$LONGEST" --block-tokens "$BLOCK_TOKENS"
fi
if [[ $STEPS == *6* ]] && (( ${#PARITY_PREFIX_SETS[@]} == 0 )); then
  image_client image_set.py images-2 client-6 --known "$OUT/images-1.jsonl" --longer-than "$BLOCK_TOKENS" \
    --block-tokens "$BLOCK_TOKENS"
fi
if [[ $STEPS == *7* ]] && (( MAX_NUM_SEQS > 1 )); then
  image_client image_groups.py image-groups client-7 --slots "$MAX_NUM_SEQS"
fi
if [[ $STEPS == *8* ]]; then
  image_client http_image_answers.py image-answers client-8
fi
if [[ $STEPS == *9* ]]; then
  SKIP=
  [[ ${RUSTPORT_REF_DRAFT:-0} != 1 ]] || SKIP=min-p-0.05,logit-bias
  [[ $ROUTE != muse* ]] || SKIP+=${SKIP:+,}thinking-budget-32
  client "$OUT" sampling.py --out "$OUT/sampling.jsonl" --only-check exact --max-model-len "$BUDGET" \
    --skip-config "$SKIP" 2>&1 | tee "$OUT/client-9.log"
  metrics sampling
fi
if [[ $STEPS == *g* ]]; then
  client "$OUT" gsm8k.py --out "$OUT/gsm8k.jsonl" --questions "$OUT/questions.jsonl" \
    ${RUSTPORT_GSM8K_FIRST:+--first "$RUSTPORT_GSM8K_FIRST"} \
    ${RUSTPORT_GSM8K_AT_ONCE:+--at-once "$RUSTPORT_GSM8K_AT_ONCE"} 2>&1 | tee "$OUT/client-g.log"
  metrics gsm8k
  # Also without --disable-log-stats: the steps and their drafts.
  [[ $SIDE != port ]] || curl -fsS http://127.0.0.1:8000/dashboard/data -o "$OUT/dashboard.json"
fi
echo "done: $OUT (status $RC, $SECONDS s)"
exit "$RC"
