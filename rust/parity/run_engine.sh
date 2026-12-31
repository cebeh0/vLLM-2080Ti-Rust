#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Engine parity run of the reference (Phase 5, building block 6): a route of
# parity/routes.sh (RUSTPORT_ROUTE fp8kv4x, fp8kv3x, fp8kv2x or nvfp4kv2x with
# several requests at a time, fp8kv1x, nvfp4kv1x and muse with one), started like every parity reference
# (server.sh), driven with a load of engine_set.py. Writes
# $RUSTPORT_BASE/parity/<run>/:
#   requests.jsonl              what each request got (engine_load.py)
#   trace/schedule/<pid>.jsonl  the schedule tape (probes/rp_schedule.py)
#   trace/topk/rank<r>.bin      with RUSTPORT_TOPK=1 the QSA block selections
#                               (probes/rp_topk.py)
#   trace/spec/rank<r>.jsonl    with speculative decoding the drafts and the
#                               accepted tokens of every step (probes/rp_spec.py)
#
# RUSTPORT_REF_DRAFT=1 leaves the profile's speculative decoding on (Phase 6),
# RUSTPORT_REF_MODE picks the launcher's mode (server.sh); a repeated run needs
# the same two settings as its source.
#
# RUSTPORT_TOPK=replay hands a repeated run the block selections its source
# recorded with RUSTPORT_TOPK=1 (Phase 6).
#
# Usage: run_engine.sh <run-name> <main|tight|preempt|long|plp|short|single>
#                                                           natural arrivals
#        run_engine.sh <run-name> repeat <run>              the requests of an
#                                                           earlier run at its
#                                                           arrivals (probes/
#                                                           rp_arrivals.py)
#
# RUSTPORT_KV_BLOCKS  the KV cache's block count, fixed with
#                     --kv-cache-memory-bytes as decision 5 of PLAN-PHASE5.md
#                     asks for parity runs (default 550, with speculative
#                     decoding 399 and on fp8kv1x 510, FINDINGS-PHASE6.md
#                     section 6: no multiple of 16, as Triton picks other
#                     variants of the QSA kernels for one; on muse "profile",
#                     which leaves the size to the profile's GPU_UTIL). A repeated run
#                     takes the earlier run's count. Without effect with NVFP4
#                     KV, whose plan fixes the blocks of every group.
#                     The launcher refuses a count that cannot hold every
#                     sequence at full length; the default with speculative
#                     decoding and the loads "tight" and "preempt" need the
#                     opt-in of allow_tight_kv.sh in the fork copy.
# RUSTPORT_IN_FLIGHT  requests in flight in a natural run (default
#                     max_num_seqs + 2, so that some always wait)
set -euo pipefail
RUN=$1 LOAD=$2 SOURCE=${3:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
[[ $ROUTE == fp8kv[1-4]x || $ROUTE == nvfp4kv[12]x || $ROUTE == muse* ]] || { echo "no engine run on route $ROUTE" >&2; exit 64; }
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
DRAFT=${RUSTPORT_REF_DRAFT:-0}
MODE=${RUSTPORT_REF_MODE:-safe}
if [[ $ROUTE == nvfp4kv* ]]; then
  BLOCKS=profile
elif [[ $ROUTE == muse* ]]; then
  BLOCKS=${RUSTPORT_KV_BLOCKS:-profile}
elif [[ $DRAFT == 1 ]]; then
  BLOCKS=399
  [[ $ROUTE != fp8kv1x ]] || BLOCKS=510
  BLOCKS=${RUSTPORT_KV_BLOCKS:-$BLOCKS}
else
  BLOCKS=${RUSTPORT_KV_BLOCKS:-550}
fi
# Bytes of a block of the FP8-KV routes on TP2: 2,112 tokens (the port's
# KvLayout::page_bytes), with DFlash2 2,304 tokens (kv_bytes / num_blocks of
# the schedule tape's config event).
BLOCK_BYTES=12165120
[[ $DRAFT != 1 ]] || BLOCK_BYTES=13271040
# Muse: 64 tokens of 13 layers, with and without the draft.
[[ $ROUTE != muse* ]] || BLOCK_BYTES=212992
if [[ $LOAD == repeat ]]; then
  SRC=$BASE/parity/$SOURCE
  [[ -f "$SRC/requests.jsonl" ]] || { echo "no run $SRC" >&2; exit 1; }
  grep -qx "engine route=$ROUTE" "$SRC/env.txt" || { echo "$SOURCE ran another route" >&2; exit 1; }
  # Runs before Phase 6 have no such line: safe, without drafts.
  LAUNCH=$(sed -n 's/^engine launch=//p' "$SRC/env.txt")
  [[ ${LAUNCH:-safe draft=0} == "$MODE draft=$DRAFT" ]] ||
    { echo "$SOURCE ran as ${LAUNCH:-safe draft=0}" >&2; exit 1; }
  BLOCKS=$(sed -n 's/^engine kv_blocks=//p' "$SRC/env.txt")
fi
if [[ $BLOCKS != profile ]]; then
  [[ $BLOCKS =~ ^[0-9]+$ ]] || { echo "bad block count $BLOCKS" >&2; exit 64; }
  # Half a block more: the count is the size divided by a block, rounded down.
  export RUSTPORT_VLLM_EXTRA="--kv-cache-memory-bytes $((BLOCKS * BLOCK_BYTES + BLOCK_BYTES / 2))"
fi
if [[ $BLOCKS != profile && $ROUTE != muse* ]] && (( BLOCKS < 500 )); then
  grep -q RUSTPORT_ALLOW_TIGHT_KV "$FORK/launcher.sh" ||
    { echo "$FORK lacks the small-cache opt-in (allow_tight_kv.sh)" >&2; exit 1; }
  export RUSTPORT_ALLOW_TIGHT_KV=1
fi
require_free_gpus
mkdir -p "$OUT/trace/site"
cp "$HERE/engine/sitecustomize.py" "$HERE"/probes/rp_{schedule,arrivals,topk}.py "$OUT/trace/site/"
[[ $DRAFT != 1 ]] || cp "$HERE/probes/rp_spec.py" "$OUT/trace/site/"
write_env "$OUT" "run=$RUN engine load=$LOAD source=${SOURCE:-<none>} topk=${RUSTPORT_TOPK:-0}"
{
  echo "engine route=$ROUTE"
  echo "engine kv_blocks=$BLOCKS"
  echo "engine launch=$MODE draft=$DRAFT"
} >>"$OUT/env.txt"
if [[ $LOAD == repeat ]]; then
  mkdir -p "$OUT/source/schedule"
  cp "$SRC/requests.jsonl" "$OUT/source/"
  cp "$SRC"/trace/schedule/*.jsonl "$OUT/source/schedule/"
  ARGS=(--repeat "$OUT/source")
  if [[ ${RUSTPORT_TOPK:-0} == replay ]]; then
    mkdir "$OUT/trace/replay"
    ln "$SRC"/trace/topk/rank*.bin "$OUT/trace/replay/"  # hard links, 20 KB per token
    ARGS+=(--topk)
  fi
else
  ARGS=(--load "$LOAD" --in-flight "${RUSTPORT_IN_FLIGHT:-$((MAX_NUM_SEQS + 2))}"
        --max-model-len "$MAX_MODEL_LEN")
fi
[[ ${RUSTPORT_TOPK:-0} != 1 ]] || ARGS+=(--topk)
[[ $DRAFT != 1 ]] || ARGS+=(--speculative)
trap 'stop_server "$OUT"' EXIT
export RUSTPORT_TRACE_DIR=$OUT/trace
start_server "$OUT"
RC=0
client "$OUT" engine_load.py --trace-dir "$OUT/trace" --out "$OUT/requests.jsonl" "${ARGS[@]}" \
  2>&1 | tee "$OUT/client.log" || RC=$?
echo "client status $RC: $OUT"
exit "$RC"
