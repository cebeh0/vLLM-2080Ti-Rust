#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Does the reference repeat itself with DFlash2 (Phase 6, building block 1)?
# One start of a route's server (RUSTPORT_ROUTE, routes.sh) in one of the
# launcher's modes, with the profile's speculative decoding, and four clients:
#   1. reference.py with the whole parity set                    pass-1.jsonl
#   2. reference.py again with the prompts up to the QSA indexer
#      budget (prompt plus max_tokens at most 2,048 tokens)      pass-2.jsonl
#   3. sampling.py, the seeded requests up to that budget, without
#      the two settings the reference refuses with speculative
#      decoding (min_p, logit_bias), for Muse also without the
#      thinking budget, which its launcher does not configure     sampling.jsonl
#   4. http_answers.py                                           answers.jsonl
#   5. salted.py, prefills of several lengths, each several
#      times without the prefix cache                            salted.jsonl
# After each it keeps the /metrics page (metrics-<step>.txt), whose
# spec_decode counters give drafts and accepted tokens. Writes
# $RUSTPORT_BASE/parity/<run>/. Start it twice with two run names and compare
# with repeat_report.py.
#
# Usage: run_repeat.sh <run-name> <safe|fast|normal|aggressive> [steps, default 1234]
#
# RUSTPORT_KV_BYTES  the KV cache's size per rank; unset leaves it to the profile
# RUSTPORT_PROBES    names of probes/ to load in the server's processes, for
#                    example "rp_schedule rp_spec"; what they write is in
#                    <run>/trace/. rp_topk writes 2 KiB per layer and token.
# RUSTPORT_ONLY      ids of prompts.py, comma-separated: step 1 sends only these
# RUSTPORT_REF_DRAFT 0 leaves the drafts out (default 1)
set -euo pipefail
RUN=$1 MODE=$2 STEPS=${3:-1234}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
[[ $MODE =~ ^(safe|fast|normal|aggressive)$ ]] || { echo "unknown mode $MODE" >&2; exit 64; }
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
export RUSTPORT_REF_MODE=$MODE RUSTPORT_REF_DRAFT=${RUSTPORT_REF_DRAFT:-1}
SKIP=min-p-0.05,logit-bias
[[ $ROUTE != muse* ]] || SKIP+=,thinking-budget-32
if [[ -n "${RUSTPORT_KV_BYTES:-}" ]]; then
  [[ $RUSTPORT_KV_BYTES =~ ^[0-9]+$ ]] || { echo "bad size $RUSTPORT_KV_BYTES" >&2; exit 64; }
  export RUSTPORT_VLLM_EXTRA="--kv-cache-memory-bytes $RUSTPORT_KV_BYTES"
fi
BUDGET=2048

metrics() {
  curl -fsS http://127.0.0.1:8000/metrics >"$OUT/metrics-$1.txt"
}

wait_free_gpus
mkdir -p "$OUT"
if [[ -n "${RUSTPORT_PROBES:-}" ]]; then
  mkdir -p "$OUT/trace/site"
  cp "$HERE/probes/sitecustomize.py" "$OUT/trace/site/"
  for probe in $RUSTPORT_PROBES; do cp "$HERE/probes/$probe.py" "$OUT/trace/site/"; done
  export RUSTPORT_TRACE_DIR=$OUT/trace
fi
write_env "$OUT" "run=$RUN repeat mode=$MODE draft=$RUSTPORT_REF_DRAFT steps=$STEPS probes=${RUSTPORT_PROBES:-<none>}"
trap 'stop_server "$OUT"' EXIT
start_server "$OUT"
echo "server up after $SECONDS s"
[[ -z "${RUSTPORT_PROBES:-}" ]] || touch "$OUT/trace/TOPK" "$OUT/trace/SPEC"
if [[ $STEPS == *1* ]]; then
  client "$OUT" reference.py --out "$OUT/pass-1.jsonl" --max-model-len "$MAX_MODEL_LEN" \
    --only "${RUSTPORT_ONLY:-}" 2>&1 | tee "$OUT/client-1.log"
  metrics pass-1
fi
if [[ $STEPS == *2* ]]; then
  client "$OUT" reference.py --out "$OUT/pass-2.jsonl" --max-model-len "$BUDGET" 2>&1 |
    tee "$OUT/client-2.log"
  metrics pass-2
fi
if [[ $STEPS == *3* ]]; then
  client "$OUT" sampling.py --out "$OUT/sampling.jsonl" --only-check exact --max-model-len "$BUDGET" \
    --skip-config "$SKIP" 2>&1 | tee "$OUT/client-3.log"
  metrics sampling
fi
if [[ $STEPS == *4* ]]; then
  client "$OUT" http_answers.py --out "$OUT/answers.jsonl" --max-model-len "$MAX_MODEL_LEN" 2>&1 |
    tee "$OUT/client-4.log"
  metrics answers
fi
if [[ $STEPS == *5* ]]; then
  client "$OUT" salted.py --out "$OUT/salted.jsonl" 2>&1 | tee "$OUT/client-5.log"
fi
echo "done: $OUT ($SECONDS s)"
