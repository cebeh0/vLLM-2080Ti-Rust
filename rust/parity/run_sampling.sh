#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Reference results for the sampling set (sampling_set.py), Phase 3 building
# block 8: the parity server (server.sh) with the sampler probe
# (sampling_probe/sitecustomize.py), started twice. Server a runs the set twice
# (passes 1 and 2), server b, a fresh start, once. Writes
#   $RUSTPORT_BASE/parity/<run>/<server>/pass-<n>.jsonl    sampling.py results
#   $RUSTPORT_BASE/parity/<run>/<server>/probe-<n>.jsonl   the probe's records
#                                                         of that pass
# The probe's records before the first pass (start-up dummy runs) stay in
# <server>/trace/sampler-rank0.jsonl.
#
# Usage: run_sampling.sh <run-name> [sampling.py arguments...]
# SERVERS="a:2 b:1" (the default) names the server starts and their passes;
# a smoke run can use SERVERS="a:1" with sampling.py --only.
set -euo pipefail
RUN=$1
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/server.sh"
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
require_free_gpus
PROBE=$HERE/sampling_probe/sitecustomize.py
SERVER_OUT=""
trap '[[ -z "$SERVER_OUT" ]] || stop_server "$SERVER_OUT"' EXIT

# run_server <name> <passes>
run_server() {
  local name=$1 passes=$2 dir=$OUT/$1 n
  shift 2
  mkdir -p "$dir/trace/site"
  cp "$PROBE" "$dir/trace/site/sitecustomize.py"
  write_env "$dir" "run=$RUN server=$name passes=$passes probe_sha256=$(sha256sum <"$PROBE" | cut -d' ' -f1)"
  export RUSTPORT_TRACE_DIR=$dir/trace
  SERVER_OUT=$dir
  start_server "$dir"
  # The start-up records stay apart from the passes.
  [[ ! -e "$dir/trace/sampler-rank0.jsonl" ]] || mv "$dir/trace/sampler-rank0.jsonl" "$dir/probe-startup.jsonl"
  for n in $(seq 1 "$passes"); do
    client "$dir" sampling.py --out "$dir/pass-$n.jsonl" "$@" 2>&1 | tee "$dir/client-$n.log"
    mv "$dir/trace/sampler-rank0.jsonl" "$dir/probe-$n.jsonl"
  done
  stop_server "$dir"
  SERVER_OUT=""
}

for spec in ${SERVERS:-a:2 b:1}; do
  run_server "${spec%%:*}" "${spec##*:}" "$@"
done
echo "done: $OUT"
