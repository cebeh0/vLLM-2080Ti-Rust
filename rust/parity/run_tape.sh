#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Op tape of the parity reference (server.sh): starts the server with the tape
# hook (tape/sitecustomize.py), runs the tape client for the given tape plan and
# stops the server. Output: $RUSTPORT_BASE/parity/<run>/trace/tape/<label>/rank<r>/.
# The client is tape.py (one request at a time), or with
# RUSTPORT_TAPE_CLIENT=tape_multi.py the scenarios with several requests per
# step (Phase 5, block 2).
#
# Usage: run_tape.sh <run-name> [client arguments]
set -euo pipefail
RUN=$1
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
require_free_gpus
mkdir -p "$OUT/trace/site"
cp "$HERE/tape/sitecustomize.py" "$OUT/trace/site/"
TAPE_CLIENT=${RUSTPORT_TAPE_CLIENT:-tape.py}
[[ -f "$HERE/$TAPE_CLIENT" ]] || { echo "no tape client $TAPE_CLIENT" >&2; exit 1; }
write_env "$OUT" "run=$RUN tape $TAPE_CLIENT $*"
trap 'stop_server "$OUT"' EXIT
export RUSTPORT_TRACE_DIR=$OUT/trace
start_server "$OUT"
client "$OUT" "$TAPE_CLIENT" --trace-dir "$OUT/trace" --out "$OUT/requests.jsonl" "$@" 2>&1 | tee "$OUT/client.log"
echo "done: $OUT"
