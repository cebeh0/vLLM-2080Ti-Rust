#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Op tape of the parity reference (server.sh): starts the server with the tape
# hook (tape/sitecustomize.py), runs tape.py for the given tape plan and stops
# the server. Output: $RUSTPORT_BASE/parity/<run>/trace/tape/<label>/rank<r>/.
#
# Usage: run_tape.sh <run-name> [tape.py arguments]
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
write_env "$OUT" "run=$RUN tape $*"
trap 'stop_server "$OUT"' EXIT
export RUSTPORT_TRACE_DIR=$OUT/trace
start_server "$OUT"
client "$OUT" tape.py --trace-dir "$OUT/trace" --out "$OUT/requests.jsonl" "$@" 2>&1 | tee "$OUT/client.log"
echo "done: $OUT"
