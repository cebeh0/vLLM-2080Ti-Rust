#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Time to the first token for real texts, with the checkpoint out of the page
# cache and in it (text_ttft.py), on one side (Phase 6, building block 18).
# Compare the runs with text_ttft.py report.
#
# Usage: run_texts.sh <reference|port> <run-name> TEXT...
# Environment: RUSTPORT_BASE, RUSTPORT_ROUTE, RUSTPORT_REF_MODE,
# RUSTPORT_REF_DRAFT and RUSTPORT_ALLOW_TIGHT_KV as in run_bench.sh
set -euo pipefail
SIDE=$1 RUN=$2
shift 2
[[ $SIDE == reference || $SIDE == port ]] || { echo "reference or port, not $SIDE" >&2; exit 64; }
(( $# > 0 )) || { echo "no text" >&2; exit 64; }
export RUSTPORT_ROUTE=${RUSTPORT_ROUTE:-fp8kv1x}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
OUT=$BASE/bench/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
PORT_ARGS=(--gpu-memory-utilization 0.95)
[[ ${RUSTPORT_ALLOW_TIGHT_KV:-0} != 1 ]] || PORT_ARGS+=(--allow-tight-kv)

wait_free_gpus
[[ $SIDE != port ]] || (port_cargo build --release -p vllm-server --bin rustport-server)
mkdir -p "$OUT"
write_env "$OUT" "run=$RUN texts side=$SIDE mode=${RUSTPORT_REF_MODE:-safe} draft=${RUSTPORT_REF_DRAFT:-0}"
trap 'stop_port; stop_server "$OUT"' EXIT
if [[ $SIDE == reference ]]; then start_server "$OUT"; else start_port "$OUT" "${PORT_ARGS[@]}"; fi
python3 -I "$HERE/text_ttft.py" run --served-name "$SERVED" --checkpoint "$MODEL" --out "$OUT/texts.jsonl" "$@"
echo "done: $OUT ($SECONDS s)"
