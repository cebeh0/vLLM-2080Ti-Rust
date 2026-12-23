#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Benchmarks a route of routes.sh over HTTP (Phase 5, building block 15), the
# reference or the port:
#   1. the launcher's own performance test: warm-up, 3 x 4K/128, 1 x 32K/512
#      (launcher_checks.sh, launcher-checks.log)
#   2. with --lanes, bench_client.py of Phase 0: the same lanes and short, long
#      and image requests, with the time to the first token, the CPU time of
#      the server's processes and their memory (requests.jsonl)
# Unlike the parity runs, each side sizes its own KV cache. Print the results
# of several runs with bench_report.py.
#
# The reference runs in one of the launcher's modes and without a draft model
# unless RUSTPORT_REF_DRAFT=1: the port has no speculative decoding. In mode
# safe it runs the kernels of the port, in mode fast it also replays the
# decode step as a CUDA graph. The launcher's SM75 tuning of mode fast needs
# the draft model, so it is on only with RUSTPORT_REF_DRAFT=1.
#
# Usage: run_bench.sh <reference|port> <run-name> [--lanes]
# Environment:
#   RUSTPORT_BASE       default ~/rustport; results go to its bench/<run-name>
#   RUSTPORT_ROUTE      route of routes.sh (default fp8kv1x)
#   RUSTPORT_REF_MODE   safe (default), normal, fast or aggressive
#   RUSTPORT_REF_DRAFT  1 runs the reference with the profile's DFlash2 draft
#   RP_POWER_LIMIT_W    the agreed power limit per GPU (default 260); a run
#                       under another one fails
set -euo pipefail
SIDE=$1 RUN=$2 LANES=${3:-}
[[ $SIDE == reference || $SIDE == port ]] || { echo "reference or port, not $SIDE" >&2; exit 64; }
[[ -z $LANES || $LANES == --lanes ]] || { echo "--lanes, not $LANES" >&2; exit 64; }
export RUSTPORT_ROUTE=${RUSTPORT_ROUTE:-fp8kv1x}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
# shellcheck source=launcher_checks.sh
source "$HERE/launcher_checks.sh"
CLIENT=$HERE/../../docs/rust-port/phase0/bench_client.py
[[ -f $CLIENT ]] || { echo "missing $CLIENT" >&2; exit 1; }
CLIENT=$(realpath "$CLIENT")
OUT=$BASE/bench/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
# The profile's share of the GPU memory, or the --set GPU_UTIL of the route.
GPU_UTIL=$(sed -n 's/^GPU_UTIL=//p' "$FORK/profiles/$PROFILE")
for set in "${PARITY_SETS[@]}"; do
  [[ $set != GPU_UTIL=* ]] || GPU_UTIL=${set#GPU_UTIL=}
done
[[ $GPU_UTIL =~ ^0\.[0-9]+$ ]] || { echo "no GPU_UTIL in $PROFILE" >&2; exit 1; }
MODE=${RUSTPORT_REF_MODE:-safe}
[[ $SIDE == reference ]] || MODE=port

wait_free_gpus
while IFS=', ' read -r idx limit; do
  [[ "${limit%%.*}" == "${RP_POWER_LIMIT_W:-260}" ]] ||
    { echo "GPU $idx power limit ${limit} W, expected ${RP_POWER_LIMIT_W:-260} W" >&2; exit 5; }
done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits)
# Compile before the clock of the start-up runs.
[[ $SIDE != port ]] || (port_cargo build --release -p vllm-server --bin rustport-server)

mkdir -p "$OUT"
write_env "$OUT" "run=$RUN bench side=$SIDE mode=$MODE draft=${RUSTPORT_REF_DRAFT:-0}"
grep -E '^(MemTotal|Cached):' /proc/meminfo >>"$OUT/env.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader,nounits -lms 500 >"$OUT/gpu.csv" &
SAMPLER=$!
trap 'stop_port; stop_server "$OUT"; kill "$SAMPLER" 2>/dev/null || true' EXIT

start=$(date +%s.%N)
if [[ $SIDE == reference ]]; then start_server "$OUT"; else start_port "$OUT" --gpu-memory-utilization "$GPU_UTIL"; fi
up=$(date +%s.%N)
if [[ $SIDE == reference ]]; then
  PIDS=$(docker top "$CID" -eo pid,args |
    awk 'NR>1 {pid=$1; $1=""; gsub(/[;:]/," "); sub(/^ /,""); printf "%s:%s;", pid, substr($0,1,60)}')
else
  # The server and its rank processes; the kernel cuts names to 15 characters.
  PIDS=$(pgrep -x rustport-server | awk '{printf "%s:rustport-server;", $1}')
fi
[[ -n $PIDS ]] || { echo "found no process of the server" >&2; exit 6; }
awk -v a="$start" -v b="$up" -v route="$ROUTE" -v side="$SIDE" -v mode="$MODE" \
  -v draft="${RUSTPORT_REF_DRAFT:-0}" -v pids="$PIDS" \
  'BEGIN { printf "{\"route\": \"%s\", \"side\": \"%s\", \"mode\": \"%s\", \"draft\": %s, \"health_s\": %.1f, \"processes\": %d}\n",
           route, side, mode, draft, b - a, gsub(/;/, "", pids) }' >"$OUT/bench.json"
cat "$OUT/bench.json"

RC=0
launcher_checks "$OUT" 2>&1 | tee "$OUT/launcher-checks.txt" || RC=$?
if [[ -n $LANES ]]; then
  docker run --rm --network host --pid host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e RP_PIDS="$PIDS" \
    --mount "type=bind,source=$FORK/tools,target=/rp-tools,readonly" \
    --mount "type=bind,source=$CLIENT,target=/rp-bench/bench_client.py,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    --mount "type=bind,source=$OUT,target=$OUT" \
    --entrypoint python3 "$IMAGE" /rp-bench/bench_client.py \
    --run "$RUN" --mode "$MODE" --model-dir "$MODEL" --served-name "$SERVED" \
    --images 6 --out "$OUT/requests.jsonl" 2>&1 | tee "$OUT/client.log" || RC=$?
fi
curl -fsS http://127.0.0.1:8000/metrics >"$OUT/metrics.txt" || RC=$?
echo "done: $OUT (status $RC, $SECONDS s)"
exit "$RC"
