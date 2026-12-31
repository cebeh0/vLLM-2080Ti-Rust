#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Benchmarks a route of routes.sh over HTTP (Phase 5, building block 15; Phase 6,
# building block 18), the reference or the port:
#   1. the launcher's own performance test: warm-up, 3 x 4K/128, 1 x 32K/512
#      (launcher_checks.sh, launcher-checks.log)
#   2. with --lanes, bench_client.py of Phase 0: the same lanes and short, long
#      and image requests, with the time to the first token, the CPU time of
#      the server's processes and their memory (requests.jsonl)
#   3. with --lanes on a route for several requests at a time,
#      bench_parallel.py: the throughput with every slot busy (parallel.jsonl)
# Unlike the parity runs, each side sizes its own KV cache. Print the results
# of several runs with bench_report.py.
#
# Both sides run in one of the launcher's modes, and without a draft model
# unless RUSTPORT_REF_DRAFT=1. The launcher's SM75 tuning of mode fast needs the
# draft model. As shipped: RUSTPORT_REF_MODE=fast RUSTPORT_REF_DRAFT=1.
#
# How many drafts the target accepts depends on the text of the prompt, up to
# 2.5 % of the decode at 32K. So give the runs that are compared the same
# RUSTPORT_BENCH_ROUND, and their prompts are the same.
#
# Usage: run_bench.sh <reference|port|launcher> <run-name> [--lanes]
#   launcher  the port as a user starts it, with rustport-launcher and the
#             runtime image (launched.sh)
# Environment:
#   RUSTPORT_BASE       default ~/rustport; results go to its bench/<run-name>
#   RUSTPORT_ROUTE      route of routes.sh (default fp8kv1x)
#   RUSTPORT_REF_MODE   safe (default), normal, fast or aggressive
#   RUSTPORT_REF_DRAFT  1 runs the profile's DFlash2 draft
#   RUSTPORT_NEW_KERNELS
#                       the port's own GPU kernels to use, none, all or names
#                       (default none; the server's own default is all)
#   RUSTPORT_FP16_SUMS  1: Muse's matrix products add up in FP16
#   RUSTPORT_ALLOW_TIGHT_KV
#                       1 starts a route whose KV cache cannot hold all its
#                       requests at full length, too (allow_tight_kv.sh)
#   RUSTPORT_COLD       1 first takes the files of both sides out of the page
#                       cache (cold_cache.py): bench.json then has the time of
#                       a cold start. The first requests still read from disk,
#                       so take the other numbers from other runs. Not for
#                       the launcher: the image has nothing to read its files
#                       with
#   RUSTPORT_PLE_PLACEMENT
#                       where the N-gram table lies, ssd or ram, with the
#                       side launcher also auto (default: ssd, launcher auto)
#   RUSTPORT_BENCH_ROUND
#                       a number up to 99: the prompts of the launcher's test
#                       and of bench_client.py depend on it alone, not on the
#                       time and the run's name
#   RP_POWER_LIMIT_W    the agreed power limit per GPU (default 260); a run
#                       under another one fails
set -euo pipefail
SIDE=$1 RUN=$2 LANES=${3:-}
[[ $SIDE =~ ^(reference|port|launcher)$ ]] ||
  { echo "reference, port or launcher, not $SIDE" >&2; exit 64; }
[[ $SIDE != launcher || ${RUSTPORT_COLD:-0} != 1 ]] || { echo "no cold start with the launcher" >&2; exit 64; }
[[ $SIDE != launcher ]] || RUSTPORT_PLE_PLACEMENT=${RUSTPORT_PLE_PLACEMENT:-auto}
[[ -z $LANES || $LANES == --lanes ]] || { echo "--lanes, not $LANES" >&2; exit 64; }
export RUSTPORT_ROUTE=${RUSTPORT_ROUTE:-fp8kv1x}
PROMPTS=$RUN
if [[ -n ${RUSTPORT_BENCH_ROUND:-} ]]; then
  [[ $RUSTPORT_BENCH_ROUND =~ ^[0-9]{1,2}$ ]] || { echo "no round: $RUSTPORT_BENCH_ROUND" >&2; exit 64; }
  PROMPTS=round-$RUSTPORT_BENCH_ROUND
  # The launcher's stamp has this form.
  RUSTPORT_PROMPT_STAMP=$(printf '20260101-0000%02d' "$((10#$RUSTPORT_BENCH_ROUND))")
  export RUSTPORT_PROMPT_STAMP
fi
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
# shellcheck source=launched.sh
source "$HERE/launched.sh"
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
PORT_ARGS=(--gpu-memory-utilization "$GPU_UTIL")
[[ ${RUSTPORT_ALLOW_TIGHT_KV:-0} != 1 ]] || PORT_ARGS+=(--allow-tight-kv)

# ram_taken: the MiB of RAM and swap that the system no longer has to give.
ram_taken() {
  awk '/^(MemTotal|SwapTotal):/ {n += $2} /^(MemAvailable|SwapFree):/ {n -= $2}
       END {printf "%d", n / 1024}' /proc/meminfo
}

wait_free_gpus
while IFS=', ' read -r idx limit; do
  [[ "${limit%%.*}" == "${RP_POWER_LIMIT_W:-260}" ]] ||
    { echo "GPU $idx power limit ${limit} W, expected ${RP_POWER_LIMIT_W:-260} W" >&2; exit 5; }
done < <(nvidia-smi --query-gpu=index,power.limit --format=csv,noheader,nounits)
# Compile before the clock of the start-up runs.
[[ $SIDE != port ]] || (port_cargo build --release -p vllm-server --bin rustport-server)

mkdir -p "$OUT"
write_env "$OUT" "run=$RUN bench side=$SIDE mode=$MODE draft=${RUSTPORT_REF_DRAFT:-0} cold=${RUSTPORT_COLD:-0} prompts=$PROMPTS pace=${RUSTPORT_PACE:-own}"
if [[ ${RUSTPORT_COLD:-0} == 1 ]]; then
  # The image's own files as root, the way the reference reads them.
  docker run --rm --mount "type=bind,source=$HERE,target=/rp-parity,readonly" --entrypoint python3 "$IMAGE" \
    -I /rp-parity/cold_cache.py --stay-under 512 / 2>&1 | tee "$OUT/cold.log"
  python3 -I "$HERE/cold_cache.py" "$FORK" "$MODEL" "$DRAFT_MODEL" "$(aot_dir)" \
    "$HERE/../target/release/rustport-server" 2>&1 | tee -a "$OUT/cold.log"
fi
grep -E '^(MemTotal|Cached):' /proc/meminfo >>"$OUT/env.txt"
echo "ram_before_mib=$(ram_taken)" >>"$OUT/env.txt"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader,nounits -lms 500 >"$OUT/gpu.csv" &
SAMPLER=$!
trap 'stop_launched "$OUT"; stop_port; stop_server "$OUT"; kill "$SAMPLER" 2>/dev/null || true' EXIT

start=$(date +%s.%N)
case $SIDE in
  reference) start_server "$OUT" ;;
  port) start_port "$OUT" "${PORT_ARGS[@]}" ;;
  # Without the test chat, like the reference in start_server.
  launcher) SKIP_STARTUP_SMOKE=1 start_launched "$OUT" ;;
esac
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
  -v draft="${RUSTPORT_REF_DRAFT:-0}" -v cold="${RUSTPORT_COLD:-0}" -v pids="$PIDS" \
  -v kernels="${RUSTPORT_NEW_KERNELS:-none}" -v sums="${RUSTPORT_FP16_SUMS:-0}" \
  'BEGIN { printf "{\"route\": \"%s\", \"side\": \"%s\", \"mode\": \"%s\", \"draft\": %s, \"kernels\": \"%s\", \"fp16_sums\": %s, \"cold\": %s, \"health_s\": %.1f, \"processes\": %d}\n",
           route, side, mode, draft, kernels, sums, cold, b - a, gsub(/;/, "", pids) }' >"$OUT/bench.json"
cat "$OUT/bench.json"

RC=0
launcher_checks "$OUT" 2>&1 | tee "$OUT/launcher-checks.txt" || RC=$?
if [[ -n $LANES ]]; then
  docker run --rm --network host --pid host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e RP_PIDS="$PIDS" -e "RUSTPORT_CHAT_KWARGS=${RUSTPORT_CHAT_KWARGS:-}" \
    -e "RUSTPORT_QUIET_KWARGS=${RUSTPORT_QUIET_KWARGS:-}" \
    --mount "type=bind,source=$FORK/tools,target=/rp-tools,readonly" \
    --mount "type=bind,source=$CLIENT,target=/rp-bench/bench_client.py,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    --mount "type=bind,source=$OUT,target=$OUT" \
    --entrypoint python3 "$IMAGE" /rp-bench/bench_client.py \
    --run "$PROMPTS" --mode "$MODE" --model-dir "$MODEL" --served-name "$SERVED" \
    --images 6 --out "$OUT/requests.jsonl" 2>&1 | tee "$OUT/client.log" || RC=$?
  if (( MAX_NUM_SEQS > 1 )); then
    docker run --rm --network host --pid host --user "$(id -u):$(id -g)" -e HOME=/tmp \
      -e RP_PIDS="$PIDS" \
      --mount "type=bind,source=$HERE,target=/rp-parity,readonly" \
      --mount "type=bind,source=$OUT,target=$OUT" \
      --entrypoint python3 "$IMAGE" /rp-parity/bench_parallel.py \
      --served-name "$SERVED" --slots "$MAX_NUM_SEQS" \
      --out "$OUT/parallel.jsonl" 2>&1 | tee "$OUT/client-parallel.log" || RC=$?
  fi
fi
echo "ram_after_mib=$(ram_taken)" >>"$OUT/env.txt"
curl -fsS http://127.0.0.1:8000/metrics >"$OUT/metrics.txt" || RC=$?
echo "done: $OUT (status $RC, $SECONDS s)"
exit "$RC"
