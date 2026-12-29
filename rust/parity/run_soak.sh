#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Runs one server for a long time with the same requests again and again
# (soak.py) and notes every 10 seconds what it holds: the memory of the cards
# and, for the port, that of its processes, their open files and threads. The
# KV cache is as large as the profile makes it. No measurement of speed.
#
# Usage: run_soak.sh <reference|port|launcher> <run-name> <minutes> [engine-run]
#   engine-run  a run of run_engine.sh with the load long: its longest prompt
#               comes at the end, on the server that has worked for so long. To
#               compare the answer, give the other side the same with 0 minutes
# RUSTPORT_ROUTE, RUSTPORT_REF_MODE, RUSTPORT_REF_DRAFT as for run_http.sh.
# RUSTPORT_SOAK_LONGEST: longest prompt in tokens, 0 for chats with images only (default 50000)
# Writes $RUSTPORT_BASE/parity/<run>/; print it with soak.py --report.
set -euo pipefail
SIDE=$1 RUN=$2 MINUTES=$3 FULL=${4:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
# shellcheck source=port.sh
source "$HERE/port.sh"
# shellcheck source=launched.sh
source "$HERE/launched.sh"
[[ $SIDE =~ ^(reference|port|launcher)$ ]] || { echo "reference, port or launcher, not $SIDE" >&2; exit 64; }
[[ $MINUTES =~ ^[0-9]+$ ]] || { echo "bad minutes $MINUTES" >&2; exit 64; }
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
wait_free_gpus
[[ $SIDE != launcher ]] || RUSTPORT_PLE_PLACEMENT=${RUSTPORT_PLE_PLACEMENT:-auto}
mkdir -p "$OUT"
write_env "$OUT" "run=$RUN soak side=$SIDE minutes=$MINUTES full=${FULL:-<none>}"
FULL_ARGS=()
if [[ -n $FULL ]]; then
  python3 -I -c '
import json, sys
with open(sys.argv[1]) as f:
    print(max(f, key=lambda line: len(json.loads(line)["prompt_token_ids"])), end="")' \
    "$BASE/parity/$FULL/requests.jsonl" >"$OUT/full.jsonl"
  FULL_ARGS=(--full "$OUT/full.jsonl")
fi

memory() {
  echo "time,card 0 MiB,card 1 MiB$([[ $SIDE == reference ]] || echo ",resident MiB,open files,threads")"
  local cards pids rss files threads pid
  while sleep 10; do
    cards=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | paste -sd,) || continue
    [[ $SIDE != reference ]] || { echo "$(date +%s),$cards"; continue; }
    pids=$(pgrep -x rustport-server) || continue
    rss=0 files=0 threads=0
    for pid in $pids; do
      rss=$((rss + $(awk '/^VmRSS/ {print $2}' "/proc/$pid/status" 2>/dev/null || echo 0)))
      threads=$((threads + $(awk '/^Threads/ {print $2}' "/proc/$pid/status" 2>/dev/null || echo 0)))
      files=$((files + $(find "/proc/$pid/fd" -mindepth 1 2>/dev/null | wc -l)))
    done
    echo "$(date +%s),$cards,$((rss / 1024)),$files,$threads"
  done
}

SAMPLER=
trap '[[ -z $SAMPLER ]] || kill "$SAMPLER"; stop_launched "$OUT"; stop_port; stop_server "$OUT"' EXIT
case $SIDE in
  reference) start_server "$OUT" ;;
  port) start_port "$OUT" ;;
  launcher) start_launched "$OUT" ;;
esac
memory >"$OUT/memory.csv" &
SAMPLER=$!
RC=0
client "$OUT" soak.py --out "$OUT/rounds.jsonl" --minutes "$MINUTES" \
  --longest "${RUSTPORT_SOAK_LONGEST:-50000}" "${FULL_ARGS[@]}" 2>&1 |
  tee "$OUT/client.log" || RC=$?
kill "$SAMPLER"
SAMPLER=
python3 -I "$HERE/soak.py" --report "$OUT" | tee "$OUT/report.txt" || RC=$?
echo "done: $OUT (status $RC, $SECONDS s)"
exit "$RC"
