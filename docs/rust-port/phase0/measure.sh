#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Phase-0 measurement run for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Starts the reference route Qwen4-35B-A3B NVFP4, DFlash2 n=7, FP8 KV, TP2 on
# 2 x RTX 2080 Ti with the fork launcher (same arguments as the host's
# ki-modell-start), measures startup, the documented request lanes, TTFT,
# server CPU per request and VRAM, and optionally traces Python functions and
# torch-profiler windows. Stops the container afterwards.
#
# Usage: measure.sh <run-name> <safe|normal|fast|aggressive> <prod|trace>
#   prod  : unmodified production fork checkout, no tracer, no profiler
#   trace : prepared copy ($BASE/ref-fork) with tracer and torch profiler
set -euo pipefail
RUN=$1 MODE=$2 KIND=$3
BASE=${RUSTPORT_BASE:-$HOME/rustport}
PROD=/opt/ki-server/vLLM-2080Ti-Definitive-0.3.5-post8
IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
MODELS=/opt/ki-server/models
MODEL=$MODELS/Qwen4-35B-A3B-UNCENSORED-NVFP4
DRAFT=$MODELS/Qwen4-35B-A3B-Dflash2
SERVED=Qwen4-35B-A3B-UNCENSORED-NVFP4
PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env
case $KIND in prod) FORK=$PROD ;; trace) FORK=$BASE/ref-fork ;; *) exit 64 ;; esac
OUT=$BASE/runs/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }

# Preconditions: nothing else on the GPUs, llama-swap stopped.
if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
while IFS=', ' read -r idx used; do
  (( used < 300 )) || { echo "GPU $idx busy (${used} MiB)" >&2; exit 3; }
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
mkdir -p "$OUT"

{
  date -Is
  echo "run=$RUN mode=$MODE kind=$KIND fork=$FORK"
  echo "fork_commit=$(git -C "$PROD" rev-parse HEAD 2>/dev/null || cat "$PROD/VERSION")"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  nvidia-smi --query-gpu=index,name,uuid,driver_version,power.limit,clocks.max.sm,pcie.link.gen.current,pcie.link.width.current --format=csv
  nvidia-smi topo -m
  uname -sr; nproc; free -m | head -2
} >"$OUT/env.txt" 2>&1

nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu,power.draw,clocks.sm,temperature.gpu \
  --format=csv,noheader,nounits -lms 500 >"$OUT/gpu.csv" &
SAMPLER=$!
CID=""
cleanup() {
  if [[ -n "$CID" ]]; then
    docker stop -t 60 "$CID" >/dev/null 2>&1 || true
    docker rm "$CID" >/dev/null 2>&1 || true
  fi
  rm -f "$FORK/run-logs/vllm-$(basename "$MODEL").pid" "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container"
  kill "$SAMPLER" 2>/dev/null || true
}
trap cleanup EXIT

export SKIP_STARTUP_SMOKE=1
CLIENT_TRACE=()
if [[ $KIND == trace ]]; then
  TD=$OUT/trace
  mkdir -p "$TD/site" "$TD/torch" "$TD/py"
  cp "$BASE/tools/trace_site/sitecustomize.py" "$TD/site/"
  echo startup >"$TD/PHASE"
  export RUSTPORT_TRACE_DIR=$TD
  export RUSTPORT_VLLM_EXTRA="--profiler-config {\"profiler\":\"torch\",\"torch_profiler_dir\":\"$TD/torch\",\"torch_profiler_with_stack\":false,\"torch_profiler_record_shapes\":true,\"ignore_frontend\":true}"
  export VLLM_RPC_TIMEOUT=1800000
  CLIENT_TRACE=(--trace-dir "$TD")
fi

cd "$FORK"
t0=$(date +%s.%N)
if ! ./launcher.sh --non-interactive --model-dir "$MODEL" --profile "$PROFILE" \
    --mode "$MODE" --gpu-devices 0,1 --tp-size 2 --pp-size 1 \
    --service-scope local --port 8000 --start-timeout 2400 \
    --set ENABLE_AUTO_TOOL_CHOICE=1 --speculative-model "$DRAFT" --ple-placement ssd \
    </dev/null >"$OUT/launcher.log" 2>&1; then
  echo "launcher failed" >&2; tail -n 40 "$OUT/launcher.log" >&2
  CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container" 2>/dev/null || true)
  exit 4
fi
t1=$(date +%s.%N)
CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container")
for _ in $(seq 1 2400); do
  curl -fsS -o /dev/null http://127.0.0.1:8000/health && break
  sleep 1
done
t2=$(date +%s.%N)
started=$(docker inspect -f '{{.State.StartedAt}}' "$CID")
awk -v a="$t0" -v b="$t1" -v c="$t2" -v s="$started" \
  'BEGIN { printf "{\"launcher_s\": %.1f, \"health_s\": %.1f, \"container_started\": \"%s\"}\n", b - a, c - a, s }' \
  >"$OUT/startup.json"
cp "$(ls -t "$FORK"/run-logs/vllm-*.log | head -1)" "$OUT/server.log" 2>/dev/null || true

PIDS=$(docker top "$CID" -eo pid,args | awk 'NR>1 {pid=$1; $1=""; gsub(/[;:]/," "); sub(/^ /,""); printf "%s:%s;", pid, substr($0,1,60)}')
echo "$PIDS" | tr ';' '\n' >"$OUT/pids.txt"

docker run --rm --network host --pid host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e RP_PIDS="$PIDS" \
  --mount "type=bind,source=$FORK/tools,target=/rp-tools,readonly" \
  --mount "type=bind,source=$BASE/tools,target=/rp-bench,readonly" \
  --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
  --mount "type=bind,source=$OUT,target=$OUT" \
  --entrypoint python3 "$IMAGE" /rp-bench/bench_client.py \
  --run "$RUN" --mode "$MODE" --model-dir "$MODEL" --served-name "$SERVED" \
  --out "$OUT/requests.jsonl" "${CLIENT_TRACE[@]}" 2>&1 | tee "$OUT/client.log"

# Server log after the requests (spec-decode metrics, warnings).
docker logs "$CID" >"$OUT/server-full.log" 2>&1 || true
echo "done: $OUT"
