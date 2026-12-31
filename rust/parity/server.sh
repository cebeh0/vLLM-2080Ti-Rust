# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Shared by the run_*.sh scripts here (sourced, not run).
#
# The parity reference for Phases 2-5 (PHASE-PLAN.md, deviation A2): a route
# of routes.sh (RUSTPORT_ROUTE, default the Phase-2 route
# 2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image) in the same
# image, mode `safe` (eager), without speculative decoding and without prefix
# caching. Not a validated route. The server runs from the fork copy
# $RUSTPORT_BASE/ref-fork, for Muse ref-fork-0.3.8 (docs/rust-port/phase0/prepare_trace_fork.sh), so the
# production checkout and its caches stay untouched; with RUSTPORT_TRACE_DIR set,
# that copy loads $RUSTPORT_TRACE_DIR/site/sitecustomize.py in the container.

BASE=${RUSTPORT_BASE:-$HOME/rustport}
# shellcheck source=routes.sh
source "$(dirname "${BASH_SOURCE[0]}")/routes.sh"
route_reference "$BASE"
select_route "$FORK"
CID=""

# Fails unless the GPUs are free: llama-swap stopped, under 300 MiB in use.
require_free_gpus() {
  [[ -f "$FORK/launcher.sh" ]] || { echo "missing fork copy: $FORK" >&2; return 1; }
  if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; return 2; fi
  local idx used
  while IFS=', ' read -r idx used; do
    (( used < 300 )) || { echo "GPU $idx busy (${used} MiB)" >&2; return 3; }
  done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
}

# A server that just stopped may take a moment to hand its memory back.
wait_free_gpus() {
  local _
  for _ in $(seq 1 30); do
    ! require_free_gpus 2>/dev/null || break
    sleep 1
  done
  require_free_gpus
}

# write_env <out-dir> <description>
write_env() {
  {
    date -Is
    echo "$2"
    echo "fork=$FORK fork_version=$(cat "$FORK/VERSION" 2>/dev/null)"
    echo "route=$ROUTE profile=$PROFILE model=$MODEL tp=$PARITY_TP"
    echo "parity sets: ${PARITY_SETS[*]}"
    echo "parity prefix sets: ${PARITY_PREFIX_SETS[*]}"
    echo "RUSTPORT_VLLM_EXTRA=${RUSTPORT_VLLM_EXTRA-<unset>}"
    echo "mode=${RUSTPORT_REF_MODE:-safe} draft=${RUSTPORT_REF_DRAFT:-0} ple=${RUSTPORT_PLE_PLACEMENT:-ssd}"
    echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-<unset>}"
    echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
    nvidia-smi --query-gpu=index,name,driver_version,power.limit --format=csv
  } >"$1/env.txt" 2>&1
}

# stop_server <out-dir>: saves the server log and removes the container.
stop_server() {
  if [[ -n "$CID" ]]; then
    docker logs "$CID" >"$1/server-full.log" 2>&1 || true
    docker stop -t 60 "$CID" >/dev/null 2>&1 || true
    docker rm "$CID" >/dev/null 2>&1 || true
    CID=""
  fi
  rm -f "$FORK/run-logs/vllm-$(basename "$MODEL").pid" "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container"
}

# start_server <out-dir>: starts the parity reference and waits for /health.
# The benchmarks (run_bench.sh) and the runs of Phase 6 set these two:
#   RUSTPORT_REF_MODE   the launcher's mode (default safe)
#   RUSTPORT_REF_DRAFT  1 leaves the profile's speculative decoding on, with the
#                       DFlash2 draft of measure.sh
#   RUSTPORT_PLE_PLACEMENT  where the N-gram table lies: ssd (default) or ram
start_server() {
  local out=$1 mode=${RUSTPORT_REF_MODE:-safe}
  local -a spec=(--set SPECULATIVE_METHOD= --set SPECULATIVE_TOKENS=)
  if [[ ${RUSTPORT_REF_DRAFT:-0} == 1 ]]; then
    spec=(--speculative-model "$DRAFT_MODEL")
  fi
  local -a ple=()
  [[ $ROUTE == muse* ]] || ple=(--ple-placement "${RUSTPORT_PLE_PLACEMENT:-ssd}")
  export SKIP_STARTUP_SMOKE=1
  if ! (cd "$FORK" && ./launcher.sh --non-interactive --model-dir "$MODEL" --profile "$PROFILE" \
      --mode "$mode" --gpu-devices 0,1 --tp-size "$PARITY_TP" --pp-size 1 \
      --service-scope local --port 8000 --start-timeout 2400 \
      --set ENABLE_AUTO_TOOL_CHOICE=1 "${spec[@]}" \
      "${PARITY_PREFIX_SETS[@]}" "${PARITY_SETS[@]}" "${ple[@]}" \
      </dev/null >"$out/launcher.log" 2>&1); then
    echo "launcher failed" >&2; tail -n 40 "$out/launcher.log" >&2
    CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container" 2>/dev/null || true)
    return 4
  fi
  CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container")
  local _
  for _ in $(seq 1 2400); do
    curl -fsS -o /dev/null http://127.0.0.1:8000/health && break
    sleep 1
  done
  grep -E "^docker run|Spec decode|Prefix cache|Mode:" "$out/launcher.log" >"$out/launch-args.txt" || true
}

# client <out-dir> <script> <args...>: runs a parity client in the image, or in
# RUSTPORT_CLIENT_IMAGE: the longer prompts quote the sources of vLLM there, so
# runs of two releases have the same prompts only with the same image here.
client() {
  local out=$1 script=$2
  shift 2
  docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e "RUSTPORT_CHAT_KWARGS=${RUSTPORT_CHAT_KWARGS:-}" \
    -e "RUSTPORT_QUIET_KWARGS=${RUSTPORT_QUIET_KWARGS:-}" \
    --mount "type=bind,source=$HERE,target=/rp-parity,readonly" \
    --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
    --mount "type=bind,source=$out,target=$out" \
    --entrypoint python3 "${RUSTPORT_CLIENT_IMAGE:-$IMAGE}" "/rp-parity/$script" \
    --model-dir "$MODEL" --served-name "$SERVED" "$@"
}
