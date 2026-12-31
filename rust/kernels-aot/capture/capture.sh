#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Kernel capture run (kernels-aot). Starts a reference route of
# parity/routes.sh (RUSTPORT_ROUTE, default Qwen4-35B-A3B NVFP4, DFlash2 n=7,
# FP8 KV, TP2) in the given mode with the same launcher arguments as the
# Phase-0 measurements (docs/rust-port/phase0/measure.sh), drives it with
# workload.py and collects:
#   trace/triton/<pid>.jsonl  every Triton specialization each server process
#                             compiled or loaded (capture/sitecustomize.py)
#   trace/humming/<pid>.jsonl every prepared Humming kernel object and every
#                             patch_cubin call (capture/sitecustomize.py)
#   trace/humming-tape/<pid>.jsonl the dispatch tables of the first Humming
#                             launches (capture/sitecustomize.py), for
#                             humming/moe_tables.py
#   humming/                  the Humming NVRTC cache of the run (kernel.cu,
#                             signature.txt, kernel.cubin per kernel)
#   flashinfer/               the libraries FlashInfer compiled for the route
#                             (its JIT cache in the fork copy), one folder per
#                             module, and SHA256SUMS
#   trace/schedule/<pid>.jsonl the schedule tape of the engine core
#                             (parity/probes/rp_schedule.py)
#   trace/image/<pid>.jsonl   every resize of the image preprocessing
#                             (parity/probes/rp_image.py)
#   trace/spec/rank<r>.jsonl  in the modes with DFlash2 the drafts, accepted
#                             tokens and graph replays of every step
#                             (parity/probes/rp_spec.py)
#   requests.jsonl, server-full.log, launcher.log, env.txt
#
# Runs on the fork copy prepared by docs/rust-port/phase0/prepare_trace_fork.sh
# ($RUSTPORT_BASE/ref-fork, for the routes of Muse ref-fork-0.3.8): it forwards RUSTPORT_TRACE_DIR into the server
# container and puts $RUSTPORT_TRACE_DIR/site on PYTHONPATH. The production
# checkout and its caches are not touched. Stops the container afterwards.
#
# Mode `parity` starts the parity reference of Phases 2-5 instead (mode safe
# without speculative decoding, deviation A2 in PHASE-PLAN.md, prefix caching
# per route as in parity/routes.sh, same arguments as parity/server.sh). Its
# decode path uses kernels and Humming shapes that no DFlash2 mode reaches.
#
# Usage: capture.sh <run-name> <safe|normal|fast|aggressive|parity> [phases]
#
# phases is a comma-separated list of workload phases (workload.py --phases),
# for a run that only adds cases to some phases. Default: with DFlash2 every
# phase but long, in mode parity every phase but spec, end and mixed. Phase long never
# reached a kernel variant of its own in the captures of Phases 1 to 5; phase
# end fills the context once; the routes of Muse leave it out by default, too, as
# its context has 1,048,576 tokens.
# The phase mixed needs the pace of v0.3.8's launcher, on an older reference
#   RUSTPORT_VLLM_EXTRA='--long-prefill-token-threshold 128 --prefill-schedule-interval 4'
#
# RUSTPORT_SERVER_ENV holds NAME=VALUE pairs with spaces between them, which the
# server gets in its environment and the launcher does not know (Phase 9:
# VLLM_HUMMING_USE_F16_ACCUM=1).
#
# RUSTPORT_PLE_PLACEMENT (ssd, ram; default ssd) says where the reference keeps
# the N-gram table. With ram it has one kernel more, which reads the rows from
# pinned host memory (Phase 7, building block 5).
set -euo pipefail
RUN=$1 MODE=$2 PHASES=${3:-}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
# shellcheck source=../../parity/routes.sh
source "$HERE/../../parity/routes.sh"
route_reference "$BASE"
select_route "$FORK"
PLE_ARGS=(--ple-placement "${RUSTPORT_PLE_PLACEMENT:-ssd}") LAST=,end
[[ $ROUTE != muse* ]] || PLE_ARGS=() LAST=
case $MODE in
  safe|normal|fast|aggressive)
    ROUTE_ARGS=(--mode "$MODE" --speculative-model "$DRAFT_MODEL" "${PARITY_SETS[@]}")
    PHASES=${PHASES:-lengths,decode,prefix,sampling,chat,image,multi,spec$LAST} ;;
  parity) ROUTE_ARGS=(--mode safe --set SPECULATIVE_METHOD= --set SPECULATIVE_TOKENS=
                      "${PARITY_PREFIX_SETS[@]}" "${PARITY_SETS[@]}") ;;
  *) echo "unknown mode $MODE" >&2; exit 64 ;;
esac
[[ -f "$FORK/launcher.sh" ]] || { echo "missing trace fork copy: $FORK" >&2; exit 1; }
grep -q RUSTPORT_TRACE_DIR "$FORK/tools/docker_runtime.sh" || { echo "$FORK lacks the trace hook" >&2; exit 1; }
OUT=$BASE/capture/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }

# Nothing else may use the GPUs.
if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
while IFS=', ' read -r idx used; do
  (( used < 300 )) || { echo "GPU $idx busy (${used} MiB)" >&2; exit 3; }
done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

TD=$OUT/trace
mkdir -p "$TD/site"
cp "$HERE/sitecustomize.py" "$HERE"/../../parity/probes/rp_*.py "$TD/site/"
echo startup >"$TD/PHASE"
[[ -z ${RUSTPORT_SERVER_ENV:-} ]] || tr ' ' '\n' <<<"$RUSTPORT_SERVER_ENV" >"$TD/ENV"
{
  date -Is
  echo "run=$RUN mode=$MODE fork=$FORK phases=${PHASES:-all}"
  echo "route=$ROUTE profile=$PROFILE model=$MODEL"
  echo "fork_version=$(cat "$FORK/VERSION" 2>/dev/null)"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  echo "max_model_len=$MAX_MODEL_LEN max_num_seqs=$MAX_NUM_SEQS"
  echo "launcher args: ${ROUTE_ARGS[*]} ${PLE_ARGS[*]}"
  echo "probes: $(cd "$TD/site" && ls rp_*.py | tr '\n' ' ')"
  echo "server_env=${RUSTPORT_SERVER_ENV:-<unset>}"
  echo "vllm_extra=${RUSTPORT_VLLM_EXTRA:-<unset>}"
  echo "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-<unset>}"
  nvidia-smi --query-gpu=index,name,driver_version,power.limit --format=csv
} >"$OUT/env.txt" 2>&1

CID=""
cleanup() {
  if [[ -n "$CID" ]]; then
    docker stop -t 60 "$CID" >/dev/null 2>&1 || true
    docker rm "$CID" >/dev/null 2>&1 || true
  fi
  rm -f "$FORK/run-logs/vllm-$(basename "$MODEL").pid" "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container"
}
trap cleanup EXIT

export SKIP_STARTUP_SMOKE=1
export RUSTPORT_TRACE_DIR=$TD
cd "$FORK"
if ! ./launcher.sh --non-interactive --model-dir "$MODEL" --profile "$PROFILE" \
    "${ROUTE_ARGS[@]}" --gpu-devices 0,1 --tp-size 2 --pp-size 1 \
    --service-scope local --port 8000 --start-timeout 2400 \
    --set ENABLE_AUTO_TOOL_CHOICE=1 "${PLE_ARGS[@]}" \
    </dev/null >"$OUT/launcher.log" 2>&1; then
  echo "launcher failed" >&2; tail -n 40 "$OUT/launcher.log" >&2
  CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container" 2>/dev/null || true)
  exit 4
fi
CID=$(cat "$FORK/run-logs/vllm-$(basename "$MODEL").pid.container")
for _ in $(seq 1 2400); do
  curl -fsS -o /dev/null http://127.0.0.1:8000/health && break
  sleep 1
done
# From here on rp_spec.py records.
[[ $MODE == parity ]] || touch "$TD/SPEC"

RC=0
docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e RUSTPORT_CHAT_KWARGS="${RUSTPORT_CHAT_KWARGS:-}" \
  --mount "type=bind,source=$HERE,target=/rp-capture,readonly" \
  --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
  --mount "type=bind,source=$OUT,target=$OUT" \
  --entrypoint python3 "$IMAGE" /rp-capture/workload.py \
  --model-dir "$MODEL" --served-name "$SERVED" --trace-dir "$TD" \
  --out "$OUT/requests.jsonl" --max-model-len "$MAX_MODEL_LEN" --max-num-seqs "$MAX_NUM_SEQS" \
  --phases "$PHASES" 2>&1 | tee "$OUT/client.log" || RC=$?

# Humming keeps its NVRTC cache in the container's /tmp.
mkdir -p "$OUT/humming"
docker exec "$CID" sh -c 'cd /tmp/.humming 2>/dev/null && tar -cf - cache' | tar -C "$OUT/humming" -xf - || true
# FlashInfer keeps the modules it compiled in the fork copy's cache.
for lib in "$FORK"/.cache/*/.cache/flashinfer/*/*/cached_ops/*/*.so; do
  [[ -f $lib ]] || continue
  install -D -m 0644 "$lib" "$OUT/flashinfer/$(basename "$(dirname "$lib")")/$(basename "$lib")"
done
[[ ! -d "$OUT/flashinfer" ]] || (cd "$OUT/flashinfer" && sha256sum -- */*.so >SHA256SUMS)
docker logs "$CID" >"$OUT/server-full.log" 2>&1 || true
echo "done: $OUT (client exit $RC)"
exit "$RC"
