#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Golden run of a reference code path without a server (kernels-aot/golden):
# runs SCRIPT in the reference image on GPU 0 (or the GPUs in
# RUSTPORT_GOLDEN_GPUS, e.g. 0,1) with the capture hook
# (kernels-aot/capture/sitecustomize.py: Triton specializations, Humming
# kernel events) and the op tape hook (parity/tape/sitecustomize.py) loaded,
# and copies Humming's NVRTC cache and Triton's cache out of the container.
# The output directory has the layout of a capture run for
# kernels-aot/humming/collect.py and triton/collect.py (env.txt,
# trace/humming, trace/triton, humming/cache) plus triton-cache/ (the
# reference cubins for golden/triton.sh), the script's own output and
# trace/tape for moe_tables.py.
#
# With RUSTPORT_GOLDEN_MODEL=<dir> the checkpoint is mounted read-only at the
# same path, with the KV layout of the routes (VLLM_KV_CACHE_LAYOUT=BLNHC, as
# tp_weights.sh), for scripts that build the reference model.
#
# Usage: [RUSTPORT_GOLDEN_GPUS=0,1] [RUSTPORT_GOLDEN_MODEL=dir] run.sh <run-name> <script.py> [script args...]
# Writes $RUSTPORT_BASE/golden/<run-name> (default base ~/rustport). RUSTPORT_IMAGE names another
# image than that of v0.3.5-post8; the recordings that need one say so.
set -euo pipefail
RUN=$1 SCRIPT=$2
shift 2
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RUST=$(cd "$HERE/../.." && pwd)
BASE=${RUSTPORT_BASE:-$HOME/rustport}
IMAGE=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
GPUS=${RUSTPORT_GOLDEN_GPUS:-0}
MODEL=${RUSTPORT_GOLDEN_MODEL:-}
model_args=()
if [[ -n $MODEL ]]; then
  [[ -d "$MODEL" ]] || { echo "no model $MODEL" >&2; exit 64; }
  model_args=(--mount "type=bind,source=$MODEL,target=$MODEL,readonly" -e VLLM_KV_CACHE_LAYOUT=BLNHC)
fi
OUT=$BASE/golden/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
[[ -f "$HERE/$SCRIPT" ]] || { echo "no script $HERE/$SCRIPT" >&2; exit 64; }

# Nothing else may use the GPUs.
if systemctl is-active --quiet llama-swap; then echo "llama-swap is active" >&2; exit 2; fi
for gpu in ${GPUS//,/ }; do
  used=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  (( used < 300 )) || { echo "GPU $gpu busy (${used} MiB)" >&2; exit 3; }
done

TD=$OUT/trace
mkdir -p "$TD/site"
cat >"$TD/site/sitecustomize.py" <<'PY'
# Loads both test hooks; each acts only with RUSTPORT_TRACE_DIR set.
import importlib.util
import sys

for _name, _path in (("rp_capture", "/rp/capture/sitecustomize.py"),
                     ("rp_tape", "/rp/tape/sitecustomize.py")):
    _spec = importlib.util.spec_from_file_location(_name, _path)
    _module = importlib.util.module_from_spec(_spec)
    sys.modules[_name] = _module
    _spec.loader.exec_module(_module)
PY
{
  date -Is
  echo "run=$RUN mode=golden script=$SCRIPT args=$* gpus=$GPUS model=${MODEL:-none}"
  echo "image=$(docker image inspect -f '{{.Id}}' "$IMAGE")"
  nvidia-smi --id="$GPUS" --query-gpu=index,name,driver_version,power.limit --format=csv
} >"$OUT/env.txt" 2>&1

# Humming keeps its NVRTC cache in the container's /tmp/.humming; the kernel
# ids of the dispatch tables hash that path, so it stays there.
docker run --rm --gpus "\"device=$GPUS\"" --ipc=host --network host --user "$(id -u):$(id -g)" \
  -e HOME=/tmp -e RUSTPORT_TRACE_DIR="$TD" -e PYTHONPATH="$TD/site" \
  -e VLLM_SM75_PREFER_HUMMING=1 \
  --mount "type=bind,source=$HERE,target=/rp-golden,readonly" \
  --mount "type=bind,source=$RUST/kernels-aot/capture,target=/rp/capture,readonly" \
  --mount "type=bind,source=$RUST/parity/tape,target=/rp/tape,readonly" \
  --mount "type=bind,source=$OUT,target=$OUT" "${model_args[@]}" \
  --entrypoint bash "$IMAGE" -c '
    python3 "/rp-golden/$0" --out "$1/out" "${@:2}"; rc=$?
    mkdir -p "$1/humming" "$1/triton-cache"
    (cd /tmp/.humming 2>/dev/null && tar -cf - cache | tar -C "$1/humming" -xf -)
    (cd "${TRITON_CACHE_DIR:-/tmp/.triton/cache}" 2>/dev/null && tar -cf - . | tar -C "$1/triton-cache" -xf -)
    exit $rc' "$SCRIPT" "$OUT" "$@" 2>&1 | tee "$OUT/run.log"
echo "done: $OUT"
