#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Golden data of the rejection sampler (rejection_golden.py) from the
# reference image on one GPU. Writes
#   $RUSTPORT_BASE/parity/<run>/golden.safetensors
#   $RUSTPORT_BASE/parity/<run>/cases.json
#
# Usage: run_rejection_golden.sh <run-name>      (the Rust test reads p11-rejection)
# GPU=0 (the default) names the GPU.
set -euo pipefail
RUN=$1
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/server.sh"
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
require_free_gpus
mkdir -p "$OUT"
docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES="${GPU:-0}" -e HOME=/tmp \
  --user "$(id -u):$(id -g)" -v "$HERE/rejection_golden.py:/g.py:ro" -v "$OUT:/out" \
  --entrypoint python3 "$IMAGE" /g.py /out 2>&1 | tee "$OUT/golden.log"
echo "done: $OUT"
