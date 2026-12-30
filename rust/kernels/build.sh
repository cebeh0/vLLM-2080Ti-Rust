#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the GPU kernels of this port (docs/rust-port/FINDINGS-KERNELS.md) with
# nvcc of the reference image, without a GPU:
#
#   kernels/build.sh <out-dir>
#
# writes <out-dir>/own/<name>.cubin for every <name>.cu here. The server uses
# them unless --new-kernels none is given.
#
# Environment:
#   RUSTPORT_IMAGE  reference image (default vllm-2080ti:0.3.5-post8-vllm0.34.0)
set -euo pipefail
if [[ $# -ne 1 ]]; then
  echo "usage: $0 <out-dir>" >&2
  exit 2
fi
image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
sources=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$1/own"
out=$(cd "$1/own" && pwd)
docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e HOME=/tmp --user "$(id -u):$(id -g)" \
  -e VERBOSE="${VERBOSE:-}" -v "$sources:/sources:ro" -v "$out:/out" --entrypoint bash "$image" -euo pipefail -c '
  cd /sources
  for source in *.cu; do
    name=${source%.cu}
    nvcc -O3 -std=c++17 -arch=sm_75 -Werror all-warnings -Xptxas -v -cubin -o "/out/$name.cubin" "$source" 2>"/tmp/$name.log" ||
      { cat "/tmp/$name.log" >&2; exit 1; }
    # A kernel that reaches for the stack is a slow one.
    if grep "stack frame" "/tmp/$name.log" | grep -qv "^ *0 bytes stack frame"; then
      echo "$source: a kernel uses the stack" >&2
      cat "/tmp/$name.log" >&2
      exit 1
    fi
    echo "$name.cubin: $(grep -c "Compiling entry function" "/tmp/$name.log") kernels, $(stat -c %s "/out/$name.cubin") bytes"
    [[ -z ${VERBOSE:-} ]] || grep "Compiling\|registers\|stack frame" "/tmp/$name.log"
  done'
