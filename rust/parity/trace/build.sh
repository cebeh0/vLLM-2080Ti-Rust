#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds recorder.cpp with the compiler and the CUPTI of the reference image to
# target/trace/librustport_trace.so. Usage: build.sh
# Environment: RUSTPORT_IMAGE as in scripts/cargo-in-reference.sh.
set -euo pipefail
image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
out=$(realpath -m "$here/../../target/trace")
mkdir -p "$out"
cuda=/usr/local/lib/python3.12/dist-packages/nvidia/cu13
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$here:/src:ro" -v "$out:/out" \
  --entrypoint g++ "$image" -std=c++17 -O2 -Wall -Wextra -shared -fPIC -fvisibility=hidden \
  -I"$cuda/include" -I/usr/local/cuda/include /src/recorder.cpp -o /out/librustport_trace.so \
  -L"$cuda/lib" -l:libcupti.so.13 "-Wl,-rpath,$cuda/lib"
echo "$out/librustport_trace.so"
