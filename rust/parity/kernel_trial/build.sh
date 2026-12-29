#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the trial's kernels (Phase 9, building block 3) for sm_75, inside the
# trial's image: few_rows_cpp.cubin with nvcc, few_rows_rust.cubin with
# cuda-oxide's compiler and the same ptxas.
#
# Usage: build.sh <output directory> [<checkout of AmaFloat>]
# With the checkout also its df_gemv, as amafloat.cubin.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT=$(realpath "$1")
nvcc -O3 -std=c++17 -arch=sm_75 -cubin -o "$OUT/few_rows_cpp.cubin" "$HERE/few_rows.cu"
nvcc -O3 -std=c++17 -arch=sm_75 -ptx -o "$OUT/few_rows_cpp.ptx" "$HERE/few_rows.cu"
[[ -z ${2:-} ]] ||
  nvcc -O3 -std=c++17 -arch=sm_75 -cubin -o "$OUT/amafloat.cubin" "$2/crates/amafloat-engine/kernels/dflash.cu"
cd "$HERE/oxide"
CARGO_TARGET_DIR=$OUT/target cargo oxide build --arch sm_75
find . "$OUT/target" -name "few_rows*.ptx" -newer "$OUT/few_rows_cpp.ptx" -exec cp {} "$OUT/few_rows_rust.ptx" \;
ptxas -O3 -arch=sm_75 -v -o "$OUT/few_rows_rust.cubin" "$OUT/few_rows_rust.ptx" 2>&1 | tee "$OUT/ptxas.log"
# The compiler puts what it does not unroll on the stack without a word.
if grep "stack frame" "$OUT/ptxas.log" | grep -qv "^ *0 bytes stack frame"; then
  echo "a kernel uses the stack" >&2
  exit 1
fi
