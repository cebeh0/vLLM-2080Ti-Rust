#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Triton recipe and build of a golden run (kernels-aot/golden/run.sh), in the
# reference image without a GPU device, like kernels-aot/build.sh:
#   1. triton/collect.py merges the run's captured specializations;
#   2. triton/build.py builds them into OUT/triton, compares every cubin with
#      the run's own Triton cache (RUN/triton-cache, which every variant must
#      be in) and writes ROUTE/triton/specs.jsonl with the reference cubins
#      as "expected" (checked in, like a route's list);
#   3. triton/params.py writes the parameter lists vllm_sys::triton needs.
#
# The variants are exactly those the run reached: a golden test feeds the
# port the run's inputs, so the port must pick the same ones. No rules.json
# completion, unlike a route.
#
# Usage: triton.sh <run-dir> <route-dir> <out-dir>
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <run-dir> <route-dir> <out-dir>" >&2
  exit 2
fi
image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
jobs=${RUSTPORT_JOBS:-10}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run_dir=$(cd "$1" && pwd)
mkdir -p "$2/triton" "$3"
route=$(cd "$2" && pwd)
out=$(cd "$3" && pwd)
[[ -d $run_dir/triton-cache ]] || { echo "$run_dir/triton-cache missing" >&2; exit 2; }
rm -rf "$out/triton" "$out/triton-captured.jsonl"

run() {
  docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e CUDA_VISIBLE_DEVICES= \
    -e HOME=/tmp --user "$(id -u):$(id -g)" \
    -v "$tools:/tools:ro" -v "$run_dir:/golden-run:ro" -v "$route:/route" -v "$out:/out" \
    --entrypoint "$1" "$image" "${@:2}"
}

run python3 /tools/triton/collect.py --out /out/triton-captured.jsonl /golden-run
run python3 /tools/triton/build.py --out /out/triton --jobs "$jobs" \
  --reference /golden-run/triton-cache --require-reference \
  --annotate /route/triton/specs.jsonl /out/triton-captured.jsonl
run python3 /tools/triton/params.py /out/triton
echo "done: $route/triton -> $out/triton"
