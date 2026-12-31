#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the runtime kernels of one route from its checked-in recipe, inside
# the reference image and without a GPU. The NVIDIA container runtime mounts
# the driver library but no device (NVIDIA_VISIBLE_DEVICES=none): importing
# vllm.vllm_flash_attn loads its CUDA extension, which links libcuda. With
# CUDA_VISIBLE_DEVICES empty, vLLM's Triton check accepts the device-less
# process:
#
#   1. triton/enumerate.py completes routes/<route>/triton/specs.jsonl with
#      routes/<route>/triton/rules.json;
#   2. triton/build.py compiles every specialization, also those for this
#      port's new kernels in routes/<route>/triton/own.jsonl, if there is one;
#      captured ones are checked against the reference cubin recorded in
#      specs.jsonl ("expected");
#   3. triton/params.py writes the parameter list of every kernel
#      (kernels.jsonl), which vllm_sys::triton::TritonCache needs to pick a
#      variant at launch;
#   4. humming/build.py replays every Humming kernel of routes/<route>/humming
#      and checks it against humming/expected.jsonl, and likewise those that add
#      up in FP16 in routes/<route>/humming-fp16-sums, if the route has them. A
#      route without Humming kernels gets an empty list of them, so that it is
#      not taken for one that is incomplete.
#
#   kernels-aot/build.sh <route-dir> <out-dir>
#
# Environment:
#   RUSTPORT_IMAGE  reference image (default vllm-2080ti:0.3.5-post8-vllm0.34.0)
#   RUSTPORT_JOBS   parallel compiles (default 10; ki-rig has 12 cores, 64 GB RAM)
#
# <out-dir>/triton has the layout of a Triton cache, <out-dir>/humming one
# <hash>/ per kernel with kernel.cubin and runtime.json. Exit status is
# non-zero if any kernel fails to build or differs from the reference.
set -euo pipefail
if [[ $# -ne 2 ]]; then
  echo "usage: $0 <route-dir> <out-dir>" >&2
  exit 2
fi
image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
jobs=${RUSTPORT_JOBS:-10}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
route=$(cd "$1" && pwd)
mkdir -p "$2"
out=$(cd "$2" && pwd)
needed=(triton/specs.jsonl triton/rules.json)
[[ ! -d $route/humming ]] || needed+=(humming/expected.jsonl)
for f in "${needed[@]}"; do
  [[ -f $route/$f ]] || { echo "$route/$f missing" >&2; exit 2; }
done
rm -rf "$out/triton" "$out/humming" "$out/humming-fp16-sums" "$out/triton-enumerated.jsonl"

run() {
  docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e CUDA_VISIBLE_DEVICES= \
    -e HOME=/tmp --user "$(id -u):$(id -g)" \
    -v "$tools:/tools:ro" -v "$route:/route:ro" -v "$out:/out" \
    --entrypoint "$1" "$image" "${@:2}"
}

run python3 /tools/triton/enumerate.py --rules /route/triton/rules.json \
  --out /out/triton-enumerated.jsonl /route/triton/specs.jsonl
own=()
[[ ! -f $route/triton/own.jsonl ]] || own=(/route/triton/own.jsonl)
run python3 /tools/triton/build.py --out /out/triton --jobs "$jobs" \
  /route/triton/specs.jsonl /out/triton-enumerated.jsonl "${own[@]}"
run python3 /tools/triton/params.py /out/triton
for set in humming humming-fp16-sums; do
  [[ ! -d $route/$set ]] || run python3 /tools/humming/build.py --out "/out/$set" --jobs "$jobs" "/route/$set"
done
if [[ ! -d $route/humming ]]; then
  mkdir "$out/humming"
  : >"$out/humming/manifest.jsonl"
fi
