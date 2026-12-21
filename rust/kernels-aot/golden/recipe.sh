#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Humming recipe and build of a golden run (kernels-aot/golden/run.sh), in the
# reference image without a GPU device, like kernels-aot/build.sh:
#   1. humming/collect.py writes the kernels of RUN to ROUTE/humming;
#   2. humming/build.py builds them into OUT/humming and checks every cubin
#      against the reference;
#   3. humming/moe_tables.py reads the dispatch tables from RUN's op tapes
#      into ROUTE/humming/moe-tables.json (mode "golden");
#   4. humming/build.py again, which copies the tables into OUT/humming.
#
# Usage: recipe.sh <run-dir> <route-dir> <out-dir>
set -euo pipefail
if [[ $# -ne 3 ]]; then
  echo "usage: $0 <run-dir> <route-dir> <out-dir>" >&2
  exit 2
fi
image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
jobs=${RUSTPORT_JOBS:-10}
tools=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
run_dir=$(cd "$1" && pwd)
mkdir -p "$2" "$3"
route=$(cd "$2" && pwd)
out=$(cd "$3" && pwd)
rm -rf "$route/humming" "$out/humming"

run() {
  docker run --rm --runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e CUDA_VISIBLE_DEVICES= \
    -e HOME=/tmp --user "$(id -u):$(id -g)" \
    -v "$tools:/tools:ro" -v "$run_dir:/golden-run:ro" -v "$route:/route" -v "$out:/out" \
    --entrypoint "$1" "$image" "${@:2}"
}

run python3 /tools/humming/collect.py --dest /route/humming /golden-run
run python3 /tools/humming/build.py --out /out/humming --jobs "$jobs" /route/humming
tapes=$(cd "$run_dir" && find trace/tape -name 'step*.jsonl' | sort | sed 's|^|/golden-run/|')
[[ -n $tapes ]] || { echo "no op tapes in $run_dir/trace/tape" >&2; exit 3; }
# shellcheck disable=SC2086
run python3 /tools/humming/moe_tables.py --cubins /out/humming --mode golden \
  --out /route/humming/moe-tables.json $tapes
run python3 /tools/humming/build.py --out /out/humming --jobs "$jobs" /route/humming
echo "done: $route/humming -> $out/humming"
