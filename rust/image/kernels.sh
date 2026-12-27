#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the kernels of all six routes for image/build.sh, one route after the
# other, with kernels-aot/build.sh. Needs the reference image, but no card.
#
#   kernels.sh [KERNELS]
#
# KERNELS (default: ~/rustport/kernels) gets one directory per route. A route
# that is there already is left alone, so a run that was stopped goes on where
# it was: a route gets its name only when it is complete. Links count, too.
#
# RUSTPORT_IMAGE and RUSTPORT_JOBS are those of kernels-aot/build.sh.
set -euo pipefail

aot=$(cd "$(dirname "$0")/../kernels-aot" && pwd)
kernels=${1:-$HOME/rustport/kernels}
# As in vllm-launcher/src/routes.rs.
routes=(
    fp8kv1x=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image
    fp8kv2x=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image
    fp8kv3x=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image
    fp8kv4x=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image
    int4align=2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image
    nvfp4kv=2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image
)

mkdir -p "$kernels"
for route in "${routes[@]}"; do
    name=${route%%=*}
    if [[ -e $kernels/$name ]]; then
        echo "$name: there already"
        continue
    fi
    echo "$name: building"
    "$aot/build.sh" "$aot/routes/${route#*=}" "$kernels/$name.part"
    mv "$kernels/$name.part" "$kernels/$name"
done
