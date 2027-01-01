#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the kernels of the routes for image/build.sh, one route after the
# other, with kernels-aot/build.sh. Needs the reference image, but no card.
#
#   kernels.sh [KERNELS [ROUTE...]]
#
# Without ROUTE it builds every route.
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
    fp8kv1x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
    fp8kv2x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image
    fp8kv3x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image
    fp8kv4x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image
    nvfp4kv1x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image
    nvfp4kv2x=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image
    int4align=qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image
    nvfp4kv=qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image
    muse=muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
    museint4=muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
)

wanted=("${@:2}")
for name in "${wanted[@]}"; do
    [[ " ${routes[*]%%=*} " == *" $name "* ]] || { echo "no route $name" >&2; exit 64; }
done

mkdir -p "$kernels"
for route in "${routes[@]}"; do
    name=${route%%=*}
    (( ${#wanted[@]} == 0 )) || [[ " ${wanted[*]} " == *" $name "* ]] || continue
    if [[ -e $kernels/$name ]]; then
        echo "$name: there already"
        continue
    fi
    echo "$name: building"
    "$aot/build.sh" "$aot/routes/${route#*=}" "$kernels/$name.part"
    mv "$kernels/$name.part" "$kernels/$name"
done
