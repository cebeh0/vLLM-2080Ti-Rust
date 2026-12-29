#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the image of RUSTPORT_REF_ORDERED=1 (routes.sh) from the reference's
# image and humming-stream-k-order.patch (Dockerfile). The patch is a copy of
# docker/sm75/patches/nemo/humming-stream-k-order.patch in the fork's v0.3.8
# (github.com/weicj/vLLM-2080Ti-Definitive, Apache-2.0). The image is what Muse
# Glimmer is compared with, and image/kernels.sh builds the kernels of its route
# from it (docs/rust-port/FINDINGS-MUSE.md, sections 3 and 19).
#
# Usage: build.sh [reference image]
set -euo pipefail
REFERENCE=${1:-vllm-2080ti:0.3.8-vllm0.34.0}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CONTEXT=$(mktemp -d)
trap 'rm -r "$CONTEXT"' EXIT
cp "$HERE/humming-stream-k-order.patch" "$CONTEXT/"
docker build --network none --build-arg "REFERENCE=$REFERENCE" -t "${REFERENCE/:/-ordered:}" \
  -f "$HERE/Dockerfile" "$CONTEXT"
