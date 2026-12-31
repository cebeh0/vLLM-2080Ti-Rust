#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Builds the runtime image rustport:VERSION: the server with its libraries and
# the kernels of the routes, without Python. Everything comes from the
# reference image and from this build; nothing is downloaded.
#
#   build.sh [KERNELS [ROUTE...]]
#
# KERNELS (default: ~/rustport/kernels) has one directory per route, or a link
# to it, with triton/ and humming/ as kernels-aot/build.sh writes them. The
# routes are named as in `rustport-server --help`. Without ROUTE the image gets
# every route that KERNELS has.
#
# RUSTPORT_IMAGE, RUSTPORT_TOOLCHAIN and RUSTPORT_JOBS are those of
# scripts/cargo-in-reference.sh.
#
# The image holds NVIDIA's CUDA libraries: do not publish it.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
workspace=$(dirname "$here")
repo=$(dirname "$workspace")
kernels=${1:-$HOME/rustport/kernels}
reference=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
toolchain=${RUSTPORT_TOOLCHAIN:-$HOME/rustport/toolchain}
version=$(sed -n 's/^version = "\(.*\)"$/\1/p' "$workspace/Cargo.toml" | head -n 1)
out=$workspace/target/image
# As in vllm-launcher/src/routes.rs.
routes=(fp8kv1x fp8kv2x fp8kv3x fp8kv4x nvfp4kv1x nvfp4kv2x int4align nvfp4kv muse museint4)
packed=("${@:2}")
for route in "${packed[@]}"; do
    [[ " ${routes[*]} " == *" $route "* ]] || { echo "no route $route" >&2; exit 64; }
done
if (( ${#packed[@]} == 0 )); then
    for route in "${routes[@]}"; do
        if [[ -e $kernels/$route ]]; then packed+=("$route"); else echo "without $route: $kernels has no kernels of it" >&2; fi
    done
fi
(( ${#packed[@]} )) || { echo "no kernels in $kernels, kernels.sh builds them" >&2; exit 2; }

mounts=()
for route in "${packed[@]}"; do
    if [[ ! -d $kernels/$route/triton || ! -d $kernels/$route/humming ]]; then
        echo "no kernels of $route in $kernels/$route (triton/ and humming/)" >&2
        exit 2
    fi
    mounts+=(-v "$(realpath "$kernels/$route"):/kernels/$route:ro")
done

mkdir -p "$out"
cargo() {
    RUSTPORT_GPUS=none "$workspace/scripts/cargo-in-reference.sh" "$@"
}
cargo build --release --locked --offline -p vllm-server --bin rustport-server \
    --message-format=json-render-diagnostics >"$out/build.jsonl"
cargo metadata --format-version 1 --locked --offline \
    --filter-platform x86_64-unknown-linux-gnu >"$out/metadata.json"

# This port's own kernels are the same for all routes. nvcc is in the reference image.
RUSTPORT_IMAGE=$reference bash "$workspace/kernels/build.sh" "$out/kernels"

docker run --rm --network none --user "$(id -u):$(id -g)" \
    -v "$repo:/repo:ro" -v "$toolchain:/toolchain:ro" -v "$out:/out" "${mounts[@]}" \
    --entrypoint python3 "$reference" -I "/repo/$(basename "$workspace")/image/collect.py" \
    --build /out/build.jsonl --metadata /out/metadata.json --repo /repo --own /out/kernels/own --out /out "${packed[@]}"

docker build --network none -t "rustport:$version" -f "$here/Dockerfile" \
    --label org.opencontainers.image.title=rustport \
    --label org.opencontainers.image.version="$version" \
    --label rustport.routes="${packed[*]}" \
    --label rustport.revision="$(git -C "$repo" describe --always --abbrev=40 --exclude '*' --dirty 2>/dev/null || echo unknown)" \
    --label rustport.reference-image="$reference" \
    --label rustport.reference-image-id="$(docker image inspect --format '{{.Id}}' "$reference")" \
    "$out"
# Docker has them now; they are 4 GB.
rm -f "$out/libraries.tar" "$out/kernels.tar" "$out/server.tar"
docker image inspect --format "rustport:$version {{.Id}} {{.Size}} bytes" "rustport:$version"
