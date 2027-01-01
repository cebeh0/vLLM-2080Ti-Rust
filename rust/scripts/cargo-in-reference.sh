#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Runs cargo inside the reference image, which provides libtorch 2.14.0+cu130,
# CUDA 13.0, gcc and ninja. Rust and CMake come from a toolchain directory
# that is mounted into the container (no installation inside the image).
#
#   rust/scripts/cargo-in-reference.sh test
#   rust/scripts/cargo-in-reference.sh clippy --all-targets -- -D warnings
#
# Environment:
#   RUSTPORT_IMAGE      reference image (default vllm-2080ti:0.3.5-post8-vllm0.34.0)
#   RUSTPORT_TOOLCHAIN  directory with rustup/, cargo/ and py/cmake (default ~/rustport/toolchain)
#   RUSTPORT_GPUS       value for docker --gpus (default all); "none" gives the
#                       container the driver library but no GPU device, for
#                       building and host-only tests while the GPUs are busy
#   RUSTPORT_NETWORK    value for docker --network; "host" lets a server that runs
#                       in the container answer on the machine's own ports
#   RUSTPORT_JOBS       parallel compile jobs (default 8; ki-rig has 12 cores, 64 GB RAM)
#   RUSTPORT_MODEL_DIR  checkpoint of the route, mounted read-only at the same
#                       path and passed on (default: the Qwen4-35B-A3B NVFP4
#                       checkpoint on the ki-rig host); tests that read it fail
#                       without it
#   RUSTPORT_PARITY_DIR parity reference results (rust/parity), mounted
#                       read-only at the same path and passed on
#                       (default ~/rustport/parity)
#   RUSTPORT_TRITON_AOT kernels-aot Triton output of the route, mounted
#                       read-only at the same path and passed on (default
#                       target/aot-route/triton of this workspace); the new
#                       kernels (kernels/build.sh) are mounted from the
#                       directory own next to it
#   RUSTPORT_HUMMING_AOT
#                       kernels-aot Humming output of the route, mounted
#                       read-only at the same path and passed on (default
#                       target/aot-route/humming of this workspace), with
#                       the directory humming-fp16-sums next to it
#   RUSTPORT_AOT_NVFP4KV
#                       kernels-aot output (triton/, humming/) of the NVFP4-KV
#                       route, mounted read-only at the same path and passed
#                       on (default target/aot-nvfp4kv of this workspace)
#   RUSTPORT_AOT_MULTI  directory with the kernels-aot outputs (triton/,
#                       humming/) of the routes with several requests,
#                       route-4x262K, route-3x300K and route-2x524K,
#                       mounted likewise (default target/aot-multi)
#   RUSTPORT_AOT_INT4   kernels-aot output (triton/, humming/) of the INT4
#                       route, mounted likewise (default target/aot-int4)
#   RUSTPORT_MODEL_DIR_DRAFT
#                       DFlash2 draft checkpoint, mounted read-only at the same
#                       path and passed on (default: Qwen4-35B-A3B-Dflash2 on
#                       the ki-rig host)
#   RUSTPORT_MODEL_DIR_INT4
#                       INT4 W4A16 checkpoint of the INT4 route, mounted
#                       read-only at the same path and passed on (default
#                       ~/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound)
#   RUSTPORT_MODEL_DIR_MUSE
#                       Muse Glimmer 1.5 30B NVFP4 checkpoint, mounted read-only
#                       at the same path and passed on (default: the checkpoint
#                       on the ki-rig host)
#   RUSTPORT_MODEL_DIR_MUSE_DRAFT
#                       its DFlash2 draft checkpoint, likewise
#   RUSTPORT_MODEL_DIR_MUSE_INT4, RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT
#                       the two with fractional INT4 weights, likewise (default
#                       ~/rustport/models/Muse-Glimmer-1.5-30B-INT4 and
#                       ...-INT4-assistant)
#   RUSTPORT_AOT_FP8    kernels-aot output (humming/) of the FP8 expert golden
#                       run, mounted likewise (default target/aot-fp8)
#   RUSTPORT_AOT_QSA_DCP
#                       kernels-aot output (triton/) of the QSA-DCP golden run
#                       (kernels-aot/golden/triton.sh), mounted likewise
#                       (default target/aot-qsa-dcp)
#   RUSTPORT_AOT_QSA_INDEXER_DCP
#                       the same for the QSA indexer golden run with DCP
#                       (default target/aot-qsa-indexer-dcp)
#   RUSTPORT_AOT_NVFP4_TP4
#                       kernels-aot output (humming/) of the NVFP4 expert
#                       golden run of a TP4 rank (kernels-aot/golden/
#                       recipe.sh), mounted likewise (default
#                       target/aot-nvfp4-tp4)
#   RUSTPORT_GOLDEN_FP8 output of kernels-aot/golden/fp8_moe.py, mounted
#                       likewise (default
#                       ~/rustport/golden/fp8-experts-tp4/out)
#   RUSTPORT_GOLDEN_DIR runs of kernels-aot/golden (golden/<run>/out),
#                       mounted likewise (default ~/rustport/golden)
#   RUSTPORT_REFERENCE_CACHE
#                       cache directory of the reference run (Triton cache,
#                       FlashInfer JIT modules), mounted read-only at
#                       /reference-cache and passed as VLLM_REFERENCE_CACHE;
#                       tests that compare against it fail without it
#                       (default: the reference installation on the ki-rig host)
#   PYTORCH_ALLOC_CONF, PYTORCH_CUDA_ALLOC_CONF
#                       passed to the container when set (libtorch's caching
#                       allocator). Without them rustport-server and the
#                       engine tests use expandable segments, everything else
#                       the allocator's defaults, as the reference does on
#                       2 x 2080 Ti
#   CUDA_INJECTION64_PATH, RUSTPORT_TRACE_OUT
#                       passed to the container when set: the kernel recorder of
#                       parity/trace and its output directory, both as paths
#                       inside the container (the repository is at /repo)
#   RUSTPORT_DAMAGE_*   passed to the container: how long the tests with damaged
#                       input go on, and with which (vllm-text/tests/common/
#                       damage.rs); ..._GOLDENS=1 if RUSTPORT_GOLDEN_DIR has
#                       other random cases (kernels-aot/golden/text.sh)
set -euo pipefail

image=${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}
toolchain=${RUSTPORT_TOOLCHAIN:-$HOME/rustport/toolchain}
gpus=${RUSTPORT_GPUS:-all}
jobs=${RUSTPORT_JOBS:-8}
workspace=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
# The repository root is mounted as well: vllm-sys builds the fork's
# docker/sm75/runtime/qwen4 sources.
repo=$(cd "$workspace/.." && pwd)

reference_cache=${RUSTPORT_REFERENCE_CACHE:-/opt/ki-server/vLLM-2080Ti-Definitive-0.3.5-post8/.cache/vllm-docker-cu130-0.34.0}
cache_args=()
if [[ -d $reference_cache ]]; then
    cache_args=(-v "$reference_cache:/reference-cache:ro" -e VLLM_REFERENCE_CACHE=/reference-cache)
else
    echo "note: reference cache $reference_cache not found; tests against it will fail" >&2
fi

model_dir=${RUSTPORT_MODEL_DIR:-/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4}
if [[ -d $model_dir ]]; then
    cache_args+=(-v "$model_dir:$model_dir:ro" -e RUSTPORT_MODEL_DIR="$model_dir")
else
    echo "note: checkpoint $model_dir not found; tests that read it will fail" >&2
fi
triton_aot=${RUSTPORT_TRITON_AOT:-$workspace/target/aot-route/triton}
if [[ -d $triton_aot ]]; then
    cache_args+=(-v "$triton_aot:$triton_aot:ro" -e RUSTPORT_TRITON_AOT="$triton_aot")
fi
own_kernels=$(dirname "$triton_aot")/own
if [[ -d $own_kernels ]]; then
    cache_args+=(-v "$own_kernels:$own_kernels:ro")
fi
humming_aot=${RUSTPORT_HUMMING_AOT:-$workspace/target/aot-route/humming}
if [[ -d $humming_aot ]]; then
    cache_args+=(-v "$humming_aot:$humming_aot:ro" -e RUSTPORT_HUMMING_AOT="$humming_aot")
fi
fp16_sums=$(dirname "$humming_aot")/humming-fp16-sums
if [[ -d $fp16_sums ]]; then
    cache_args+=(-v "$fp16_sums:$fp16_sums:ro")
fi
nvfp4kv_aot=${RUSTPORT_AOT_NVFP4KV:-$workspace/target/aot-nvfp4kv}
if [[ -d $nvfp4kv_aot ]]; then
    cache_args+=(-v "$nvfp4kv_aot:$nvfp4kv_aot:ro" -e RUSTPORT_AOT_NVFP4KV="$nvfp4kv_aot")
fi
multi_aot=${RUSTPORT_AOT_MULTI:-$workspace/target/aot-multi}
if [[ -d $multi_aot ]]; then
    cache_args+=(-v "$multi_aot:$multi_aot:ro" -e RUSTPORT_AOT_MULTI="$multi_aot")
fi
int4_aot=${RUSTPORT_AOT_INT4:-$workspace/target/aot-int4}
if [[ -d $int4_aot ]]; then
    cache_args+=(-v "$int4_aot:$int4_aot:ro" -e RUSTPORT_AOT_INT4="$int4_aot")
fi
int4_model_dir=${RUSTPORT_MODEL_DIR_INT4:-$HOME/rustport/models/Qwen4-35B-A3B-W4A16-AutoRound}
if [[ -d $int4_model_dir ]]; then
    cache_args+=(-v "$int4_model_dir:$int4_model_dir:ro" -e RUSTPORT_MODEL_DIR_INT4="$int4_model_dir")
fi
draft_model_dir=${RUSTPORT_MODEL_DIR_DRAFT:-/opt/ki-server/models/Qwen4-35B-A3B-Dflash2}
if [[ -d $draft_model_dir ]]; then
    cache_args+=(-v "$draft_model_dir:$draft_model_dir:ro" -e RUSTPORT_MODEL_DIR_DRAFT="$draft_model_dir")
fi
muse_model_dir=${RUSTPORT_MODEL_DIR_MUSE:-/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-Uncensored}
if [[ -d $muse_model_dir ]]; then
    cache_args+=(-v "$muse_model_dir:$muse_model_dir:ro" -e RUSTPORT_MODEL_DIR_MUSE="$muse_model_dir")
fi
muse_draft_dir=${RUSTPORT_MODEL_DIR_MUSE_DRAFT:-/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-assistant}
if [[ -d $muse_draft_dir ]]; then
    cache_args+=(-v "$muse_draft_dir:$muse_draft_dir:ro" -e RUSTPORT_MODEL_DIR_MUSE_DRAFT="$muse_draft_dir")
fi
muse_int4_dir=${RUSTPORT_MODEL_DIR_MUSE_INT4:-$HOME/rustport/models/Muse-Glimmer-1.5-30B-INT4}
if [[ -d $muse_int4_dir ]]; then
    cache_args+=(-v "$muse_int4_dir:$muse_int4_dir:ro" -e RUSTPORT_MODEL_DIR_MUSE_INT4="$muse_int4_dir")
fi
muse_int4_draft_dir=${RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT:-$HOME/rustport/models/Muse-Glimmer-1.5-30B-INT4-assistant}
if [[ -d $muse_int4_draft_dir ]]; then
    cache_args+=(-v "$muse_int4_draft_dir:$muse_int4_draft_dir:ro" -e RUSTPORT_MODEL_DIR_MUSE_INT4_DRAFT="$muse_int4_draft_dir")
fi
fp8_aot=${RUSTPORT_AOT_FP8:-$workspace/target/aot-fp8}
if [[ -d $fp8_aot ]]; then
    cache_args+=(-v "$fp8_aot:$fp8_aot:ro" -e RUSTPORT_AOT_FP8="$fp8_aot")
fi
qsa_dcp_aot=${RUSTPORT_AOT_QSA_DCP:-$workspace/target/aot-qsa-dcp}
if [[ -d $qsa_dcp_aot ]]; then
    cache_args+=(-v "$qsa_dcp_aot:$qsa_dcp_aot:ro" -e RUSTPORT_AOT_QSA_DCP="$qsa_dcp_aot")
fi
qsa_indexer_aot=${RUSTPORT_AOT_QSA_INDEXER_DCP:-$workspace/target/aot-qsa-indexer-dcp}
if [[ -d $qsa_indexer_aot ]]; then
    cache_args+=(-v "$qsa_indexer_aot:$qsa_indexer_aot:ro"
        -e RUSTPORT_AOT_QSA_INDEXER_DCP="$qsa_indexer_aot")
fi
nvfp4_tp4_aot=${RUSTPORT_AOT_NVFP4_TP4:-$workspace/target/aot-nvfp4-tp4}
if [[ -d $nvfp4_tp4_aot ]]; then
    cache_args+=(-v "$nvfp4_tp4_aot:$nvfp4_tp4_aot:ro" -e RUSTPORT_AOT_NVFP4_TP4="$nvfp4_tp4_aot")
fi
fp8_golden=${RUSTPORT_GOLDEN_FP8:-$HOME/rustport/golden/fp8-experts-tp4/out}
if [[ -d $fp8_golden ]]; then
    cache_args+=(-v "$fp8_golden:$fp8_golden:ro" -e RUSTPORT_GOLDEN_FP8="$fp8_golden")
fi
golden_dir=${RUSTPORT_GOLDEN_DIR:-$HOME/rustport/golden}
if [[ -d $golden_dir ]]; then
    cache_args+=(-v "$golden_dir:$golden_dir:ro" -e RUSTPORT_GOLDEN_DIR="$golden_dir")
fi
parity_dir=${RUSTPORT_PARITY_DIR:-$HOME/rustport/parity}
if [[ -d $parity_dir ]]; then
    cache_args+=(-v "$parity_dir:$parity_dir:ro" -e RUSTPORT_PARITY_DIR="$parity_dir")
fi
for name in PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF CUDA_INJECTION64_PATH RUSTPORT_TRACE_OUT \
    "${!RUSTPORT_DAMAGE_@}"; do
    if [[ -n ${!name:-} ]]; then
        cache_args+=(-e "$name=${!name}")
    fi
done

if [[ -n ${RUSTPORT_NETWORK:-} ]]; then
    cache_args+=(--network "$RUSTPORT_NETWORK")
fi

for required in "$toolchain/cargo/bin/cargo" "$toolchain/py/cmake/data/bin/cmake"; do
    if [[ ! -x $required ]]; then
        echo "missing $required (see rust/README.md)" >&2
        exit 2
    fi
done

# --ipc=host as in the reference container (tools/docker_runtime.sh): the
# golden scripts that start vLLM worker processes share CUDA IPC handles and
# NCCL shared memory between them.
if [[ $gpus == none ]]; then
    gpu_args=(--runtime nvidia -e NVIDIA_VISIBLE_DEVICES=none -e CUDA_VISIBLE_DEVICES=)
else
    gpu_args=(--gpus "$gpus")
fi

# --init: as process 1 cargo would ignore SIGTERM, and its tests would go on
# behind a time limit, with the cards in use.
exec docker run --rm --init "${gpu_args[@]}" --ipc=host --user "$(id -u):$(id -g)" \
    -e HOME=/tmp \
    -e RUSTUP_HOME=/toolchain/rustup -e CARGO_HOME=/toolchain/cargo \
    -e PATH=/toolchain/cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    -e CMAKE=/toolchain/py/cmake/data/bin/cmake -e CMAKE_GENERATOR=Ninja \
    -e CARGO_BUILD_JOBS="$jobs" -e CMAKE_BUILD_PARALLEL_LEVEL="$jobs" \
    -v "$toolchain:/toolchain" -v "$repo:/repo" -w "/repo/$(basename "$workspace")" \
    "${cache_args[@]}" \
    --entrypoint /toolchain/cargo/bin/cargo "$image" "$@"
