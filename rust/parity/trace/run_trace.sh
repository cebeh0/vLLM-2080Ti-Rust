#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Runs run_bench.sh for the port with the kernel recorder (Phase 9, building
# block 1). The trace goes to bench/<run-name>/trace, the times of the requests
# to requests.jsonl beside it; read both with kernels.py. The recorder slows
# the server down, so the run's tokens per second are no benchmark.
#
# Usage: run_trace.sh <run-name>
# Environment: that of run_bench.sh (RUSTPORT_ROUTE, RUSTPORT_REF_MODE, ...).
set -euo pipefail
RUN=$1
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
base=${RUSTPORT_BASE:-$HOME/rustport}
"$here/build.sh"
# The container of the server sees the repository at /repo.
out=$(realpath -m "$here/../../target/trace")/$RUN
mkdir "$out"
rc=0
CUDA_INJECTION64_PATH=/repo/rust/target/trace/librustport_trace.so \
  RUSTPORT_TRACE_OUT=/repo/rust/target/trace/$RUN \
  "$here/../run_bench.sh" port "$RUN" --lanes || rc=$?
mv "$out" "$base/bench/$RUN/trace"
ls -l "$base/bench/$RUN/trace"
exit "$rc"
