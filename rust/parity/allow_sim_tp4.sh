#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Adds an opt-in to the parity fork copy (docs/rust-port/phase0/
# prepare_trace_fork.sh), never to the source checkout. With
# RUSTPORT_SIM_TP4=1, launcher.sh starts a TP4 route on half as many GPUs,
# two ranks per GPU (simulated TP4, Phase 4, building block 8):
#   - launcher.sh: the check "selected GPU count must equal TP_SIZE x
#     PP_SIZE" accepts twice the TP size of the GPU count;
#   - launcher.sh: the DCP2 check no longer requires DFlash2 (Phase 4,
#     decision 2 (a): the parity reference runs mode safe without
#     speculative decoding);
#   - launcher.sh: vLLM gets --distributed-executor-backend mp, because its
#     automatic backend choice refuses a world larger than the GPU count;
#   - tools/docker_runtime.sh: the GPU peer check before the start checks
#     the GPUs the ranks run on (TP_SIZE / 2 of them). Otherwise its
#     "CUDA device count" RuntimeError lands in the server log, which
#     wait_for_ready reads as a failed start.
# The ranks' devices and the collectives of the TP group are the business of
# the server-side hook parity/sim_tp4/sitecustomize.py; NCCL refuses two
# ranks of one communicator on one GPU.
#
# Usage: allow_sim_tp4.sh <fork-copy>
set -euo pipefail
fork=$1
[[ -f "$fork/launcher.sh" && -f "$fork/tools/docker_runtime.sh" ]] ||
  { echo "not a fork copy: $fork" >&2; exit 1; }

# patch <file> <python edits>: applies the (old, new) pairs once.
patch() {
  local file=$1 edits=$2
  if grep -q RUSTPORT_SIM_TP4 "$file"; then
    echo "already applied: $file"
    return 0
  fi
  python3 - "$file" "$edits" <<'PY'
import sys

path, which = sys.argv[1], sys.argv[2]
EDITS = {
    "launcher": [
        ('  if (( selected_gpu_count != TP_SIZE * effective_pp_size )); then\n',
         '  # rust-port phase 4 (copy only): simulated TP4, two ranks per GPU.\n'
         '  if (( selected_gpu_count != TP_SIZE * effective_pp_size )) &&\n'
         '     ! [[ "${RUSTPORT_SIM_TP4:-0}" == 1 &&\n'
         '          $(( 2 * selected_gpu_count )) == $(( TP_SIZE * effective_pp_size )) ]]; then\n'),
        ('          ( "$speculative_method" != dflash && ( "${QWEN4_LOOP:-0}" != 1 || "$speculative_method" != none ) ) ]]; then\n',
         '          ( "${RUSTPORT_SIM_TP4:-0}" != 1 && "$speculative_method" != dflash &&\n'
         '            ( "${QWEN4_LOOP:-0}" != 1 || "$speculative_method" != none ) ) ]]; then\n'),
        ('    VLLM_ARGS+=(--decode-context-parallel-size "$DECODE_CONTEXT_PARALLEL_SIZE")\n',
         '    VLLM_ARGS+=(--decode-context-parallel-size "$DECODE_CONTEXT_PARALLEL_SIZE")\n'
         '  fi\n'
         '  # rust-port phase 4 (copy only): simulated TP4 needs the mp backend.\n'
         '  if [[ "${RUSTPORT_SIM_TP4:-0}" == 1 ]]; then\n'
         '    VLLM_ARGS+=(--distributed-executor-backend mp)\n'),
    ],
    "docker_runtime": [
        ('  local tp=${TP_SIZE:-1} pp=${PP_SIZE:-1} log_file=$1\n',
         '  local tp=${TP_SIZE:-1} pp=${PP_SIZE:-1} log_file=$1\n'
         '  # rust-port phase 4 (copy only): simulated TP4 checks the GPUs it runs on.\n'
         '  if [[ "${RUSTPORT_SIM_TP4:-0}" == 1 ]]; then\n'
         '    tp=$((tp / 2))\n'
         '  fi\n'),
    ],
}
text = open(path).read()
for old, new in EDITS[which]:
    if text.count(old) != 1:
        sys.exit(f"anchor not unique in {path}: {old.strip()[:70]}")
    text = text.replace(old, new, 1)
open(path, "w").write(text)
PY
  bash -n "$file"
  echo "applied: $file"
}

patch "$fork/launcher.sh" launcher
patch "$fork/tools/docker_runtime.sh" docker_runtime
