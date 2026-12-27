#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Adds an opt-in to the parity fork copy (docs/rust-port/phase0/
# prepare_trace_fork.sh), never to the source checkout: with
# RUSTPORT_ALLOW_NVFP4_KV_SAFE=1, launcher.sh skips its check that NVFP4 KV
# runs only in mode fast with DFlash2 n=7. The parity reference (mode safe,
# without speculative decoding, deviation A2) can then start the NVFP4-KV
# route. The image's Python code does not need fast mode or DFlash2 for it;
# the check lives in the launcher only. Decision of 2026-12-20,
# docs/rust-port/FINDINGS-PHASE3.md (building block 9).
#
# Usage: allow_nvfp4kv_safe.sh <fork-copy>
set -euo pipefail
ls=$1/launcher.sh
[[ -f "$ls" ]] || { echo "not a fork copy: $1" >&2; exit 1; }
if grep -q RUSTPORT_ALLOW_NVFP4_KV_SAFE "$ls"; then
  echo "already applied: $ls"
  exit 0
fi
anchor='  if [[ "${KV_CACHE_DTYPE:-}" == nvfp4 ]]; then'
[[ $(grep -cxF "$anchor" "$ls") == 1 ]] || { echo "check anchor not unique in $ls" >&2; exit 1; }
python3 - "$ls" "$anchor" <<'PY'
import sys
path, anchor = sys.argv[1], sys.argv[2]
new = ('  # rust-port phase 3 (copy only): parity reference of the NVFP4-KV route.\n'
       '  if [[ "${KV_CACHE_DTYPE:-}" == nvfp4 && "${RUSTPORT_ALLOW_NVFP4_KV_SAFE:-0}" != 1 ]]; then')
text = open(path).read()
open(path, "w").write(text.replace(anchor, new, 1))
PY
bash -n "$ls"
echo "applied: $ls"
