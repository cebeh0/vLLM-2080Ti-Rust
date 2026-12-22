#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Adds an opt-in to the parity fork copy (docs/rust-port/phase0/
# prepare_trace_fork.sh), never to the source checkout: with
# RUSTPORT_ALLOW_TIGHT_KV=1, launcher.sh keeps a server whose KV cache cannot
# hold MAX_NUM_SEQS requests of MAX_MODEL_LEN. The launcher refuses such a
# server, so on its routes no request is ever preempted; the parity run
# "preempt" (run_engine.sh, Phase 5, building block 6) needs preemptions and
# therefore a smaller cache. The engine itself accepts it. Not a served
# configuration.
#
# Usage: allow_tight_kv.sh <fork-copy>
set -euo pipefail
ls=$1/launcher.sh
[[ -f "$ls" ]] || { echo "not a fork copy: $1" >&2; exit 1; }
if grep -q RUSTPORT_ALLOW_TIGHT_KV "$ls"; then
  echo "already applied: $ls"
  exit 0
fi
anchor='  if (( total < required )); then'
[[ $(grep -cxF "$anchor" "$ls") == 1 ]] || { echo "check anchor not unique in $ls" >&2; exit 1; }
python3 - "$ls" "$anchor" <<'PY'
import sys
path, anchor = sys.argv[1], sys.argv[2]
new = ('  # rust-port phase 5 (copy only): parity run with preemptions.\n'
       '  if (( total < required )) && [[ "${RUSTPORT_ALLOW_TIGHT_KV:-0}" != 1 ]]; then')
text = open(path).read()
open(path, "w").write(text.replace(anchor, new, 1))
PY
bash -n "$ls"
echo "applied: $ls"
