#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Greedy results of the parity reference (server.sh) for the 50 prompts:
# starts the server once, runs reference.py PASSES times against it, writes
# $RUSTPORT_BASE/parity/<run>/pass-<n>.jsonl and stops the server. Prompts
# beyond the route's MAX_MODEL_LEN are skipped (reference.py).
#
# Usage: run_reference.sh <run-name> [passes, default 2]
#
# RUSTPORT_SITE_HOOK=<file> loads that file as sitecustomize.py in every server
# process (copied to <run>/site-hook/site/, its SHA-256 goes to env.txt). Only
# for diagnostic runs such as fixed_topk/sitecustomize.py; such a run is not
# the parity reference.
set -euo pipefail
RUN=$1 PASSES=${2:-2}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=server.sh
source "$HERE/server.sh"
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
require_free_gpus
mkdir -p "$OUT"
hook_note=""
if [[ -n "${RUSTPORT_SITE_HOOK:-}" ]]; then
  mkdir -p "$OUT/site-hook/site"
  cp "$RUSTPORT_SITE_HOOK" "$OUT/site-hook/site/sitecustomize.py"
  export RUSTPORT_TRACE_DIR=$OUT/site-hook
  hook_note=" site_hook=$RUSTPORT_SITE_HOOK sha256=$(sha256sum <"$RUSTPORT_SITE_HOOK" | cut -d' ' -f1)"
fi
write_env "$OUT" "run=$RUN passes=$PASSES$hook_note"
trap 'stop_server "$OUT"' EXIT
start_server "$OUT"
for n in $(seq 1 "$PASSES"); do
  client "$OUT" reference.py --out "$OUT/pass-$n.jsonl" --max-model-len "$MAX_MODEL_LEN" \
    2>&1 | tee "$OUT/client-$n.log"
done
echo "done: $OUT"
