#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Parity reference of route simtp4 (routes.sh: TP4 with DCP2 simulated on two
# GPUs, Phase 4, building block 8) with the kernel capture. Starts the server
# of server.sh with two hooks in every server process:
#   - sim_tp4/sitecustomize.py (as rp_simtp): two ranks per GPU, host
#     collectives for the TP group;
#   - kernels-aot/capture/sitecustomize.py (as rp_capture): every Triton
#     specialization and Humming kernel the ranks use.
# Runs reference.py PASSES times for the prompts of the parity set with
# prompt + max_tokens <= MAX_TOKENS (default 2048), copies Humming's NVRTC
# cache out of the container and stops the server.
#
# Output $RUSTPORT_BASE/parity/<run>: pass-<n>.jsonl (format of reference.py)
# and the layout of a capture run (env.txt with mode=parity, trace/triton,
# trace/humming, humming/cache) for kernels-aot/triton/collect.py and
# humming/collect.py, plus triton-cache (the fork copy's Triton cache after
# the run) for kernels-aot/golden/triton.sh.
#
# Usage: run_sim_tp4.sh <run-name> <requests.jsonl> [passes, default 2] [max tokens]
# requests.jsonl is a result file of the parity reference (e.g. TP2
# pass-1.jsonl); only its ids and lengths are read, to pick the prompts.
set -euo pipefail
RUN=$1 REQUESTS=$2 PASSES=${3:-2} MAX_TOKENS=${4:-2048}
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export RUSTPORT_ROUTE=simtp4
# shellcheck source=server.sh
source "$HERE/server.sh"
OUT=$BASE/parity/$RUN
[[ ! -e "$OUT" ]] || { echo "run exists: $OUT" >&2; exit 1; }
[[ -f "$REQUESTS" ]] || { echo "no requests file $REQUESTS" >&2; exit 64; }
ONLY=$(python3 -I - "$REQUESTS" "$MAX_TOKENS" <<'PY'
import json
import sys

rows = [json.loads(line) for line in open(sys.argv[1], encoding="utf-8")]
limit = int(sys.argv[2])
print(",".join(r["id"] for r in rows if len(r["prompt_token_ids"]) + r["max_tokens"] <= limit))
PY
)
[[ -n $ONLY ]] || { echo "no prompt within $MAX_TOKENS tokens" >&2; exit 64; }
require_free_gpus
TD=$OUT/trace
mkdir -p "$TD/site"
cp "$HERE/sim_tp4/sitecustomize.py" "$TD/site/rp_simtp.py"
cp "$HERE/../kernels-aot/capture/sitecustomize.py" "$TD/site/rp_capture.py"
cat >"$TD/site/sitecustomize.py" <<'PY'
# Loads the hooks of parity/run_sim_tp4.sh; each acts only with RUSTPORT_TRACE_DIR set.
import rp_simtp  # noqa: F401
import rp_capture  # noqa: F401
PY
echo startup >"$TD/PHASE"
write_env "$OUT" "run=$RUN mode=parity passes=$PASSES max_tokens=$MAX_TOKENS sim_tp4 only=$ONLY
sim hook sha256=$(sha256sum <"$HERE/sim_tp4/sitecustomize.py" | cut -d' ' -f1)
capture hook sha256=$(sha256sum <"$HERE/../kernels-aot/capture/sitecustomize.py" | cut -d' ' -f1)"
export RUSTPORT_TRACE_DIR=$TD
copy_humming() {
  if [[ -n "$CID" ]]; then
    mkdir -p "$OUT/humming"
    docker exec "$CID" sh -c 'cd /tmp/.humming 2>/dev/null && tar -cf - cache' |
      tar -C "$OUT/humming" -xf - || true
  fi
  stop_server "$OUT"
  # The fork copy's Triton cache, with every variant the run compiled or
  # loaded (kernels-aot/golden/triton.sh compares the port's builds with it).
  cp -a "$FORK"/.cache/vllm-docker-*/triton "$OUT/triton-cache" || true
}
trap copy_humming EXIT
start_server "$OUT"
echo parity >"$TD/PHASE"
for n in $(seq 1 "$PASSES"); do
  client "$OUT" reference.py --out "$OUT/pass-$n.jsonl" --max-model-len "$MAX_MODEL_LEN" \
    --only "$ONLY" 2>&1 | tee "$OUT/client-$n.log"
done
echo "done: $OUT"
