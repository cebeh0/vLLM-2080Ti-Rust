#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# How long the dynamic loader takes for rustport-server and its libraries, most
# of it libtorch (Phase 6, building block 18). It starts the program with an
# argument it refuses, so it ends before any other work, RUNS times (default 5),
# and prints the wall time of each start and the part the loader itself counts
# (LD_DEBUG=statistics): finding, mapping and relocating the libraries, without
# their initializers. Needs no GPU.
#
# Usage: load_time.sh
#   RUSTPORT_COLD=1  one start with the image's files out of the page cache
#                    (cold_cache.py), then the others
set -euo pipefail
RUNS=${RUNS:-5}
if [[ ${1:-} != --within ]]; then
  HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  export RUSTPORT_GPUS=none
  "$HERE/../scripts/cargo-in-reference.sh" build --release -p vllm-server --bin rustport-server
  if [[ ${RUSTPORT_COLD:-0} == 1 ]]; then
    python3 -I "$HERE/cold_cache.py" "$HERE/../target/release"
    docker run --rm --mount "type=bind,source=$HERE,target=/rp-parity,readonly" --entrypoint python3 \
      "${RUSTPORT_IMAGE:-vllm-2080ti:0.3.5-post8-vllm0.34.0}" -I /rp-parity/cold_cache.py --stay-under 512 /
  fi
  # cargo runs the program through this script, with the library path it sets.
  exec "$HERE/../scripts/cargo-in-reference.sh" \
    --config 'target.x86_64-unknown-linux-gnu.runner = ["env", "RUNS='"$RUNS"'", "bash", "parity/load_time.sh", "--within"]' \
    run --release -p vllm-server --bin rustport-server -- --mode none
fi
shift
for (( run = 1; run <= RUNS; run++ )); do
  start=$(date +%s%N)
  LD_DEBUG=statistics "$@" >/tmp/load-time 2>&1 || true
  end=$(date +%s%N)
  grep -q 'unknown mode "none"' /tmp/load-time || { cat /tmp/load-time >&2; exit 1; }
  # The loader counts cycles of the time stamp counter.
  awk -v run="$run" -v ms="$(( (end - start) / 1000000 ))" '
    /total startup time/ && !cycles { sub(/.*: */, ""); cycles = $1 }
    END { printf "start %d: %d ms, %.1f million cycles of it in the loader\n", run, ms, cycles / 1e6 }' /tmp/load-time
done
