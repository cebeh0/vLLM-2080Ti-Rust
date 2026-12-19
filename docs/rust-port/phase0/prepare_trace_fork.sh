#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Phase-0 helper for the Rust port of vLLM 2080 Ti Definitive Edition
# (github.com/weicj/vLLM-2080Ti-Definitive), based on upstream vLLM.
#
# Copies a fork checkout to a scratch location and adds two opt-in hooks to
# the copy only (the source checkout stays untouched):
#   RUSTPORT_TRACE_DIR  mounts that directory into the server container and
#                       puts $RUSTPORT_TRACE_DIR/site on PYTHONPATH, so the
#                       phase tracer (sitecustomize.py) loads in every process.
#   RUSTPORT_VLLM_EXTRA appends space-separated arguments to `vllm serve`
#                       (used for --profiler-config).
# Usage: prepare_trace_fork.sh <source-fork> <target-dir>
set -euo pipefail
src=$1 dst=$2
[[ -f "$src/launcher.sh" && -f "$src/tools/docker_runtime.sh" ]] || { echo "not a fork checkout: $src" >&2; exit 1; }
[[ ! -e "$dst" ]] || { echo "target exists: $dst" >&2; exit 1; }
mkdir -p "$dst"
tar -C "$src" --exclude=./run-logs --exclude=./build-logs -cf - . | tar -C "$dst" -xf -
mkdir -p "$dst/run-logs"

rt="$dst/tools/docker_runtime.sh"
anchor='  done < <(compgen -e)'
[[ $(grep -cxF "$anchor" "$rt") == 1 ]] || { echo "hook anchor not unique in $rt" >&2; exit 1; }
python3 - "$rt" "$anchor" <<'PY'
import sys
path, anchor = sys.argv[1], sys.argv[2]
hook = '''
  # rust-port phase 0 (copy only): tracer mount and PYTHONPATH.
  if [[ -n "${RUSTPORT_TRACE_DIR:-}" ]]; then
    docker_runtime_mount "$RUSTPORT_TRACE_DIR" || return 1
    DOCKER_RUNTIME_OPTIONS+=(--env "PYTHONPATH=$RUSTPORT_TRACE_DIR/site"
      --env "RUSTPORT_TRACE_DIR=$RUSTPORT_TRACE_DIR")
  fi'''
text = open(path).read()
open(path, "w").write(text.replace(anchor + "\n", anchor + hook + "\n", 1))
PY

ls="$dst/launcher.sh"
anchor2='  docker_check_gpu_peers "$log_file" || return 1'
[[ $(grep -cxF "$anchor2" "$ls") == 1 ]] || { echo "hook anchor not unique in $ls" >&2; exit 1; }
python3 - "$ls" "$anchor2" <<'PY'
import sys
path, anchor = sys.argv[1], sys.argv[2]
hook = '''
  # rust-port phase 0 (copy only): extra vllm serve arguments.
  if [[ -n "${RUSTPORT_VLLM_EXTRA:-}" ]]; then
    local -a rustport_extra
    read -ra rustport_extra <<<"$RUSTPORT_VLLM_EXTRA"
    VLLM_ARGS+=("${rustport_extra[@]}")
  fi'''
text = open(path).read()
open(path, "w").write(text.replace(anchor + "\n", anchor + hook + "\n", 1))
PY
bash -n "$ls"
bash -n "$rt"
diff -ru --exclude=.cache --exclude=run-logs --exclude=build-logs "$src" "$dst" || true
echo "prepared $dst"
