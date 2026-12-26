#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Compares a run of run_http.sh with one or more reference runs, step by step:
#   pass-1, pass-2, sampling, images-1, images-2, image-groups
#                    compare.py against the first reference run (token ids, top
#                    logprobs and accepted drafts, bitwise), and with several
#                    reference runs
#                    spread.py: bitwise up to the QSA indexer budget, above it
#                    against the references' spread among each other. The INT4
#                    reference repeats itself at no length (BEFUND-PHASE3.md,
#                    block 10), so there the spread counts at every length
#   answers, image-answers
#                    http_compare.py against the reference runs of its route
#   metrics          the counters of /metrics after every step, likewise
#   launcher checks  the lines of both runs that are not "ok" ("none": the
#                    launcher has nothing to check there in this mode)
#
# Reference runs of different routes serve the passes only as long as they ran
# the same prompts. image-groups has several requests in a step: there only runs
# of the same route count.
#
# Usage: http_report.sh <run> <reference-run> [reference-run ...]
#   Names below $RUSTPORT_BASE/parity (default base ~/rustport).
# Exit status 0 when every comparison both runs have files for came out equal
# (with several reference runs: spread.py instead of compare.py).
set -uo pipefail
(( $# >= 2 )) || { echo "usage: $0 <run> <reference-run> [reference-run ...]" >&2; exit 64; }
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PARITY=${RUSTPORT_BASE:-$HOME/rustport}/parity
RUN=$PARITY/$1
shift
REFS=("${@/#/$PARITY/}")
REF=${REFS[0]}
for dir in "$RUN" "${REFS[@]}"; do
  [[ -d $dir ]] || { echo "no run $dir" >&2; exit 66; }
done
RC=0
step() {
  echo "== $1"
  shift
  "$@" || { echo "-> status $?"; RC=1; }
}

route_of() { sed -n 's/^http route=\([a-z0-9]*\) .*/\1/p' "$1/env.txt"; }
# The reference runs' files of this name, of the runs on RUN's route.
same_route() {
  same=()
  local dir
  for dir in "${REFS[@]}"; do
    [[ ! -e $dir/$1 || $(route_of "$dir") != "$(route_of "$RUN")" ]] || same+=("$dir/$1")
  done
}

BUDGET=()
[[ $(route_of "$RUN") != int4* ]] || BUDGET=(--budget 0)
for pass in pass-1 pass-2 sampling images-1 images-2 image-groups; do
  [[ -e $RUN/$pass.jsonl ]] || continue
  if [[ $pass == image-groups ]]; then
    same_route "$pass.jsonl"
    others=("${same[@]}")
  else
    others=()
    for dir in "${REFS[@]}"; do
      [[ ! -e $dir/$pass.jsonl ]] || others+=("$dir/$pass.jsonl")
    done
  fi
  if (( ${#others[@]} > 1 )); then
    first=${others[0]%/*}
    echo "== $pass: equal to ${first##*/}, for information"
    python3 -I "$HERE/compare.py" "$RUN/$pass.jsonl" "${others[0]}" | tail -n 3
    step "$pass: against ${#others[@]} reference runs" \
      python3 -I "$HERE/spread.py" "${BUDGET[@]}" "$RUN/$pass.jsonl" "${others[@]}"
  elif (( ${#others[@]} )); then
    step "$pass" python3 -I "$HERE/compare.py" "$RUN/$pass.jsonl" "${others[0]}"
  fi
done
# Answers and counters only against runs of the same route.
for answers in answers image-answers; do
  [[ -e $RUN/$answers.jsonl ]] || continue
  same_route "$answers.jsonl"
  (( ! ${#same[@]} )) || step "$answers" python3 -I "$HERE/http_compare.py" "$RUN/$answers.jsonl" "${same[@]}"
done
for file in "$RUN"/metrics-*.txt; do
  name=${file##*/}
  [[ -e $file ]] || continue
  same_route "$name"
  (( ! ${#same[@]} )) || step "${name%.txt}" python3 -I "$HERE/http_compare.py" --metrics "$file" "${same[@]}"
done
for dir in "$RUN" "$REF"; do
  checks=$dir/launcher-checks.txt
  [[ -e $checks ]] || continue
  echo "== launcher checks of ${dir##*/}: $(grep -c '^ok' "$checks") ok"
  grep '^none' "$checks"
  if grep -v '^ok\|^none' "$checks"; then RC=1; fi
done
exit "$RC"
