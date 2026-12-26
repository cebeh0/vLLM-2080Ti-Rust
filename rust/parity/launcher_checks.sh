# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Runs the checks the reference's launcher makes of a server that just
# started (Phase 5, building block 11), sourced by run_http.sh: the smoke
# request, the 4K/128 warm-up, three times 4K/128 and once 32K/512 with
# tools/profile_request.py, and the KV usage it reads from /metrics.
#
# The functions are the launcher's own: they are cut out of the fork copy's
# launcher.sh and run unchanged, profile_request.py too. The one stand-in is
# run_performance_helper, which starts profile_request.py in the image: the
# launcher's adds the server's container options, which a client does not need.
#
# launcher_checks <out-dir>: needs FORK, IMAGE, MODEL, SERVED, MAX_MODEL_LEN and
# PROFILE of server.sh. Writes <out-dir>/launcher-checks.log. The tokens per
# second in it are what the launcher prints, not a benchmark of these runs.
# RUSTPORT_PROMPT_STAMP takes the place of the launcher's time stamp, which
# starts every prompt of its test.
LAUNCHER_CHECKS=(
  normalize_bool config_key_has_explicit_value current_prefix_cache_label
  kv_cache_usage_ratio_from_metrics smoke_test
  clear_startup_performance_state startup_performance_helper_path
  startup_performance_eligibility_reason startup_performance_prefix_cache_label
  run_startup_performance_sample startup_performance_sample_values
  startup_performance_statistics record_startup_performance_helper_error
  run_startup_performance_test run_startup_performance_warmup
)

# launcher_function <launcher> <name>: the text of one function. It ends at the
# first closing brace in column 0 up to which bash can parse it; a here-document
# may hold such a line too.
launcher_function() {
  local line text="" inside=0
  while IFS= read -r line; do
    [[ $line != "$2() {" ]] || inside=1
    (( inside )) || continue
    text+=$line$'\n'
    if [[ $line == "}" ]] && bash -n <<<"$text" 2>/dev/null; then
      printf '%s' "$text"
      return 0
    fi
  done <"$1"
  echo "the launcher has no function $2" >&2
  return 1
}

launcher_checks() (
  set +e
  local out=$1 name body failed=0 smoke usage line
  local log=$out/launcher-checks.log
  for name in "${LAUNCHER_CHECKS[@]}"; do
    body=$(launcher_function "$FORK/launcher.sh" "$name") || return 1
    eval "$body"
  done
  run_performance_helper() {
    local helper=$1
    shift
    docker run --rm --network host --user "$(id -u):$(id -g)" -e HOME=/tmp \
      --mount "type=bind,source=$helper,target=$helper,readonly" \
      --mount "type=bind,source=$MODEL,target=$MODEL,readonly" \
      --entrypoint python3 "$IMAGE" "$helper" "$@"
  }
  declare -A CONFIG_OVERRIDE_SOURCE=() CONFIG_OVERRIDE_UNSET=()
  MANAGER_ROOT=$FORK RUNTIME_ROOT=$FORK
  MODEL_DIR=$MODEL SERVED_NAME=$SERVED PORT=8000
  MODEL_VARIANT=""
  MODEL_FAMILY=$(sed -n 's/^MODEL_FAMILY=//p' "$FORK/profiles/$PROFILE")
  KV_CACHE_DTYPE=$(sed -n 's/^KV_CACHE_DTYPE=//p' "$FORK/profiles/$PROFILE")
  LOG_DIR=$out STAMP=${RUSTPORT_PROMPT_STAMP:-$(date +%Y%m%d-%H%M%S)}
  check() {
    if [[ $1 == 0 ]]; then echo "ok      $2"; else echo "FAILED  $2"; failed=1; fi
  }
  : >"$log"
  smoke=$(smoke_test 127.0.0.1 2>&1)
  check $? "smoke request: ${smoke##*$'\n'}"
  echo "smoke: $smoke" >>"$log"
  startup_performance_eligibility_reason >>"$log"
  check $? "eligible for the performance test"
  line=$(run_startup_performance_warmup 127.0.0.1 2>&1)
  echo "$line" >>"$log"
  [[ $line == *": completed (4K/128"* ]]
  check $? "warm-up 4K/128"
  clear_startup_performance_state
  run_startup_performance_test 127.0.0.1 >>"$log" 2>&1
  check $? "3 x 4K/128 and 32K/512${LAST_PERF_NOTE:+: $LAST_PERF_NOTE}"
  [[ $LAST_PERF_STATUS == completed ]]
  check $? "performance status: $LAST_PERF_STATUS"
  # The port has no launch-args.txt; start_port follows the same rule.
  if [[ ${RUSTPORT_REF_MODE:-safe} != safe ]] ||
    grep -qsE 'Mode: +(normal|fast|aggressive)$' "$out/launch-args.txt"; then
    echo "none    KV usage from /metrics: the launcher turns the statistics off in this mode"
  else
    usage=$(kv_cache_usage_ratio_from_metrics http://127.0.0.1:8000)
    check $? "KV usage from /metrics: $usage"
  fi
  return $failed
)
