# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Starts and stops the port's rustport-server on a route of routes.sh, sourced
# by run_http.sh and run_bench.sh after server.sh. Needs HERE, BASE, RELEASE,
# ROUTE, MODEL, SERVED and MAX_NUM_SEQS. RUSTPORT_SERVER_AOT names other kernels than aot_dir's.
# RUSTPORT_REF_DRAFT=1 gives the port the draft model of server.sh, too,
# RUSTPORT_REF_MODE its mode and RUSTPORT_PLE_PLACEMENT the place of the N-gram
# table, which Muse Glimmer does not have. RUSTPORT_NEW_KERNELS is the server's
# --new-kernels, here by default none: only the original's kernels give its
# numbers. RUSTPORT_FP16_SUMS=1 is its --fp16-sums.

# What the launcher gives the reference for images (profiles with text and
# images; NVFP4-KV: launcher.sh, the MM_PROCESSOR_KWARGS of 224 x 224 pixels).
IMAGE_LIMIT=64
IMAGE_ARGS=(--mm-processor-kwargs '{"size":{"shortest_edge":65536,"longest_edge":1048576}}')
if [[ $ROUTE == nvfp4kv* ]]; then
  IMAGE_LIMIT=4
  IMAGE_ARGS=(--mm-processor-kwargs '{"size":{"shortest_edge":50176,"longest_edge":50176}}' --skip-mm-profiling)
elif [[ $ROUTE == muse* ]]; then
  IMAGE_ARGS=()
fi
IMAGE_ARGS+=(--limit-mm-per-prompt "{\"image\":$IMAGE_LIMIT,\"video\":0,\"audio\":0}")

aot_dir() {
  local target=$HERE/../target
  case $ROUTE in
    fp8kv1x) echo "$target/aot-route" ;;
    fp8kv2x) echo "$BASE/aot/route-2x524K" ;;
    fp8kv3x) echo "$BASE/aot/route-3x300K" ;;
    fp8kv4x) echo "$BASE/aot/route-4x262K" ;;
    int4align) echo "$target/aot-int4" ;;
    nvfp4kv) echo "$target/aot-nvfp4kv" ;;
    nvfp4kv1x) echo "$BASE/aot/route-nvfp4kv-1x1M" ;;
    nvfp4kv2x) echo "$BASE/aot/route-nvfp4kv-2x524K" ;;
    muse | museint4) echo "$BASE/aot/route-$ROUTE" ;;
    *) echo "rustport-server has no route $ROUTE" >&2; return 1 ;;
  esac
}

# port_cargo <cargo args...>: cargo in the reference image with the route's
# kernels and checkpoint.
port_cargo() {
  local aot
  aot=$(realpath "${RUSTPORT_SERVER_AOT:-$(aot_dir)}")
  RUSTPORT_TRITON_AOT=$aot/triton RUSTPORT_HUMMING_AOT=$aot/humming \
    RUSTPORT_NETWORK=host RUSTPORT_MODEL_DIR=$MODEL \
    exec "$HERE/../scripts/cargo-in-reference.sh" "$@"
}

PORT_PID=""
stop_port() {
  [[ -n $PORT_PID ]] || return 0
  kill -TERM "$PORT_PID" 2>/dev/null || true
  wait "$PORT_PID" || echo "the port's server ended with status $?"
  PORT_PID=""
}

# start_port <out-dir> [server args...]: starts the server and waits for
# /health.
start_port() {
  local out=$1
  shift
  local -a draft=()
  if [[ ${RUSTPORT_REF_DRAFT:-0} == 1 ]]; then
    # As the launcher generates it for these profiles.
    draft=(--speculative-config "{\"method\":\"dflash\",\"num_speculative_tokens\":7,\"model\":\"$DRAFT_MODEL\",\"attention_backend\":\"TRITON_ATTN\",\"kv_cache_dtype\":\"float16\",\"draft_sample_method\":\"greedy\"}"
      --per-request-spec-decode-metrics detailed)
    export RUSTPORT_MODEL_DIR_DRAFT=$DRAFT_MODEL
  fi
  local parser=qwen4
  local -a model=()
  if [[ $ROUTE == muse* ]]; then
    parser=muse_glimmer
  elif [[ ${RUSTPORT_PLE_PLACEMENT:-ssd} == ram ]]; then
    model=(--engram-config '{"cpu_offload":true,"disk_offload":false}')
  else
    model=(--engram-config '{"disk_offload":true}')
  fi
  case $RELEASE in
    # The launcher of v0.3.8, for every model.
    0.3.8) model+=(--long-prefill-token-threshold 128 --prefill-schedule-interval 4) ;;
    # That of v0.3.5-post8 for DFlash2 on two GPUs with several requests.
    *) [[ ${RUSTPORT_REF_DRAFT:-0} != 1 ]] || (( MAX_NUM_SEQS <= 1 )) ||
      model+=(--long-prefill-token-threshold 2560) ;;
  esac
  # apply_mode of the launcher.
  [[ ${RUSTPORT_REF_MODE:-safe} == safe ]] || draft+=(--disable-log-stats)
  draft+=(--new-kernels "${RUSTPORT_NEW_KERNELS:-none}")
  [[ ${RUSTPORT_FP16_SUMS:-0} != 1 ]] || draft+=(--fp16-sums)
  echo "port kernels=$(realpath "${RUSTPORT_SERVER_AOT:-$(aot_dir)}") new=${RUSTPORT_NEW_KERNELS:-none} fp16-sums=${RUSTPORT_FP16_SUMS:-0}" >>"$out/env.txt"
  # exec in port_cargo keeps the PID that of cargo-in-reference.sh, which
  # becomes docker run and hands SIGTERM on to the server.
  port_cargo run --release -p vllm-server --bin rustport-server -- \
    --route "$ROUTE" --mode "${RUSTPORT_REF_MODE:-safe}" \
    --model "$MODEL" --served-model-name "$SERVED" \
    "${model[@]}" --host 127.0.0.1 --port 8000 --reasoning-parser "$parser" \
    --tool-call-parser "$parser" --enable-auto-tool-choice --enable-prompt-tokens-details \
    "${draft[@]}" "$@" "${IMAGE_ARGS[@]}" >"$out/port.log" 2>&1 </dev/null &
  PORT_PID=$!
  local _
  for _ in $(seq 1 900); do
    curl -fsS -o /dev/null http://127.0.0.1:8000/health 2>/dev/null && return 0
    kill -0 "$PORT_PID" 2>/dev/null || break
    sleep 1
  done
  echo "the port's server did not start" >&2
  tail -n 20 "$out/port.log" >&2
  return 4
}
