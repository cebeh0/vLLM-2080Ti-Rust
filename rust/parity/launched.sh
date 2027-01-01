# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Starts and stops the port as a user does: with rustport-launcher and the
# runtime image, on the profile of a route of routes.sh. Sourced by run_http.sh
# after server.sh and port.sh. Needs HERE, ROUTE, MODEL, PROFILE, DRAFT_MODEL,
# PARITY_TP, PARITY_SETS and RUSTPORT_PLE_PLACEMENT.
#
# The settings are those that server.sh gives the reference's launcher, so both
# launchers derive the rest from the same input. RUSTPORT_REF_DRAFT,
# RUSTPORT_REF_MODE, RUSTPORT_PLE_PLACEMENT, RUSTPORT_NEW_KERNELS (by default
# none, as in port.sh) and RUSTPORT_FP16_SUMS count here, too.
#
#   RUSTPORT_PACE            how long prompts are read beside other requests: as
#                            the launcher of 0.3.10, 0.3.8 or 0.3.5-post8 has it, or own,
#                            the port's launcher's choice (default:
#                            RUSTPORT_REF_RELEASE if that is set, else own)
#   RUSTPORT_LAUNCHER        the program (default: target/release/rustport-launcher)
#   RUSTPORT_RUNTIME_IMAGE   the image, read by the launcher (default: its own)
#   RUSTPORT_ALLOW_TIGHT_KV  1 starts the container with the launcher's own
#                            command line plus --allow-tight-kv: the launcher
#                            has no setting for a KV cache that cannot hold all
#                            requests at full length

launcher_cmd=()
# launcher_args [args...]: sets launcher_cmd.
launcher_args() {
  local -a spec=(--set SPECULATIVE_METHOD= --set SPECULATIVE_TOKENS=)
  [[ ${RUSTPORT_REF_DRAFT:-0} != 1 ]] || spec=(--speculative-model "$DRAFT_MODEL")
  # Muse has no N-gram table.
  local -a ple=()
  [[ $ROUTE == muse* ]] || ple=(--ple-placement "$RUSTPORT_PLE_PLACEMENT")
  local -a new=(--new-kernels "${RUSTPORT_NEW_KERNELS:-none}")
  [[ ${RUSTPORT_FP16_SUMS:-0} != 1 ]] || new+=(--fp16-sums)
  local -a pace=()
  case ${RUSTPORT_PACE:-${RUSTPORT_REF_RELEASE:-own}} in
    0.3.8 | 0.3.10) pace=(--set LONG_PREFILL_TOKEN_THRESHOLD=128 --set PREFILL_SCHEDULE_INTERVAL=4) ;;
    0.3.5-post8) pace=(--set LONG_PREFILL_TOKEN_THRESHOLD=2560 --set PREFILL_SCHEDULE_INTERVAL=1) ;;
  esac
  launcher_cmd=("${RUSTPORT_LAUNCHER:-$HERE/../target/release/rustport-launcher}"
    --non-interactive --model-dir "$MODEL" --profile "$PROFILE" --mode "${RUSTPORT_REF_MODE:-safe}"
    --gpu-devices 0,1 --tp-size "$PARITY_TP" --service-scope local --port 8000
    --set ENABLE_AUTO_TOOL_CHOICE=1 "${spec[@]}" "${ple[@]}" "${new[@]}" "${pace[@]}" "${PARITY_SETS[@]}" "$@")
}

LAUNCHED=0
stop_launched() {
  (( LAUNCHED )) || return 0
  docker logs rustport-8000 >"$1/port.log" 2>&1 || true
  "${launcher_cmd[0]}" --stop --port 8000 | tee -a "$1/launcher.log"
  LAUNCHED=0
}

# start_launched <out-dir>: starts the server and waits for /health.
start_launched() {
  local out=$1
  export LOG_DIR=$out/logs
  mkdir -p "$LOG_DIR"
  if [[ ${RUSTPORT_ALLOW_TIGHT_KV:-0} != 1 ]]; then
    launcher_args
    LAUNCHED=1
    "${launcher_cmd[@]}" >"$out/launcher.log" 2>&1 && return 0
    LAUNCHED=0
    tail -n 20 "$out/launcher.log" >&2
    return 4
  fi
  launcher_args --print-config
  "${launcher_cmd[@]}" >"$out/launcher.log" 2>&1 || { cat "$out/launcher.log" >&2; return 4; }
  local -a command
  # The launcher quotes its command line for a shell.
  eval "command=($(sed -n 's/^Command: //p' "$out/launcher.log"))"
  [[ "${command[*]:0:2}" == "docker create" ]] || { echo "no command in $out/launcher.log" >&2; return 4; }
  LAUNCHED=1
  "${command[@]}" --allow-tight-kv >>"$out/launcher.log" && docker start rustport-8000 >>"$out/launcher.log" || return 4
  local _
  for _ in $(seq 1 900); do
    curl -fsS -o /dev/null http://127.0.0.1:8000/health 2>/dev/null && return 0
    [[ $(docker inspect -f '{{.State.Running}}' rustport-8000) == true ]] || break
    sleep 1
  done
  docker logs --tail 20 rustport-8000 >&2
  return 4
}
