# SPDX-License-Identifier: Apache-2.0
# Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
# based on upstream vLLM (github.com/vllm-project/vllm).
#
# Routes of the parity reference, sourced by parity/server.sh and
# kernels-aot/capture/capture.sh (not run). RUSTPORT_ROUTE picks one:
#   fp8kv    2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image
#            (the default; Phase 2)
#   nvfp4kv  2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image
#            (Phase 3, building block 9). The reference launcher accepts NVFP4
#            KV only in mode fast with DFlash2 n=7; the parity copy skips that
#            check when RUSTPORT_ALLOW_NVFP4_KV_SAFE=1 (allow_nvfp4kv_safe.sh).
#   int4     2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image
#            (Phase 3, building block 10), INT4 W4A16 weights. The model
#            folder Qwen4-35B-A3B-W4A16-AutoRound-parity holds hard links to
#            the downloaded weights and JSON files and the tokenizer and
#            processor code of the NVFP4 checkpoint (byte-identical), so no
#            code from the download runs; it leaves out scripts/, vllm-patch/
#            and launch.sh. The parity reference runs with GPU_UTIL=0.95, the
#            value of the 2x2080Ti profiles of this model (all with 4,096-token
#            chunks), instead of the profile's 0.9685 (sized for 2 x T10
#            16 GiB in mode fast): at 0.9685 the reference runs out of device
#            memory on 2 x 2080 Ti in this mode at its first prefill of 3,000
#            to 4,063 tokens of ordinary text (kernel capture c6-int4, with
#            and without expandable segments; the memory profile reserves
#            0.4 GiB of activations). GPU_UTIL sets only the KV cache size.
#   simtp4   4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image, TP4 with
#            DCP2, simulated on two GPUs (Phase 4, building block 8): two
#            ranks per GPU, the TP group's collectives on the host
#            (sim_tp4/sitecustomize.py, loaded by run_sim_tp4.sh). Needs the
#            opt-in of allow_sim_tp4.sh in the fork copy, which also drops the
#            launcher's DFlash2 requirement for DCP2 (decision 2 (a)). Two
#            ranks share one GPU, so vLLM's memory profile counts the other
#            rank's memory as its own (first start: "Available KV cache
#            memory: -6.63 GiB"). The route therefore sets the KV cache to a
#            fixed 1,024 MiB per rank (--kv-cache-memory-bytes through
#            RUSTPORT_VLLM_EXTRA of the fork copy, which skips the profile and
#            the extensible KV cache) and MAX_MODEL_LEN=262144 instead of the
#            profile's 1,048,576, whose KV cache (3.4 GiB per rank) two ranks
#            per 22 GiB GPU cannot hold. GPU_UTIL=0.47 of a GPU per rank only
#            passes vLLM's start check. Not the reference's TP4 arithmetic
#            (the sums run in rank order), not a validated route.
#
# select_route <fork-copy> sets ROUTE, MODEL, SERVED, PROFILE, MAX_MODEL_LEN
# (the profile's, or the route's --set), PARITY_TP (the TP size) and PARITY_SETS (launcher --set
# arguments the parity reference adds for the route).
select_route() {
  local fork=$1
  ROUTE=${RUSTPORT_ROUTE:-fp8kv}
  MODEL=/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4
  PARITY_SETS=()
  PARITY_TP=2
  case $ROUTE in
    fp8kv) PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env ;;
    nvfp4kv)
      PROFILE=2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env
      grep -q RUSTPORT_ALLOW_NVFP4_KV_SAFE "$fork/launcher.sh" ||
        { echo "$fork lacks the NVFP4-KV opt-in (allow_nvfp4kv_safe.sh)" >&2; return 1; }
      export RUSTPORT_ALLOW_NVFP4_KV_SAFE=1
      ;;
    int4)
      MODEL=$BASE/models/Qwen4-35B-A3B-W4A16-AutoRound-parity
      PROFILE=2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image.env
      PARITY_SETS=(--set GPU_UTIL=0.95)
      ;;
    simtp4)
      PROFILE=4xT10/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env
      grep -q RUSTPORT_SIM_TP4 "$fork/launcher.sh" ||
        { echo "$fork lacks the simulated-TP4 opt-in (allow_sim_tp4.sh)" >&2; return 1; }
      export RUSTPORT_SIM_TP4=1
      PARITY_TP=4
      PARITY_SETS=(--set GPU_UTIL=0.47 --set MAX_MODEL_LEN=262144)
      export RUSTPORT_VLLM_EXTRA="--kv-cache-memory-bytes $((1024 * 1024 * 1024))"
      ;;
    *) echo "unknown route $ROUTE" >&2; return 1 ;;
  esac
  SERVED=$(basename "$MODEL")
  MAX_MODEL_LEN=$(sed -n 's/^MAX_MODEL_LEN=//p' "$fork/profiles/$PROFILE")
  [[ $MAX_MODEL_LEN =~ ^[0-9]+$ ]] || { echo "no MAX_MODEL_LEN in $PROFILE" >&2; return 1; }
  # A --set MAX_MODEL_LEN of the route replaces the profile's value.
  local i
  for ((i = 0; i + 1 < ${#PARITY_SETS[@]}; i++)); do
    if [[ ${PARITY_SETS[i]} == --set && ${PARITY_SETS[i + 1]} == MAX_MODEL_LEN=* ]]; then
      MAX_MODEL_LEN=${PARITY_SETS[i + 1]#MAX_MODEL_LEN=}
    fi
  done
}
