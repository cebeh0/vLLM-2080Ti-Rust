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
#   fp8kv2x  2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image
#   fp8kv3x  2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image
#   fp8kv4x  2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image
#            (Phase 5) The profiles with two to four requests at a time. They
#            differ from fp8kv only in MAX_MODEL_LEN and MAX_NUM_SEQS. Their
#            parity reference keeps prefix caching as the launcher sets it:
#            on, with MAMBA_CACHE_MODE=align (decision 4 of PLAN-PHASE5.md).
#   fp8kv1x  the profile of fp8kv with prefix caching as the launcher sets it
#            (Phase 5, building block 11): what a server on this profile runs.
#            fp8kv itself stays without it, so its goldens stay reproducible.
#   int4align
#            int4 with prefix caching as the launcher sets it, likewise.
#   nvfp4kv1x  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image
#   nvfp4kv2x  qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image
#            The profiles with NVFP4 KV for 2 x 22 GB, which came with v0.3.8.
#            That release is their reference; its launcher turns prefix caching
#            on and allows the mode fast with DFlash2 only. RUSTPORT_REF_POST8=1
#            takes v0.3.5-post8 instead, from which the kernels of every Qwen4
#            route come: with a copy of the profile and prefix caching turned
#            on, which that release left off with NVFP4 KV. Nothing that computes
#            differs between the two for this model, but the launchers give the
#            scheduler another pace for long prompts (FINDINGS-NVFP4KV.md).
#   muse     muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image
#            (Phase 8), the port's own profile under rust/profiles, copied into
#            the fork copy. Its reference is the fork's v0.3.8 and not
#            v0.3.5-post8, and prefix caching stays as the launcher sets it: on.
#            The chat template writes today's date into the prompt, so the
#            clients fix it (RUSTPORT_CHAT_KWARGS, reference.py). The launcher
#            would parse Muse's tool calls as qwen3_xml, so the route names the
#            model's own parser. RUSTPORT_REF_ORDERED=1 takes the image of
#            ordered/ instead, a reference that repeats itself: Humming's
#            kernels in v0.3.8 add FP16 partial sums in no fixed order.
#
# Prefix caching: the routes of Phases 2 to 4 run their parity reference
# without it (--set DISABLE_PREFIX_CACHING=1, PARITY_PREFIX_SETS), so their
# goldens stay reproducible; the routes of Phase 5 leave it to the launcher.
#
# route_reference <base> sets FORK (the fork copy), IMAGE and DRAFT_MODEL of the
# route's reference.
#
# select_route <fork-copy> sets ROUTE, MODEL, SERVED, PROFILE, MAX_MODEL_LEN
# (the profile's, or the route's --set), MAX_NUM_SEQS (the profile's, 1 if it
# has none), PARITY_TP (the TP size), PARITY_SETS
# (launcher --set arguments the parity reference adds for the route) and
# PARITY_PREFIX_SETS (the --set that turns prefix caching off, or nothing).
route_reference() {
  case ${RUSTPORT_ROUTE:-fp8kv} in
    muse)
      FORK=$1/ref-fork-0.3.8
      IMAGE=vllm-2080ti:0.3.8-vllm0.34.0
      if [[ ${RUSTPORT_REF_ORDERED:-0} == 1 ]]; then
        IMAGE=vllm-2080ti-ordered:0.3.8-vllm0.34.0
        # The launcher's way to name another image.
        export VLLM_DOCKER_IMAGE=$IMAGE
      fi
      DRAFT_MODEL=/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-assistant
      ;;
    nvfp4kv1x | nvfp4kv2x)
      FORK=$1/ref-fork-0.3.8
      IMAGE=vllm-2080ti:0.3.8-vllm0.34.0
      if [[ ${RUSTPORT_REF_POST8:-0} == 1 ]]; then
        FORK=$1/ref-fork
        IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
      fi
      DRAFT_MODEL=/opt/ki-server/models/Qwen4-35B-A3B-Dflash2
      ;;
    *)
      FORK=$1/ref-fork
      IMAGE=vllm-2080ti:0.3.5-post8-vllm0.34.0
      DRAFT_MODEL=/opt/ki-server/models/Qwen4-35B-A3B-Dflash2
      ;;
  esac
}

select_route() {
  local fork=$1
  ROUTE=${RUSTPORT_ROUTE:-fp8kv}
  MODEL=/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4
  PARITY_SETS=()
  PARITY_PREFIX_SETS=(--set DISABLE_PREFIX_CACHING=1)
  PARITY_TP=2
  case $ROUTE in
    fp8kv) PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env ;;
    fp8kv1x | fp8kv2x | fp8kv3x | fp8kv4x)
      local size
      case $ROUTE in
        fp8kv1x) size=1x1M ;;
        fp8kv2x) size=2x524K ;;
        fp8kv3x) size=3x300K ;;
        fp8kv4x) size=4x262K ;;
      esac
      PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-$size-text-image.env
      PARITY_PREFIX_SETS=()
      ;;
    nvfp4kv)
      PROFILE=2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env
      grep -q RUSTPORT_ALLOW_NVFP4_KV_SAFE "$fork/launcher.sh" ||
        { echo "$fork lacks the NVFP4-KV opt-in (allow_nvfp4kv_safe.sh)" >&2; return 1; }
      export RUSTPORT_ALLOW_NVFP4_KV_SAFE=1
      ;;
    nvfp4kv1x | nvfp4kv2x)
      local size=1x1M dir=qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2
      [[ $ROUTE == nvfp4kv1x ]] || size=2x524K
      PROFILE=$dir/dflash2-nvfp4kv-$size-text-image.env
      PARITY_PREFIX_SETS=()
      if [[ ${RUSTPORT_REF_POST8:-0} == 1 ]]; then
        local own=$PROFILE
        PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/${own##*/}
        PARITY_SETS=(--set ENABLE_PREFIX_CACHING=1)
        install -D -m 0644 "$(dirname "${BASH_SOURCE[0]}")/../../profiles/$own" "$fork/profiles/$PROFILE" || return 1
      fi
      ;;
    int4 | int4align)
      [[ $ROUTE == int4 ]] || PARITY_PREFIX_SETS=()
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
    muse)
      MODEL=/opt/ki-server/models/Muse-Glimmer-1.5-30B-NVFP4-Uncensored
      PROFILE=muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env
      PARITY_PREFIX_SETS=()
      PARITY_SETS=(--set TOOL_CALL_PARSER=muse_glimmer)
      install -D -m 0644 "$(dirname "${BASH_SOURCE[0]}")/../profiles/$PROFILE" "$fork/profiles/$PROFILE" || return 1
      export RUSTPORT_CHAT_KWARGS='{"current_date": "2026-12-28"}'
      # http_answers.py: the model always thinks, at least a little.
      export RUSTPORT_QUIET_KWARGS='{"reasoning_effort": "low"}'
      ;;
    *) echo "unknown route $ROUTE" >&2; return 1 ;;
  esac
  SERVED=$(basename "$MODEL")
  MAX_MODEL_LEN=$(sed -n 's/^MAX_MODEL_LEN=//p' "$fork/profiles/$PROFILE")
  [[ $MAX_MODEL_LEN =~ ^[0-9]+$ ]] || { echo "no MAX_MODEL_LEN in $PROFILE" >&2; return 1; }
  MAX_NUM_SEQS=$(sed -n 's/^MAX_NUM_SEQS=//p' "$fork/profiles/$PROFILE")
  MAX_NUM_SEQS=${MAX_NUM_SEQS:-1}
  [[ $MAX_NUM_SEQS =~ ^[0-9]+$ ]] || { echo "bad MAX_NUM_SEQS in $PROFILE" >&2; return 1; }
  # A --set MAX_MODEL_LEN of the route replaces the profile's value.
  local i
  for ((i = 0; i + 1 < ${#PARITY_SETS[@]}; i++)); do
    if [[ ${PARITY_SETS[i]} == --set && ${PARITY_SETS[i + 1]} == MAX_MODEL_LEN=* ]]; then
      MAX_MODEL_LEN=${PARITY_SETS[i + 1]#MAX_MODEL_LEN=}
    fi
  done
}
