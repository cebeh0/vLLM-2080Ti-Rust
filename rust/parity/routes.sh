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
#
# select_route <fork-copy> sets ROUTE, MODEL, SERVED, PROFILE and
# MAX_MODEL_LEN (the profile's).
select_route() {
  local fork=$1
  ROUTE=${RUSTPORT_ROUTE:-fp8kv}
  MODEL=/opt/ki-server/models/Qwen4-35B-A3B-UNCENSORED-NVFP4
  case $ROUTE in
    fp8kv) PROFILE=2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env ;;
    nvfp4kv)
      PROFILE=2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env
      grep -q RUSTPORT_ALLOW_NVFP4_KV_SAFE "$fork/launcher.sh" ||
        { echo "$fork lacks the NVFP4-KV opt-in (allow_nvfp4kv_safe.sh)" >&2; return 1; }
      export RUSTPORT_ALLOW_NVFP4_KV_SAFE=1
      ;;
    *) echo "unknown route $ROUTE" >&2; return 1 ;;
  esac
  SERVED=$(basename "$MODEL")
  MAX_MODEL_LEN=$(sed -n 's/^MAX_MODEL_LEN=//p' "$fork/profiles/$PROFILE")
  [[ $MAX_MODEL_LEN =~ ^[0-9]+$ ]] || { echo "no MAX_MODEL_LEN in $PROFILE" >&2; return 1; }
}
