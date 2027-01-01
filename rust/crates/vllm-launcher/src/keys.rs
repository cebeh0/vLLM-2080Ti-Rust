// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The settings of the reference's launcher and what becomes of them.

/// What the port does with a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    /// It has the effect it has in the reference.
    Used,
    /// The port behaves like this anyway; another value is refused.
    Only(&'static str, &'static str),
    /// The port has no counterpart, whatever the value.
    Refused(&'static str),
    /// Handed to the server, which reads the variable.
    Passed,
}

#[derive(Debug, Clone, Copy)]
pub struct Key {
    pub name: &'static str,
    pub rule: Rule,
    /// Also an option of its own (`GPU_UTIL` as `--gpu-util`), not only with
    /// `--set`: `ROUTE_PROFILE_KEYS` and `NON_INTERACTIVE_CONFIG_KEYS`.
    pub option: bool,
    /// The option without a value means 1: `NON_INTERACTIVE_BOOLEAN_KEYS`.
    pub switch: bool,
    /// A profile may set it: `profile_key_is_allowed`.
    pub profile: bool,
}

const fn key(name: &'static str, rule: Rule) -> Key {
    Key {
        name,
        rule,
        option: false,
        switch: false,
        profile: false,
    }
}

impl Key {
    const fn option(self) -> Self {
        Self {
            option: true,
            ..self
        }
    }

    const fn switch(self) -> Self {
        Self {
            switch: true,
            ..self
        }
    }

    const fn profile(self) -> Self {
        Self {
            option: true,
            profile: true,
            ..self
        }
    }

    /// The option's name, `--gpu-util` for `GPU_UTIL`.
    pub fn flag(&self) -> String {
        format!("--{}", self.name.to_lowercase().replace('_', "-"))
    }
}

use Rule::{Only, Passed, Refused, Used};

const MODEL: &str = "the port has no counterpart to this model";
const LOOP: &str = "the port does not have Looped Qwen4";
const DISK: &str = "the port has no disk KV cache";
const TEMPLATE: &str = "the port has the checkpoint's own chat format only";
const DRAFT: &str = "the port has one way to draft, the launcher's for DFlash2";
const NCCL: &str = "the port picks the way between the cards itself";
const JSON: &str = "the port has no such configuration";
const SWITCHES: &str = "the port has no such switch";
const MODE: &str = "the mode decides this";

pub const KEYS: &[Key] = &[
    // The profile's.
    key("MODE", Used).profile(),
    // `RUNTIME_POLICY_FIELDS` of v0.3.9, which the modes stand for.
    key(
        "SAFETY_DIAGNOSTICS",
        Only("0", "it needs an FP16 KV cache, which the port does not have; GRAPH_POLICY=eager or MODE=safe runs without graphs"),
    )
    .switch()
    .profile(),
    key("GRAPH_POLICY", Used).profile(),
    key("QWEN4_SM75_TUNING", Used).profile(),
    key("QWEN4_HC_SP", Used).profile(),
    // Two more fields of v0.3.10.
    key("QWEN4_SM75_DEFAULT_KV_SCALES", Used).switch().profile(),
    key(
        "QWEN4_QSA_INDEXER_DECODE_WMMA",
        Only("0", "the port does not have this kernel, which the reference has as an option"),
    )
    .switch()
    .profile(),
    key("LIVE_METRICS", Used).switch().profile(),
    key("MODEL_FAMILY", Used).profile(),
    key("MODEL_VARIANT", Used).profile(),
    key("QUANTIZATION", Used).profile(),
    key("KV_CACHE_DTYPE", Used).profile(),
    key("KV_CACHE_MIB", Refused("GPU_UTIL sets the KV cache")).profile(),
    key(
        "VLLM_KV_CACHE_LAYOUT",
        Only("BLNHC", "the KV pages have this layout"),
    )
    .profile(),
    key(
        "DECODE_CONTEXT_PARALLEL_SIZE",
        Refused("routes on four cards are not in the port"),
    )
    .profile(),
    key(
        "ENABLE_YARN",
        Only("0", "the port does not stretch the context"),
    )
    .switch()
    .profile(),
    key("MAX_MODEL_LEN", Used).profile(),
    key("GPU_UTIL", Used).profile(),
    key("MAX_BATCHED_TOKENS", Used).profile(),
    key("MAX_NUM_SEQS", Used).profile(),
    key("LONG_PREFILL_TOKEN_THRESHOLD", Used).profile(),
    key(
        "NO_ASYNC_SCHEDULING",
        Only("0", "the port schedules as the asynchronous way does"),
    )
    .switch()
    .profile(),
    key("SPECULATIVE_METHOD", Used).profile(),
    key("QWEN4_LOOP", Only("0", LOOP)).profile(),
    key(
        "QWEN4_MOE_TOP_K",
        Refused("the port routes as the checkpoint says"),
    )
    .profile(),
    key(
        "QWEN4_MOE_NORM_CALIBRATION",
        Refused("the port routes as the checkpoint says"),
    )
    .profile(),
    // In a profile since v0.3.8.
    key("SPECULATIVE_MODEL", Used).profile(),
    key("SPECULATIVE_TOKENS", Used).profile(),
    key("SPECULATIVE_DRAFT_SAMPLE_METHOD", Used).profile(),
    key("MESSAGE_TYPE", Used).profile(),
    key("MM_PROCESSOR_KWARGS", Used).profile(),
    // The launch's.
    key("MODEL_DIR", Used).option(),
    key("SERVED_NAME", Used).option(),
    key("PER_REQUEST_SPEC_DECODE_METRICS", Used).option(),
    key("PREFILL_SCHEDULE_INTERVAL", Used).option(),
    key("PROFILE_DIR", Used).option(),
    key("PROFILE", Used).option(),
    key("PROFILE_FILE", Used).option(),
    key("PLE_PLACEMENT", Used).option(),
    key("PORT", Used).option(),
    key("SERVICE_SCOPE", Used).option(),
    key("API_ALLOWED_ORIGINS", Used).option(),
    key("GPU_DEVICES", Used).option(),
    key("TP_SIZE", Used).option(),
    key("PP_SIZE", Only("1", "the port has no pipeline parallelism")).option(),
    key("REASONING_PARSER", Used).option(),
    key("DEFAULT_CHAT_TEMPLATE_KWARGS", Used).option(),
    key(
        "REASONING_MODE",
        Refused("use DEFAULT_CHAT_TEMPLATE_KWARGS"),
    )
    .option(),
    key(
        "REASONING_BUDGET",
        Refused("set thinking_token_budget per request (Qwen4 only)"),
    )
    .option(),
    key("ENABLE_AUTO_TOOL_CHOICE", Used).switch().option(),
    key("TOOL_CALL_PARSER", Used).option(),
    key(
        "TOOL_PARSER_PLUGIN",
        Refused("the port has no parser plugins"),
    )
    .option(),
    key("VLLM_ENFORCE_STRICT_TOOL_CALLING", Passed)
        .switch()
        .option(),
    key("ENABLE_PREFIX_CACHING", Used).switch().option(),
    key("DISABLE_PREFIX_CACHING", Used).switch().option(),
    key("MAMBA_CACHE_MODE", Used).option(),
    key("ENABLE_PROMPT_TOKENS_DETAILS", Used).switch().option(),
    key("ENFORCE_EAGER", Used).switch().option(),
    key("DISABLE_LOG_STATS", Used).switch().option(),
    // Not in the reference.
    key("DASHBOARD", Used).switch().option(),
    key("NEW_KERNELS", Used).option(),
    key("FP16_SUMS", Used).switch().option(),
    key("CUSTOM_ALL_REDUCE_MODE", Only("auto", NCCL)).option(),
    key("MM_IMAGE_LIMIT", Used).option(),
    key("MM_LIMIT_JSON", Used).option(),
    key("LOG_DIR", Used).option(),
    key("START_TIMEOUT", Used).option(),
    key("CUDA_VISIBLE_DEVICES", Used).option(),
    key(
        "CUDA_DEVICE_ORDER",
        Only("PCI_BUS_ID", "GPU_DEVICES counts as nvidia-smi does"),
    )
    .option(),
    key("RUNTIME_ROOT", Refused("the port has no caches on disk")).option(),
    key("STATE_FILE", Refused("the port keeps no state of a menu")).option(),
    key("CHAT_TEMPLATE_FILE", Refused(TEMPLATE)).option(),
    key("CHAT_TEMPLATE_PRESET", Refused(TEMPLATE)).option(),
    key("TEMPLATE_DIR", Refused(TEMPLATE)).option(),
    key("KV_DISK_CACHE_DIR", Refused(DISK)).option(),
    key("KV_DISK_CPU_BYTES", Refused(DISK)).option(),
    key("QWEN4_LOOP_ADAPTER", Refused(LOOP)).option(),
    key("GGUF_FILE", Refused(MODEL)).option(),
    key("GGUF_MM_PROJ", Refused(MODEL)).option(),
    key("GGUF_QSA_CPU_GIB", Refused(MODEL)).option(),
    key("GGUF_QSA_GPU_MIB", Refused(MODEL)).option(),
    key("GGUF_EXPERT_CPU_GIB", Refused(MODEL)).option(),
    key("GGUF_EXPERT_CACHE_SLOTS", Refused(MODEL)).option(),
    // What launcher.sh reads beside them, from --set or the environment.
    key("NON_INTERACTIVE", Used),
    key("PRINT_CONFIG", Used),
    key("DRY_RUN", Used),
    key("SKIP_STARTUP_SMOKE", Used),
    key("LOG_TAIL_LINES", Used),
    key("SKIP_MM_PROFILING", Used).switch(),
    key(
        "LANGUAGE_MODEL_ONLY",
        Only("0", "the routes have the vision tower"),
    )
    .switch(),
    key("DISABLE_HYBRID_KV_CACHE_MANAGER", Only("0", SWITCHES)).switch(),
    key("DISABLE_CUSTOM_ALL_REDUCE", Only("0", NCCL)).switch(),
    key(
        "SPECULATIVE_CONFIG",
        Refused("use SPECULATIVE_MODEL and the profile"),
    ),
    key("SPECULATIVE_ATTENTION_BACKEND", Only("TRITON_ATTN", DRAFT)),
    key("SPECULATIVE_KV_CACHE_DTYPE", Only("float16", DRAFT)),
    key(
        "SPECULATIVE_DRAFT_TP_SIZE",
        Only("2", "the draft model runs on both cards"),
    ),
    key("SPECULATIVE_MAX_MODEL_LEN", Refused(DRAFT)),
    key("SPECULATIVE_DISABLE_PADDED_DRAFTER_BATCH", Only("0", DRAFT)).switch(),
    key("SPECULATIVE_USE_LOCAL_ARGMAX_REDUCTION", Only("0", DRAFT)).switch(),
    key("MTP_K", Only("0", DRAFT)),
    key(
        "GENERATION_CONFIG",
        Only("auto", "the defaults come from the checkpoint"),
    ),
    key("ATTENTION_BACKEND", Refused(JSON)),
    key("ADDITIONAL_CONFIG_JSON", Refused(JSON)),
    key("COMPILATION_CONFIG_JSON", Refused(MODE)),
    key("HF_OVERRIDES_JSON", Refused(JSON)),
    key("DEEPSEEK_MARLIN", Refused(MODEL)),
    key(
        "VLLM_RUNTIME_BACKEND",
        Only("docker", "the server runs in a container"),
    ),
    // Variables tools/docker_runtime.sh sets by route and mode.
    key("NCCL_P2P_DISABLE", Only("0", NCCL)),
    key("NCCL_P2P_LEVEL", Refused(NCCL)),
    key("VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC", Only("1", NCCL)),
    key(
        "VLLM_SM75_PREFER_HUMMING",
        Only("1", "the routes have Humming kernels"),
    ),
    key(
        "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB",
        Only("32", "the kernels are built for it"),
    ),
    key("VLLM_SM75_QSA_INDEXER_CUBLAS", Refused(MODE)),
    key(
        "VLLM_SM75_QSA_INDEXER_DECODE_WMMA",
        Only("0", "the port does not have this kernel, which the reference has as an option"),
    )
    .switch(),
    key(
        "VLLM_SM75_KV_CALIBRATE_OUT",
        Refused("the port reads scales, it does not make them: the reference does"),
    ),
    key("VLLM_SM75_QSA_ATTN_CUDA", Refused(MODE)),
    key("VLLM_QWEN4_SM75_TUNING", Refused(MODE)),
    key(
        "VLLM_QWEN4_NVFP4_KV",
        Refused("KV_CACHE_DTYPE decides this"),
    ),
    key(
        "VLLM_QWEN_AUDIT_COMPACT_KV",
        Refused("KV_CACHE_DTYPE decides this"),
    ),
    key(
        "VLLM_USE_FLASHINFER_SAMPLER",
        Refused("KV_CACHE_DTYPE decides this"),
    ),
    key("VLLM_DISABLE_TILELANG", Refused(SWITCHES)),
    key(
        "VLLM_COMPILE_PREWARM",
        Refused("the kernels are built beforehand"),
    ),
    key(
        "VLLM_ALLOW_LONG_MAX_MODEL_LEN",
        Only("0", "the port does not stretch the context"),
    )
    .switch(),
    key("VLLM_TURBOQUANT_SPEC_DECODE_CHUNK_SIZE", Refused(MODEL)).switch(),
    key("VLLM_INT8KV_FA_CASCADE_DEQUANT", Only("0", SWITCHES)).switch(),
    key("VLLM_INT8KV_FA_CONTINUATION_DEQUANT", Only("0", SWITCHES)).switch(),
    key("VLLM_INT8KV_FA_PREFILL", Only("0", SWITCHES)).switch(),
    // Read by the server.
    key("VLLM_API_KEY", Passed),
    key("VLLM_QWEN4_SM75_GDN_WARPS", Passed),
    key("VLLM_SM75_KV_SCALE_FILE", Passed),
    key("VLLM_SM75_KV_SCALE_EXPECT_LAYERS", Passed),
    key("VLLM_IMAGE_FETCH_TIMEOUT", Passed),
    key("VLLM_MEDIA_FETCH_MAX_RETRIES", Passed),
    key("VLLM_MEDIA_URL_ALLOW_REDIRECTS", Passed),
    key("VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB", Passed),
    key("VLLM_MAX_MEDIA_REQUEST_DOWNLOAD_SIZE_MB", Passed),
    key("VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", Passed),
    key("VLLM_MAX_IMAGE_PIXELS", Passed),
    key("VLLM_MEDIA_LOADING_THREAD_COUNT", Passed),
    key("NCCL_DEBUG", Passed),
    key("NCCL_DEBUG_SUBSYS", Passed),
    key("PYTORCH_ALLOC_CONF", Passed),
    key("PYTORCH_CUDA_ALLOC_CONF", Passed),
];

pub fn find(name: &str) -> Option<&'static Key> {
    KEYS.iter().find(|key| key.name == name)
}

/// Settings the reference's mode `safe` drops (`apply_safety_diagnostics`).
pub fn dropped_by_safe(name: &str) -> bool {
    name.starts_with("VLLM_SM75_KV_SCALE_")
}

/// The key of an option, `GPU_UTIL` for `--gpu-util`.
pub fn of_flag(flag: &str) -> Option<&'static Key> {
    KEYS.iter().find(|key| key.option && key.flag() == flag)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_key_is_there_twice() {
        for (at, key) in KEYS.iter().enumerate() {
            assert!(
                KEYS[at + 1..].iter().all(|other| other.name != key.name),
                "{}",
                key.name
            );
        }
    }

    #[test]
    fn flags() {
        assert_eq!(of_flag("--gpu-util").unwrap().name, "GPU_UTIL");
        assert!(of_flag("--GPU-UTIL").is_none());
        // Known, but with --set only, as in the reference.
        assert!(of_flag("--mtp-k").is_none());
        assert_eq!(KEYS.iter().filter(|key| key.profile).count(), 31);
    }
}
