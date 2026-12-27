// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The routes the port has kernels for, by the values of their profiles.

/// A route of `rustport-server` and the values that lead to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    /// `--route` of the server.
    pub name: &'static str,
    /// The profile below `profiles/`.
    pub profile: &'static str,
    pub model_variant: &'static str,
    pub quantization: &'static str,
    pub kv_cache_dtype: &'static str,
    pub max_model_len: i64,
    pub max_batched_tokens: i64,
    pub max_num_seqs: usize,
    /// Where it was found not to start with drafts, for the guided start.
    pub limits: &'static str,
}

const FP8_KV_1X: Route = Route {
    name: "fp8kv1x",
    profile: "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-1x1M-text-image.env",
    model_variant: "nvfp4",
    quantization: "modelopt_mixed",
    kv_cache_dtype: "fp8",
    max_model_len: 1_048_576,
    max_batched_tokens: 4096,
    max_num_seqs: 1,
    limits: "",
};

pub const ROUTES: [Route; 6] = [
    FP8_KV_1X,
    Route {
        name: "fp8kv2x",
        profile: "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-2x524K-text-image.env",
        max_model_len: 524_288,
        max_num_seqs: 2,
        limits: "on 2 x 2080 Ti only in safe and fast: else the KV cache is too small",
        ..FP8_KV_1X
    },
    Route {
        name: "fp8kv3x",
        profile: "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-3x300K-text-image.env",
        max_model_len: 300_000,
        max_num_seqs: 3,
        ..FP8_KV_1X
    },
    Route {
        name: "fp8kv4x",
        profile: "2x2080Ti/qwen4-35b-a3b/nvfp4/dflash2-fp8kv-4x262K-text-image.env",
        max_model_len: 262_144,
        max_num_seqs: 4,
        limits: "not on 2 x 2080 Ti: the KV cache is too small",
        ..FP8_KV_1X
    },
    Route {
        name: "int4align",
        profile: "2xT10/qwen4-35b-a3b/int4/dflash2-fp8kv-1x420K-text-image.env",
        model_variant: "w4a16",
        quantization: "compressed-tensors",
        max_model_len: 420_000,
        ..FP8_KV_1X
    },
    Route {
        name: "nvfp4kv",
        profile: "2xT10/qwen4-35b-a3b/nvfp4/dflash2-nvfp4kv-1x208K-text-image.env",
        kv_cache_dtype: "nvfp4",
        max_model_len: 208_896,
        max_batched_tokens: 2048,
        ..FP8_KV_1X
    },
];

impl Route {
    /// The values a route is found by, with their settings' names.
    pub fn values(&self) -> [(&'static str, String); 6] {
        [
            ("QUANTIZATION", self.quantization.into()),
            ("MODEL_VARIANT", self.model_variant.into()),
            ("KV_CACHE_DTYPE", self.kv_cache_dtype.into()),
            ("MAX_MODEL_LEN", self.max_model_len.to_string()),
            ("MAX_BATCHED_TOKENS", self.max_batched_tokens.to_string()),
            ("MAX_NUM_SEQS", self.max_num_seqs.to_string()),
        ]
    }

    pub fn has_nvfp4_kv(&self) -> bool {
        self.kv_cache_dtype == "nvfp4"
    }
}
