// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The routes the port has kernels for, by the values of their profiles.

use crate::checkpoint::{Family, FRACTIONAL_INT4};

/// The release of the reference whose launcher a route follows. They differ in
/// what they set without being told.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Release {
    V0_3_5Post8,
    V0_3_8,
}

/// A route of `rustport-server` and the values that lead to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Route {
    /// `--route` of the server.
    pub name: &'static str,
    pub family: Family,
    pub release: Release,
    /// The profile below `profiles/`, or below `rust/profiles/` if the
    /// reference has none.
    pub profile: &'static str,
    pub model_variant: &'static str,
    pub quantization: &'static str,
    pub kv_cache_dtype: &'static str,
    pub max_model_len: i64,
    pub max_batched_tokens: i64,
    pub max_num_seqs: usize,
    /// As the reference's launcher sets it: with NVFP4 KV off in v0.3.5-post8,
    /// on in v0.3.8, which brought the profiles for 2 x 22 GB.
    pub prefix_caching: bool,
    /// Where it was found not to start with drafts, for the guided start.
    pub limits: &'static str,
}

const FP8_KV_1X: Route = Route {
    name: "fp8kv1x",
    family: Family::Qwen4,
    release: Release::V0_3_5Post8,
    profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env",
    model_variant: "nvfp4",
    quantization: "modelopt_mixed",
    kv_cache_dtype: "fp8",
    max_model_len: 1_048_576,
    max_batched_tokens: 4096,
    max_num_seqs: 1,
    prefix_caching: true,
    limits: "",
};

const NVFP4_KV_1X: Route = Route {
    name: "nvfp4kv1x",
    release: Release::V0_3_8,
    profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-1x1M-text-image.env",
    kv_cache_dtype: "nvfp4",
    ..FP8_KV_1X
};

const MUSE: Route = Route {
    name: "muse",
    family: Family::Muse,
    release: Release::V0_3_8,
    profile: "muse15-30b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env",
    max_batched_tokens: 2048,
    ..FP8_KV_1X
};

pub const ROUTES: [Route; 10] = [
    FP8_KV_1X,
    Route {
        name: "fp8kv2x",
        profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-2x524K-text-image.env",
        max_model_len: 524_288,
        max_num_seqs: 2,
        limits: "on 2 x 2080 Ti only in safe and fast: else the KV cache is too small",
        ..FP8_KV_1X
    },
    Route {
        name: "fp8kv3x",
        profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-3x300K-text-image.env",
        max_model_len: 300_000,
        max_num_seqs: 3,
        ..FP8_KV_1X
    },
    Route {
        name: "fp8kv4x",
        profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-4x262K-text-image.env",
        max_model_len: 262_144,
        max_num_seqs: 4,
        limits: "not on 2 x 2080 Ti: the KV cache is too small",
        ..FP8_KV_1X
    },
    NVFP4_KV_1X,
    Route {
        name: "nvfp4kv2x",
        profile: "qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-nvfp4kv-2x524K-text-image.env",
        max_model_len: 524_288,
        max_num_seqs: 2,
        ..NVFP4_KV_1X
    },
    Route {
        name: "int4align",
        profile: "qwen4-35b-a3b/int4_w4a16/2x16G/tp2/dflash2-fp8kv-1x420K-text-image.env",
        model_variant: "w4a16",
        quantization: "compressed-tensors",
        max_model_len: 420_000,
        ..FP8_KV_1X
    },
    Route {
        name: "nvfp4kv",
        profile: "qwen4-35b-a3b/nvfp4_w4a16/2x16G/tp2/dflash2-nvfp4kv-1x208K-text-image.env",
        kv_cache_dtype: "nvfp4",
        max_model_len: 208_896,
        max_batched_tokens: 2048,
        prefix_caching: false,
        ..FP8_KV_1X
    },
    MUSE,
    Route {
        name: "museint4",
        profile: "muse15-30b/int4_w4a8/2x22G/tp2/dflash2-fp8kv-1x1M-text-image.env",
        model_variant: "int4",
        quantization: FRACTIONAL_INT4,
        ..MUSE
    },
];

/// The routes of a model, or all.
pub fn of(family: Option<Family>) -> impl Iterator<Item = &'static Route> {
    let is_it = move |route: &&Route| family.is_none() || family == Some(route.family);
    ROUTES.iter().filter(is_it)
}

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

    /// The reference's own scales are used for its FP8 KV cache. Not with the
    /// profile for 2 x T10, which stays as it was compared.
    pub fn has_kv_scales(&self) -> bool {
        self.takes_kv_scales() && self.quantization == "modelopt_mixed"
    }

    /// Scales for its FP8 KV cache can be given.
    pub fn takes_kv_scales(&self) -> bool {
        self.family == Family::Qwen4 && self.kv_cache_dtype == "fp8"
    }

    /// Its weights are Meta's INT4 ones, which have kernels of their own.
    pub fn has_fractional_int4(&self) -> bool {
        self.quantization == FRACTIONAL_INT4
    }

    pub fn has_nvfp4_kv(&self) -> bool {
        self.kv_cache_dtype == "nvfp4"
    }
}
