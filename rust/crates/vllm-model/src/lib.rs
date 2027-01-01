// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text models of the routes on one tensor-parallel rank: configuration,
//! weights as the reference holds them after loading, and the forward; and
//! the DFlash2 draft model that proposes tokens for them ([`dflash`]).
//!
//! Qwen4-Exp (`vllm/models/qwen4_exp/nvidia` of the reference image) is here
//! at the top, Muse Glimmer in [`muse`]; [`family`] tells them apart.

#![forbid(unsafe_code)]

pub mod config;
pub mod cores;
pub mod dcp;
pub mod decoder;
pub mod dflash;
pub mod drafts;
pub mod embedding;
pub mod family;
pub mod gdn;
pub mod hc;
pub mod humming;
pub mod input_batch;
pub mod kernels;
pub mod kv_scales;
pub mod linear;
pub mod model;
pub mod moe;
pub mod muse;
pub mod ngram;
mod nvfp4;
pub mod ops;
pub mod own;
pub mod pages;
pub mod ple;
pub mod qsa;
pub mod qsa_prefill;
pub mod quant;
pub mod rope;
pub mod runtime;
pub mod sampler;
pub mod sequence_parallel;
pub mod step_buffer;
pub mod vision;
mod w4a8;
pub mod weights;

pub use config::{LayerType, RopeParameters, TextConfig};
pub use family::{ModelConfig, ModelFamily};
pub use kernels::NewKernels;
pub use kv_scales::KvScales;
pub use runtime::Runtime;
pub use vision::{VisionConfig, VisionTower, VisionWeights};
pub use weights::{ModelWeights, TpRank, WeightLoader};
