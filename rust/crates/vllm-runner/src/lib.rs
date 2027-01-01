// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The model runner of the parity routes: the KV cache, the inputs of each
//! step, generation with the sampler and the runner of the parity set.

#![forbid(unsafe_code)]

pub mod align;
pub mod blocks;
pub mod engine;
pub mod engine_parity;
pub mod graphs;
pub mod images;
pub mod kv_cache;
pub mod parity;
pub mod plan;
pub mod rank;
pub mod request;
pub mod route;
pub mod runner;
pub mod sample;
mod sampled;
pub mod score;
pub mod step_metadata;
pub mod stop;
pub mod target_model;
