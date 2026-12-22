// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The HTTP server of the route, after the reference's `vllm/entrypoints`:
//! the OpenAI routes with their request validation and streaming, `/tokenize`
//! and `/metrics` (Phase 5, Baustein 10).

pub mod body;
mod checks;
mod error;
mod json;
mod schema;
mod validate;

pub use error::ApiError;
