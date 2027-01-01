// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The HTTP server of the route, after the reference's `vllm/entrypoints`:
//! the OpenAI routes with their request validation and streaming, `/tokenize`
//! and `/metrics` (Phase 5, building block 10). The status page at
//! `/dashboard` is an addition of the port.

#![forbid(unsafe_code)]

mod app;
pub mod args;
pub mod body;
mod chat;
mod checks;
mod completion;
mod dashboard;
mod error;
mod frontend;
mod json;
mod media;
mod metrics;
pub mod run;
mod sampling;
mod schema;
mod service;
mod tokenize;
mod validate;

pub use app::{handle, serve, VERSION};
pub use dashboard::DashboardConfig;
pub use error::ApiError;
pub use frontend::Frontend;
pub use media::{image_processor, MediaConfig};
pub use service::{ServerConfig, Service};
