// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Checkpoint access for the Rust runtime: safetensors files, a name index
//! over a checkpoint directory, whole-tensor and narrowed reads (the
//! tensor-parallel shards of vLLM's weight loaders).
//!
//! The model-specific weight transformations (dtype casts, fusions, quantized
//! layouts) live with the model; this crate only moves bytes.

#![forbid(unsafe_code)]

pub mod checkpoint;
pub mod safetensors;

pub use checkpoint::{Checkpoint, HostTensor};
pub use safetensors::{parse_dtype, SafetensorsFile, TensorInfo};
