// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The images of a request, after the reference's `vllm/multimodal/media` and
//! the image processor of the checkpoint (Phase 5, building block 12).
//!
//! The reference reads images with Pillow. Its pixels are the ones the model
//! sees, so [`image`] follows Pillow's readers and the libraries they use
//! step by step, also where a file is damaged. [`load`] gets the files, from
//! the request itself or over HTTP.

#![forbid(unsafe_code)]

mod http;
pub mod image;
pub mod load;
pub mod processor;
mod unpack;
mod url;
