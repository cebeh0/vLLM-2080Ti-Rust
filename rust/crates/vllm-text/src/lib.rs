// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text side of the server, after the reference's `vllm/tokenizers`,
//! `vllm/renderers` and the Python files of the Qwen4 checkpoint
//! (Phase 5, Baustein 7): the BPE tokenizer with the checkpoint's special
//! tokens, and the chat encoding that turns messages into token ids.
//!
//! Pure CPU code without I/O except for loading the vocabulary. Values that
//! come from a request keep Python's semantics ([`pyjson`]), because the
//! reference prints them into the prompt with `json.dumps`.

pub mod chat;
mod error;
pub mod params;
pub mod pyjson;
pub mod tokenizer;

pub use chat::{ChatOptions, MediaItem, MediaLimits, Modality, Qwen4Renderer, RenderedChat};
pub use error::ClientError;
pub use params::TokenizeParams;
pub use tokenizer::{Tokenizer, TokenizerError};
