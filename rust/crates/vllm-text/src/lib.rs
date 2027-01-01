// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text side of the server, after the reference's `vllm/tokenizers`,
//! `vllm/renderers`, the frontend part of `vllm/v1/engine` and the Python
//! files of the Qwen4 checkpoint: the BPE tokenizer with the checkpoint's
//! special tokens and the chat encoding that turns messages into token ids
//! (Phase 5, building block 7; for Muse Glimmer 1.5 Phase 8, building block 2); the way back from the engine's tokens to text with
//! stop strings, logprobs and usage (building block 8); and the parser that takes
//! an answer apart into reasoning, content and tool calls (building block 9).
//!
//! Pure CPU code without I/O except for loading the vocabulary. Values that
//! come from a request keep Python's semantics ([`pyjson`]), because the
//! reference prints them into the prompt with `json.dumps`.

#![forbid(unsafe_code)]

pub mod bad_words;
pub mod chat;
mod detokenizer;
mod error;
pub mod logprobs;
pub mod output;
pub mod params;
pub mod parser;
pub mod pydantic;
pub mod pyjson;
pub mod response;
pub mod tokenizer;

pub use chat::{
    ChatFormat, ChatOptions, ChatRenderer, Conversation, MediaItem, MediaLimits, Message, Modality,
    RenderedChat,
};
pub use error::ClientError;
pub use output::{EngineOutput, OutputParams, OutputProcessor, RequestOutput};
pub use params::TokenizeParams;
pub use tokenizer::{Tokenizer, TokenizerError};
