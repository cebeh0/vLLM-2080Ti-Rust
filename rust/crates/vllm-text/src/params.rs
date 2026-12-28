// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Length limits and truncation of prompts (`vllm/renderers/params.py`,
//! `TokenizeParams`), for text prompts and for prompts that are token ids.
//!
//! Left out are the options no route of this server sets: padding, lower
//! case and token offsets.

use std::ops::Range;

use crate::error::ClientError;
use crate::tokenizer::Tokenizer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationSide {
    Left,
    Right,
}

#[derive(Debug, Clone)]
pub struct TokenizeParams {
    max_total_tokens: Option<usize>,
    /// The most tokens a truncated prompt may keep: one less than the context
    /// if the request generates tokens, so that there is room for one.
    max_truncation_tokens: Option<usize>,
    /// `None`: no truncation. Negative: as many as `max_truncation_tokens`.
    truncate_prompt_tokens: Option<i64>,
    truncation_side: Option<TruncationSide>,
    add_special_tokens: bool,
}

/// What a request asks for.
#[derive(Debug, Clone, Default)]
pub struct TokenizeRequest {
    /// The context length; `None` checks nothing (`/tokenize`).
    pub max_total_tokens: Option<usize>,
    /// The output tokens asked for: `None` without a limit, 0 if the request
    /// generates nothing.
    pub max_output_tokens: Option<usize>,
    /// The parameter `max_output_tokens` came from, for the error.
    pub max_output_tokens_param: Option<&'static str>,
    pub truncate_prompt_tokens: Option<i64>,
    pub truncation_side: Option<TruncationSide>,
    /// Whether a text gets the token in front that every prompt starts with;
    /// `None`: yes. A chat template writes that token itself.
    pub add_special_tokens: Option<bool>,
}

impl TokenizeParams {
    pub fn new(request: TokenizeRequest) -> Result<Self, ClientError> {
        let TokenizeRequest {
            max_total_tokens,
            max_output_tokens,
            max_output_tokens_param,
            truncate_prompt_tokens,
            truncation_side,
            add_special_tokens,
        } = request;
        if let Some(total) = max_total_tokens {
            if let Some(output) = max_output_tokens.filter(|&output| output > total) {
                let param = max_output_tokens_param.unwrap_or("max_output_tokens");
                return Err(ClientError::of(
                    param,
                    format!(
                        "{param}={output} cannot be greater than max_model_len={total}. \
                         Please request fewer output tokens."
                    ),
                )
                .with_value(output));
            }
            if let Some(keep) = truncate_prompt_tokens.filter(|&keep| keep > total as i64) {
                return Err(ClientError::of(
                    "truncate_prompt_tokens",
                    format!(
                        "truncate_prompt_tokens={keep} cannot be greater than max_model_len \
                         = {total}. Please request a smaller truncation size."
                    ),
                )
                .with_value(keep));
            }
        }
        Ok(Self {
            max_total_tokens,
            max_truncation_tokens: max_total_tokens.map(|total| match max_output_tokens {
                Some(0) => total,
                _ => total.saturating_sub(1),
            }),
            truncate_prompt_tokens,
            truncation_side,
            add_special_tokens: add_special_tokens.unwrap_or(true),
        })
    }

    /// The number of tokens truncation keeps, if there is any.
    fn keep(&self) -> Option<usize> {
        match self.truncate_prompt_tokens? {
            keep if keep < 0 => self.max_truncation_tokens,
            keep => Some(keep as usize),
        }
    }

    /// The ids of a text prompt.
    pub fn encode(&self, tokenizer: &Tokenizer, text: &str) -> Result<Vec<u32>, ClientError> {
        let text = self.cut_text(tokenizer, text)?;
        let mut ids = Vec::with_capacity(text.len() / 4 + 1);
        ids.extend(tokenizer.bos_token_id().filter(|_| self.add_special_tokens));
        let first = ids.len();
        tokenizer.encode_into(text, true, &mut ids)?;
        // The reference has the tokenizer cut the ids already, from the left:
        // to the truncated length, or to one token more than the context so
        // that the check below still fails, with "at least" in its message.
        // The token a prompt starts with stays and counts.
        let explicit = self.truncation_side.is_some() && self.truncate_prompt_tokens.is_some();
        if !explicit {
            let limit = match self.truncate_prompt_tokens {
                Some(_) => self.keep(),
                None => self.max_total_tokens.map(|total| total + 1),
            };
            // A limit of 0 is none at all to Hugging Face.
            if let Some(limit) = limit.filter(|&limit| limit > 0 && limit < ids.len()) {
                ids.drain(first..ids.len() - limit + first);
            }
        }
        self.apply(ids)
    }

    /// `_truncation_slice`: what truncation leaves of `count` tokens; `None`
    /// if that is all of them.
    pub fn truncation(&self, count: usize) -> Option<Range<usize>> {
        let keep = self.keep().filter(|&keep| keep < count)?;
        Some(match self.truncation_side {
            Some(TruncationSide::Right) => 0..keep,
            Some(TruncationSide::Left) | None => count - keep..count,
        })
    }

    /// The number of tokens to keep as the request says it.
    pub fn truncate_prompt_tokens(&self) -> Option<i64> {
        self.truncate_prompt_tokens
    }

    /// Truncates and checks a prompt that is token ids already.
    pub fn apply<T>(&self, mut ids: Vec<T>) -> Result<Vec<T>, ClientError> {
        if let Some(kept) = self.truncation(ids.len()) {
            ids.truncate(kept.end);
            ids.drain(..kept.start);
        }
        let count = ids.len();
        match self.max_total_tokens {
            Some(total) if count > total => {
                let qualifier = if count == total + 1 { "at least " } else { "" };
                Err(ClientError::of(
                    "input_tokens",
                    format!(
                        "This model's maximum context length is {total} tokens. However, your \
                         prompt contains {qualifier}{count} input tokens, which exceeds this \
                         limit even without any output tokens. Please reduce the length of the \
                         input prompt."
                    ),
                )
                .with_value(count))
            }
            _ => Ok(ids),
        }
    }

    /// Refuses or cuts a text that has too many characters for the context,
    /// before any time goes into tokenizing it (`apply_pre_tokenization`).
    pub fn cut_text<'a>(
        &self,
        tokenizer: &Tokenizer,
        text: &'a str,
    ) -> Result<&'a str, ClientError> {
        let Some(total) = self.max_total_tokens else {
            return Ok(text);
        };
        let max_chars = total.saturating_mul(tokenizer.max_chars_per_token());
        // A character has at least one byte.
        if text.len() <= max_chars {
            return Ok(text);
        }
        let chars = text.chars().count();
        if chars <= max_chars {
            return Ok(text);
        }
        if self.truncate_prompt_tokens.is_none() {
            return Err(ClientError::of(
                "input_text",
                format!(
                    "This model's maximum context length is {total} tokens. However, your prompt \
                     contains {chars} characters (more than {max_chars} characters, which is the \
                     upper bound for {total} input tokens). Please reduce the length of the \
                     input prompt."
                ),
            )
            .with_value(chars));
        }
        let byte_at = |n: usize| text.char_indices().nth(n).map_or(text.len(), |(at, _)| at);
        Ok(match self.truncation_side {
            None => text,
            Some(TruncationSide::Right) => &text[..byte_at(max_chars)],
            // `text[-0:]` is the whole text.
            Some(TruncationSide::Left) if max_chars == 0 => text,
            Some(TruncationSide::Left) => &text[byte_at(chars - max_chars)..],
        })
    }
}
