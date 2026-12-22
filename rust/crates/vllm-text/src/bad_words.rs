// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `bad_words` as token sequences (`SamplingParams.update_from_tokenizer`,
//! `sampling_params.py`).

use crate::error::ClientError;
use crate::pyjson::{is_space, str_repr};
use crate::tokenizer::Tokenizer;

/// `VLLM_MAX_NUM_BAD_WORDS`.
const MAX_NUM_BAD_WORDS: usize = 128;

/// The check of `SamplingParams._verify_args`.
pub fn verify(words: &[String]) -> Result<(), ClientError> {
    if words.iter().any(String::is_empty) {
        return Err(ClientError::new(format!(
            "bad_words cannot contain an empty string. Got bad_words={}",
            list(words)
        )));
    }
    Ok(())
}

/// `words` as Python prints them.
fn list(words: &[String]) -> String {
    let words: Vec<String> = words.iter().map(|w| str_repr(w)).collect();
    format!("[{}]", words.join(", "))
}

/// The sequences that must not be generated: each word as it starts a text,
/// and as it follows a space where that gives as many tokens. `words` holds
/// none twice.
pub fn token_ids(tokenizer: &Tokenizer, words: &[String]) -> Result<Vec<Vec<u32>>, ClientError> {
    verify(words)?;
    let mut ids: Vec<Vec<u32>> = Vec::new();
    for word in words {
        let word = word.trim_start_matches(is_space);
        let first = tokenizer.encode(word, true)?;
        if first.is_empty() {
            return Err(ClientError::of(
                "bad_words",
                "bad_words entries must tokenize to at least one token.",
            )
            .with_value(list(words)));
        }
        let spaced = tokenizer.encode(&format!(" {word}"), true)?;
        // The reference also compares the first tokens, but only one of them
        // starts with a space.
        let keep_spaced = spaced.len() == first.len();
        ids.push(first);
        if keep_spaced {
            ids.push(spaced);
        }
        if ids.len() > MAX_NUM_BAD_WORDS {
            let num = MAX_NUM_BAD_WORDS + 1;
            return Err(ClientError::of(
                "bad_words",
                format!(
                    "Too many bad words after tokenization: {num}. \
                     The max number is {MAX_NUM_BAD_WORDS}."
                ),
            )
            .with_value(list(words)));
        }
    }
    Ok(ids)
}
