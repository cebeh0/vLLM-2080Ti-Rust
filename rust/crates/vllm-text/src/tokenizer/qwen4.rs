// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// The special-token table and the split pattern are derived from
// `tokenization_qwen4.py` of Qwen/Qwen4-35B-A3B, Apache-2.0,
// Copyright 2026 Alibaba Cloud (Qwen Team).

//! The tokenizer files of the Qwen4 checkpoint: `tiktoken.model` and
//! `tokenizer_config.json`. 276 special tokens follow the vocabulary.
//!
//! The reference wraps tiktoken into a slow Hugging Face tokenizer. Text
//! prompts go through Hugging Face's split at the added tokens, chat segments
//! straight to tiktoken; both give the same ids (golden `encode.jsonl`).

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;

use super::{check_special_name, Files, Merges, Parts, TokenizerError};
use crate::pyjson::{self, Value};

/// `Qwen4Tokenizer.pat_str`.
const SPLIT: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)",
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+",
    r"|\p{N}",
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*",
    r"|\s*[\r\n]+",
    r"|\s+(?!\S)",
    r"|\s+",
);

/// `Qwen4Tokenizer.num_reserved_special_tokens`.
const NUM_SPECIAL: usize = 276;

/// The only vocabulary size the reference's tokenizer accepts.
const VOCAB_SIZE: usize = 248_320;

pub(super) fn load(files: &Files) -> Result<Parts, TokenizerError> {
    let (path, text) = files.read("tiktoken.model")?;
    let tokens = base_tokens(&text).map_err(|what| TokenizerError::Invalid(path.clone(), what))?;
    if tokens.len() + NUM_SPECIAL != VOCAB_SIZE {
        let size = tokens.len() + NUM_SPECIAL;
        let what = format!("unexpected Qwen4 vocabulary size: {size}");
        return Err(TokenizerError::Invalid(path, what));
    }
    let (path, text) = files.read("tokenizer_config.json")?;
    let config = Config::parse(&text, tokens.len() as u32)
        .map_err(|what| TokenizerError::Invalid(path, what))?;
    Ok(Parts {
        tokens,
        merges: Merges::Ranks,
        split: SPLIT,
        // tiktoken uses the same regex engine; at its limit the reference
        // fails with the same message.
        parts_last_space: false,
        special: config.special,
        added_ids: config.added_ids,
        all_special_ids: config.all_special_ids,
        bos_token_id: None,
        eos_token_id: config.eos_token_id,
        pad_token_id: config.pad_token_id,
    })
}

/// `load_tiktoken_bpe`: one line per token, base64 and rank. The ranks must
/// count up from 0, and every byte must be a token.
fn base_tokens(text: &str) -> Result<Vec<Box<[u8]>>, String> {
    let mut tokens: Vec<Box<[u8]>> = Vec::with_capacity(VOCAB_SIZE);
    let mut bytes = [false; 256];
    for line in text.lines().filter(|line| !line.is_empty()) {
        let parsed = line.split_once(' ').and_then(|(token, rank)| {
            Some((
                BASE64.decode(token).ok()?,
                rank.trim().parse::<usize>().ok()?,
            ))
        });
        let (token, rank) = parsed.ok_or_else(|| format!("error parsing line {line:?}"))?;
        if rank != tokens.len() {
            return Err(format!("rank {rank} at position {}", tokens.len()));
        }
        if let [b] = token[..] {
            bytes[b as usize] = true;
        }
        tokens.push(token.into());
    }
    match bytes.iter().position(|seen| !seen) {
        Some(b) => Err(format!("no token for byte {b:#04x}")),
        None => Ok(tokens),
    }
}

/// What `tokenizer_config.json` contributes.
struct Config {
    /// Names of the special tokens, from the first id behind the vocabulary.
    special: Vec<String>,
    added_ids: Vec<u32>,
    all_special_ids: Vec<u32>,
    eos_token_id: u32,
    pad_token_id: u32,
}

impl Config {
    fn parse(text: &str, first_special: u32) -> Result<Self, String> {
        let Value::Dict(config) = pyjson::loads(text).map_err(|e| e.to_string())? else {
            return Err("not a JSON object".into());
        };
        let mut special: Vec<String> = (first_special..)
            .take(NUM_SPECIAL)
            .map(|id| format!("<|reserved_token_{id}|>"))
            .collect();
        let Some(Value::Dict(added)) = config.get("added_tokens_decoder") else {
            return Err("no added_tokens_decoder".into());
        };
        let mut added_ids = Vec::with_capacity(added.len());
        for (id, token) in added.iter() {
            let (slot, id) = id
                .parse::<u32>()
                .ok()
                .and_then(|id| {
                    let at = id.checked_sub(first_special)?;
                    Some((special.get_mut(at as usize)?, id))
                })
                .ok_or_else(|| format!("added token {id} is not a special token"))?;
            added_ids.push(id);
            let Value::Dict(token) = token else {
                return Err(format!("added token {id} is not an object"));
            };
            // Hugging Face would treat text next to such a token differently.
            for flag in ["lstrip", "rstrip", "single_word", "normalized"] {
                if token.get(flag).is_some_and(Value::truthy) {
                    return Err(format!("added token {id}: {flag} is not supported"));
                }
            }
            *slot = token
                .get_str("content")
                .ok_or_else(|| format!("added token {id} has no content"))?
                .to_owned();
        }
        special
            .iter()
            .try_for_each(|name| check_special_name(name))?;

        let id_of = |name: &str| {
            let at = special.iter().position(|s| s == name);
            at.map(|at| first_special + at as u32)
                .ok_or_else(|| format!("{name:?} is not a special token"))
        };
        let named = |key: &str| match config.get(key) {
            None | Some(Value::None) => Ok(None),
            Some(Value::Str(name)) => id_of(name).map(Some),
            Some(_) => Err(format!("{key} is not a string")),
        };
        if config
            .get("split_special_tokens")
            .is_some_and(Value::truthy)
        {
            return Err("split_special_tokens is not supported".into());
        }
        for key in ["bos_token", "unk_token"] {
            if named(key)?.is_some() {
                return Err(format!("{key} is not supported"));
            }
        }
        let eos_token_id = named("eos_token")?.ok_or("no eos_token")?;
        let pad_token_id = named("pad_token")?.ok_or("no pad_token")?;

        // Hugging Face's order: the named tokens, the model's extra ones,
        // the additional ones.
        let mut names = Vec::new();
        if let Some(Value::Dict(extra)) = config.get("extra_special_tokens") {
            names.extend(extra.iter().map(|(_, v)| v));
        }
        if let Some(Value::List(additional)) = config.get("additional_special_tokens") {
            names.extend(additional);
        }
        let mut all_special_ids = vec![eos_token_id, pad_token_id];
        for name in names {
            let Value::Str(name) = name else {
                return Err("a special token is not a string".into());
            };
            let id = id_of(name)?;
            if !all_special_ids.contains(&id) {
                all_special_ids.push(id);
            }
        }
        Ok(Self {
            special,
            added_ids,
            all_special_ids,
            eos_token_id,
            pad_token_id,
        })
    }
}
