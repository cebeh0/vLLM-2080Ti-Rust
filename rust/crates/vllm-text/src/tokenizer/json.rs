// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Hugging Face's `tokenizer.json`, as far as the Muse Glimmer 1.5 checkpoint
//! uses it, and the names of the special tokens in `tokenizer_config.json`.
//!
//! The format can describe far more than this. Everything that would change
//! the ids is compared with what the port implements, and the file is refused
//! if it asks for something else.

use std::collections::HashMap;

use super::{byte_char, check_special_name, Files, Merges, Parts, TokenizerError};
use crate::pyjson::{self, Dict, Value};

/// The split pattern of Muse Glimmer 1.5: a change of case ends a word, a
/// contraction belongs to the word before it, digits come in threes.
///
/// The file has one alternative more, [`LAST_SPACE`], which the port does by
/// hand: the regex engine could not take a million blanks in a row.
const SPLIT: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    r"|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n/]*",
    r"|\s*[\r\n]+",
    r"|\s+",
);

/// Stands in front of the last alternative of [`SPLIT`].
const LAST_SPACE: &str = r"|\s+(?!\S)";

/// What the port does with a text, in the words of `tokenizer.json`. The
/// placeholders stand for the split pattern and the first token of a prompt.
const PIPELINE: &str = r#"{
    "truncation": null,
    "padding": null,
    "normalizer": null,
    "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": "SPLIT"}, "behavior": "Isolated", "invert": false},
        {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
    ]},
    "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}
}"#;

/// The settings of the model besides its tables.
const MODEL: &str = r#"{
    "type": "BPE",
    "dropout": null,
    "unk_token": null,
    "continuing_subword_prefix": null,
    "end_of_word_suffix": null,
    "fuse_unk": false,
    "byte_fallback": false,
    "ignore_merges": true
}"#;

pub(super) fn load(files: &Files) -> Result<Parts, TokenizerError> {
    let (path, text) = files.read("tokenizer.json")?;
    let file = File::parse(&text).map_err(|what| TokenizerError::Invalid(path, what))?;
    let (path, text) = files.read("tokenizer_config.json")?;
    file.finish(&text)
        .map_err(|what| TokenizerError::Invalid(path, what))
}

/// What `tokenizer.json` contributes.
struct File {
    tokens: Vec<Box<[u8]>>,
    pairs: HashMap<(u32, u32), (u32, u32)>,
    special: Vec<String>,
    /// The token the post-processor puts in front.
    first: String,
}

impl File {
    fn parse(text: &str) -> Result<Self, String> {
        let file = object(text)?;
        let (split, last) = SPLIT.split_at(SPLIT.len() - r"|\s+".len());
        let split = format!("{split}{LAST_SPACE}{last}").replace('\\', r"\\");
        let pipeline = PIPELINE.replace("SPLIT", &split);
        check_settings(&file, &pipeline)?;
        let Some(Value::Dict(model)) = file.get("model") else {
            return Err("no model".into());
        };
        check_settings(model, MODEL)?;

        let Some(Value::Dict(vocab)) = model.get("vocab") else {
            return Err("no vocabulary".into());
        };
        let bytes_of: HashMap<char, u8> = (0..=u8::MAX).map(|b| (byte_char(b), b)).collect();
        let mut tokens: Vec<Option<Box<[u8]>>> = vec![None; vocab.len()];
        let mut ids: HashMap<&str, u32> = HashMap::with_capacity(vocab.len());
        for (name, id) in vocab.iter() {
            let id = index(id).ok_or_else(|| format!("the id of token {name:?} is no number"))?;
            let bytes: Option<Box<[u8]>> =
                name.chars().map(|c| bytes_of.get(&c).copied()).collect();
            let bytes = bytes.ok_or_else(|| format!("token {name:?} does not stand for bytes"))?;
            match tokens.get_mut(id as usize) {
                Some(slot @ None) => *slot = Some(bytes),
                _ => return Err(format!("token {name:?}: id {id} is taken or leaves a gap")),
            }
            ids.insert(name, id);
        }

        let Some(Value::List(merges)) = model.get("merges") else {
            return Err("no merges".into());
        };
        let mut pairs = HashMap::with_capacity(merges.len());
        let mut joined = String::new();
        for (rank, merge) in (0..).zip(merges) {
            let pair = match merge {
                Value::List(pair) => match &pair[..] {
                    [Value::Str(left), Value::Str(right)] => Some((left, right)),
                    _ => None,
                },
                _ => None,
            };
            let (left, right) = pair.ok_or_else(|| format!("merge {rank} is not a pair"))?;
            joined.clear();
            joined.push_str(left);
            joined.push_str(right);
            let id = |name: &str| {
                let id = ids.get(name).copied();
                id.ok_or_else(|| format!("merge {rank}: {name:?} is not a token"))
            };
            // The last of two equal pairs counts, as in the reference.
            pairs.insert((id(left)?, id(right)?), (rank, id(&joined)?));
        }

        Ok(Self {
            special: added_tokens(&file, tokens.len())?,
            tokens: tokens.into_iter().flatten().collect(),
            pairs,
            first: first_token(&file)?,
        })
    }

    /// Adds what `tokenizer_config.json` says.
    fn finish(self, config: &str) -> Result<Parts, String> {
        let config = object(config)?;
        for key in ["split_special_tokens", "add_prefix_space"] {
            if config.get(key).is_some_and(Value::truthy) {
                return Err(format!("{key} is not supported"));
            }
        }
        let base = self.tokens.len() as u32;
        let id_of: HashMap<&str, u32> = (base..)
            .zip(&self.special)
            .map(|(id, name)| (name.as_str(), id))
            .collect();
        let id = |name: &str| {
            let id = id_of.get(name).copied();
            id.ok_or_else(|| format!("{name:?} is not a special token"))
        };
        let named = |key: &str| id(config.get_str(key).ok_or_else(|| format!("no {key}"))?);
        let bos_token_id = named("bos_token")?;
        if id(&self.first)? != bos_token_id {
            return Err(format!(
                "a prompt starts with {:?}, not with bos_token",
                self.first
            ));
        }
        let eos_token_id = named("eos_token")?;
        let pad_token_id = named("pad_token")?;

        // Hugging Face's order: the named tokens, then the model's others.
        let mut all_special_ids = vec![bos_token_id, eos_token_id, pad_token_id];
        let mut seen = vec![false; self.special.len()];
        for id in &all_special_ids {
            seen[(id - base) as usize] = true;
        }
        if let Some(Value::List(extra)) = config.get("extra_special_tokens") {
            for name in extra {
                let Value::Str(name) = name else {
                    return Err("a special token is not a string".into());
                };
                let id = id(name)?;
                if !std::mem::replace(&mut seen[(id - base) as usize], true) {
                    all_special_ids.push(id);
                }
            }
        }
        if seen.contains(&false) {
            return Err("extra_special_tokens does not name every special token".into());
        }
        Ok(Parts {
            added_ids: all_special_ids.clone(),
            all_special_ids,
            tokens: self.tokens,
            merges: Merges::Pairs(self.pairs),
            split: SPLIT,
            parts_last_space: true,
            bos_token_id: Some(bos_token_id),
            eos_token_id,
            pad_token_id,
            special: self.special,
        })
    }
}

fn object(text: &str) -> Result<Dict, String> {
    match pyjson::loads(text).map_err(|e| e.to_string())? {
        Value::Dict(dict) => Ok(dict),
        _ => Err("not a JSON object".into()),
    }
}

fn index(value: &Value) -> Option<u32> {
    match value {
        Value::Int(digits) => digits.parse().ok(),
        _ => None,
    }
}

/// Every setting of `want` must be in `file` as it is there.
fn check_settings(file: &Dict, want: &str) -> Result<(), String> {
    for (key, want) in object(want)?.iter() {
        let found = file.get(key).unwrap_or(&Value::None);
        if found != want {
            let found = found.dumps();
            return Err(format!("{key} is not supported as it is: {found}"));
        }
    }
    Ok(())
}

/// The names of the special tokens, which must follow the vocabulary.
fn added_tokens(file: &Dict, vocab: usize) -> Result<Vec<String>, String> {
    let Some(Value::List(added)) = file.get("added_tokens") else {
        return Err("no added_tokens".into());
    };
    let mut names = Vec::with_capacity(added.len());
    for (want, token) in (vocab as u32..).zip(added) {
        let Value::Dict(token) = token else {
            return Err("an added token is not an object".into());
        };
        let name = token
            .get_str("content")
            .ok_or("an added token has no content")?;
        if token.get("id").and_then(index) != Some(want) {
            return Err(format!("added token {name:?} does not have the id {want}"));
        }
        for flag in ["lstrip", "rstrip", "single_word", "normalized"] {
            if token.get(flag).is_some_and(Value::truthy) {
                return Err(format!("added token {name:?}: {flag} is not supported"));
            }
        }
        if !token.get("special").is_some_and(Value::truthy) {
            return Err(format!("added token {name:?} is not special"));
        }
        check_special_name(name)?;
        names.push(name.to_owned());
    }
    Ok(names)
}

/// The token in front of a prompt: `single` of the template must be that
/// token and the text.
fn first_token(file: &Dict) -> Result<String, String> {
    let template = match file.get("post_processor") {
        Some(Value::Dict(p)) if p.get_str("type") == Some("TemplateProcessing") => p.get("single"),
        _ => None,
    };
    let first = match template {
        Some(Value::List(parts)) => match &parts[..] {
            [Value::Dict(token), Value::Dict(text)] if text.contains_key("Sequence") => {
                match token.get("SpecialToken") {
                    Some(Value::Dict(token)) => token.get_str("id"),
                    _ => None,
                }
            }
            _ => None,
        },
        _ => None,
    };
    let first = first.ok_or("the post-processor is not \"first token, then the text\"")?;
    Ok(first.to_owned())
}
