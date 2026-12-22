// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// The special-token table and the split pattern are derived from
// `tokenization_qwen4.py` of Qwen/Qwen4-35B-A3B, Apache-2.0,
// Copyright 2026 Alibaba Cloud (Qwen Team).

//! The tokenizer of the Qwen4 checkpoint: byte-pair encoding over
//! `tiktoken.model`, split by a regular expression first, plus 276 special
//! tokens behind the vocabulary.
//!
//! The reference wraps tiktoken into a slow Hugging Face tokenizer. Text
//! prompts go through Hugging Face's split at the added tokens, chat segments
//! straight to tiktoken; both give the same ids (golden `encode.jsonl`), so
//! there is one [`Tokenizer::encode`] here.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use fancy_regex::Regex;

use crate::error::ClientError;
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

/// Why the tokenizer files could not be loaded.
#[derive(Debug)]
pub enum TokenizerError {
    Read(PathBuf, std::io::Error),
    Invalid(PathBuf, String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read(path, e) => write!(f, "{}: {e}", path.display()),
            Self::Invalid(path, what) => write!(f, "{}: {what}", path.display()),
        }
    }
}

impl std::error::Error for TokenizerError {}

pub struct Tokenizer {
    /// The bytes of every token, special tokens included.
    tokens: Vec<Box<[u8]>>,
    /// Rank, which is the id, of every base token.
    ranks: HashMap<Box<[u8]>, u32>,
    special: HashMap<String, u32>,
    longest_special: usize,
    added_ids: Vec<u32>,
    all_special_ids: Vec<u32>,
    eos_token_id: u32,
    pad_token_id: u32,
    max_chars_per_token: usize,
    split: Regex,
}

impl fmt::Debug for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tokenizer")
            .field("vocab_size", &self.tokens.len())
            .field("eos_token_id", &self.eos_token_id)
            .field("pad_token_id", &self.pad_token_id)
            .finish_non_exhaustive()
    }
}

impl Tokenizer {
    /// Loads `tiktoken.model` and `tokenizer_config.json` of a checkpoint.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let read = |name: &str| {
            let path = dir.join(name);
            match std::fs::read_to_string(&path) {
                Ok(text) => Ok((path, text)),
                Err(e) => Err(TokenizerError::Read(path, e)),
            }
        };
        let (path, text) = read("tiktoken.model")?;
        let mut tokens =
            base_tokens(&text).map_err(|what| TokenizerError::Invalid(path.clone(), what))?;
        if tokens.len() + NUM_SPECIAL != VOCAB_SIZE {
            let size = tokens.len() + NUM_SPECIAL;
            let what = format!("unexpected Qwen4 vocabulary size: {size}");
            return Err(TokenizerError::Invalid(path, what));
        }
        let ranks = (0..)
            .zip(&tokens)
            .map(|(id, token)| (token.clone(), id))
            .collect::<HashMap<_, _>>();
        if ranks.len() != tokens.len() {
            return Err(TokenizerError::Invalid(path, "a token occurs twice".into()));
        }

        let (path, text) = read("tokenizer_config.json")?;
        let config = Config::parse(&text, tokens.len() as u32)
            .map_err(|what| TokenizerError::Invalid(path, what))?;
        tokens.extend(config.special.iter().map(|s| s.as_bytes().into()));
        Ok(Self {
            max_chars_per_token: tokens.iter().map(|t| t.len()).max().unwrap_or(0),
            longest_special: config.special.iter().map(String::len).max().unwrap_or(0),
            special: (ranks.len() as u32..)
                .zip(config.special)
                .map(|(id, name)| (name, id))
                .collect(),
            tokens,
            ranks,
            added_ids: config.added_ids,
            all_special_ids: config.all_special_ids,
            eos_token_id: config.eos_token_id,
            pad_token_id: config.pad_token_id,
            split: Regex::new(SPLIT).expect("the split pattern is valid"),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> u32 {
        self.pad_token_id
    }

    /// The tokens `skip_special_tokens` leaves out (`all_special_ids`), in
    /// the reference's order. Not every special token is one of them.
    pub fn all_special_ids(&self) -> &[u32] {
        &self.all_special_ids
    }

    /// Whether the checkpoint names the token (`added_tokens_decoder`). The
    /// reserved special tokens are none of these.
    pub fn is_added(&self, id: u32) -> bool {
        self.added_ids.contains(&id)
    }

    /// The most characters one token can stand for.
    pub fn max_chars_per_token(&self) -> usize {
        self.max_chars_per_token
    }

    /// The id of a special token.
    pub fn special_id(&self, name: &str) -> Option<u32> {
        self.special.get(name).copied()
    }

    /// The bytes of a token; `None` for an id outside the vocabulary.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize).map(|t| &**t)
    }

    /// The token as Hugging Face shows it (`convert_ids_to_tokens`): every
    /// byte as one printable character, GPT-2's way.
    pub fn token_str(&self, id: u32) -> Option<String> {
        Some(
            self.token_bytes(id)?
                .iter()
                .map(|&b| byte_char(b))
                .collect(),
        )
    }

    /// `Encoding.decode`: the text of the ids, with U+FFFD for bytes that are
    /// not UTF-8. `Err` holds the first id outside the vocabulary.
    pub fn decode(&self, ids: &[u32]) -> Result<String, u32> {
        let mut bytes = Vec::with_capacity(4 * ids.len());
        for &id in ids {
            bytes.extend_from_slice(self.token_bytes(id).ok_or(id)?);
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// The ids of `text`. With `allow_special` the names of special tokens
    /// become those tokens; without it they are ordinary text.
    pub fn encode(&self, text: &str, allow_special: bool) -> Result<Vec<u32>, ClientError> {
        let mut ids = Vec::with_capacity(text.len() / 4);
        self.encode_into(text, allow_special, &mut ids)?;
        Ok(ids)
    }

    /// [`Self::encode`], appending to `ids`.
    pub fn encode_into(
        &self,
        text: &str,
        allow_special: bool,
        ids: &mut Vec<u32>,
    ) -> Result<(), ClientError> {
        let mut rest = text;
        if allow_special {
            while let Some((start, end, id)) = self.find_special(rest) {
                self.encode_ordinary(&rest[..start], ids)?;
                ids.push(id);
                rest = &rest[end..];
            }
        }
        self.encode_ordinary(rest, ids)
    }

    /// The first special token in `text`: start, end and id. Every special
    /// token runs from a `<` to the next `>` ([`Config::parse`] checks it).
    fn find_special(&self, text: &str) -> Option<(usize, usize, u32)> {
        for (start, _) in text.match_indices('<') {
            let window = &text.as_bytes()[start..text.len().min(start + self.longest_special)];
            if let Some(len) = window.iter().position(|&b| b == b'>') {
                let end = start + len + 1;
                if let Some(&id) = self.special.get(&text[start..end]) {
                    return Some((start, end, id));
                }
            }
        }
        None
    }

    fn encode_ordinary(&self, text: &str, ids: &mut Vec<u32>) -> Result<(), ClientError> {
        for piece in self.split.find_iter(text) {
            // The pattern matches any character, so only the engine's
            // backtracking limit can fail (about a million white space
            // characters in a row); the reference answers with this message.
            let piece = piece
                .map_err(|e| ClientError::new(format!("Regex error while tokenizing: {e}")))?
                .as_str()
                .as_bytes();
            match self.ranks.get(piece) {
                Some(&id) => ids.push(id),
                None => self.merge(piece, ids),
            }
        }
        Ok(())
    }

    /// Byte-pair encoding: joins the neighbours whose union has the lowest
    /// rank, the leftmost first, until no union is a token.
    fn merge(&self, piece: &[u8], ids: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;
        // `next[i]` is the end of the part that starts at byte `i`, and the
        // start of the part after it; `prev[i]` the start of the part before.
        let mut next: Vec<usize> = (1..=piece.len()).collect();
        let mut prev: Vec<usize> = (0..piece.len()).map(|i| i.wrapping_sub(1)).collect();
        // Rank of the part at `i` joined with the next one; entries of the
        // heap that no longer agree with it are outdated.
        let mut joined: Vec<Option<u32>> = vec![None; piece.len()];
        let mut heap = BinaryHeap::with_capacity(piece.len());
        let rank_at = |next: &[usize], i: usize| -> Option<u32> {
            let end = *next.get(next[i])?;
            if end - i > self.max_chars_per_token {
                return None;
            }
            self.ranks.get(&piece[i..end]).copied()
        };
        for (i, slot) in joined.iter_mut().enumerate() {
            *slot = rank_at(&next, i);
            if let Some(rank) = *slot {
                heap.push(Reverse((rank, i)));
            }
        }
        while let Some(Reverse((rank, i))) = heap.pop() {
            if joined[i] != Some(rank) {
                continue;
            }
            let gone = next[i];
            next[i] = next[gone];
            joined[gone] = None;
            if let Some(p) = prev.get_mut(next[i]) {
                *p = i;
            }
            for at in [i, prev[i]] {
                if at != NONE {
                    joined[at] = rank_at(&next, at);
                    if let Some(rank) = joined[at] {
                        heap.push(Reverse((rank, at)));
                    }
                }
            }
        }
        let mut start = 0;
        while start < piece.len() {
            ids.push(self.ranks[&piece[start..next[start]]]);
            start = next[start];
        }
    }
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
        for name in &special {
            let inner = name.strip_prefix('<').and_then(|n| n.strip_suffix('>'));
            if !inner.is_some_and(|n| !n.contains(['<', '>'])) {
                return Err(format!("special token {name:?} is not of the form <...>"));
            }
        }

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

/// GPT-2's `bytes_to_unicode`: printable Latin-1 bytes stand for themselves,
/// the others follow from U+0100 on.
fn byte_char(b: u8) -> char {
    let code = match b {
        b'!'..=b'~' | 0xa1..=0xac | 0xae..=0xff => b as u32,
        0..=0x20 => 0x100 + b as u32,
        0x7f..=0xa0 => 0x100 + 0x21 + (b - 0x7f) as u32,
        0xad => 0x100 + 0x21 + 0x22,
    };
    char::from_u32(code).expect("below the surrogates")
}
