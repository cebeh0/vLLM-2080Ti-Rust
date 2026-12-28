// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// `merge_pairs` follows `Word::merge_all` of Hugging Face's tokenizers
// (github.com/huggingface/tokenizers), Apache-2.0.

//! The tokenizer of a checkpoint: byte-pair encoding over a vocabulary of
//! byte strings, split by a regular expression first, plus special tokens
//! behind the vocabulary.
//!
//! Two kinds of files are read: tiktoken's ([`qwen4`]) and Hugging Face's
//! `tokenizer.json` ([`json`]). They differ in what ranks a merge, so the
//! same vocabulary would not give the same ids in both.

mod json;
mod qwen4;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};

use fancy_regex::Regex;

use crate::error::ClientError;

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

/// The directory of a checkpoint.
struct Files<'a>(&'a Path);

impl Files<'_> {
    fn read(&self, name: &str) -> Result<(PathBuf, String), TokenizerError> {
        let path = self.0.join(name);
        match std::fs::read_to_string(&path) {
            Ok(text) => Ok((path, text)),
            Err(e) => Err(TokenizerError::Read(path, e)),
        }
    }
}

/// What decides the order in which neighbours are joined.
enum Merges {
    /// tiktoken: the rank of the joined bytes, which is their id.
    Ranks,
    /// Hugging Face: a list of pairs of ids. Holds the place of the pair in
    /// the list and the id of what it joins to. Several pairs can give the
    /// same token.
    Pairs(HashMap<(u32, u32), (u32, u32)>),
}

/// What the files of a checkpoint say.
struct Parts {
    /// The base tokens, from id 0.
    tokens: Vec<Box<[u8]>>,
    merges: Merges,
    split: &'static str,
    /// The split pattern lacks `\s+(?!\S)`, its last alternative but one:
    /// of white space in front of something else, the last character starts
    /// a piece of its own.
    parts_last_space: bool,
    /// Names of the special tokens, from the first id behind the vocabulary.
    special: Vec<String>,
    added_ids: Vec<u32>,
    all_special_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    pad_token_id: u32,
}

pub struct Tokenizer {
    /// The bytes of every token, special tokens included.
    tokens: Vec<Box<[u8]>>,
    /// The id of every base token.
    base: HashMap<Box<[u8]>, u32>,
    /// The token of every single byte.
    bytes: [u32; 256],
    merges: Merges,
    special: HashMap<String, u32>,
    longest_special: usize,
    /// Sorted.
    added_ids: Vec<u32>,
    all_special_ids: Vec<u32>,
    /// The same, sorted.
    skipped_ids: Vec<u32>,
    bos_token_id: Option<u32>,
    eos_token_id: u32,
    pad_token_id: u32,
    max_chars_per_token: usize,
    split: Regex,
    parts_last_space: bool,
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
    /// Loads the tokenizer files of a checkpoint.
    pub fn from_dir(dir: &Path) -> Result<Self, TokenizerError> {
        let files = Files(dir);
        let (name, parts) = if dir.join("tiktoken.model").exists() {
            ("tiktoken.model", qwen4::load(&files)?)
        } else {
            ("tokenizer.json", json::load(&files)?)
        };
        Self::new(parts).map_err(|what| TokenizerError::Invalid(dir.join(name), what))
    }

    fn new(parts: Parts) -> Result<Self, String> {
        let mut tokens = parts.tokens;
        let base: HashMap<_, _> = (0..)
            .zip(&tokens)
            .map(|(id, token)| (token.clone(), id))
            .collect();
        if base.len() != tokens.len() {
            return Err("a token occurs twice".into());
        }
        let mut bytes = [0; 256];
        for (b, slot) in (0..=u8::MAX).zip(&mut bytes) {
            *slot = *base
                .get(&[b][..])
                .ok_or_else(|| format!("no token for byte {b:#04x}"))?;
        }
        tokens.extend(parts.special.iter().map(|s| s.as_bytes().into()));
        let sorted = |ids: &[u32]| {
            let mut ids = ids.to_vec();
            ids.sort_unstable();
            ids
        };
        Ok(Self {
            max_chars_per_token: tokens.iter().map(|t| t.len()).max().unwrap_or(0),
            longest_special: parts.special.iter().map(String::len).max().unwrap_or(0),
            special: (base.len() as u32..)
                .zip(parts.special)
                .map(|(id, name)| (name, id))
                .collect(),
            tokens,
            base,
            bytes,
            merges: parts.merges,
            added_ids: sorted(&parts.added_ids),
            skipped_ids: sorted(&parts.all_special_ids),
            all_special_ids: parts.all_special_ids,
            bos_token_id: parts.bos_token_id,
            eos_token_id: parts.eos_token_id,
            pad_token_id: parts.pad_token_id,
            split: Regex::new(parts.split).expect("the split pattern is valid"),
            parts_last_space: parts.parts_last_space,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Whether the reference reads these files with Hugging Face's tokenizers
    /// (`TokenizersBackend`) and not with Python code of the checkpoint.
    pub(crate) fn is_fast(&self) -> bool {
        matches!(self.merges, Merges::Pairs(_))
    }

    /// The token every text prompt starts with, if there is one.
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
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

    /// Whether `skip_special_tokens` leaves the token out.
    pub fn is_skipped(&self, id: u32) -> bool {
        self.skipped_ids.binary_search(&id).is_ok()
    }

    /// Whether the checkpoint names the token (`added_tokens_decoder`). The
    /// reserved special tokens are none of these.
    pub fn is_added(&self, id: u32) -> bool {
        self.added_ids.binary_search(&id).is_ok()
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

    /// The text of the ids, with U+FFFD for bytes that are not UTF-8. An id
    /// outside the vocabulary is an error to tiktoken (`Err` holds the first)
    /// and nothing at all to Hugging Face.
    pub fn decode(&self, ids: &[u32]) -> Result<String, u32> {
        let mut bytes = Vec::with_capacity(4 * ids.len());
        for &id in ids {
            match (self.token_bytes(id), &self.merges) {
                (Some(token), _) => bytes.extend_from_slice(token),
                (None, Merges::Pairs(_)) => {}
                (None, Merges::Ranks) => return Err(id),
            }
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
    /// token runs from a `<` to the next `>` ([`check_special_name`]).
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
        let mut at = 0;
        while at < text.len() {
            // The pattern matches any character, so only the engine's
            // backtracking limit can fail (about a million white space
            // characters in a row); the reference answers with this message.
            let found = self
                .split
                .find_from_pos(text, at)
                .map_err(|e| ClientError::new(format!("Regex error while tokenizing: {e}")))?;
            let Some(found) = found else { break };
            let mut piece = found.as_str();
            if self.parts_last_space && found.end() < text.len() {
                piece = without_last_space(piece);
            }
            at = found.start() + piece.len();
            let piece = piece.as_bytes();
            match (self.base.get(piece), &self.merges) {
                (Some(&id), _) => ids.push(id),
                (None, Merges::Ranks) => self.merge_ranks(piece, ids),
                (None, Merges::Pairs(pairs)) => self.merge_pairs(pairs, piece, ids),
            }
        }
        Ok(())
    }

    /// tiktoken's merges: joins the neighbours whose union has the lowest
    /// rank, the leftmost first, until no union is a token.
    fn merge_ranks(&self, piece: &[u8], ids: &mut Vec<u32>) {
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
            self.base.get(&piece[i..end]).copied()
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
            ids.push(self.base[&piece[start..next[start]]]);
            start = next[start];
        }
    }

    /// Hugging Face's merges: joins the neighbours whose pair comes first in
    /// the list, the leftmost first. An entry of the heap counts as outdated
    /// only if its neighbours would now join to another token; if they still
    /// join to the same one, but as a pair from further down the list, they
    /// are joined all the same.
    fn merge_pairs(
        &self,
        pairs: &HashMap<(u32, u32), (u32, u32)>,
        piece: &[u8],
        ids: &mut Vec<u32>,
    ) {
        // The parts, named after the byte each starts with; `next` of the
        // last one is the length. What is joined to the left is `gone`.
        let mut token: Vec<u32> = piece.iter().map(|&b| self.bytes[b as usize]).collect();
        let mut next: Vec<usize> = (1..=piece.len()).collect();
        let mut prev: Vec<usize> = (0..piece.len()).map(|i| i.wrapping_sub(1)).collect();
        let mut gone = vec![false; piece.len()];
        let mut heap: BinaryHeap<Reverse<(u32, usize, u32)>> = token
            .windows(2)
            .enumerate()
            .filter_map(|(at, pair)| {
                let &(rank, joined) = pairs.get(&(pair[0], pair[1]))?;
                Some(Reverse((rank, at, joined)))
            })
            .collect();
        while let Some(Reverse((_, at, joined))) = heap.pop() {
            let right = next[at];
            if gone[at] || right == piece.len() {
                continue;
            }
            match pairs.get(&(token[at], token[right])) {
                Some(&(_, now)) if now == joined => {}
                _ => continue,
            }
            token[at] = joined;
            gone[right] = true;
            next[at] = next[right];
            if let Some(p) = prev.get_mut(next[at]) {
                *p = at;
            }
            let before = prev[at];
            if before != NONE {
                if let Some(&(rank, joined)) = pairs.get(&(token[before], token[at])) {
                    heap.push(Reverse((rank, before, joined)));
                }
            }
            if let Some(&after) = token.get(next[at]) {
                if let Some(&(rank, joined)) = pairs.get(&(token[at], after)) {
                    heap.push(Reverse((rank, at, joined)));
                }
            }
        }
        let mut at = 0;
        while at < piece.len() {
            ids.push(token[at]);
            at = next[at];
        }
    }
}

/// No part of a text piece.
const NONE: usize = usize::MAX;

/// What `\s+(?!\S)` leaves of a piece that is not the end of the text. Only
/// the last alternative of the pattern gives pieces that end in white space
/// other than a line break, and they hold nothing else.
fn without_last_space(piece: &str) -> &str {
    let mut rest = piece.chars();
    match rest.next_back() {
        Some(last) if last.is_whitespace() && !matches!(last, '\r' | '\n') => {}
        _ => return piece,
    }
    match rest.as_str() {
        "" => piece,
        rest => rest,
    }
}

/// [`Tokenizer::find_special`] looks for names of this form only.
fn check_special_name(name: &str) -> Result<(), String> {
    let inner = name.strip_prefix('<').and_then(|n| n.strip_suffix('>'));
    match inner {
        Some(inner) if !inner.contains(['<', '>']) => Ok(()),
        _ => Err(format!("special token {name:?} is not of the form <...>")),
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
