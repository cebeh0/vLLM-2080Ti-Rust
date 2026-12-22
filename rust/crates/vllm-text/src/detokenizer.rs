// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Token ids to text while a request runs, and its stop strings
//! (`SlowIncrementalDetokenizer`, `v1/engine/detokenizer.py`, and
//! `detokenize_incrementally`, `tokenizers/detokenizer_utils.py`). The
//! reference takes the slow path on the route because the checkpoint's
//! tokenizer is a Python one.

use std::sync::Arc;

use crate::output::OutputParams;
use crate::tokenizer::Tokenizer;

/// Prompt tokens the first output token is decoded with.
const INITIAL_OFFSET: usize = 5;

/// What a character looks like whose bytes are not complete yet.
pub(crate) const REPLACEMENT: char = '\u{fffd}';

#[derive(Debug)]
pub(crate) struct Detokenizer {
    tokenizer: Arc<Tokenizer>,
    skip_special_tokens: bool,
    spaces_between_special_tokens: bool,
    stop: Vec<String>,
    include_stop_str_in_output: bool,
    min_tokens: usize,
    /// Characters kept back while the request runs: they may be the start of
    /// a stop string that is not to be shown.
    hold_back: usize,
    /// The last tokens, which decide how the next one decodes; `None` is an
    /// id outside the vocabulary, which has no text.
    window: Vec<Option<u32>>,
    /// Tokens of `window` whose text is out.
    read: usize,
    token_ids: Vec<u32>,
    text: String,
    /// Bytes of `text` handed out by [`Self::next_text`].
    sent: usize,
}

impl Detokenizer {
    pub fn new(tokenizer: Arc<Tokenizer>, prompt: &[u32], params: &OutputParams) -> Self {
        let mut detok = Self {
            skip_special_tokens: params.skip_special_tokens,
            spaces_between_special_tokens: params.spaces_between_special_tokens,
            include_stop_str_in_output: params.include_stop_str_in_output,
            min_tokens: params.min_tokens,
            hold_back: match params.stop.iter().map(|s| s.chars().count()).max() {
                Some(longest) if !params.include_stop_str_in_output => longest.saturating_sub(1),
                _ => 0,
            },
            stop: params.stop.clone(),
            tokenizer,
            window: Vec::new(),
            read: 0,
            token_ids: Vec::new(),
            text: String::new(),
            sent: 0,
        };
        // Two more, in case some of them are left out.
        for &id in &prompt[prompt.len().saturating_sub(INITIAL_OFFSET + 2)..] {
            detok.push(id);
        }
        let surplus = detok.window.len().saturating_sub(INITIAL_OFFSET);
        detok.window.drain(..surplus);
        detok.read = detok.window.len();
        detok
    }

    pub fn token_ids(&self) -> &[u32] {
        &self.token_ids
    }

    /// Takes the tokens of one step. `stopped` says that the engine ended the
    /// request at the last of them, which is then kept out of the text.
    /// Returns the stop string that ends the request now, if there is one;
    /// tokens after the one that completes it are dropped.
    pub fn update(&mut self, new_token_ids: &[u32], stopped: bool) -> Option<String> {
        let (&last, before_last) = new_token_ids.split_last()?;
        let shown = if stopped && !self.include_stop_str_in_output {
            before_last
        } else {
            new_token_ids
        };
        let num_previous = self.token_ids.len();
        // Where in the text each new token starts, and where the last ends.
        let mut offsets = vec![self.text.len()];
        for &id in shown {
            self.token_ids.push(id);
            let text = self.decode_next(id);
            self.text.push_str(&text);
            offsets.push(self.text.len());
        }
        if shown.len() < new_token_ids.len() {
            self.token_ids.push(last);
        }
        if self.token_ids.len() <= self.min_tokens {
            return None;
        }

        let checked = offsets[self.min_tokens.saturating_sub(num_previous)];
        let (stop, start) = first_stop(&self.text, checked, &self.stop)?;
        let end = start + stop.len();
        let kept = 1 + offsets[1..].partition_point(|&offset| offset < end);
        self.token_ids.truncate(num_previous + kept);
        self.text.truncate(if self.include_stop_str_in_output {
            end
        } else {
            start
        });
        Some(stop.to_owned())
    }

    /// The text since the last call. Until the request has `finished`, the
    /// characters that may belong to a stop string stay back.
    pub fn next_text(&mut self, finished: bool) -> String {
        let mut end = self.text.len();
        if !finished && self.hold_back > 0 {
            let held = self.text.char_indices().rev().nth(self.hold_back - 1);
            end = held.map_or(0, |(at, _)| at);
        }
        if end <= self.sent {
            return String::new();
        }
        let new = self.text[self.sent..end].to_owned();
        self.sent = end;
        new
    }

    /// `convert_ids_to_tokens`, onto the window.
    fn push(&mut self, id: u32) {
        if self.skip_special_tokens && self.tokenizer.all_special_ids().contains(&id) {
            return;
        }
        let known = (id as usize) < self.tokenizer.vocab_size();
        self.window.push(known.then_some(id));
    }

    /// The text `id` adds: what the window decodes to beyond its tokens
    /// before. Nothing while a character is incomplete.
    fn decode_next(&mut self, id: u32) -> String {
        self.push(id);
        let before = self.window_text(&self.window[..self.read]).chars().count();
        let text = self.window_text(&self.window);
        if text.ends_with(REPLACEMENT) {
            return String::new();
        }
        let Some((start, _)) = text.char_indices().nth(before) else {
            return String::new();
        };
        self.window.drain(..self.read);
        self.read = self.window.len();
        text[start..].to_owned()
    }

    /// `_convert_tokens_to_string_with_added_encoders`: added tokens stand
    /// alone, the bytes of the others decode together from one added token
    /// to the next.
    fn window_text(&self, tokens: &[Option<u32>]) -> String {
        let mut parts: Vec<Vec<u8>> = Vec::new();
        let mut open = false;
        for &token in tokens {
            let bytes = token.and_then(|id| self.tokenizer.token_bytes(id));
            let bytes = bytes.unwrap_or_default();
            let added = token.is_some_and(|id| self.tokenizer.is_added(id));
            match parts.last_mut() {
                Some(part) if open && !added => part.extend_from_slice(bytes),
                _ => parts.push(bytes.to_vec()),
            }
            open = !added;
        }
        let parts: Vec<_> = parts.iter().map(|p| String::from_utf8_lossy(p)).collect();
        parts.join(if self.spaces_between_special_tokens {
            " "
        } else {
            ""
        })
    }
}

/// `check_stop_strings`: of the stop strings that end behind `checked` in
/// `text`, the one that ends first, and where it starts. The first in the
/// list wins a tie.
fn first_stop<'a>(text: &str, checked: usize, stop: &'a [String]) -> Option<(&'a str, usize)> {
    if checked >= text.len() {
        return None;
    }
    let mut best: Option<(&str, usize)> = None;
    for stop in stop {
        let mut from = (checked + 1).saturating_sub(stop.len());
        while !text.is_char_boundary(from) {
            from += 1;
        }
        if let Some(at) = text[from..].find(stop.as_str()) {
            let start = from + at;
            let end = start + stop.len();
            if best.map_or(true, |(other, at)| end < at + other.len()) {
                best = Some((stop, start));
            }
        }
    }
    best
}
