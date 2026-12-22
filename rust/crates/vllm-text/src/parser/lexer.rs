// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Text to markers and the text between them
//! (`parser/engine/incremental_lexer.py`). Text that may be the start of a
//! marker is held back until the next piece decides.

use std::collections::HashSet;
use std::sync::Arc;

use super::grammar::{Grammar, Terminal};

/// A marker, or text without one.
#[derive(Debug)]
pub(super) struct Lexeme {
    pub(super) terminal: Option<Terminal>,
    pub(super) text: String,
    /// How many tokens start in the text.
    pub(super) tokens: usize,
}

#[derive(Debug)]
pub(super) struct Lexer {
    grammar: Arc<Grammar>,
    buffer: String,
    /// The tokens that start at each byte of the buffer.
    starts: Vec<usize>,
}

impl Lexer {
    pub(super) fn new(grammar: Arc<Grammar>) -> Self {
        Self {
            grammar,
            buffer: String::new(),
            starts: Vec::new(),
        }
    }

    /// `text` came from `tokens` tokens, `token_texts` as far as known.
    pub(super) fn feed(
        &mut self,
        text: &str,
        token_texts: &[String],
        tokens: usize,
    ) -> Vec<Lexeme> {
        self.starts.extend(token_starts(text, token_texts, tokens));
        self.buffer.push_str(text);
        self.drain(false)
    }

    /// The text held back; there is no more to come for it.
    pub(super) fn flush(&mut self) -> Vec<Lexeme> {
        self.drain(true)
    }

    fn drain(&mut self, last: bool) -> Vec<Lexeme> {
        let mut lexemes = Vec::new();
        let mut at = 0;
        while at < self.buffer.len() {
            let rest = &self.buffer[at..];
            if !last && self.grammar.is_open(rest) {
                break;
            }
            let (terminal, len) = match self.grammar.literal_at(rest) {
                Some((terminal, len)) => (Some(terminal), len),
                None => (None, self.text_len(rest)),
            };
            lexemes.push(Lexeme {
                terminal,
                text: rest[..len].to_owned(),
                tokens: self.starts[at..at + len].iter().sum(),
            });
            at += len;
        }
        self.buffer.drain(..at);
        self.starts.drain(..at);
        lexemes
    }

    /// The length of the text before the next possible marker. The first
    /// character is text in any case.
    fn text_len(&self, rest: &str) -> usize {
        rest.char_indices()
            .skip(1)
            .filter(|(_, c)| matches!(c, '<' | '>'))
            .map(|(i, _)| i)
            .find(|&i| self.grammar.may_start(&rest[i..]))
            .unwrap_or(rest.len())
    }
}

/// `_char_token_counts`: where in `text` its tokens start. Tokens that cannot
/// be found (they hold part of a character) count at the first byte.
fn token_starts(text: &str, token_texts: &[String], tokens: usize) -> Vec<usize> {
    let mut starts = vec![0; text.len()];
    if text.is_empty() {
        return starts;
    }
    let mut at = 0;
    let mut found = 0;
    // What is not in the rest of the text is not in a shorter rest either.
    let mut missing = HashSet::new();
    for token in token_texts.iter().filter(|t| !t.is_empty()) {
        if missing.contains(token) {
            continue;
        }
        match text[at..].find(token.as_str()) {
            Some(i) => {
                starts[at + i] += 1;
                found += 1;
                at += i + token.len();
            }
            None => {
                missing.insert(token);
            }
        }
    }
    starts[0] += tokens.saturating_sub(found);
    starts
}
