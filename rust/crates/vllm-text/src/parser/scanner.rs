// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Finds the special tokens of a step by their ids and splits its text there
//! (`parser/engine/token_id_scanner.py`).
//!
//! The detokenizer may hold text back, so the text of a step can end before
//! the text of its tokens. A marker whose text is still to come is deferred
//! until it arrives.

use std::sync::Arc;

use super::grammar::{Grammar, Terminal};
use crate::tokenizer::Tokenizer;

/// Text for the lexer.
#[derive(Debug, Default)]
pub(super) struct Chunk {
    pub(super) text: String,
    pub(super) token_texts: Vec<String>,
    pub(super) tokens: usize,
}

#[derive(Debug)]
pub(super) enum Piece {
    Text(Chunk),
    Marker(Marker),
}

/// A special token.
#[derive(Debug)]
pub(super) struct Marker {
    pub(super) terminal: Terminal,
    pub(super) text: String,
}

#[derive(Debug)]
struct Deferred {
    marker: Marker,
    /// Tokens between the marker before and this one.
    tokens_before: usize,
}

#[derive(Debug)]
pub(super) struct Scanner {
    grammar: Arc<Grammar>,
    tokenizer: Arc<Tokenizer>,
    deferred: Vec<Deferred>,
    /// Tokens after the last deferred marker.
    tokens_after: usize,
    /// Text that has arrived before the text of the first deferred marker.
    text_before: String,
}

impl Scanner {
    pub(super) fn new(grammar: Arc<Grammar>, tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            grammar,
            tokenizer,
            deferred: Vec::new(),
            tokens_after: 0,
            text_before: String::new(),
        }
    }

    pub(super) fn scan(&mut self, text: &str, ids: &[u32]) -> Vec<Piece> {
        let mut pieces = Vec::new();
        let mut tokens_after = 0;
        let resolved;
        let mut text = text;
        if !self.deferred.is_empty() {
            (pieces, resolved, tokens_after) = self.resolve_deferred(text, ids.len());
            text = &resolved;
        }
        if !ids.iter().any(|&id| self.grammar.token(id).is_some()) {
            if !text.is_empty() {
                pieces.push(Piece::Text(Chunk {
                    text: text.to_owned(),
                    token_texts: ids.iter().map(|&id| self.token_text(id)).collect(),
                    tokens: tokens_after + ids.len(),
                }));
            }
            return pieces;
        }

        let mut found = Vec::new();
        if tokens_after > 0 {
            found.push(Piece::Text(Chunk {
                tokens: tokens_after,
                ..Chunk::default()
            }));
        }
        let mut between = Chunk::default();
        for &id in ids {
            let token = self.token_text(id);
            match self.grammar.token(id) {
                Some(terminal) => {
                    if between.tokens > 0 {
                        found.push(Piece::Text(std::mem::take(&mut between)));
                    }
                    found.push(Piece::Marker(Marker {
                        terminal,
                        text: token,
                    }));
                }
                None => {
                    between.text.push_str(&token);
                    between.token_texts.push(token);
                    between.tokens += 1;
                }
            }
        }
        if between.tokens > 0 {
            found.push(Piece::Text(between));
        }

        if text.is_empty() {
            self.defer(found);
        } else {
            pieces.extend(self.align(text, found));
        }
        pieces
    }

    /// Everything still waiting for its text; the stream has ended.
    pub(super) fn flush(&mut self) -> Vec<Piece> {
        let mut pieces = Vec::new();
        if !self.text_before.is_empty() {
            pieces.push(Piece::Text(Chunk {
                text: std::mem::take(&mut self.text_before),
                token_texts: Vec::new(),
                tokens: self.deferred.first().map_or(0, |d| d.tokens_before),
            }));
        }
        let tokens = std::mem::take(&mut self.tokens_after);
        pieces.extend(self.deferred.drain(..).map(|d| Piece::Marker(d.marker)));
        if tokens > 0 {
            pieces.push(Piece::Text(Chunk {
                tokens,
                ..Chunk::default()
            }));
        }
        pieces
    }

    /// The text of one token, U+FFFD for part of a character. An id outside
    /// the vocabulary has none.
    fn token_text(&self, id: u32) -> String {
        self.tokenizer.decode(&[id]).unwrap_or_default()
    }

    /// The step has no text yet: its markers wait for it.
    fn defer(&mut self, pieces: Vec<Piece>) {
        let mut tokens_before = 0;
        for piece in pieces {
            match piece {
                Piece::Text(chunk) => tokens_before += chunk.tokens,
                Piece::Marker(marker) => {
                    self.deferred.push(Deferred {
                        marker,
                        tokens_before,
                    });
                    tokens_before = 0;
                }
            }
        }
        self.tokens_after += tokens_before;
    }

    /// Splits new text at the deferred markers. Returns the pieces up to the
    /// last marker found, the text after it, and the tokens that came with
    /// earlier steps but belong to that text.
    fn resolve_deferred(&mut self, text: &str, tokens: usize) -> (Vec<Piece>, String, usize) {
        let deferred = std::mem::take(&mut self.deferred);
        let mut tokens_after = std::mem::take(&mut self.tokens_after);
        let mut rest = std::mem::take(&mut self.text_before) + text;
        let mut pieces = Vec::new();
        for Deferred {
            marker,
            mut tokens_before,
        } in deferred
        {
            if let Some(at) = rest.find(&marker.text) {
                let after = rest.split_off(at + marker.text.len());
                rest.truncate(at);
                if at > 0 {
                    pieces.push(Piece::Text(Chunk {
                        text: rest,
                        token_texts: Vec::new(),
                        tokens: tokens_before,
                    }));
                }
                pieces.push(Piece::Marker(marker));
                rest = after;
            } else {
                // Only the marker says where its state begins, so the text
                // before it waits with it.
                if !rest.is_empty() {
                    self.text_before.push_str(&rest);
                    tokens_before += tokens;
                    rest.clear();
                }
                self.deferred.push(Deferred {
                    marker,
                    tokens_before,
                });
            }
        }
        if !self.deferred.is_empty() {
            self.tokens_after = tokens_after;
            tokens_after = 0;
        }
        (pieces, rest, tokens_after)
    }

    /// `_recover_holdback_text`: the text of a step may start with text of
    /// earlier tokens.
    fn align(&mut self, text: &str, pieces: Vec<Piece>) -> Vec<Piece> {
        let own: String = pieces
            .iter()
            .map(|piece| match piece {
                Piece::Text(chunk) => chunk.text.as_str(),
                Piece::Marker(marker) => marker.text.as_str(),
            })
            .collect();
        match text.find(&own) {
            Some(0) => pieces,
            Some(at) => {
                let earlier = Piece::Text(Chunk {
                    text: text[..at].to_owned(),
                    ..Chunk::default()
                });
                std::iter::once(earlier).chain(pieces).collect()
            }
            None => self.split_at_markers(text, pieces),
        }
    }

    /// `_rebuild_from_anchors`: the tokens' own texts do not add up to the
    /// text (a character of several tokens, or text held back), so the
    /// markers are searched in it, the last one first. A marker that is not
    /// there is deferred.
    fn split_at_markers(&mut self, text: &str, pieces: Vec<Piece>) -> Vec<Piece> {
        let mut markers = Vec::new();
        // The tokens before each marker, then those after the last one.
        let mut groups = vec![Chunk::default()];
        for piece in pieces {
            match piece {
                Piece::Marker(marker) => {
                    markers.push(marker);
                    groups.push(Chunk::default());
                }
                Piece::Text(chunk) => {
                    let group = groups.last_mut().expect("starts with one group");
                    group.token_texts.extend(chunk.token_texts);
                    group.tokens += chunk.tokens;
                }
            }
        }
        let mut places = vec![None; markers.len()];
        let mut end = text.len();
        for (place, marker) in places.iter_mut().zip(&markers).rev() {
            *place = text[..end].rfind(&marker.text);
            end = place.unwrap_or(end);
        }

        let mut split = Vec::new();
        let mut done = 0;
        let mut groups = groups.into_iter();
        let mut next_group = || groups.next().expect("one group more than markers");
        for (i, marker) in markers.into_iter().enumerate() {
            let group = next_group();
            match places[i] {
                Some(at) => {
                    if at > done {
                        split.push(Piece::Text(Chunk {
                            text: text[done..at].to_owned(),
                            ..group
                        }));
                    }
                    done = at + marker.text.len();
                    split.push(Piece::Marker(marker));
                }
                None => {
                    // The text of a dropped token may never come: the
                    // detokenizer leaves out the token that ended the answer.
                    let later = places[i + 1..].iter().any(Option::is_some);
                    if !later && marker.terminal != Terminal::Drop {
                        self.text_before.push_str(&text[done..]);
                        done = text.len();
                    }
                    self.deferred.push(Deferred {
                        marker,
                        tokens_before: group.tokens,
                    });
                }
            }
        }
        if done < text.len() {
            split.push(Piece::Text(Chunk {
                text: text[done..].to_owned(),
                ..next_group()
            }));
        }
        split
    }
}
