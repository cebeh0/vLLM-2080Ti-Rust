// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The state machine over the markers
//! (`parser/engine/streaming_parser_engine.py`).
//!
//! The reference's engine also reads formats that no Qwen4 answer has: JSON
//! arguments, several calls in one JSON array, message headers. That part is
//! not ported.

use std::sync::Arc;

use super::grammar::{transition, Grammar, Signal, State, Terminal};
use super::lexer::{Lexeme, Lexer};
use super::scanner::{Marker, Piece, Scanner};
use crate::tokenizer::Tokenizer;

/// Tool calls are numbered from 0.
#[derive(Debug)]
pub(super) enum Event {
    Text(String),
    Reasoning(String),
    ReasoningEnd,
    ToolStart(usize),
    ToolName(usize, String),
    Arguments(usize, String),
    ToolEnd(usize),
}

/// Reads one answer.
#[derive(Debug)]
pub(super) struct EventEngine {
    state: State,
    scanner: Scanner,
    lexer: Lexer,
    tools_started: usize,
    /// Once token ids are known, text that spells a special token is text.
    saw_ids: bool,
    reasoning_tokens: usize,
    /// For the reasoning pass: `<tool_call>` ends the reasoning and stays in
    /// the content, for the tool pass to read.
    pub(super) skip_tools: bool,
    /// Without a reasoning parser the thinking markers are content.
    pub(super) skip_reasoning: bool,
}

impl EventEngine {
    pub(super) fn new(grammar: Arc<Grammar>, tokenizer: Arc<Tokenizer>, state: State) -> Self {
        Self {
            state,
            scanner: Scanner::new(grammar.clone(), tokenizer),
            lexer: Lexer::new(grammar),
            tools_started: 0,
            saw_ids: false,
            reasoning_tokens: 0,
            skip_tools: false,
            skip_reasoning: false,
        }
    }

    pub(super) fn reasoning_tokens(&self) -> usize {
        self.reasoning_tokens
    }

    pub(super) fn feed(&mut self, text: &str, ids: &[u32]) -> Vec<Event> {
        self.saw_ids |= !ids.is_empty();
        let mut events = Vec::new();
        let pieces = self.scanner.scan(text, ids);
        self.read(pieces, &mut events);
        events
    }

    /// The end of the answer; nothing can follow.
    pub(super) fn finish(&mut self) -> Vec<Event> {
        let mut events = Vec::new();
        let pieces = self.scanner.flush();
        self.read(pieces, &mut events);
        let lexemes = self.lexer.flush();
        self.read_lexemes(lexemes, &mut events);
        if !matches!(self.state, State::Content | State::Reasoning) {
            events.push(Event::ToolEnd(self.tool()));
        }
        events
    }

    /// The call that is being read.
    fn tool(&self) -> usize {
        self.tools_started
            .checked_sub(1)
            .expect("every way into a call starts one")
    }

    fn read(&mut self, pieces: Vec<Piece>, events: &mut Vec<Event>) {
        for piece in pieces {
            match piece {
                Piece::Marker(Marker { terminal, text }) => {
                    let lexemes = self.lexer.flush();
                    self.read_lexemes(lexemes, events);
                    self.marker(terminal, text, 0, events);
                }
                // Tokens whose text went out earlier.
                Piece::Text(chunk) if chunk.text.is_empty() => {
                    if chunk.tokens > 0 {
                        self.text(chunk.text, chunk.tokens, events);
                    }
                }
                Piece::Text(chunk) => {
                    let lexemes = self
                        .lexer
                        .feed(&chunk.text, &chunk.token_texts, chunk.tokens);
                    self.read_lexemes(lexemes, events);
                }
            }
        }
    }

    fn read_lexemes(&mut self, lexemes: Vec<Lexeme>, events: &mut Vec<Event>) {
        for lexeme in lexemes {
            match lexeme.terminal {
                Some(terminal) if !(self.saw_ids && terminal.is_token()) => {
                    self.marker(terminal, lexeme.text, lexeme.tokens, events);
                }
                _ => self.text(lexeme.text, lexeme.tokens, events),
            }
        }
    }

    fn marker(&mut self, terminal: Terminal, text: String, tokens: usize, events: &mut Vec<Event>) {
        let Some((next, signals)) = transition(self.state, terminal) else {
            if terminal != Terminal::Drop {
                self.text(text, tokens, events);
            }
            return;
        };
        if self.skip_reasoning && matches!(terminal, Terminal::ThinkStart | Terminal::ThinkEnd) {
            return self.text(text, tokens, events);
        }
        if self.skip_tools && terminal == Terminal::ToolStart {
            self.state = State::Content;
            events.push(Event::ReasoningEnd);
            events.push(Event::Text(text));
            return;
        }
        self.state = next;
        for signal in signals {
            events.push(match signal {
                Signal::ReasoningEnd => Event::ReasoningEnd,
                Signal::ToolStart => {
                    self.tools_started += 1;
                    Event::ToolStart(self.tool())
                }
                Signal::ToolEnd => Event::ToolEnd(self.tool()),
            });
        }
    }

    /// Text in the current state. Between the parts of a call it is dropped.
    fn text(&mut self, text: String, tokens: usize, events: &mut Vec<Event>) {
        events.push(match self.state {
            State::Content => Event::Text(text),
            State::Reasoning => {
                self.reasoning_tokens += tokens;
                Event::Reasoning(text)
            }
            State::ToolName => Event::ToolName(self.tool(), text),
            State::ToolArgs => Event::Arguments(self.tool(), text),
            State::ToolPreamble | State::ToolBetween => return,
        });
    }
}
