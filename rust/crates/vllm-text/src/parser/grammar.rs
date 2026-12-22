// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The markup of a Qwen4 answer (`parser/qwen4.py` on top of
//! `parser/qwen3.py`):
//!
//! ```text
//! reasoning</think>content<tool_call>
//! <function=NAME>
//! <parameter=KEY>
//! VALUE
//! </parameter>
//! </function>
//! </tool_call>
//! ```
//!
//! The four outer markers are special tokens and count only as such, as far
//! as the token ids are known; the inner ones are ordinary text.

use std::collections::HashMap;

use crate::tokenizer::Tokenizer;

/// The special tokens that separate the turns of a conversation.
const TURN_BOUNDARIES: [&str; 2] = ["<|im_start|>", "<|im_end|>"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Terminal {
    ThinkStart,
    ThinkEnd,
    ToolStart,
    ToolEnd,
    FuncPrefix,
    FuncEnd,
    ParamStart,
    ParamEnd,
    CloseAngle,
    /// Any other special token: left out of the answer.
    Drop,
}

impl Terminal {
    /// The terminals that are special tokens.
    pub(super) fn is_token(self) -> bool {
        matches!(
            self,
            Self::ThinkStart | Self::ThinkEnd | Self::ToolStart | Self::ToolEnd | Self::Drop
        )
    }
}

const LITERALS: [(&str, Terminal); 9] = [
    ("<think>", Terminal::ThinkStart),
    ("</think>", Terminal::ThinkEnd),
    ("<tool_call>", Terminal::ToolStart),
    ("</tool_call>", Terminal::ToolEnd),
    ("<function=", Terminal::FuncPrefix),
    ("</function>", Terminal::FuncEnd),
    ("<parameter=", Terminal::ParamStart),
    ("</parameter>", Terminal::ParamEnd),
    (">", Terminal::CloseAngle),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum State {
    Content,
    Reasoning,
    /// After `<tool_call>`, before `<function=`.
    ToolPreamble,
    ToolName,
    ToolArgs,
    /// After `</function>`.
    ToolBetween,
}

/// What a transition reports.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Signal {
    ReasoningEnd,
    ToolStart,
    ToolEnd,
}

/// The transition table. `None`: the marker means nothing in this state and
/// is text of it, as `<parameter=` and `</parameter>` are of the arguments.
pub(super) fn transition(state: State, terminal: Terminal) -> Option<(State, &'static [Signal])> {
    use Signal::{ReasoningEnd, ToolEnd, ToolStart};
    use State::{Content, Reasoning, ToolArgs, ToolBetween, ToolName, ToolPreamble};
    use Terminal as T;
    Some(match (state, terminal) {
        (Reasoning, T::ThinkStart) => (Reasoning, &[]),
        (Reasoning, T::ThinkEnd) => (Content, &[ReasoningEnd]),
        // A second `</think>`.
        (Content, T::ThinkEnd) => (Content, &[]),
        // A tool call ends the reasoning, too.
        (Reasoning | Content, T::ToolStart) => (ToolPreamble, &[ReasoningEnd, ToolStart]),
        (ToolPreamble, T::ToolEnd) => (Content, &[ToolEnd]),
        (ToolPreamble, T::FuncPrefix) => (ToolName, &[]),
        (ToolName, T::CloseAngle) => (ToolArgs, &[]),
        // The name is never closed.
        (ToolName, T::FuncEnd) => (ToolBetween, &[ToolEnd]),
        (ToolName, T::ToolEnd) => (Content, &[ToolEnd]),
        (ToolName, T::ToolStart) => (ToolPreamble, &[ToolEnd, ToolStart]),
        (ToolName | ToolArgs, T::FuncPrefix) => (ToolName, &[ToolEnd, ToolStart]),
        (ToolArgs, T::FuncEnd) => (ToolBetween, &[ToolEnd]),
        (ToolBetween, T::ToolEnd) => (Content, &[]),
        // Another call without `</tool_call>` before it.
        (ToolBetween, T::ToolStart) => (ToolPreamble, &[ToolStart]),
        (ToolBetween, T::FuncPrefix) => (ToolName, &[ToolStart]),
        _ => return None,
    })
}

/// The markers of the grammar for one tokenizer.
#[derive(Debug)]
pub(super) struct Grammar {
    literals: Vec<(String, Terminal)>,
    tokens: HashMap<u32, Terminal>,
    turn_boundaries: Vec<u32>,
}

impl Grammar {
    pub(super) fn new(tokenizer: &Tokenizer) -> Self {
        let mut literals: Vec<(String, Terminal)> = LITERALS
            .iter()
            .map(|&(text, terminal)| (text.to_owned(), terminal))
            .collect();
        let mut tokens: HashMap<u32, Terminal> = LITERALS
            .iter()
            .filter(|(_, terminal)| terminal.is_token())
            .filter_map(|&(text, terminal)| Some((tokenizer.special_id(text)?, terminal)))
            .collect();
        for &id in tokenizer.all_special_ids() {
            let text = tokenizer.decode(&[id]).unwrap_or_default();
            if !LITERALS.iter().any(|(literal, _)| *literal == text) {
                tokens.insert(id, Terminal::Drop);
                literals.push((text, Terminal::Drop));
            }
        }
        Self {
            literals,
            tokens,
            turn_boundaries: TURN_BOUNDARIES
                .iter()
                .filter_map(|name| tokenizer.special_id(name))
                .collect(),
        }
    }

    /// The terminal a token id stands for.
    pub(super) fn token(&self, id: u32) -> Option<Terminal> {
        self.tokens.get(&id).copied()
    }

    /// Whether a token id opens a tool call.
    pub(super) fn starts_call(&self, id: u32) -> bool {
        self.token(id) == Some(Terminal::ToolStart)
    }

    /// The longest literal `text` starts with, and its length.
    pub(super) fn literal_at(&self, text: &str) -> Option<(Terminal, usize)> {
        self.literals
            .iter()
            .filter(|(literal, _)| text.starts_with(literal.as_str()))
            .map(|(literal, terminal)| (*terminal, literal.len()))
            .max_by_key(|(_, len)| *len)
    }

    /// Whether more text could turn `text` as a whole into a literal.
    pub(super) fn is_open(&self, text: &str) -> bool {
        self.literals
            .iter()
            .any(|(literal, _)| literal.len() > text.len() && literal.starts_with(text))
    }

    /// Whether `text` starts with a literal or, at its end, with the
    /// beginning of one.
    pub(super) fn may_start(&self, text: &str) -> bool {
        self.literals
            .iter()
            .any(|(literal, _)| literal.starts_with(text) || text.starts_with(literal.as_str()))
    }

    /// `is_reasoning_end`: whether the text after `ids` is outside a thinking
    /// block. The newest marker or turn boundary decides; without a marker in
    /// the current turn it depends on whether the answer starts with one.
    pub(super) fn ends_reasoning(&self, ids: &[u32], thinking: bool) -> bool {
        for id in ids.iter().rev() {
            match self.token(*id) {
                Some(Terminal::ThinkEnd | Terminal::ToolStart) => return true,
                Some(Terminal::ThinkStart) => return !thinking,
                _ if self.turn_boundaries.contains(id) => return !thinking,
                _ => {}
            }
        }
        !thinking
    }

    /// `extract_content_ids`: the ids of the content in a step that ended
    /// the reasoning.
    pub(super) fn content_ids<'a>(&self, ids: &'a [u32]) -> &'a [u32] {
        let last_end = |&id: &u32| self.token(id) == Some(Terminal::ThinkEnd);
        if let Some(at) = ids.iter().rposition(last_end) {
            return &ids[at + 1..];
        }
        let turn = ids.iter().rposition(|id| self.turn_boundaries.contains(id));
        let turn = turn.map_or(0, |at| at + 1);
        let call = |&id: &u32| self.token(id) == Some(Terminal::ToolStart);
        match ids[turn..].iter().position(call) {
            Some(at) => &ids[turn + at..],
            None => ids,
        }
    }
}
