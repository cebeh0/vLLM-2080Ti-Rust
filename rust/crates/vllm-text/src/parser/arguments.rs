// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The arguments of a call, `<parameter=KEY>VALUE</parameter>` one after the
//! other, as a JSON object of strings (`_qwen3_arg_converter` and
//! `_param_value_extender` in `parser/qwen3.py`).
//!
//! The reference reads the tags with regular expressions that allow white
//! space inside them. They are matched by hand here: a pattern with
//! backtracking can run into its limit on a long argument.

use crate::pyjson::{Dict, Value};

/// What a text that starts with `<` is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tag {
    /// `<parameter=`, this many bytes long.
    Open(usize),
    /// `</parameter>`, this many bytes long.
    Close(usize),
    /// More text could make it one of the two.
    Partial,
    Other,
}

fn tag(text: &str) -> Tag {
    const NAME: &str = "parameter";
    let Some(rest) = text.strip_prefix('<') else {
        return Tag::Other;
    };
    let rest = rest.trim_start();
    let closing = rest.starts_with('/');
    let rest = if closing {
        rest[1..].trim_start()
    } else {
        rest
    };
    let Some(rest) = rest.strip_prefix(NAME) else {
        return if NAME.starts_with(rest) {
            Tag::Partial
        } else {
            Tag::Other
        };
    };
    let rest = rest.trim_start();
    if rest.is_empty() {
        return Tag::Partial;
    }
    let len = text.len() - rest.len() + 1;
    match rest.as_bytes()[0] {
        b'>' if closing => Tag::Close(len),
        b'=' if !closing => Tag::Open(len),
        _ => Tag::Other,
    }
}

/// The first `<parameter=` or `</parameter>` of `text` and where it starts.
fn find_tag(text: &str, wanted: impl Fn(Tag) -> bool) -> Option<(usize, Tag)> {
    text.match_indices('<')
        .map(|(at, _)| (at, tag(&text[at..])))
        .find(|(_, tag)| wanted(*tag))
}

fn is_open(tag: Tag) -> bool {
    matches!(tag, Tag::Open(_))
}

/// Whether the tag ends the value before it.
fn ends_value(tag: Tag) -> bool {
    matches!(tag, Tag::Open(_) | Tag::Close(_))
}

/// Without the newlines the chat template puts around a value.
fn unwrap_newlines(value: &str) -> &str {
    let value = value.strip_prefix('\n').unwrap_or(value);
    value.strip_suffix('\n').unwrap_or(value)
}

struct Params {
    closed: Dict,
    /// Key and raw value of a parameter that is still open at the end.
    open: Option<(String, String)>,
}

fn parse(raw: &str, partial: bool) -> Params {
    let mut closed = Dict::new();
    let mut outside = String::new();
    let mut at = 0;
    while let Some((start, Tag::Open(len))) = find_tag(&raw[at..], is_open) {
        let key_at = at + start + len;
        // Without an end for this parameter there is none for a later one.
        let Some(key_len) = raw[key_at..].find('>') else {
            break;
        };
        let value_at = key_at + key_len + 1;
        let Some((value_len, end)) = find_tag(&raw[value_at..], ends_value) else {
            break;
        };
        let key = raw[key_at..key_at + key_len].trim_start();
        let value = &raw[value_at..value_at + value_len];
        closed.insert(key, unwrap_newlines(value).into());
        outside.push_str(&raw[at..at + start]);
        at = value_at + value_len;
        if let Tag::Close(len) = end {
            at += len;
        }
    }
    let open = partial.then(|| open_param(outside + &raw[at..])).flatten();
    Params { closed, open }
}

/// `_PARTIAL_PARAM_RE`: the first parameter with a key; everything after it
/// is its value.
fn open_param(text: String) -> Option<(String, String)> {
    let mut at = 0;
    while let Some((start, Tag::Open(len))) = find_tag(&text[at..], is_open) {
        let key_at = at + start + len;
        let key = &text[key_at..key_at + text[key_at..].find('>')?];
        let name = match key.trim_start() {
            // The key needs one character, white space if there is no other.
            "" => key.chars().next_back().map(String::from),
            name => Some(name.to_owned()),
        };
        if let Some(name) = name {
            return Some((name, text[key_at + key.len() + 1..].to_owned()));
        }
        at += start + 1;
    }
    None
}

/// The JSON of the raw arguments. With `partial` an open parameter counts
/// with the value it has so far.
pub(super) fn to_json(raw: &str, partial: bool) -> String {
    let Params { mut closed, open } = parse(raw, partial);
    if let Some((key, value)) = open {
        closed.insert(key, unwrap_newlines(&value).into());
    }
    Value::Dict(closed).dumps()
}

/// Turns more text of an open value into more of its JSON string, so that a
/// long value is not converted again with every step.
#[derive(Debug)]
pub(super) struct ValueExtender {
    /// The end of the text, if it may be the beginning of the value's end.
    window: String,
    started: bool,
    /// The value ends with a newline that may be the one before its end.
    newline_held: bool,
}

impl ValueExtender {
    /// `None` if the arguments do not end in an open value, or if that value
    /// replaces an earlier one with the same key.
    pub(super) fn new(raw: &str) -> Option<Self> {
        let Params { closed, open } = parse(raw, true);
        let (_, value) = open.filter(|(key, _)| !closed.contains_key(key))?;
        Some(Self {
            window: end_window(&value).to_owned(),
            started: !value.is_empty(),
            newline_held: value.ends_with('\n') && value != "\n",
        })
    }

    /// The JSON to append for `delta`, which is not empty, or `None` if it ends
    /// the value.
    pub(super) fn extend(&mut self, delta: &str) -> Option<String> {
        let seen = std::mem::take(&mut self.window) + delta;
        if find_tag(&seen, ends_value).is_some() {
            return None;
        }
        self.window = end_window(&seen).to_owned();
        let mut text = String::new();
        if self.newline_held {
            text.push('\n');
        }
        text.push_str(delta);
        let mut text = text.as_str();
        if !self.started {
            self.started = true;
            text = text.strip_prefix('\n').unwrap_or(text);
        }
        self.newline_held = text.ends_with('\n');
        let text = text.strip_suffix('\n').unwrap_or(text);
        let json = Value::from(text).dumps();
        Some(json[1..json.len() - 1].to_owned())
    }
}

/// The end of `text` that may still grow into the end of a value.
fn end_window(text: &str) -> &str {
    let tail = &text[text.rfind('<').unwrap_or(text.len())..];
    if tag(tail) == Tag::Partial {
        tail
    } else {
        ""
    }
}
