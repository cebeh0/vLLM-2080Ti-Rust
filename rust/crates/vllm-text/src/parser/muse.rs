// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Answers of Muse Glimmer 1.5 (`reasoning/muse_reasoning_parser.py` and
//! `tool_parsers/muse_tool_parser.py` in their Glimmer profile, driven by
//! `DelegatingParser`, `parser/abstract_parser.py`).
//!
//! The model writes messages with a recipient:
//!
//! ```text
//! to=self<|message|>reasoning<|eom|>
//! <|start|>assistant to=get_weather<|message|><atem:function_calls>
//! <atem:invoke name="get_weather">
//! <atem:parameter name="city">Berlin</atem:parameter>
//! </atem:invoke>
//! </atem:function_calls><|eom|>
//! <|start|>assistant to=user<|message|>answer<|eot|>
//! ```
//!
//! The reference works on the text, with regular expressions, and looks at
//! the whole answer again with every piece of a stream. What it makes of
//! damaged answers follows from these expressions, so each function here
//! names the one it stands for. They are written out because Rust's
//! expressions would need backtracking, too, and that has a limit.

use std::borrow::Cow;
use std::sync::{Arc, OnceLock};

use fancy_regex::Regex;

use super::message::append;
use super::schema::ToolSchemas;
use super::{
    tool_call_id, DeltaFunctionCall, DeltaMessage, DeltaToolCall, ParserConfig, ToolCall, ToolMode,
};
use crate::detokenizer::REPLACEMENT;
use crate::pyjson::{self, is_space, Dict, JsonError, Value};
use crate::tokenizer::Tokenizer;

const EOM: &str = "<|eom|>";
const EOT: &str = "<|eot|>";
const START: &str = "<|start|>";
const MESSAGE: &str = "<|message|>";
const MARKERS: [&str; 4] = [EOM, EOT, START, MESSAGE];
const REASONING: &str = "to=self<|message|>";
const ANSWER: &str = "to=user<|message|>";
const TURN: &str = "<|start|>assistant";
const CALLS: &str = "<atem:function_calls>";
const INVOKE: &str = "<atem:invoke";
const INVOKE_END: &str = "</atem:invoke>";
const PARAMETER: &str = "<atem:parameter";
const PARAMETER_END: &str = "</atem:parameter>";

fn has_calls(text: &str) -> bool {
    text.contains(INVOKE) || text.contains(CALLS)
}

fn find_from(text: &str, what: &str, from: usize) -> Option<usize> {
    text[from..].find(what).map(|at| from + at)
}

/// `text[n:]` in Python, which counts characters.
fn skip_chars(text: &str, n: usize) -> &str {
    text.char_indices()
        .nth(n)
        .map_or("", |(start, _)| &text[start..])
}

// ------------------------------------------------------------- reasoning

/// `to=<recipient><|message|>`.
struct ChannelHeader<'a> {
    start: usize,
    end: usize,
    recipient: &'a str,
}

/// `_CHANNEL_HEADER_RE`: the first header from `from` on.
fn channel_header(text: &str, from: usize) -> Option<ChannelHeader<'_>> {
    let mut search = from;
    while let Some(at) = find_from(text, MESSAGE, search) {
        // A recipient has no white space and no "<".
        let before = &text[from..at];
        let word = before.trim_end_matches(|c: char| !c.is_whitespace() && c != '<');
        let word = from + word.len();
        if let Some(to) = text[word..at].find("to=") {
            let recipient = &text[word + to + 3..at];
            if !recipient.is_empty() {
                return Some(ChannelHeader {
                    start: word + to,
                    end: at + MESSAGE.len(),
                    recipient,
                });
            }
        }
        search = at + MESSAGE.len();
    }
    None
}

/// Where a match of `(?:<\|start\|>assistant\s*)?to=self<\|message\|>` begins
/// whose second part is at `at`.
fn with_turn(text: &str, from: usize, at: usize) -> usize {
    let before = text[from..at].trim_end();
    before.strip_suffix(TURN).map_or(at, |b| from + b.len())
}

/// `_STRIP_REASONING_RE.sub("", text)`: without the reasoning that has an
/// end.
fn strip_reasoning(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let mut done = 0;
    while let Some(at) = find_from(text, REASONING, done) {
        let Some(end) = find_from(text, EOM, at + REASONING.len()) else {
            break;
        };
        out.push_str(&text[done..with_turn(text, done, at)]);
        done = end + EOM.len();
    }
    if done == 0 {
        return text.into();
    }
    out.push_str(&text[done..]);
    out.into()
}

/// Reasoning without an end: up to the next header or the end of the text.
/// Returns the end of its text, or nothing if it does have an end.
fn open_reasoning(text: &str, body: usize) -> Option<usize> {
    let end = channel_header(text, body).map_or(text.len(), |next| next.start);
    (!text[body..end].contains(EOM)).then_some(end)
}

/// `_STRIP_OPEN_REASONING_RE.sub("", text)`.
fn strip_open_reasoning(text: &str) -> Cow<'_, str> {
    let mut out = String::new();
    let (mut done, mut search) = (0, 0);
    while let Some(at) = find_from(text, REASONING, search) {
        match open_reasoning(text, at + REASONING.len()) {
            Some(end) => {
                out.push_str(&text[done..with_turn(text, done, at)]);
                (done, search) = (end, end);
            }
            None => search = at + 1,
        }
    }
    if done == 0 {
        return text.into();
    }
    out.push_str(&text[done..]);
    out.into()
}

/// `_tool_channel_remainder`: the current turn from the first message to a
/// tool on, with its header.
fn tool_messages(text: &str) -> Option<String> {
    let turn = match text.rfind(TURN) {
        Some(at) => &text[at + TURN.len()..],
        None => text,
    };
    let turn = strip_reasoning(turn);
    let turn = strip_open_reasoning(&turn);
    let mut from = 0;
    while let Some(header) = channel_header(&turn, from) {
        if !matches!(header.recipient, "self" | "user") {
            return Some(turn[header.start..].to_owned());
        }
        from = header.end;
    }
    None
}

/// `is_reasoning_end`: whether the model has begun to call a tool. An answer
/// to the user does not end the reasoning.
fn ends_reasoning(text: &str) -> bool {
    tool_messages(text).is_some_and(|messages| has_calls(&messages))
}

/// `_classify_bodies`: the reasoning and the content so far.
fn classify(text: &str) -> (String, String) {
    let (mut reasoning, mut content) = (String::new(), String::new());
    let mut from = 0;
    while let Some(header) = channel_header(text, from) {
        let end = [EOM, EOT]
            .iter()
            .filter_map(|marker| Some((find_from(text, marker, header.end)?, marker.len())))
            .chain(channel_header(text, header.end).map(|next| (next.start, 0)))
            .min();
        let (mut body, next) = match end {
            Some((end, marker)) => (&text[header.end..end], end + marker),
            None => (trim_open(&text[header.end..]), text.len()),
        };
        if header.recipient == "user" && has_calls(body) {
            body = "";
        }
        match header.recipient {
            "self" => reasoning.push_str(body),
            "user" => content.push_str(body),
            _ => {}
        }
        from = next;
    }
    (reasoning, content)
}

/// `_trim_open_body`: keeps back what may become a marker or a header.
fn trim_open(mut body: &str) -> &str {
    loop {
        let before = body.len();
        let marker = MARKERS.iter().find_map(|marker| {
            (1..marker.len())
                .rev()
                .find_map(|n| body.strip_suffix(&marker[..n]))
        });
        body = marker.unwrap_or(body);
        // `[\s](?:t|to|to=[^\s<]*)$`; `$` is also in front of a last newline.
        let line = body.strip_suffix('\n').unwrap_or(body);
        if let Some((at, _)) = line.char_indices().rev().find(|(_, c)| c.is_whitespace()) {
            let word = line[at..].trim_start();
            let recipient = word.strip_prefix("to=");
            if matches!(word, "t" | "to") || recipient.is_some_and(|r| !r.contains('<')) {
                body = &body[..at];
            }
        }
        if body.len() == before {
            return body;
        }
    }
}

/// `extract_reasoning`: the reasoning and the rest of a complete answer.
fn split_reasoning(text: &str) -> (Option<String>, Option<String>) {
    // `_COLLAPSE_RE`: from the end of one reasoning to the start of the next.
    let mut collapsed = String::new();
    let mut done = 0;
    while let Some(eom) = find_from(text, EOM, done) {
        let Some(next) = find_from(text, REASONING, eom + EOM.len()) else {
            break;
        };
        collapsed.push_str(&text[done..eom]);
        collapsed.push('\n');
        done = next + REASONING.len();
    }
    collapsed.push_str(&text[done..]);

    let mut found = Vec::new();
    let mut from = 0;
    while let Some(at) = find_from(&collapsed, REASONING, from) {
        let body = at + REASONING.len();
        let Some(end) = find_from(&collapsed, EOM, body) else {
            break;
        };
        found.push(&collapsed[body..end]);
        from = end + EOM.len();
    }
    // The first reasoning without an end, `_OPEN_REASONING_RE`.
    let open = text.match_indices(REASONING).find_map(|(at, _)| {
        let body = at + REASONING.len();
        Some(&text[body..open_reasoning(text, body)?])
    });
    found.extend(open.filter(|open| !open.is_empty()));
    let reasoning = (!found.is_empty()).then(|| found.join("\n"));

    let filled = |text: &str| (!text.is_empty()).then(|| text.to_owned());
    let rest = strip_reasoning(text);
    let rest = strip_open_reasoning(&rest);
    if has_calls(&rest) {
        return (reasoning, filled(&rest));
    }
    if let Some(at) = text.find(ANSWER) {
        // `_CONTENT_RE`, whose `$` is in front of a last newline.
        let body = &text[at + ANSWER.len()..];
        let end = [EOM, EOT].iter().filter_map(|marker| body.find(marker));
        let body = match end.min() {
            Some(end) => &body[..end],
            None => body.strip_suffix('\n').unwrap_or(body),
        };
        return (reasoning, filled(body));
    }
    if text.contains(REASONING) {
        return (reasoning, None);
    }
    (None, filled(text))
}

// ----------------------------------------------------------------- tools

/// A message as the tool parser sees it.
struct Message<'a> {
    recipient: Option<&'a str>,
    body: &'a str,
    closed: bool,
}

/// `_MSG_HEADER_RE`: start, end and recipient of the first header from
/// `from` on. Everything in front of `<|message|>` can be missing.
fn message_header(text: &str, from: usize) -> Option<(usize, usize, Option<&str>)> {
    let at = find_from(text, MESSAGE, from)?;
    let before = &text[from..at];
    let is_name = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
    let to = before.trim_end_matches(is_name);
    let name = &before[to.len()..];
    let (head, recipient) = match to.strip_suffix("to=") {
        Some(head) if !name.is_empty() => (head, Some(name)),
        _ => (before, None),
    };
    let head = trim_spaces(head);
    let turn = head
        .strip_suffix("assistant")
        .and_then(|head| head.trim_end().strip_suffix(START));
    let start = turn.unwrap_or(head).len();
    Some((from + start, at + MESSAGE.len(), recipient))
}

/// Without the white space at the end, up to a newline (`[^\S\n]*`).
fn trim_spaces(text: &str) -> &str {
    text.trim_end_matches(|c: char| c.is_whitespace() && c != '\n')
}

/// `_iter_messages`.
fn messages(text: &str) -> Vec<Message<'_>> {
    let mut found = Vec::new();
    let mut from = 0;
    while let Some((_, start, recipient)) = message_header(text, from) {
        let end = [EOM, EOT]
            .iter()
            .filter_map(|marker| find_from(text, marker, start))
            .min();
        let mut closed = end.is_some();
        let mut body = &text[start..end.unwrap_or(text.len())];
        from = end.map_or(text.len(), |end| end + EOM.len());
        if let Some((next, ..)) = message_header(text, start) {
            if next < start + body.len() {
                body = &text[start..next];
                closed = false;
                from = next;
            }
        }
        // A header that is not complete yet.
        if let Some(at) = body.find(START) {
            body = &body[..at];
            closed = false;
        }
        found.push(Message {
            recipient,
            body,
            closed,
        });
    }
    found
}

/// `_visible_channels`: a text for the client, and whether its last message
/// still grows.
#[derive(Default)]
struct Channel {
    text: String,
    open: bool,
}

impl Channel {
    fn add(&mut self, message: &Message) {
        self.text.push_str(message.body);
        self.open = !message.closed;
    }

    /// What can go out now (`_safe_open_body`).
    fn safe(&self) -> &str {
        let text = &self.text;
        if !self.open {
            return text;
        }
        // `[^\S\n]+to=[A-Za-z0-9_.\-]*$`
        let line = text.strip_suffix('\n').unwrap_or(text);
        let is_name = |c: char| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | '-');
        if let Some(head) = line.trim_end_matches(is_name).strip_suffix("to=") {
            let start = trim_spaces(head);
            if start.len() < head.len() {
                return start;
            }
        }
        let longest = MARKERS.iter().map(|marker| marker.len()).max();
        (1..longest.unwrap_or(0))
            .rev()
            .find_map(|n| {
                let start = text.len().checked_sub(n)?;
                let tail = text.get(start..)?;
                let begins = MARKERS.iter().any(|marker| marker.starts_with(tail));
                begins.then(|| &text[..start])
            })
            .unwrap_or(text)
    }
}

/// The content and the reasoning of an answer.
fn visible(messages: &[Message]) -> (Channel, Channel) {
    let (mut content, mut reasoning) = (Channel::default(), Channel::default());
    for message in messages {
        match message.recipient {
            Some("self") => reasoning.add(message),
            None | Some("user") => content.add(message),
            _ => {}
        }
    }
    (content, reasoning)
}

/// `_extract_content`: the content, or a text that has no messages.
fn content_of(text: &str) -> Option<String> {
    let (content, reasoning) = visible(&messages(text));
    if !content.text.is_empty() {
        return Some(content.text);
    }
    let plain = reasoning.text.is_empty() && !text.contains(MESSAGE);
    (plain && !text.is_empty()).then(|| text.to_owned())
}

/// A call without its id.
#[derive(Debug, PartialEq, Eq)]
struct Call {
    name: String,
    arguments: String,
}

/// The reference fails on the arguments and then reads no call at all.
#[derive(Debug, PartialEq, Eq)]
struct Unreadable;

/// `_parse_tool_calls`: the complete calls in messages to a tool, or anywhere
/// in a text that has no messages.
fn calls_of(text: &str, tools: &ToolSchemas) -> Result<Vec<Call>, Unreadable> {
    let bodies: Vec<_> = messages(text)
        .iter()
        .filter(|message| !matches!(message.recipient, None | Some("self" | "user")))
        .map(|message| message.body)
        .collect();
    let scoped = if !bodies.is_empty() {
        bodies.join("\n")
    } else if !text.contains(MESSAGE) && has_calls(text) {
        text.to_owned()
    } else {
        return Ok(Vec::new());
    };

    // `_INVOKE_RE`
    let mut calls = Vec::new();
    let mut from = 0;
    while let Some(at) = find_from(&scoped, INVOKE, from) {
        let inside = at + INVOKE.len();
        if starts_with_word(&scoped[inside..]) {
            from = inside;
            continue;
        }
        let Some(end) = find_from(&scoped, INVOKE_END, inside) else {
            break;
        };
        from = end + INVOKE_END.len();
        calls.extend(call_of(&scoped[at..from], tools)?);
    }
    Ok(calls)
}

fn call_of(invoke: &str, tools: &ToolSchemas) -> Result<Option<Call>, Unreadable> {
    // `_NAME_RE`
    let name = invoke
        .match_indices(INVOKE)
        .find_map(|(at, tag)| name_attribute(invoke, at + tag.len()));
    let Some((name, _)) = name else {
        return Ok(None);
    };
    // `_PARAM_RE`
    let mut arguments = Dict::new();
    let mut from = 0;
    while let Some(at) = find_from(invoke, PARAMETER, from) {
        from = at + PARAMETER.len();
        let Some((key, after)) = name_attribute(invoke, from) else {
            continue;
        };
        let Some(value) = find_from(invoke, ">", after).map(|at| at + 1) else {
            break;
        };
        let Some(end) = find_from(invoke, PARAMETER_END, value) else {
            break;
        };
        arguments.insert(key, value_of(&invoke[value..end])?);
        from = end + PARAMETER_END.len();
    }
    Ok(Some(Call {
        name: tool_name(name, tools).to_owned(),
        arguments: Value::Dict(arguments).dumps(),
    }))
}

/// `\b[^>]*?\bname="([^"]+)"` right behind a tag's name: the attribute and
/// where its text goes on.
fn name_attribute(text: &str, from: usize) -> Option<(&str, usize)> {
    const NAME: &str = "name=\"";
    if starts_with_word(&text[from..]) {
        return None;
    }
    let tag_end = find_from(text, ">", from).unwrap_or(text.len());
    let mut search = from;
    loop {
        let at = find_from(text, NAME, search).filter(|&at| at <= tag_end)?;
        search = at + 1;
        let start = at + NAME.len();
        // Without a second quote there is none for a later attribute either.
        let end = find_from(text, "\"", start)?;
        let in_word = at == from || text[..at].chars().next_back().is_some_and(is_word);
        if !in_word && end > start {
            return Some((&text[start..end], end + 1));
        }
    }
}

fn starts_with_word(text: &str) -> bool {
    text.chars().next().is_some_and(is_word)
}

/// `\w`.
fn is_word(c: char) -> bool {
    static WORD: OnceLock<Regex> = OnceLock::new();
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    let word = WORD.get_or_init(|| Regex::new(r"\w").expect("a valid character class"));
    word.is_match(c.encode_utf8(&mut [0; 4])).unwrap_or(false)
}

/// `_normalize_name`: a tool registered as `f` that is called `f.f`.
fn tool_name<'a>(name: &'a str, tools: &ToolSchemas) -> &'a str {
    match name.split_once('.') {
        Some((head, tail)) if head == tail && !tools.has(name) && tools.has(head) => head,
        _ => name,
    }
}

/// `_decode_value`: JSON where it is JSON, else the text.
fn value_of(raw: &str) -> Result<Value, Unreadable> {
    match pyjson::loads(raw) {
        Ok(value) => Ok(value),
        Err(JsonError::Syntax { .. } | JsonError::IntDigits(_)) => Ok(raw.into()),
        // Python's `RecursionError`.
        Err(JsonError::Depth) => Err(Unreadable),
    }
}

// ---------------------------------------------------------------- driver

/// The parts of a complete answer, before the request's wishes apply.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Parts {
    pub reasoning: Option<String>,
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
}

/// `DelegatingParser.parse`.
pub(super) fn parse(
    config: ParserConfig,
    mode: ToolMode,
    tools: &ToolSchemas,
    text: &str,
) -> Parts {
    let (reasoning, content) = if config.reasoning {
        split_reasoning(text)
    } else {
        (None, Some(text.to_owned()))
    };
    let mut parts = Parts {
        reasoning,
        content,
        tool_calls: Vec::new(),
    };
    if !config.tools || mode == ToolMode::None {
        return parts;
    }
    let is_blank = |text: &str| text.chars().all(is_space);
    let text = parts.content.as_deref().unwrap_or_default();
    let calls = calls_of(text, tools).unwrap_or_default();
    if !calls.is_empty() {
        parts.content = content_of(text).filter(|content| !is_blank(content));
        parts.tool_calls = calls
            .into_iter()
            .map(|call| ToolCall {
                id: tool_call_id(),
                name: call.name,
                arguments: call.arguments,
            })
            .collect();
    } else if mode.is_forced() && is_blank(text) {
        parts.content = None;
    }
    parts
}

/// `DelegatingParser.parse_delta` for one streamed answer.
#[derive(Debug)]
pub(super) struct MuseStream {
    tokenizer: Arc<Tokenizer>,
    config: ParserConfig,
    mode: ToolMode,
    tools: Arc<ToolSchemas>,
    /// A tool is called: from here on the tool parser reads the answer.
    reasoning_ended: bool,
    /// What the parser in charge has seen.
    text: String,
    /// The answer by its tokens. It can be ahead of `text`, where a stop
    /// string holds some back; it decides when the reasoning ends.
    token_text: String,
    /// The bytes of a character that is not complete yet.
    token_rest: Vec<u8>,
    /// The reasoning and the content the reasoning parser has sent.
    sent_reasoning: String,
    sent_content: String,
    handed_over: bool,
    /// Characters, and calls, the tool parser has sent.
    streamed_reasoning: usize,
    streamed_content: usize,
    streamed_calls: usize,
}

impl MuseStream {
    pub(super) fn new(
        tokenizer: Arc<Tokenizer>,
        config: ParserConfig,
        mode: ToolMode,
        tools: Arc<ToolSchemas>,
        prompt: &[u32],
    ) -> Self {
        Self {
            reasoning_ended: !config.reasoning || prompt_ends_reasoning(&tokenizer, prompt),
            tokenizer,
            config,
            mode,
            tools,
            text: String::new(),
            token_text: String::new(),
            token_rest: Vec::new(),
            sent_reasoning: String::new(),
            sent_content: String::new(),
            handed_over: false,
            streamed_reasoning: 0,
            streamed_content: 0,
            streamed_calls: 0,
        }
    }

    pub(super) fn step(&mut self, text: &str, ids: &[u32], last: bool) -> Option<DeltaMessage> {
        if self.reasoning_ended && !self.config.tools {
            // No parser is left: the text as it is.
            return Some(DeltaMessage::of_content(text));
        }
        let mut delta = None;
        let mut new = Cow::Borrowed(text);
        let mut is_first = self.text.is_empty();
        self.text.push_str(text);
        if !self.reasoning_ended {
            delta = self.reasoning_step();
            if self.tokens_end_reasoning(ids) {
                self.reasoning_ended = true;
                // Only what this step returned goes on to the tool parser.
                let rest = delta.as_ref().and_then(|d| d.content.clone().flatten());
                self.text = rest.unwrap_or_default();
                new = Cow::Owned(self.text.clone());
                is_first = true;
            }
        }
        if self.reasoning_ended && self.config.tools {
            let reasoning = delta.filter(DeltaMessage::has_reasoning);
            delta = if self.mode == ToolMode::None {
                (!new.is_empty()).then(|| DeltaMessage::of_content(new))
            } else {
                self.tool_step(is_first)
            };
            if let Some(DeltaMessage { reasoning, .. }) = reasoning {
                let delta = delta.get_or_insert_with(DeltaMessage::default);
                if !delta.has_reasoning() {
                    delta.reasoning = reasoning;
                }
            }
        }
        if last && !self.reasoning_ended {
            // `get_streaming_fallback_content`
            let (_, content) = classify(&self.text);
            let rest = skip_chars(&content, self.sent_content.chars().count());
            if !rest.is_empty() {
                let delta = delta.get_or_insert_with(DeltaMessage::default);
                append(&mut delta.content, Some(Some(rest.to_owned())));
            }
        }
        delta
    }

    /// `is_reasoning_end_streaming` on all tokens so far.
    fn tokens_end_reasoning(&mut self, ids: &[u32]) -> bool {
        for &id in ids {
            let bytes = self.tokenizer.token_bytes(id).unwrap_or_default();
            self.token_rest.extend_from_slice(bytes);
        }
        let rest = String::from_utf8_lossy(&self.token_rest);
        let known = self.token_text.len();
        self.token_text.push_str(&rest);
        let ends = ends_reasoning(&self.token_text);
        if rest.ends_with(REPLACEMENT) {
            self.token_text.truncate(known);
        } else {
            self.token_rest.clear();
        }
        ends
    }

    /// `extract_reasoning_streaming`.
    fn reasoning_step(&mut self) -> Option<DeltaMessage> {
        fn news(sent: &mut String, now: String) -> Option<String> {
            let new = now.strip_prefix(&**sent)?.to_owned();
            *sent = now;
            (!new.is_empty()).then_some(new)
        }
        let (reasoning, content) = classify(&self.text);
        let reasoning = news(&mut self.sent_reasoning, reasoning);
        let content = news(&mut self.sent_content, content);
        if !self.handed_over {
            let messages = tool_messages(&self.text).filter(|messages| has_calls(messages));
            if messages.is_some() {
                self.handed_over = true;
                return Some(DeltaMessage {
                    reasoning: Some(reasoning),
                    content: Some(messages),
                    ..DeltaMessage::default()
                });
            }
        }
        (reasoning.is_some() || content.is_some()).then(|| DeltaMessage {
            reasoning: reasoning.map(Some),
            content: content.map(Some),
            ..DeltaMessage::default()
        })
    }

    /// `extract_tool_calls_streaming`.
    fn tool_step(&mut self, is_first: bool) -> Option<DeltaMessage> {
        if is_first {
            self.streamed_content = 0;
            self.streamed_reasoning = 0;
            self.streamed_calls = 0;
        }
        // Calls that cannot be read hold up the content, too.
        let calls = calls_of(&self.text, &self.tools).ok()?;
        let num_calls = calls.len();
        let (content, reasoning) = visible(&messages(&self.text));
        let (content, reasoning) = (content.safe(), reasoning.safe());
        let new = |text: &str, sent: usize| {
            let new = skip_chars(text, sent);
            (!new.is_empty()).then(|| Some(new.to_owned()))
        };
        let delta = DeltaMessage {
            role: None,
            content: new(content, self.streamed_content),
            reasoning: new(reasoning, self.streamed_reasoning),
            tool_calls: calls
                .into_iter()
                .enumerate()
                .skip(self.streamed_calls)
                .map(|(index, call)| DeltaToolCall {
                    id: Some(tool_call_id()),
                    kind: Some("function"),
                    index,
                    function: DeltaFunctionCall {
                        name: Some(call.name),
                        arguments: Some(call.arguments),
                    },
                })
                .collect(),
        };
        if delta == DeltaMessage::default() {
            return None;
        }
        self.streamed_content = content.chars().count();
        self.streamed_reasoning = reasoning.chars().count();
        self.streamed_calls = num_calls;
        Some(delta)
    }
}

/// `is_reasoning_end` on the prompt. Only the turn at its end counts, so a
/// long prompt is not decoded as a whole.
fn prompt_ends_reasoning(tokenizer: &Tokenizer, prompt: &[u32]) -> bool {
    let mut tokens = 64;
    loop {
        let tail = &prompt[prompt.len().saturating_sub(tokens)..];
        let text = tokenizer.decode(tail).unwrap_or_default();
        if tail.len() == prompt.len() || text.contains(TURN) {
            return ends_reasoning(&text);
        }
        tokens *= 16;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_those_of_unicode_16() {
        // Runs and characters. `\w` of the reference (Python's `regex`
        // 2026.11.15) has all of them and 17,559 more, which came with
        // Unicode 17 and 18.
        let mut is_before = false;
        let (mut runs, mut count) = (0, 0);
        for c in '\0'..=char::MAX {
            let is = is_word(c);
            runs += u32::from(is && !is_before);
            count += u32::from(is);
            is_before = is;
        }
        assert_eq!((runs, count), (796, 144_667));
    }

    #[test]
    fn headers() {
        let header = |text| channel_header(text, 0).map(|h| (h.start, h.recipient));
        assert_eq!(header("to=a<|message|>"), Some((0, "a")));
        assert_eq!(header("x to=to=a<|message|>"), Some((2, "to=a")));
        assert_eq!(header("to=<|message|> to=b<|message|>"), Some((15, "b")));
        assert_eq!(header("to=a b<|message|>"), None);
        assert_eq!(header("to=a<|messag"), None);

        let header = |text| message_header(text, 0).map(|(start, _, name)| (start, name));
        let turn = "x<|start|>\nassistant  to=f.g<|message|>";
        assert_eq!(header(turn), Some((1, Some("f.g"))));
        assert_eq!(header("ab \t<|message|>"), Some((2, None)));
        assert_eq!(header("a\n to=ü<|message|>"), Some((8, None)));
        assert_eq!(header("assistant<|message|>"), Some((9, None)));
    }

    #[test]
    fn open_ends_are_kept_back() {
        for (body, kept) in [
            ("a<", "a"),
            ("a<|eo", "a"),
            ("a to=skill<|mess", "a"),
            ("a t", "a"),
            ("a to\n", "a"),
            ("a tot", "a tot"),
            ("to=x", "to=x"),
            ("a\n\n", "a\n\n"),
        ] {
            assert_eq!(trim_open(body), kept, "{body:?}");
        }
    }
}
