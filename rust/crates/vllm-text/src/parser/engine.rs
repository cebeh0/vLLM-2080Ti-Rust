// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Events to messages (`parser/engine/parser_engine.py` with the settings of
//! `qwen3_config`).

use std::sync::Arc;

use super::arguments::{self, ValueExtender};
use super::events::{Event, EventEngine};
use super::grammar::{Grammar, State};
use super::message::{DeltaFunctionCall, DeltaMessage, DeltaToolCall, ToolCall};
use super::schema::ToolSchemas;
use super::{random_id, ParserError};
use crate::pyjson::{self, is_space, JsonError, Value};
use crate::tokenizer::Tokenizer;

/// A tool call as far as it has been read.
#[derive(Debug, Default)]
struct Slot {
    id: String,
    name: String,
    /// The arguments as the model writes them.
    raw: String,
    /// The name has been streamed.
    name_sent: bool,
    /// See [`ToolSchemas::string_keys`].
    string_keys: Option<Vec<String>>,
    /// The JSON of the arguments streamed so far.
    sent: String,
    extender: Option<ValueExtender>,
    /// The open value is a string that streams.
    open_value_streams: bool,
}

/// The parts of a complete text.
#[derive(Debug, Default)]
pub(super) struct Parsed {
    pub(super) content: Option<String>,
    pub(super) tool_calls: Vec<ToolCall>,
}

/// Reads one answer, whole or in steps.
#[derive(Debug)]
pub(super) struct ParserEngine {
    events: EventEngine,
    tools: Arc<ToolSchemas>,
    reasoning_ended: bool,
    /// `tool_choice` is `none`: calls are read and dropped.
    pub(super) suppress_tools: bool,
    slots: Vec<Slot>,
    /// Content that waits: white space at the start, which goes if a tool
    /// call follows, and text after a call that has not been announced.
    deferred: String,
    content_started: bool,
}

impl ParserEngine {
    pub(super) fn new(
        tokenizer: &Arc<Tokenizer>,
        grammar: &Arc<Grammar>,
        tools: Arc<ToolSchemas>,
        state: State,
    ) -> Self {
        Self {
            events: EventEngine::new(grammar.clone(), tokenizer.clone(), state),
            tools,
            reasoning_ended: false,
            suppress_tools: false,
            slots: Vec::new(),
            deferred: String::new(),
            content_started: false,
        }
    }

    /// The reasoning is over: a marker has ended it.
    pub(super) fn reasoning_ended(&self) -> bool {
        self.reasoning_ended
    }

    pub(super) fn reasoning_tokens(&self) -> usize {
        self.events.reasoning_tokens()
    }

    pub(super) fn set_skip_tools(&mut self) {
        self.events.skip_tools = true;
    }

    pub(super) fn set_skip_reasoning(&mut self) {
        self.events.skip_reasoning = true;
    }

    /// The next step of a stream.
    pub(super) fn step(
        &mut self,
        text: &str,
        ids: &[u32],
    ) -> Result<Option<DeltaMessage>, ParserError> {
        let events = self.events.feed(text, ids);
        self.delta(events, false)
    }

    /// What is left at the end of a stream.
    pub(super) fn finish(&mut self) -> Result<Option<DeltaMessage>, ParserError> {
        let events = self.events.finish();
        self.delta(events, true)
    }

    fn read_all(&mut self, text: &str, ids: &[u32]) -> Vec<Event> {
        let mut events = self.events.feed(text, ids);
        events.extend(self.events.finish());
        events
    }

    /// Reasoning and content of a complete answer.
    pub(super) fn split_reasoning(&mut self, text: &str) -> (Option<String>, Option<String>) {
        let mut reasoning = String::new();
        let mut content = String::new();
        for event in self.read_all(text, &[]) {
            match event {
                Event::Reasoning(text) => reasoning.push_str(&text),
                Event::Text(text) => content.push_str(&text),
                _ => {}
            }
        }
        (filled(reasoning), filled(content))
    }

    /// `_single_pass_parse`.
    pub(super) fn parse(&mut self, text: &str, ids: &[u32]) -> Result<Parsed, ParserError> {
        let events = self.read_all(text, ids);
        let delta = self.delta(events, true)?;
        let tool_calls = self.tool_calls()?;
        let mut content = delta.and_then(|d| d.content).flatten();
        if !tool_calls.is_empty() {
            content = content.and_then(|c| filled(c.trim_matches(is_space).to_owned()));
        }
        Ok(Parsed {
            content,
            tool_calls,
        })
    }

    /// `_events_to_delta`.
    fn delta(
        &mut self,
        events: Vec<Event>,
        last: bool,
    ) -> Result<Option<DeltaMessage>, ParserError> {
        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<DeltaToolCall> = Vec::new();
        let deferred_before = self.deferred.len();
        let mut saw_tool = false;
        for event in events {
            match event {
                Event::Text(text) if saw_tool => self.deferred.push_str(&text),
                Event::Text(text) => content.push_str(&text),
                Event::Reasoning(text) => reasoning.push_str(&text),
                Event::ReasoningEnd => self.reasoning_ended = true,
                _ if self.suppress_tools => {}
                Event::ToolStart(tool) => {
                    saw_tool = true;
                    if self.slots.len() <= tool {
                        self.slots.resize_with(tool + 1, Slot::default);
                    }
                }
                Event::ToolName(tool, text) => {
                    saw_tool = true;
                    self.slots[tool].name.push_str(&text);
                }
                Event::Arguments(tool, text) => {
                    saw_tool = true;
                    self.arguments(tool, &text, &mut calls)?;
                }
                Event::ToolEnd(tool) => {
                    saw_tool = true;
                    self.end_tool(tool, &mut calls)?;
                }
            }
        }
        let calls = join_calls(calls);

        if calls.is_empty() {
            // Content from earlier steps comes first, what followed the call
            // of this step last.
            let mut before = std::mem::take(&mut self.deferred);
            let after = before.split_off(deferred_before);
            content = before + &content + &after;
        }
        if !self.content_started && !content.is_empty() {
            if !content.chars().all(is_space) {
                self.content_started = true;
            } else if !self.slots.is_empty() {
                content.clear();
            } else if !last {
                self.deferred = std::mem::take(&mut content);
            }
        }

        let delta = DeltaMessage {
            role: None,
            content: filled(content).map(Some),
            reasoning: filled(reasoning).map(Some),
            tool_calls: calls,
        };
        Ok((delta != DeltaMessage::default()).then_some(delta))
    }

    /// `_handle_arg_chunk`. The name goes out with the first piece of the
    /// arguments, these from the next piece on.
    fn arguments(
        &mut self,
        tool: usize,
        text: &str,
        calls: &mut Vec<DeltaToolCall>,
    ) -> Result<(), ParserError> {
        let slot = &mut self.slots[tool];
        slot.raw.push_str(text);
        if slot.name_sent {
            if !text.is_empty() {
                calls.extend(
                    self.more_arguments(tool, text)?
                        .map(|json| arguments_of(tool, json)),
                );
            }
            return Ok(());
        }
        let name = if !slot.name.is_empty() {
            Some(slot.name.clone())
        } else if !text.is_empty() {
            name_in_json(&slot.raw)
        } else {
            None
        };
        if let Some(name) = name {
            calls.push(self.announce(tool, name, None)?);
        }
        Ok(())
    }

    /// `_handle_tool_end`.
    fn end_tool(&mut self, tool: usize, calls: &mut Vec<DeltaToolCall>) -> Result<(), ParserError> {
        let rest = self.last_arguments(tool)?;
        let slot = &self.slots[tool];
        if slot.name_sent {
            calls.extend(rest.map(|json| arguments_of(tool, json)));
            return Ok(());
        }
        let name = filled(slot.name.clone()).or_else(|| name_in_json(&slot.raw));
        if let Some(name) = name {
            calls.push(self.announce(tool, name, rest)?);
        }
        Ok(())
    }

    /// The first delta of a call.
    fn announce(
        &mut self,
        tool: usize,
        name: String,
        arguments: Option<String>,
    ) -> Result<DeltaToolCall, ParserError> {
        let string_keys = self.tools.string_keys(&name)?;
        let slot = &mut self.slots[tool];
        slot.name.clone_from(&name);
        slot.name_sent = true;
        slot.string_keys = string_keys;
        slot.id = tool_call_id();
        Ok(DeltaToolCall {
            id: Some(slot.id.clone()),
            kind: Some("function"),
            index: tool,
            function: DeltaFunctionCall {
                name: Some(name),
                arguments,
            },
        })
    }

    /// `_compute_arg_delta`: the JSON that `text`, already part of the raw
    /// arguments, adds for sure.
    fn more_arguments(&mut self, tool: usize, text: &str) -> Result<Option<String>, ParserError> {
        let slot = &mut self.slots[tool];
        if let Some(extender) = &mut slot.extender {
            if let Some(more) = extender.extend(text) {
                if more.is_empty() || !slot.open_value_streams {
                    return Ok(None);
                }
                slot.sent.push_str(&more);
                return Ok(Some(more));
            }
        }
        let json = arguments::to_json(&slot.raw, true);
        let mut json = self.tools.fix_types(json, &slot.name)?;
        let (len, streams) = stable_prefix(&json, slot.string_keys.as_deref());
        if len == 0 {
            return Ok(None);
        }
        json.truncate(len);
        slot.extender = ValueExtender::new(&slot.raw);
        let Some(more) = json.strip_prefix(slot.sent.as_str()) else {
            // A repeated key replaced a value that is already out.
            slot.open_value_streams = false;
            return Ok(None);
        };
        let more = filled(more.to_owned());
        slot.open_value_streams = streams;
        slot.sent = json;
        Ok(more)
    }

    /// `_flush_arg_converter`: what the finished arguments add.
    fn last_arguments(&mut self, tool: usize) -> Result<Option<String>, ParserError> {
        let slot = &mut self.slots[tool];
        let json = arguments::to_json(&slot.raw, false);
        let json = self.tools.fix_types(json, &slot.name)?;
        let Some(more) = json.strip_prefix(slot.sent.as_str()) else {
            return Ok(None);
        };
        let more = filled(more.to_owned());
        if more.is_some() {
            slot.sent = json;
        }
        Ok(more)
    }

    /// `_build_extracted_result`: the calls of a complete text.
    fn tool_calls(&mut self) -> Result<Vec<ToolCall>, ParserError> {
        let mut calls = Vec::new();
        for slot in &mut self.slots {
            let mut name = slot.name.trim_matches(is_space).to_owned();
            let raw = slot.raw.trim_matches(is_space);
            let arguments = if raw.is_empty() {
                "{}".into()
            } else if name.is_empty() {
                let (json_name, arguments) = name_and_arguments(raw)?;
                name = json_name;
                arguments
            } else {
                arguments::to_json(&slot.raw, false)
            };
            if name.is_empty() {
                continue;
            }
            if slot.id.is_empty() {
                slot.id = tool_call_id();
            }
            calls.push(ToolCall {
                id: slot.id.clone(),
                arguments: self.tools.fix_types(arguments, &name)?,
                name,
            });
        }
        Ok(calls)
    }
}

fn filled(text: String) -> Option<String> {
    (!text.is_empty()).then_some(text)
}

/// `make_tool_call_id`.
fn tool_call_id() -> String {
    format!("chatcmpl-tool-{}", random_id())
}

fn arguments_of(tool: usize, json: String) -> DeltaToolCall {
    DeltaToolCall {
        id: None,
        kind: None,
        index: tool,
        function: DeltaFunctionCall {
            name: None,
            arguments: Some(json),
        },
    }
}

/// One delta per call: later ones of the same call only add arguments.
fn join_calls(calls: Vec<DeltaToolCall>) -> Vec<DeltaToolCall> {
    let mut joined: Vec<DeltaToolCall> = Vec::new();
    for call in calls {
        match joined.iter_mut().find(|c| c.index == call.index) {
            Some(first) => {
                if let Some(more) = call.function.arguments {
                    let arguments = &mut first.function.arguments;
                    arguments.get_or_insert_with(String::new).push_str(&more);
                }
            }
            None => joined.push(call),
        }
    }
    joined
}

/// `_try_extract_name`: the first `"name": "..."` in arguments that are JSON.
fn name_in_json(raw: &str) -> Option<String> {
    const KEY: &str = "\"name\"";
    raw.match_indices(KEY)
        .find_map(|(at, _)| {
            let rest = raw[at + KEY.len()..].trim_start().strip_prefix(':')?;
            let rest = rest.trim_start().strip_prefix('"')?;
            Some(&rest[..rest.find('"')?])
        })
        .and_then(|name| filled(name.to_owned()))
}

/// `_extract_name_and_args`: a call written as JSON. The name is empty if the
/// text is none.
fn name_and_arguments(raw: &str) -> Result<(String, String), ParserError> {
    let mut call = match pyjson::loads(raw) {
        Ok(Value::Dict(call)) => call,
        Err(e @ JsonError::IntDigits(_)) => return Err(ParserError::Json(e)),
        _ => return Ok((String::new(), raw.to_owned())),
    };
    let name = match call.remove("name") {
        Some(Value::Str(name)) => name,
        Some(other) if other.truthy() => return Err(ParserError::Name(other)),
        _ => String::new(),
    };
    let arguments = ["arguments", "parameters"]
        .into_iter()
        .find_map(|key| call.remove(key));
    let arguments = match arguments {
        Some(Value::Str(text)) => text,
        Some(value) => value.dumps(),
        None => Value::Dict(call).dumps(),
    };
    Ok((name, arguments))
}

/// `_safe_arg_prefix`: the length of the JSON object's text that later
/// arguments will not change, and whether it ends inside a string that can
/// grow. Up to the last value everything stays; of the last one only a string
/// does, and only if its parameter is always a string.
fn stable_prefix(json: &str, string_keys: Option<&[String]>) -> (usize, bool) {
    let bytes = json.as_bytes();
    // The last colon of the object itself, and the string before it.
    let mut last = None;
    let mut string = "";
    let mut depth = 0i32;
    let mut at = 0;
    while at < bytes.len() {
        match bytes[at] {
            b'"' => {
                let end = string_end(bytes, at + 1);
                string = &json[at + 1..end];
                at = end;
            }
            b'{' | b'[' => depth += 1,
            b'}' | b']' => depth -= 1,
            b':' if depth == 1 => last = Some((at, string)),
            _ => {}
        }
        at += 1;
    }
    let Some((colon, key)) = last else {
        return (0, false);
    };
    let is_blank = |b: &&u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r');
    let value = colon + 1 + bytes[colon + 1..].iter().take_while(is_blank).count();
    let may_stream = string_keys.map_or(true, |keys| keys.iter().any(|k| k == key));
    if bytes.get(value) == Some(&b'"') && may_stream {
        (string_end(bytes, value + 1), true)
    } else {
        (value, false)
    }
}

/// Where the string that starts at `at` has its closing quote, or the end.
fn string_end(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() && bytes[at] != b'"' {
        at += if bytes[at] == b'\\' { 2 } else { 1 };
    }
    at.min(bytes.len())
}
