// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// Derived from `encoding_qwen4.py` of Qwen/Qwen4-35B-A3B, Apache-2.0,
// Copyright 2026 Alibaba Cloud (Qwen Team).

//! The Qwen4 chat protocol (`Qwen4ChatEncoder`): messages and tools become a
//! list of segments, each tokenized on its own. Only the protocol's own text
//! may contain special tokens; what comes from the request cannot inject any.
//!
//! Training labels and the parser for finished answers are not ported; the
//! server path of the reference uses neither.

use std::collections::HashMap;

use crate::error::ClientError;
use crate::pyjson::{self, is_space, str_repr, Dict, JsonError, Value};

const ROLES: &str = "('system', 'user', 'assistant', 'tool')";
const EFFORTS: &str = "('xhigh', 'high', 'low', 'off')";

const IMAGE: &str = "<|vision_start|><|image_pad|><|vision_end|>";
const VIDEO: &str = "<|vision_start|><|video_pad|><|vision_end|>";
const AUDIO: &str = "<|audio_start|><|audio_pad|><|audio_end|>";

/// A run of text that is tokenized as one piece.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Segment {
    pub text: String,
    /// Protocol text: names of special tokens become those tokens.
    pub allow_special: bool,
}

/// The arguments of `Qwen4ChatEncoder.encode` besides messages and tools, as
/// Python values because the errors show them.
#[derive(Debug, Clone)]
pub struct EncodeOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: Value,
    pub reasoning_effort: Value,
    pub preserve_thinking: Value,
}

impl Default for EncodeOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: false,
            enable_thinking: Value::None,
            reasoning_effort: Value::None,
            preserve_thinking: Value::Bool(true),
        }
    }
}

/// `Qwen4ChatEncoder.encode`.
pub fn encode(
    messages: Vec<Dict>,
    tools: Option<&Value>,
    options: &EncodeOptions,
) -> Result<Vec<Segment>, ClientError> {
    let effort = effective_effort(&options.enable_thinking, &options.reasoning_effort)?;
    let messages = normalize_messages(messages, &options.preserve_thinking)?;
    let tools = normalize_tools(tools)?;

    // The reasoning effort is always the first system message; the tools
    // follow it there.
    let mut segments = Segments::default();
    segments.special("<|im_start|>system\n");
    segments.data(format!("Reasoning effort is set to {effort}."));
    if !tools.is_empty() {
        segments.special("\n\n");
        segments.tools(&tools);
    }
    segments.special("<|im_end|>\n");

    for message in &messages {
        // `normalize_messages` left no other role.
        match message.get_str("role") {
            Some("assistant") => segments.assistant(message)?,
            Some("tool") => {
                segments.special("<|im_start|>tool\n");
                segments.content(message.get("content"))?;
                segments.special("\n<|im_end|>\n");
            }
            Some(role) => {
                segments.special(&format!("<|im_start|>{role}\n"));
                segments.content(message.get("content"))?;
                segments.special("<|im_end|>\n");
            }
            None => return Err(unsupported_role(message.get("role"))),
        }
    }
    if options.add_generation_prompt {
        segments.special("<|im_start|>assistant\n");
        segments.special("<think>");
        if effort == "off" {
            segments.special("</think>");
        }
    }
    Ok(segments.0)
}

/// `normalize_thinking_controls`: the effort the two controls stand for.
fn effective_effort(enable: &Value, effort: &Value) -> Result<&'static str, ClientError> {
    let enable = match enable {
        Value::None => None,
        Value::Bool(on) => Some(*on),
        other => {
            return Err(ClientError::new(format!(
                "unsupported enable_thinking value: {}, expected True, False, or None",
                other.repr()
            )))
        }
    };
    let level = match effort {
        Value::None => None,
        Value::Str(s) => ["xhigh", "high", "low", "off"].into_iter().find(|e| e == s),
        _ => None,
    };
    if level.is_none() && *effort != Value::None {
        return Err(ClientError::new(format!(
            "unsupported reasoning_effort value: {}, expected one of {EFFORTS}",
            effort.repr()
        )));
    }
    match (enable, level) {
        (None | Some(true), None) => Ok("high"),
        (Some(false), None | Some("off")) => Ok("off"),
        (None, Some(level)) => Ok(level),
        (Some(true), Some(level)) if level != "off" => Ok(level),
        (Some(on), _) => Err(ClientError::new(format!(
            "conflict thinking settings: enable_thinking={} reasoning_effort={} ",
            Value::Bool(on).repr(),
            effort.repr()
        ))),
    }
}

fn unsupported_role(role: Option<&Value>) -> ClientError {
    let role = role.unwrap_or(&Value::None).repr();
    ClientError::new(format!(
        "unsupported message role: {role}, expected {ROLES}"
    ))
}

fn normalize_messages(
    mut messages: Vec<Dict>,
    preserve_thinking: &Value,
) -> Result<Vec<Dict>, ClientError> {
    let preserve_thinking = match preserve_thinking {
        Value::None => true,
        Value::Bool(on) => *on,
        other => {
            return Err(ClientError::new(format!(
                "unsupported preserve_thinking value: {}, expected True, False, or None",
                other.repr()
            )))
        }
    };
    for message in &mut messages {
        match message.get_str("role") {
            Some("developer") => message.insert("role", "system".into()),
            Some("system" | "user" | "assistant" | "tool") => {}
            _ => return Err(unsupported_role(message.get("role"))),
        }
        if !message.contains_key("reasoning_content") {
            if let Some(reasoning) = message.remove("reasoning") {
                message.insert("reasoning_content", reasoning);
            }
        }
    }
    if !preserve_thinking {
        // Drops the reasoning of the turns before the last user message.
        let is = |message: &Dict, role| message.get_str("role") == Some(role);
        let last_user = messages.iter().rposition(|m| is(m, "user")).unwrap_or(0);
        for message in &mut messages[..last_user] {
            if is(message, "assistant") {
                message.insert("reasoning_content", Value::None);
            }
        }
    }
    Ok(reorder_tool_results(messages))
}

/// Puts each run of `tool` messages into the order of the calls they answer.
/// A run with an answer to an unknown call stays as it is.
pub(super) fn reorder_tool_results<M: AsRef<Dict>>(messages: Vec<M>) -> Vec<M> {
    let mut out: Vec<M> = Vec::with_capacity(messages.len());
    let mut calls: HashMap<String, usize> = HashMap::new();
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        match message.as_ref().get_str("role") {
            Some("assistant") => {
                calls.clear();
                if let Some(Value::List(list)) = message.as_ref().get("tool_calls") {
                    for (position, call) in list.iter().enumerate() {
                        let Value::Dict(call) = call else { continue };
                        if let Some(id) = call.get("id").filter(|id| **id != Value::None) {
                            calls.entry(id.to_str()).or_insert(position);
                        }
                    }
                }
                out.push(message);
            }
            Some("tool") => {
                let mut run = vec![message];
                while let Some(next) =
                    messages.next_if(|next| next.as_ref().get_str("role") == Some("tool"))
                {
                    run.push(next);
                }
                let position = |message: &M| {
                    let message = message.as_ref();
                    let id = message.get("tool_call_id").or_else(|| message.get("id"));
                    let id = id.filter(|id| **id != Value::None)?;
                    calls.get(&id.to_str()).copied()
                };
                if run.iter().all(|message| position(message).is_some()) {
                    run.sort_by_key(position);
                }
                out.extend(run);
            }
            _ => out.push(message),
        }
    }
    out
}

/// `_normalize_tools`: every tool as `{"type": "function", "function": ...}`.
fn normalize_tools(tools: Option<&Value>) -> Result<Vec<Value>, ClientError> {
    let unsupported =
        |repr: String| Err(ClientError::new(format!("unsupported tool spec: {repr}")));
    let list = match tools {
        None => return Ok(Vec::new()),
        Some(tools) if !tools.truthy() => return Ok(Vec::new()),
        Some(Value::List(list)) => list,
        // Python iterates over the keys or the characters.
        Some(Value::Dict(dict)) => {
            return unsupported(
                dict.iter()
                    .next()
                    .map_or(String::new(), |(k, _)| str_repr(k)),
            )
        }
        Some(Value::Str(s)) => {
            return unsupported(str_repr(&s.chars().take(1).collect::<String>()))
        }
        Some(other) => {
            return Err(ClientError::new(format!(
                "'{}' object is not iterable",
                other.type_name()
            )))
        }
    };
    let mut out = Vec::with_capacity(list.len());
    for tool in list {
        let Value::Dict(dict) = tool else {
            return unsupported(tool.repr());
        };
        let function = match dict.get("function") {
            Some(_) if dict.get_str("type") == Some("function") => {
                out.push(tool.clone());
                continue;
            }
            Some(function) => function.clone(),
            None => tool.clone(),
        };
        let mut wrapped = Dict::new();
        wrapped.insert("type", "function".into());
        wrapped.insert("function", function);
        out.push(Value::Dict(wrapped));
    }
    Ok(out)
}

/// `_normalize_arguments`: the arguments of a call as ordered pairs.
fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, Value)>, ClientError> {
    let pairs = |dict: &Dict| -> Vec<(String, Value)> {
        dict.iter()
            .map(|(k, v)| (k.to_owned(), v.clone()))
            .collect()
    };
    let parsed;
    let arguments = match arguments {
        None | Some(Value::None) => return Ok(Vec::new()),
        Some(Value::Str(text)) => {
            let text = text.trim_matches(is_space);
            if text.is_empty() {
                return Ok(Vec::new());
            }
            parsed = pyjson::loads(text).map_err(|e| match e {
                JsonError::Syntax { .. } => {
                    let repr = arguments.unwrap_or(&Value::None).repr();
                    ClientError::new(format!("tool arguments not valid JSON: {repr}"))
                }
                other => ClientError::new(other.to_string()),
            })?;
            &parsed
        }
        Some(other) => other,
    };
    match arguments {
        Value::Dict(dict) => Ok(pairs(dict)),
        Value::List(items) => {
            let mut out = Vec::new();
            for item in items {
                let Value::Dict(dict) = item else {
                    return Err(ClientError::new(format!(
                        "list argument element must be dict, got {}",
                        item.repr()
                    )));
                };
                out.extend(pairs(dict));
            }
            Ok(out)
        }
        other => Err(ClientError::new(format!(
            "unsupported arguments type: <class '{}'>",
            other.type_name()
        ))),
    }
}

/// `_as_text`: a string as it is, anything else as JSON.
fn as_text(value: &Value) -> String {
    match value {
        Value::Str(s) => s.clone(),
        other => other.dumps(),
    }
}

/// The text of a text part. Pydantic lets only strings through; a missing
/// text is empty.
fn part_text(part: &Dict) -> Result<&str, ClientError> {
    match part.get("text") {
        None | Some(Value::None) => Ok(""),
        Some(Value::Str(text)) => Ok(text),
        Some(other) => Err(ClientError::new(format!(
            "the text of a content part must be a string, got {}",
            other.repr()
        ))),
    }
}

/// `_reasoning_to_text`: the inside of the think block.
fn reasoning_text(reasoning: Option<&Value>) -> Result<String, ClientError> {
    let parts = match reasoning {
        None | Some(Value::None) => return Ok(String::new()),
        Some(Value::List(parts)) => parts,
        Some(other) => return Ok(as_text(other)),
    };
    let mut out = String::new();
    for part in parts {
        match part {
            Value::Dict(dict)
                if matches!(dict.get("type"), None | Some(Value::None))
                    || dict.get_str("type") == Some("text") =>
            {
                out.push_str(part_text(dict)?)
            }
            other => out.push_str(&as_text(other)),
        }
    }
    Ok(out)
}

#[derive(Default)]
struct Segments(Vec<Segment>);

impl Segments {
    fn push(&mut self, text: String, allow_special: bool) {
        if !text.is_empty() {
            self.0.push(Segment {
                text,
                allow_special,
            });
        }
    }

    /// Protocol text.
    fn special(&mut self, text: &str) {
        self.push(text.to_owned(), true);
    }

    /// Text from the request.
    fn data(&mut self, text: String) {
        self.push(text, false);
    }

    fn content(&mut self, content: Option<&Value>) -> Result<(), ClientError> {
        let parts = match content {
            None | Some(Value::None) => return Ok(()),
            Some(Value::List(parts)) => parts,
            Some(other) => {
                self.data(as_text(other));
                return Ok(());
            }
        };
        for part in parts {
            let dict = match part {
                Value::Str(text) => {
                    self.data(text.clone());
                    continue;
                }
                Value::Dict(dict) => dict,
                other => {
                    return Err(ClientError::new(format!(
                        "'{}' object has no attribute 'get'",
                        other.type_name()
                    )))
                }
            };
            match dict.get_str("type") {
                Some("text") => self.data(part_text(dict)?.to_owned()),
                Some("image" | "image_url") => self.special(IMAGE),
                Some("video" | "video_url") => self.special(VIDEO),
                Some("audio" | "audio_url") => self.special(AUDIO),
                _ => {
                    return Err(ClientError::new(format!(
                        "unsupported content part type: {}",
                        dict.get("type").unwrap_or(&Value::None).repr()
                    )))
                }
            }
        }
        Ok(())
    }

    fn assistant(&mut self, message: &Dict) -> Result<(), ClientError> {
        self.special("<|im_start|>assistant\n");

        // The outer white space of the content goes, up to the first media
        // part or the first character that stays.
        let mut content = Segments::default();
        content.content(message.get("content"))?;
        for segment in &mut content.0 {
            if segment.allow_special {
                break;
            }
            segment.text = segment.text.trim_start_matches(is_space).to_owned();
            if !segment.text.is_empty() {
                break;
            }
        }
        for segment in content.0.iter_mut().rev() {
            if segment.text.is_empty() {
                continue;
            }
            if segment.allow_special {
                break;
            }
            segment.text = segment.text.trim_end_matches(is_space).to_owned();
            if !segment.text.is_empty() {
                break;
            }
        }

        // Every turn has exactly one think block, if only an empty one.
        let reasoning = reasoning_text(message.get("reasoning_content"))?;
        self.special("<think>");
        self.data(reasoning.trim_matches(is_space).to_owned());
        self.special("</think>");
        for segment in content.0 {
            self.push(segment.text, segment.allow_special);
        }
        match message.get("tool_calls") {
            Some(Value::List(calls)) => {
                for call in calls {
                    self.tool_call(call)?;
                }
            }
            Some(other) if other.truthy() => {
                return Err(ClientError::new("tool_calls must be a list"));
            }
            _ => {}
        }
        self.special("<|im_end|>");
        self.special("\n");
        Ok(())
    }

    fn tool_call(&mut self, call: &Value) -> Result<(), ClientError> {
        let Value::Dict(call) = call else {
            return Err(ClientError::new("a tool call must be an object"));
        };
        let fields = match call.get("function") {
            Some(Value::Dict(function)) => function,
            _ => call,
        };
        let name = match fields.get("name") {
            None => "",
            Some(Value::Str(name)) => name,
            Some(_) => return Err(ClientError::new("the name of a tool must be a string")),
        };
        // One segment for the whole body: split at the names, the ids would
        // differ from those of the text the model wrote.
        let mut body = format!("<function={name}>\n");
        for (key, value) in normalize_arguments(fields.get("arguments"))? {
            body.push_str(&format!(
                "<parameter={key}>\n{}\n</parameter>\n",
                as_text(&value)
            ));
        }
        body.push_str("</function>\n");
        self.special("<tool_call>\n");
        self.data(body);
        self.special("</tool_call>");
        Ok(())
    }

    fn tools(&mut self, tools: &[Value]) {
        self.special(concat!(
            "# Tools\n\n",
            "You may call one or more functions to assist with the user query.\n\n",
            "You are provided with function signatures within <tools></tools> XML tags:\n",
            "<tools>\n",
        ));
        for tool in tools {
            self.data(tool.dumps());
            self.special("\n");
        }
        self.special("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.special("<tool_call>\n");
        self.data(
            concat!(
                "<function={function-name}>\n",
                "<parameter={parameter-name}>\n",
                "{parameter-value}\n",
                "</parameter>\n",
                "</function>\n",
            )
            .to_owned(),
        );
        self.special("</tool_call>");
    }
}
