// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Messages of a request to the messages the chat encoder reads
//! (`parse_chat_messages` in `vllm/renderers/chat_utils/chat_message.py`,
//! with the content format `openai`), and the media they refer to, in the
//! order of their placeholders.

use super::Message;
use crate::error::ClientError;
use crate::pydantic::{error_text, Finding};
use crate::pyjson::{self, str_repr, Dict, JsonError, Value};

/// `MM_PARSER_MAP`, sorted as the error lists them.
const PART_TYPES: [&str; 16] = [
    "audio_embeds",
    "audio_url",
    "image_embeds",
    "image_pil",
    "image_url",
    "input_audio",
    "input_image",
    "input_text",
    "output_text",
    "prompt_embeds",
    "refusal",
    "text",
    "thinking",
    "tool_reference",
    "video_embeds",
    "video_url",
];

const BILLING_HEADER: &str = "x-anthropic-billing-header";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Image,
    Video,
    Audio,
}

impl Modality {
    pub fn name(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Video => "video",
            Self::Audio => "audio",
        }
    }
}

/// An image or a video of a request, not loaded yet.
#[derive(Debug, Clone, PartialEq)]
pub struct MediaItem {
    pub modality: Modality,
    /// The URL; `None` if the request gives only a `uuid`.
    pub url: Option<String>,
    pub uuid: Option<String>,
}

/// How many items of each modality one prompt may have
/// (`--limit-mm-per-prompt`). The model takes no audio.
#[derive(Debug, Clone, Copy)]
pub struct MediaLimits {
    pub image: usize,
    pub video: usize,
}

impl Default for MediaLimits {
    fn default() -> Self {
        Self {
            image: 999,
            video: 999,
        }
    }
}

/// `for_template` is `normalize_for_jinja`: the messages go to a chat
/// template instead of the checkpoint's own encoder.
pub(super) fn parse(
    messages: &[Message],
    limits: &MediaLimits,
    for_template: bool,
) -> Result<(Vec<Dict>, Vec<MediaItem>), ClientError> {
    let mut parser = Parser {
        limits,
        for_template,
        media: Vec::new(),
    };
    let mut conversation = messages
        .iter()
        .map(|message| parser.message(message))
        .collect::<Result<Vec<_>, _>>()?;
    for message in &mut conversation {
        normalize_tool_calls(message)?;
    }
    Ok((conversation, parser.media))
}

struct Parser<'a> {
    limits: &'a MediaLimits,
    for_template: bool,
    media: Vec<MediaItem>,
}

impl Parser<'_> {
    /// `parse_chat_message_content`.
    fn message(&mut self, message: &Message) -> Result<Dict, ClientError> {
        let Message {
            fields: message,
            refused,
        } = message;
        let role = message.get("role").cloned().unwrap_or(Value::None);
        let is = |name: &str| matches!(&role, Value::Str(role) if role == name);

        let reasoning = message.get("reasoning").filter(|r| **r != Value::None);
        if let Some(Value::Dict(part)) = reasoning {
            if part.get_str("type") == Some("prompt_embeds") {
                return Err(no_prompt_embeds(part.get("data")));
            }
        }

        let mut content = Vec::new();
        let mut add = |part: &Value| -> Result<(), ClientError> {
            let part = if is("system") {
                match strip_billing_header(part) {
                    Some(part) => part,
                    None => return Ok(()),
                }
            } else {
                part.clone()
            };
            content.extend(self.part(&part)?);
            Ok(())
        };
        match message.get("content") {
            None | Some(Value::None) => {}
            Some(text @ Value::Str(_)) => add(text)?,
            Some(Value::List(parts)) => parts.iter().try_for_each(add)?,
            Some(other) => {
                return Err(ClientError::new(format!(
                    "'{}' object is not iterable",
                    other.type_name()
                )))
            }
        }

        if let Some(refused) = refused {
            return Err(ClientError::new(refused.as_str()));
        }

        let mut out = Dict::new();
        if is("assistant") {
            if let Some(calls) = message.get("tool_calls").filter(|c| **c != Value::None) {
                out.insert("tool_calls", calls.clone());
            }
            if let Some(reasoning) = reasoning {
                out.insert("reasoning_content", reasoning.clone());
            }
        } else if is("tool") {
            if let Some(id) = message.get("tool_call_id") {
                out.insert("tool_call_id", id.clone());
            }
        }
        let mut content = Value::List(content);
        if self.for_template {
            if is("tool") {
                content = joined_text(content);
            }
            // The encoder of the checkpoints without a template ignores it.
            if let Some(name @ Value::Str(_)) = message.get("name") {
                out.insert("name", name.clone());
            }
        }
        out.insert("role", role);
        out.insert("content", content);
        Ok(out)
    }

    /// `parse_chat_message_content_part`: the part for the encoder, or `None`
    /// if there is nothing in it.
    fn part(&mut self, part: &Value) -> Result<Option<Value>, ClientError> {
        let part = match part {
            Value::Str(text) => return Ok(Some(text_part(text))),
            Value::Dict(part) => part,
            other => {
                return Err(ClientError::new(format!(
                    "a content part must be an object, got {}",
                    other.repr()
                )))
            }
        };
        let (kind, content) = part_kind(part)?;
        let content = content.filter(|c| **c != Value::None);
        match kind {
            "text" | "refusal" | "input_text" | "output_text" | "thinking" => match content {
                None => Ok(None),
                Some(Value::Str(text)) => Ok(Some(text_part(text))),
                Some(other) => Err(ClientError::new(format!(
                    "the text of a content part must be a string, got {}",
                    other.repr()
                ))),
            },
            "image_url" | "input_image" => self.media(part, Modality::Image, content).map(Some),
            "video_url" => self.media(part, Modality::Video, content).map(Some),
            "audio_url" | "input_audio" => self.media(part, Modality::Audio, content).map(Some),
            "tool_reference" => {
                let mut out = Dict::new();
                out.insert("type", "tool_reference".into());
                out.insert("name", content.cloned().unwrap_or(Value::None));
                Ok(Some(Value::Dict(out)))
            }
            "image_embeds" => Err(no_mm_embeds("image_embeds")),
            "video_embeds" => Err(no_mm_embeds("video_embeds")),
            "audio_embeds" => Err(no_mm_embeds("audio_embeds")),
            "prompt_embeds" => Err(no_prompt_embeds(content)),
            // `image_pil` holds a Python object; a request cannot carry one.
            other => Err(ClientError::of(
                "type",
                format!("content parts of type {other:?} are not supported over HTTP"),
            )),
        }
    }

    fn media(
        &mut self,
        part: &Dict,
        modality: Modality,
        content: Option<&Value>,
    ) -> Result<Value, ClientError> {
        let count = self.media.iter().filter(|m| m.modality == modality).count() + 1;
        let limit = match modality {
            Modality::Image => self.limits.image,
            Modality::Video => self.limits.video,
            Modality::Audio => 0,
        };
        let name = modality.name();
        if count > limit {
            return Err(ClientError::of(
                name,
                format!("At most {limit} {name}(s) may be provided in one prompt."),
            ));
        }
        let url = match content {
            None => None,
            Some(Value::Str(url)) => Some(url.clone()),
            // `if image_url`: nothing to load.
            Some(other) if !other.truthy() => None,
            Some(other) => {
                return Err(ClientError::of(
                    name,
                    format!(
                        "the URL of a content part must be a string, got {}",
                        other.repr()
                    ),
                ))
            }
        };
        self.media.push(MediaItem {
            modality,
            url,
            uuid: part
                .get("uuid")
                .filter(|u| **u != Value::None)
                .map(Value::to_str),
        });
        let mut out = Dict::new();
        out.insert("type", name.into());
        Ok(Value::Dict(out))
    }
}

/// What a tool returned as one text, if it is nothing but text.
fn joined_text(content: Value) -> Value {
    let Value::List(parts) = &content else {
        return content;
    };
    let mut texts = Vec::with_capacity(parts.len());
    for part in parts {
        match part {
            Value::Dict(part) if part.get_str("type") == Some("text") => {
                texts.push(part.get_str("text").unwrap_or_default());
            }
            _ => return content,
        }
    }
    Value::Str(texts.join("\n"))
}

fn text_part(text: &str) -> Value {
    let mut out = Dict::new();
    out.insert("type", "text".into());
    out.insert("text", text.into());
    Value::Dict(out)
}

fn no_mm_embeds(kind: &'static str) -> ClientError {
    ClientError::of(
        kind,
        format!("You must set `--enable-mm-embeds` to input `{kind}`"),
    )
}

pub(super) fn no_prompt_embeds(data: Option<&Value>) -> ClientError {
    let message = if data.is_some_and(Value::truthy) {
        "You must set `--enable-prompt-embeds` to input `prompt_embeds`"
    } else {
        "prompt_embeds content part requires a non-empty `data` field with base64-encoded tensor \
         bytes."
    };
    ClientError::of("prompt_embeds", message)
}

/// `parse_chat_message_content_mm_part`: the type of a part and what it
/// holds.
fn part_kind(part: &Dict) -> Result<(&'static str, Option<&Value>), ClientError> {
    let uuid = part.get("uuid").filter(|u| **u != Value::None);
    let kind = part.get("type").filter(|t| **t != Value::None);
    // The URL in `{"url": ...}`, or itself.
    let url = |key: &str| match part.get(key) {
        Some(Value::Dict(inner)) => inner.get("url"),
        other => other,
    };

    if let (Some(Value::Str(kind)), None) = (kind, uuid) {
        let Some(&kind) = PART_TYPES.iter().find(|known| *known == kind) else {
            return Err(ClientError::of(
                "type",
                format!(
                    "Unsupported chat content part type: {}. Supported types: {}.",
                    str_repr(kind),
                    PART_TYPES.join(", ")
                ),
            )
            .with_value(kind));
        };
        if matches!(
            kind,
            "image_url" | "input_image" | "video_url" | "audio_url"
        ) {
            check_url_part(part, kind)?;
        }
        let content = match kind {
            "input_text" | "output_text" => part.get("text"),
            "input_image" => part.get("image_url"),
            "image_url" | "audio_url" | "video_url" => url(kind),
            "prompt_embeds" => part.get("data"),
            "tool_reference" => part.get("name"),
            same => part.get(same),
        };
        return Ok((kind, content));
    }

    if kind.is_none() || uuid.is_some() {
        // Without a type, or with a uuid, the key tells what it is.
        let is_video_embeds = matches!(kind, Some(Value::Str(k)) if k == "video_embeds");
        for key in [
            "image_url",
            "image_pil",
            "image_embeds",
            "audio_embeds",
            "video_embeds",
            "prompt_embeds",
            "audio_url",
            "input_audio",
            "video_url",
            "tool_reference",
        ] {
            if !part.contains_key(key) || (key == "audio_embeds" && is_video_embeds) {
                continue;
            }
            let content = match key {
                "image_url" | "audio_url" | "video_url" => url(key),
                "prompt_embeds" => part.get("data"),
                "tool_reference" => part.get("name"),
                _ => part.get(key),
            };
            return Ok((key, content));
        }
        return Err(ClientError::of(
            "type",
            "Missing 'type' field in multimodal part.",
        ));
    }
    Err(ClientError::of(
        "type",
        "Invalid 'type' field in multimodal part.",
    ))
}

/// What `TypeAdapter.validate_python` finds in a part with a URL. The
/// validation of the request lets more through than these types hold.
fn check_url_part(part: &Dict, kind: &'static str) -> Result<(), ClientError> {
    const DETAIL: &str = "detail";
    let mut findings = Findings(Vec::new());
    let title = match kind {
        "input_image" => {
            findings.choice(part, "", DETAIL, &["low", "high", "auto", "original"]);
            for name in ["file_id", "image_url"] {
                if part.get(name).is_some_and(|value| *value != Value::None) {
                    findings.text(part, "", name);
                }
            }
            "ResponseInputImageParam"
        }
        _ => {
            if let Some(url) = findings.object(part, kind) {
                findings.text(url, kind, "url");
                if kind == "image_url" && url.contains_key(DETAIL) {
                    findings.choice(url, kind, DETAIL, &["auto", "low", "high", "original"]);
                }
            }
            match kind {
                "image_url" => "ChatCompletionContentPartImageParam",
                "video_url" => "ChatCompletionContentPartVideoParam",
                _ => "ChatCompletionContentPartAudioParam",
            }
        }
    };
    const MARK: &str = "prompt_cache_breakpoint";
    if matches!(kind, "image_url" | "input_image") && part.contains_key(MARK) {
        if let Some(mark) = findings.object(part, MARK) {
            findings.choice(mark, MARK, "mode", &["explicit"]);
            if mark.contains_key("ttl") {
                findings.choice(mark, MARK, "ttl", &["30m", "12h"]);
            }
        }
    }
    match findings.0.is_empty() {
        true => Ok(()),
        false => Err(ClientError::new(error_text(title, &findings.0))),
    }
}

/// What a validation finds. Each check is for the field `name` of an object
/// at the place `at`.
struct Findings(Vec<Finding>);

impl Findings {
    fn add(&mut self, at: &str, name: &str, kind: &'static str, message: &str, input: &Value) {
        let dot = if at.is_empty() { "" } else { "." };
        self.0.push(Finding {
            place: format!("{at}{dot}{name}"),
            kind,
            message: message.to_owned(),
            input: input.clone(),
        });
    }

    fn required<'a>(&mut self, object: &'a Dict, at: &str, name: &str) -> Option<&'a Value> {
        let value = object.get(name);
        if value.is_none() {
            let object = Value::Dict(object.clone());
            self.add(at, name, "missing", "Field required", &object);
        }
        value
    }

    fn object<'a>(&mut self, part: &'a Dict, name: &str) -> Option<&'a Dict> {
        match self.required(part, "", name)? {
            Value::Dict(object) => Some(object),
            other => {
                let message = "Input should be a valid dictionary";
                self.add("", name, "dict_type", message, other);
                None
            }
        }
    }

    fn text(&mut self, object: &Dict, at: &str, name: &str) {
        match self.required(object, at, name) {
            None | Some(Value::Str(_)) => {}
            Some(other) => {
                let message = "Input should be a valid string";
                self.add(at, name, "string_type", message, other);
            }
        }
    }

    fn choice(&mut self, object: &Dict, at: &str, name: &str, choices: &[&str]) {
        match self.required(object, at, name) {
            None => {}
            Some(Value::Str(text)) if choices.contains(&text.as_str()) => {}
            Some(other) => {
                let names: Vec<String> = choices.iter().map(|name| str_repr(name)).collect();
                let names = match names.split_last() {
                    Some((last, rest)) if !rest.is_empty() => {
                        format!("{} or {last}", rest.join(", "))
                    }
                    _ => names.join(""),
                };
                let message = format!("Input should be {names}");
                self.add(at, name, "literal_error", &message, other);
            }
        }
    }
}

/// `_strip_claude_code_billing_header`: a system text without the header line
/// that changes with every request; `None` if nothing else is in it.
fn strip_billing_header(part: &Value) -> Option<Value> {
    let text = match part {
        Value::Str(text) => text,
        Value::Dict(dict) if dict.get_str("type") == Some("text") => match dict.get("text") {
            Some(Value::Str(text)) => text,
            _ => return Some(part.clone()),
        },
        _ => return Some(part.clone()),
    };
    if !text.starts_with(BILLING_HEADER) {
        return Some(part.clone());
    }
    let rest = text.split_once('\n').map_or("", |(_, rest)| rest);
    if rest.is_empty() {
        return None;
    }
    Some(match part {
        Value::Dict(dict) => {
            let mut dict = dict.clone();
            dict.insert("text", rest.into());
            Value::Dict(dict)
        }
        _ => rest.into(),
    })
}

/// `_postprocess_messages`: the arguments of tool calls as dictionaries. What
/// is not a JSON object becomes an empty one: it is history, and an error
/// would block every later turn of the conversation.
fn normalize_tool_calls(message: &mut Dict) -> Result<(), ClientError> {
    let error = |message| Err(ClientError::of("tool_calls", message));
    let calls = match message.remove("tool_calls") {
        Some(Value::List(calls)) if calls.is_empty() => return Ok(()),
        Some(Value::List(calls)) => calls,
        Some(other) => {
            message.insert("tool_calls", other);
            return Ok(());
        }
        None => return Ok(()),
    };
    let mut out = Vec::with_capacity(calls.len());
    for call in calls {
        let Value::Dict(mut call) = call else {
            return error("assistant tool_calls entries must be objects.");
        };
        let is_function = !call.contains_key("type") || call.get_str("type") == Some("function");
        let (true, Some(Value::Dict(function))) = (is_function, call.get("function")) else {
            return error("chat completions only support assistant tool_calls of type 'function'.");
        };
        let arguments = match function.get("arguments") {
            Some(Value::Dict(dict)) => dict.clone(),
            Some(Value::Str(text)) if !text.is_empty() => match pyjson::loads(text) {
                Ok(Value::Dict(dict)) => dict,
                Ok(_) | Err(JsonError::Syntax { .. }) => Dict::new(),
                Err(e) => return Err(ClientError::new(e.to_string())),
            },
            _ => Dict::new(),
        };
        let mut function = function.clone();
        function.insert("arguments", Value::Dict(arguments));
        call.insert("function", Value::Dict(function));
        out.push(Value::Dict(call));
    }
    message.insert("tool_calls", Value::List(out));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(json: &str) -> Message {
        match pyjson::loads(json).unwrap() {
            Value::Dict(dict) => dict.into(),
            other => panic!("not a message: {other:?}"),
        }
    }

    #[test]
    fn media_keep_the_order_of_their_placeholders() {
        let messages = [
            message(
                r#"{"role": "tool", "content": [
                    {"type": "image_url", "image_url": {"url": "a"}},
                    {"type": "text", "text": "x"},
                    {"type": "video_url", "video_url": {"url": "b"}}]}"#,
            ),
            message(
                r#"{"role": "user", "content": [
                    {"type": "image_url", "image_url": null, "uuid": 7},
                    {"image_url": "c"}]}"#,
            ),
        ];
        let (conversation, media) = parse(&messages, &MediaLimits::default(), false).unwrap();
        let item = |modality, url: Option<&str>, uuid: Option<&str>| MediaItem {
            modality,
            url: url.map(str::to_owned),
            uuid: uuid.map(str::to_owned),
        };
        assert_eq!(
            media,
            [
                item(Modality::Image, Some("a"), None),
                item(Modality::Video, Some("b"), None),
                item(Modality::Image, None, Some("7")),
                item(Modality::Image, Some("c"), None),
            ]
        );
        assert_eq!(
            Value::Dict(conversation[1].clone()).dumps(),
            r#"{"role": "user", "content": [{"type": "image"}, {"type": "image"}]}"#
        );
    }

    #[test]
    fn media_beyond_the_limit_are_refused() {
        let limits = MediaLimits { image: 1, video: 0 };
        let image = r#"{"type": "image_url", "image_url": {"url": "a"}}"#;
        for (parts, modality, limit) in [
            (format!("{image}, {image}"), "image", 1),
            (r#"{"video_url": "a"}"#.to_owned(), "video", 0),
            (r#"{"audio_url": "a"}"#.to_owned(), "audio", 0),
        ] {
            let message = message(&format!(r#"{{"role": "user", "content": [{parts}]}}"#));
            let error = parse(&[message], &limits, false).unwrap_err();
            assert_eq!(
                error.message,
                format!("At most {limit} {modality}(s) may be provided in one prompt.")
            );
            assert_eq!(error.parameter, Some(modality));
        }
    }
}
