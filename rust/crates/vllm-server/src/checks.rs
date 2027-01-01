// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The validators of the request models that are Python functions in the
//! reference (`entrypoints/openai/{chat_completion,completion}/protocol.py`,
//! `entrypoints/generate/base/protocol.py`, `sampling_params.py`).
//!
//! They raise `VLLMValidationError`, which Pydantic does not collect: the
//! first one ends the validation. Where the reference's code runs into a
//! `TypeError`, `AttributeError` or `KeyError` on a body of the wrong shape,
//! so does this one ([`Failure`]).

use vllm_text::pyjson::{Dict, Value};
use vllm_text::ClientError;

use crate::error::Failure;
use crate::validate::{Out, Refusal};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Check {
    // Chat.
    SystemContent,
    PromptIdsWithMedia,
    GenerationPrompt,
    ToolUsage,
    ChatStructuredOutputs,
    ChatLogprobs,
    StreamOptions,
    ResponseFormat,
    Messages,
    CacheSalt,
    MmKwargsAlias,
    MaterializeToolCalls,
    DeferLoading,
    // Completions.
    PromptListLength,
    PromptOrEmbeds,
    CompletionLogprobs,
    CompletionStructuredOutputs,
    NullMaxTokens,
    // Single fields.
    NullIsZero,
    ThinkingTokenBudget,
}

impl Check {
    /// The port of the validator with this `__qualname__`.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "ChatCompletionRequest.check_system_message_content_type" => Self::SystemContent,
            "ChatCompletionRequest.drop_prompt_token_ids_with_media" => Self::PromptIdsWithMedia,
            "ChatCompletionRequest.check_generation_prompt"
            | "TokenizeChatRequest.check_generation_prompt" => Self::GenerationPrompt,
            "ChatCompletionRequest.check_tool_usage" => Self::ToolUsage,
            "ChatCompletionRequest.check_structured_outputs_count" => Self::ChatStructuredOutputs,
            "ChatCompletionRequest.check_logprobs" => Self::ChatLogprobs,
            "ChatCompletionRequest.validate_stream_options"
            | "CompletionRequest.validate_stream_options" => Self::StreamOptions,
            "ChatCompletionRequest.validate_response_format"
            | "CompletionRequest.validate_response_format" => Self::ResponseFormat,
            "ChatCompletionRequest._normalize_messages_before" => Self::Messages,
            "ChatCompletionRequest.check_cache_salt_support"
            | "CompletionRequest.check_cache_salt_support" => Self::CacheSalt,
            "ChatCompletionRequest.apply_return_mm_kwargs_alias"
            | "CompletionRequest.apply_return_mm_kwargs_alias" => Self::MmKwargsAlias,
            "ChatCompletionRequest._materialize_tool_calls_after" => Self::MaterializeToolCalls,
            "ChatCompletionToolsParam._propagate_defer_loading" => Self::DeferLoading,
            "CompletionRequest.validate_prompt_list_length" => Self::PromptListLength,
            "CompletionRequest.validate_prompt_and_prompt_embeds" => Self::PromptOrEmbeds,
            "CompletionRequest.check_logprobs" => Self::CompletionLogprobs,
            "CompletionRequest.check_structured_outputs_count" => Self::CompletionStructuredOutputs,
            "CompletionRequest.normalize_null_max_tokens" => Self::NullMaxTokens,
            "null_is_zero" => Self::NullIsZero,
            "validate_thinking_token_budget" => Self::ThinkingTokenBudget,
            _ => return None,
        })
    }
}

/// `VLLM_MAX_COMPLETION_PROMPTS`.
const MAX_PROMPTS: usize = 1024;

const MAX_CACHE_SALT_LENGTH: usize = 128;

/// The parts of a message's content that hold no media.
const TEXT_PART_TYPES: [&str; 6] = [
    "text",
    "refusal",
    "input_text",
    "output_text",
    "thinking",
    "tool_reference",
];

const MEDIA_KEYS: [&str; 10] = [
    "audio_embeds",
    "audio_url",
    "image_embeds",
    "image_pil",
    "image_url",
    "input_audio",
    "input_image",
    "prompt_embeds",
    "video_embeds",
    "video_url",
];

type Checked = Result<(), Failure>;

/// Runs a check that sees the whole body and may change it.
pub(crate) fn before(check: Check, body: &mut Value) -> Checked {
    let Value::Dict(body) = body else {
        return Ok(());
    };
    match check {
        Check::SystemContent => system_content(body),
        Check::PromptIdsWithMedia => {
            if has_non_text_content(body.get("messages")) {
                drop_prompt_ids(body);
            }
            Ok(())
        }
        Check::GenerationPrompt => {
            if truthy(body, "continue_final_message") && truthy(body, "add_generation_prompt") {
                return Err(ClientError::new(
                    "Cannot set both `continue_final_message` and `add_generation_prompt` to True.",
                )
                .into());
            }
            Ok(())
        }
        Check::ToolUsage => tool_usage(body),
        Check::ChatStructuredOutputs => {
            let count = constraints(body)?;
            if count > 1 {
                return Err(ClientError::new(
                    "You can only use one kind of constraints for structured outputs ('json', \
                     'regex' or 'choice').",
                )
                .into());
            }
            let free = match body.get("tool_choice") {
                None => true,
                Some(Value::Str(choice)) => {
                    matches!(choice.as_str(), "none" | "auto" | "required")
                }
                Some(_) => false,
            };
            if count > 0 && !free {
                return Err(ClientError::new(
                    "You can only either use constraints for structured outputs or tools, not \
                     both.",
                )
                .into());
            }
            structural_tag(body)
        }
        Check::CompletionStructuredOutputs => {
            if constraints(body)? > 1 {
                return Err(ClientError::of(
                    "structured_outputs",
                    "You can only use one kind of constraints for structured outputs ('json', \
                     'regex' or 'choice').",
                )
                .into());
            }
            structural_tag(body)
        }
        Check::ChatLogprobs => chat_logprobs(body),
        Check::CompletionLogprobs => completion_logprobs(body),
        Check::StreamOptions => {
            if truthy(body, "stream_options") && !truthy(body, "stream") {
                return Err(ClientError::of(
                    "stream_options",
                    "Stream options can only be defined when `stream=True`.",
                )
                .into());
            }
            Ok(())
        }
        Check::ResponseFormat => response_format(body),
        Check::Messages => normalize_messages(body),
        Check::CacheSalt => cache_salt(body),
        Check::MmKwargsAlias => {
            if body.get("return_mm_kwargs") == Some(&Value::Bool(false))
                && !body.contains_key("mm_payload")
            {
                body.insert("mm_payload", "none".into());
            }
            Ok(())
        }
        Check::PromptListLength => prompt_list_length(body),
        Check::PromptOrEmbeds => {
            let no_prompt = match body.get("prompt") {
                None | Some(Value::None) => true,
                Some(Value::Str(text)) => text.is_empty(),
                Some(_) => false,
            };
            let no_embeds = match body.get("prompt_embeds") {
                None | Some(Value::None) => true,
                Some(Value::List(list)) => list.is_empty(),
                Some(_) => false,
            };
            if no_prompt && no_embeds {
                return Err(ClientError::of(
                    "prompt",
                    "Either prompt or prompt_embeds must be provided and non-empty.",
                )
                .into());
            }
            Ok(())
        }
        Check::NullMaxTokens => {
            if given(body, "max_tokens").is_none() {
                body.insert("max_tokens", Value::Int("16".into()));
            }
            Ok(())
        }
        Check::MaterializeToolCalls
        | Check::DeferLoading
        | Check::NullIsZero
        | Check::ThinkingTokenBudget => unreachable!("{check:?} does not see a body"),
    }
}

/// Runs a check of a single field before its type is looked at.
pub(crate) fn convert(check: Check, value: &Value) -> Result<Value, Failure> {
    match check {
        Check::NullIsZero => Ok(match value {
            Value::None => Value::Int("0".into()),
            value => value.clone(),
        }),
        Check::ThinkingTokenBudget => {
            let refused = || {
                ClientError::of(
                    "thinking_token_budget",
                    "`thinking_token_budget` must be a non-negative integer or -1 for unlimited.",
                )
                .with_value(value.to_str())
                .into()
            };
            match value {
                Value::None => Ok(Value::None),
                Value::Int(digits) if digits == "-1" => Ok(Value::None),
                Value::Int(digits) if !digits.starts_with('-') => Ok(value.clone()),
                _ => Err(refused()),
            }
        }
        other => unreachable!("{other:?} is no check of a single field"),
    }
}

/// Runs a check on a validated model.
pub(crate) fn after(check: Check, out: Out) -> Result<Out, Refusal> {
    let Out::Object(mut fields) = out else {
        unreachable!("a check runs after a model")
    };
    match check {
        Check::MaterializeToolCalls => {
            let messages = fields.iter_mut().find(|(name, _)| name == "messages");
            let Some((_, Out::List(messages))) = messages else {
                unreachable!("a chat request has messages")
            };
            for message in messages {
                let Out::Dict(message) = message else {
                    continue;
                };
                let calls = message.iter_mut().find(|(key, _)| key == "tool_calls");
                if let Some((_, calls @ Out::Iterator { .. })) = calls {
                    let read = std::mem::replace(calls, Out::Value(Value::None));
                    let Out::Iterator { items, refused } = read else {
                        unreachable!("matched above")
                    };
                    if let Some(lines) = refused {
                        return Err(Refusal::Lines(lines));
                    }
                    *calls = Out::List(items);
                }
            }
        }
        Check::DeferLoading => tool_as_dumped(&mut fields),
        other => unreachable!("{other:?} does not run after a model"),
    }
    Ok(Out::Object(fields))
}

/// `_propagate_defer_loading`, and at once how the models of a tool write
/// themselves: without unknown keys, and without `strict` and
/// `defer_loading` where these are null.
fn tool_as_dumped(tool: &mut Vec<(String, Out)>) {
    let is_none = |value: &Out| matches!(value, Out::Value(Value::None));
    let own = tool
        .iter()
        .find(|(key, value)| key == "defer_loading" && !is_none(value))
        .map(|(_, value)| value.clone());
    for (key, value) in tool.iter_mut() {
        if let (true, Out::Object(function)) = (key == "function", value) {
            function.retain(|(key, _)| {
                matches!(
                    key.as_str(),
                    "name" | "description" | "parameters" | "strict" | "defer_loading"
                )
            });
            if let (Some(own), Some((_, value))) = (
                &own,
                function.iter_mut().find(|(key, _)| key == "defer_loading"),
            ) {
                if is_none(value) {
                    *value = own.clone();
                }
            }
            function.retain(|(key, value)| {
                !(matches!(key.as_str(), "strict" | "defer_loading") && is_none(value))
            });
        }
    }
    tool.retain(|(key, value)| match key.as_str() {
        "type" | "function" => true,
        "defer_loading" => !is_none(value),
        _ => false,
    });
}

/// `__post_init__` of the dataclasses.
pub(crate) fn post_init(class: &str, fields: &[(String, Out)]) -> Checked {
    let get = |name: &str| match fields.iter().find(|(key, _)| key == name) {
        Some((_, Out::Value(value))) => value.clone(),
        Some((_, other)) => other.clone().into_value(&mut None),
        None => Value::None,
    };
    let number = |name: &str| number(&get(name)).unwrap_or(0.0);
    match class {
        "StructuredOutputsParams" => {
            let count = [
                "json",
                "regex",
                "choice",
                "grammar",
                "json_object",
                "structural_tag",
            ]
            .iter()
            .filter(|name| get(name) != Value::None)
            .count();
            let found = match count {
                0 => {
                    "You must use one kind of structured outputs constraint but none are specified"
                }
                1 => return Ok(()),
                _ => {
                    "You can only use one kind of structured outputs constraint but multiple are \
                     specified"
                }
            };
            let mut all = Dict::new();
            for (key, _) in fields {
                all.insert(key.clone(), get(key));
            }
            Err(ClientError::new(format!("{found}: {}", Value::Dict(all).repr())).into())
        }
        "RepetitionDetectionParams" => {
            let (max, min) = (number("max_pattern_size"), number("min_pattern_size"));
            if max < 0.0 || min < 0.0 || min > max {
                return Err(ClientError::new(
                    "max_pattern_size, min_pattern_size must be >=0, with min_pattern_size <= \
                     max_pattern_size. Set both to 0 to disable repetitive pattern detection.",
                )
                .into());
            }
            if max > 0.0 && number("min_count") < 2.0 {
                return Err(ClientError::new(
                    "min_count must be >= 2 to detect repetitive patterns in engine output. If you \
                     do not wish to detect repetitive patterns, set max_pattern_size to 0.",
                )
                .into());
            }
            Ok(())
        }
        other => unreachable!("no port of {other}.__post_init__"),
    }
}

/// `list(text)`.
pub(crate) fn characters(text: &str) -> Vec<Value> {
    text.chars().map(|c| Value::Str(c.to_string())).collect()
}

fn get_mut<'a>(dict: &'a mut Dict, key: &str) -> Option<&'a mut Value> {
    dict.iter_mut().find(|(k, _)| *k == key).map(|(_, v)| v)
}

/// The value under `key` unless it is null.
fn given<'a>(dict: &'a Dict, key: &str) -> Option<&'a Value> {
    dict.get(key).filter(|value| **value != Value::None)
}

fn truthy(dict: &Dict, key: &str) -> bool {
    dict.get(key).is_some_and(Value::truthy)
}

/// A number for a comparison with a small one.
fn number(value: &Value) -> Option<f64> {
    match value {
        Value::Bool(value) => Some(f64::from(u8::from(*value))),
        Value::Int(digits) => digits.parse().ok(),
        Value::Float(number) => Some(*number),
        _ => None,
    }
}

/// `iter(value)`, for what a `for` loop goes over.
fn iterate(value: &Value) -> Result<Vec<Value>, Failure> {
    match value {
        Value::List(items) => Ok(items.clone()),
        Value::Dict(dict) => Ok(dict.iter().map(|(key, _)| key.into()).collect()),
        Value::Str(text) => Ok(characters(text)),
        other => {
            Err(ClientError::new(format!("'{}' object is not iterable", other.type_name())).into())
        }
    }
}

/// `value[key]`.
fn subscript<'a>(value: &'a Value, key: &str) -> Result<&'a Value, Failure> {
    let message = match value {
        Value::Dict(dict) => {
            // `str(KeyError(key))` is the key's repr.
            return dict
                .get(key)
                .ok_or_else(|| Failure::Internal(format!("'{key}'")));
        }
        Value::List(_) => "list indices must be integers or slices, not str".to_owned(),
        Value::Str(_) => "string indices must be integers, not 'str'".to_owned(),
        other => format!("'{}' object is not subscriptable", other.type_name()),
    };
    Err(ClientError::new(message).into())
}

/// `check_system_message_content_type` warns of media in a system message.
/// The warning is shown once per type, so an unhashable type is an error.
fn system_content(body: &Dict) -> Checked {
    let Some(messages) = body.get("messages") else {
        return Ok(());
    };
    for message in iterate(messages)? {
        let Value::Dict(message) = message else {
            continue;
        };
        let Some(Value::List(parts)) = message
            .get("content")
            .filter(|_| message.get_str("role") == Some("system"))
        else {
            continue;
        };
        for part in parts {
            let Value::Dict(part) = part else { continue };
            if let Some(kind @ (Value::List(_) | Value::Dict(_))) = part.get("type") {
                if kind.truthy() {
                    return Err(ClientError::new(format!(
                        "unhashable type: '{}'",
                        kind.type_name()
                    ))
                    .into());
                }
            }
        }
    }
    Ok(())
}

/// Prompt ids of a chat count only if it has nothing but text.
pub(crate) fn drop_prompt_ids(request: &mut Dict) {
    if let Some(Value::Dict(params)) = get_mut(request, "kv_transfer_params") {
        if given(params, "prompt_token_ids").is_some() {
            params.remove("prompt_token_ids");
        }
    }
}

/// `has_non_text_content`.
pub(crate) fn has_non_text_content(messages: Option<&Value>) -> bool {
    let Some(Value::List(messages)) = messages else {
        return false;
    };
    messages.iter().any(|message| {
        let Value::Dict(message) = message else {
            return false;
        };
        let embeds = ["reasoning", "reasoning_content"].iter().any(|key| {
            matches!(message.get(key), Some(Value::Dict(part))
                if part.get_str("type") == Some("prompt_embeds"))
        });
        let media = match message.get("content") {
            Some(Value::List(parts)) => parts.iter().any(|part| {
                let Value::Dict(part) = part else {
                    return false;
                };
                let text = match part.get("type") {
                    None => true,
                    Some(Value::Str(kind)) => TEXT_PART_TYPES.contains(&kind.as_str()),
                    // Some schemas let it pass.
                    Some(_) => false,
                };
                !text || MEDIA_KEYS.iter().any(|key| part.contains_key(key))
            }),
            _ => false,
        };
        embeds || media
    })
}

/// `check_tool_usage`.
fn tool_usage(body: &mut Dict) -> Checked {
    let named = matches!(body.get("tool_choice"), Some(Value::Dict(_)));
    // OpenAI treats an empty list of tools like none.
    if matches!(body.get("tools"), Some(Value::List(tools)) if tools.is_empty()) && !named {
        body.insert("tools", Value::None);
        if matches!(body.get_str("tool_choice"), Some("auto" | "required")) {
            body.insert("tool_choice", "none".into());
        }
    }
    if !body.contains_key("tool_choice") && truthy(body, "tools") {
        body.insert("tool_choice", "auto".into());
    }
    let choice = match given(body, "tool_choice") {
        None => return Ok(()),
        Some(Value::Str(choice)) if choice == "none" => return Ok(()),
        Some(choice) => choice,
    };
    let Some(tools) = given(body, "tools") else {
        return Err(ClientError::of(
            "tool_choice",
            "When using `tool_choice`, `tools` must be set.",
        )
        .into());
    };
    let choice = match choice {
        Value::Str(choice) if choice == "auto" || choice == "required" => return Ok(()),
        Value::Dict(choice) => choice,
        other => {
            return Err(ClientError::of(
                "tool_choice",
                format!(
                    "Invalid value for `tool_choice`: {}! Only named tools, \"none\", \"auto\" or \
                     \"required\" are supported.",
                    other.to_str()
                ),
            )
            .into())
        }
    };
    const USAGE: &str =
        "Correct usage: `{\"type\": \"function\", \"function\": {\"name\": \"my_function\"}}`";
    let function = match choice.get("function") {
        Some(Value::Dict(function)) => function,
        other => {
            let shown = other.unwrap_or(&Value::None).to_str();
            return Err(ClientError::of(
                "tool_choice.function",
                format!("Invalid value for `function`: `{shown}` in `tool_choice`! {USAGE}"),
            )
            .into());
        }
    };
    let name = match function.get("name") {
        Some(Value::Str(name)) if !name.is_empty() => name,
        None => {
            return Err(ClientError::of(
                "tool_choice.function.name",
                format!("Expected field `name` in `function` in `tool_choice`! {USAGE}"),
            )
            .into())
        }
        Some(other) => {
            return Err(ClientError::of(
                "tool_choice.function.name",
                format!(
                    "Invalid `name` in `function`: `{}` in `tool_choice`! {USAGE}",
                    other.to_str()
                ),
            )
            .into())
        }
    };
    for tool in iterate(tools)? {
        if matches!(subscript(subscript(&tool, "function")?, "name")?, Value::Str(n) if n == name) {
            return Ok(());
        }
    }
    Err(ClientError::of(
        "tool_choice",
        format!(
            "The tool `{name}` specified in `tool_choice` does not match any of the specified \
             `tools`"
        ),
    )
    .into())
}

/// How many of the constraints that exclude each other a request sets.
fn constraints(body: &Dict) -> Result<usize, Failure> {
    match given(body, "structured_outputs") {
        None => Ok(0),
        Some(Value::Dict(outputs)) => Ok(["json", "regex", "choice"]
            .iter()
            .filter(|key| given(outputs, key).is_some())
            .count()),
        Some(other) => Err(Failure::Internal(format!(
            "'{}' object has no attribute 'get'",
            other.type_name()
        ))),
    }
}

/// The reference compiles a structural tag here to refuse a wrong one. This
/// port has no grammars and refuses all of them.
fn no_structural_tag(parameter: &'static str) -> Failure {
    ClientError::of(
        parameter,
        "Structural tags need guided decoding, which this server does not support.",
    )
    .into()
}

fn structural_tag(body: &Dict) -> Checked {
    match given(body, "structured_outputs") {
        Some(Value::Dict(outputs)) if given(outputs, "structural_tag").is_some() => {
            Err(no_structural_tag("structured_outputs"))
        }
        _ => Ok(()),
    }
}

fn response_format(body: &Dict) -> Checked {
    let Some(Value::Dict(format)) = body.get("response_format") else {
        return Ok(());
    };
    match format.get_str("type") {
        Some("json_schema") if given(format, "json_schema").is_none() => Err(ClientError::of(
            "response_format",
            "When response_format type is 'json_schema', the 'json_schema' field must be provided.",
        )
        .into()),
        Some("structural_tag") => Err(no_structural_tag("response_format")),
        _ => Ok(()),
    }
}

/// Refuses what is no number, so that it can be compared.
fn numbers(body: &Dict, names: [&'static str; 2]) -> Checked {
    for name in names {
        if let Some(value) = given(body, name).filter(|value| number(value).is_none()) {
            return Err(
                ClientError::of(name, format!("`{name}` must be an integer."))
                    .with_value(value.to_str())
                    .into(),
            );
        }
    }
    Ok(())
}

/// A count of logprobs is -1 for all, or not negative.
fn count_of_logprobs(body: &Dict, name: &'static str) -> Result<Option<f64>, Failure> {
    let Some(value) = given(body, name) else {
        return Ok(None);
    };
    let count = number(value).unwrap_or(0.0);
    if count < 0.0 && count != -1.0 {
        return Err(
            ClientError::of(name, format!("`{name}` must be a positive value or -1."))
                .with_value(value.to_str())
                .into(),
        );
    }
    Ok(Some(count))
}

fn prompt_logprobs(body: &Dict) -> Checked {
    let count = given(body, "prompt_logprobs").and_then(number);
    if truthy(body, "stream") && count.is_some_and(|count| count > 0.0 || count == -1.0) {
        return Err(ClientError::of(
            "prompt_logprobs",
            "`prompt_logprobs` are not available when `stream=True`.",
        )
        .into());
    }
    count_of_logprobs(body, "prompt_logprobs").map(|_| ())
}

/// `ChatCompletionRequest.check_logprobs`.
fn chat_logprobs(body: &Dict) -> Checked {
    let ids = "logprob_token_ids";
    if truthy(body, ids) && truthy(body, "use_beam_search") {
        return Err(ids_with_beam_search());
    }
    if truthy(body, ids) && !truthy(body, "logprobs") {
        return Err(ClientError::of(
            ids,
            "when using `logprob_token_ids`, `logprobs` must be set to true.",
        )
        .into());
    }
    numbers(body, ["prompt_logprobs", "top_logprobs"])?;
    prompt_logprobs(body)?;
    if let Some(count) = count_of_logprobs(body, "top_logprobs")? {
        if (count == -1.0 || count > 0.0) && !truthy(body, "logprobs") {
            return Err(ClientError::of(
                "top_logprobs",
                "when using `top_logprobs`, `logprobs` must be set to true.",
            )
            .into());
        }
    }
    Ok(())
}

fn ids_with_beam_search() -> Failure {
    ClientError::of(
        "logprob_token_ids",
        "`logprob_token_ids` is not supported with beam search.",
    )
    .into()
}

/// `CompletionRequest.check_logprobs`.
fn completion_logprobs(body: &Dict) -> Checked {
    let ids = "logprob_token_ids";
    if truthy(body, ids) && truthy(body, "use_beam_search") {
        return Err(ids_with_beam_search());
    }
    if truthy(body, "use_beam_search") && truthy(body, "echo") && given(body, "logprobs").is_some()
    {
        return Err(ClientError::of(
            "echo",
            "`echo` with `logprobs` is not supported with beam search because beam search does \
             not compute prompt logprobs.",
        )
        .into());
    }
    let no_tokens = given(body, "max_tokens").and_then(number) == Some(0.0);
    if truthy(body, ids) && truthy(body, "echo") && no_tokens {
        return Err(ClientError::of(
            ids,
            "`logprob_token_ids` is not supported when `echo=True` and `max_tokens=0` because no \
             output tokens are generated.",
        )
        .into());
    }
    if truthy(body, ids) && given(body, "logprobs").is_none() {
        return Err(ClientError::of(
            ids,
            "when using `logprob_token_ids`, `logprobs` must be set.",
        )
        .into());
    }
    numbers(body, ["prompt_logprobs", "logprobs"])?;
    prompt_logprobs(body)?;
    count_of_logprobs(body, "logprobs").map(|_| ())
}

/// `_normalize_messages_before`: calls of tools as a list, and the old name
/// of the reasoning replaced.
fn normalize_messages(body: &mut Dict) -> Checked {
    let Some(Value::List(messages)) = get_mut(body, "messages") else {
        return Ok(());
    };
    for message in messages {
        let Value::Dict(message) = message else {
            continue;
        };
        if let Some(calls) = given(message, "tool_calls") {
            if !matches!(calls, Value::List(_)) {
                let calls = iterate(calls)?;
                message.insert("tool_calls", Value::List(calls));
            }
        }
        let reasoning = message.remove("reasoning_content");
        if let Some(reasoning) = reasoning.filter(|r| *r != Value::None) {
            if given(message, "reasoning").is_none() {
                message.insert("reasoning", reasoning);
            }
        }
    }
    Ok(())
}

/// `validate_cache_salt`.
fn cache_salt(body: &Dict) -> Checked {
    let message = match given(body, "cache_salt") {
        None => return Ok(()),
        Some(Value::Str(salt)) if !salt.is_empty() => {
            if salt.chars().count() <= MAX_CACHE_SALT_LENGTH
                && !salt.contains(['@', '/', '\\', '\0'])
            {
                return Ok(());
            }
            "Parameter 'cache_salt' must be at most 128 characters and must not contain '@', '/', \
             '\\\\', or NUL."
        }
        Some(_) => "Parameter 'cache_salt' must be a non-empty string if provided.",
    };
    Err(ClientError::of("cache_salt", message).into())
}

/// `validate_prompt_list_length`.
fn prompt_list_length(body: &Dict) -> Checked {
    let refuse = |name: &'static str, count: usize| {
        Err(ClientError::of(
            name,
            format!(
                "{name} list length {count} exceeds the maximum allowed count of {MAX_PROMPTS}. To \
                 increase this limit, set the VLLM_MAX_COMPLETION_PROMPTS environment variable."
            ),
        )
        .into())
    };
    if let Some(Value::List(prompts)) = body.get("prompt") {
        // Token ids are one prompt; the reference looks at the first item.
        let ids = matches!(prompts.first(), Some(Value::Int(_) | Value::Bool(_)));
        if prompts.len() > MAX_PROMPTS && !ids {
            return refuse("prompt", prompts.len());
        }
    }
    match body.get("prompt_embeds") {
        Some(Value::List(embeds)) if embeds.len() > MAX_PROMPTS => {
            refuse("prompt_embeds", embeds.len())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use vllm_text::pyjson::loads;

    use super::*;

    #[test]
    fn content_that_is_no_text() {
        let asked = |messages: &str| has_non_text_content(Some(&loads(messages).unwrap()));
        for text in [
            r#""image_url""#,
            r#"[1, {"content": "image_url"}, {"reasoning": {"type": "text"}}]"#,
            r#"[{"content": ["image_url", {}, {"type": "thinking"}, {"text": "a"}]}]"#,
        ] {
            assert!(!asked(text), "{text}");
        }
        for other in [
            r#"[{"reasoning_content": {"type": "prompt_embeds"}}]"#,
            r#"[{"content": [{"type": "image_url"}]}]"#,
            r#"[{"content": [{"type": "text", "image_url": null}]}]"#,
            // No name of a type, which messages of a tool may have.
            r#"[{"content": [{"type": null, "text": "a"}]}]"#,
            r#"[{"content": [{}, {"type": {"a": 1}, "text": "a"}]}]"#,
        ] {
            assert!(asked(other), "{other}");
        }
    }
}
