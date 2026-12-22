// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Chat requests to token ids (`vllm/renderers/qwen4.py`, with the keyword
//! arguments as `build_chat_params` and `with_defaults` assemble them).
//!
//! The input are the messages after request validation; the validation itself
//! belongs to the HTTP server.

mod encoder;
mod messages;

use std::sync::Arc;

pub use encoder::{encode, EncodeOptions, Segment};
pub use messages::{MediaItem, MediaLimits, Modality};

use crate::error::ClientError;
use crate::pyjson::{Dict, Value};
use crate::tokenizer::Tokenizer;

/// A message of a request after its validation.
#[derive(Debug, Clone, PartialEq)]
pub struct Message {
    pub fields: Dict,
    /// The reference validates the parts of `content` only while it renders
    /// them. `content` ends before the first part it refuses; this is the
    /// error it raises there.
    pub refused: Option<String>,
}

impl AsRef<Dict> for Message {
    fn as_ref(&self) -> &Dict {
        &self.fields
    }
}

impl From<Dict> for Message {
    fn from(fields: Dict) -> Self {
        Self {
            fields,
            refused: None,
        }
    }
}

/// The fields of a request that shape the prompt, besides its messages.
#[derive(Debug, Clone)]
pub struct ChatOptions {
    /// The tools as the reference's Pydantic models dump them.
    pub tools: Option<Value>,
    pub reasoning_effort: Option<String>,
    pub add_generation_prompt: bool,
    pub continue_final_message: bool,
    pub chat_template: Option<String>,
    pub chat_template_kwargs: Dict,
    /// `--default-chat-template-kwargs` of the server.
    pub default_chat_template_kwargs: Dict,
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            tools: None,
            reasoning_effort: None,
            add_generation_prompt: true,
            continue_final_message: false,
            chat_template: None,
            chat_template_kwargs: Dict::new(),
            default_chat_template_kwargs: Dict::new(),
        }
    }
}

impl ChatOptions {
    /// `validate_chat_template`: no template comes with a request.
    pub fn check_template(&self) -> Result<(), ClientError> {
        let given = |v: Option<&Value>| v.is_some_and(|v| *v != Value::None);
        if self.chat_template.is_some() || given(self.chat_template_kwargs.get("chat_template")) {
            return Err(ClientError::new(
                "Chat template is passed with request, but --trust-request-chat-template is not \
                 set. Refused request with untrusted chat template.",
            ));
        }
        Ok(())
    }

    /// The keyword arguments of `build_chat_params`: fields of the request
    /// win over its `chat_template_kwargs`.
    fn request_kwargs(&self) -> Dict {
        let mut kwargs = self.chat_template_kwargs.clone();
        kwargs.insert("continue_final_message", self.continue_final_message.into());
        if let Some(effort) = self.reasoning_effort.as_deref() {
            kwargs.insert("reasoning_effort", effort.into());
            if !self.chat_template_kwargs.contains_key("enable_thinking") {
                kwargs.insert("enable_thinking", (effort != "none").into());
            }
        }
        kwargs
    }

    /// `with_defaults` for the parser, which leaves the arguments as they are
    /// if there are no defaults.
    pub(crate) fn parser_kwargs(&self) -> Dict {
        let defaults = &self.default_chat_template_kwargs;
        if defaults.is_empty() {
            return self.request_kwargs();
        }
        merge_kwargs(defaults.clone(), &self.request_kwargs())
    }
}

/// `merge_kwargs`: `None` and "auto" override nothing.
fn merge_kwargs(mut defaults: Dict, overrides: &Dict) -> Dict {
    for (key, value) in overrides.iter() {
        if *value != Value::None && *value != Value::Str("auto".into()) {
            defaults.insert(key, value.clone());
        }
    }
    defaults
}

/// The messages of a chat request, read but not encoded yet.
#[derive(Debug, Clone, PartialEq)]
pub struct Conversation {
    messages: Vec<Dict>,
    /// One item per placeholder of the encoded chat, in the same order.
    pub media: Vec<MediaItem>,
}

/// A chat request as token ids.
#[derive(Debug, Clone, PartialEq)]
pub struct RenderedChat {
    /// With one placeholder per image or video.
    pub token_ids: Vec<u32>,
    /// The last message as the encoder got it, for `echo`.
    pub last_message: Option<Dict>,
}

/// `Qwen4Renderer`: renders prompts with the checkpoint's chat encoder.
#[derive(Debug, Clone)]
pub struct Qwen4Renderer {
    tokenizer: Arc<Tokenizer>,
    limits: MediaLimits,
}

impl Qwen4Renderer {
    pub fn new(tokenizer: Arc<Tokenizer>, limits: MediaLimits) -> Self {
        Self { tokenizer, limits }
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The first half of `render_messages`: what the messages hold. The
    /// reference loads the media next, before it looks at anything else.
    pub fn parse(&self, messages: Vec<Message>) -> Result<Conversation, ClientError> {
        // Results of tools move before the media are collected, so that both
        // keep the same order.
        let messages = encoder::reorder_tool_results(messages);
        let (messages, media) = messages::parse(&messages, &self.limits)?;
        Ok(Conversation { messages, media })
    }

    /// The second half: the conversation as token ids.
    pub fn encode(
        &self,
        conversation: Conversation,
        options: &ChatOptions,
    ) -> Result<RenderedChat, ClientError> {
        let messages = conversation.messages;
        let last_message = messages.last().cloned();
        let kwargs = Kwargs::new(options)?;
        let segments = encode(messages, kwargs.tools.as_ref(), &kwargs.encode)?;
        let mut token_ids = Vec::new();
        for segment in &segments {
            self.tokenizer
                .encode_into(&segment.text, segment.allow_special, &mut token_ids)?;
        }
        if let Some(max_length) = kwargs.max_length {
            token_ids.truncate(slice_end(token_ids.len(), max_length));
        }
        Ok(RenderedChat {
            token_ids,
            last_message,
        })
    }
}

/// What reaches the tokenizer's `apply_chat_template`.
struct Kwargs {
    tools: Option<Value>,
    encode: EncodeOptions,
    /// Set if the ids are cut to `ids[:max_length]`.
    max_length: Option<i64>,
}

impl Kwargs {
    fn new(options: &ChatOptions) -> Result<Self, ClientError> {
        // The request's tools win over the server's defaults, and
        // `chat_template_kwargs` over both.
        let mut kwargs = options.default_chat_template_kwargs.clone();
        if let Some(tools) = options
            .tools
            .as_ref()
            .filter(|tools| **tools != Value::None)
        {
            kwargs.insert("tools", tools.clone());
        }
        let mut kwargs = merge_kwargs(kwargs, &options.request_kwargs());
        let mut take = |key: &str| kwargs.remove(key).filter(|value| *value != Value::None);
        let tools = take("tools");
        if take("continue_final_message").is_some_and(|v| v.truthy()) {
            return Err(ClientError::of(
                "continue_final_message",
                "Qwen4 native chat encoding does not support continuing a final message.",
            ));
        }
        let enable_thinking = take("enable_thinking");
        let enable_thinking = take("thinking").or(enable_thinking);
        let reasoning_effort = match take("reasoning_effort") {
            Some(Value::Str(effort)) if effort == "none" => Some("off".into()),
            other => other,
        };
        let preserve_thinking = take("preserve_thinking");
        // Options of the Hugging Face method that change the shape of its
        // result: the reference fails on them after rendering, or pads.
        for key in ["conversation", "self", "return_tensors"] {
            if take(key).is_some() {
                return Err(unsupported_kwarg(key));
            }
        }
        // Padding one prompt to the longest of the batch does nothing.
        if take("padding").is_some_and(|v| v.truthy() && v != Value::Bool(true)) {
            return Err(unsupported_kwarg("padding"));
        }
        let truncation = take("truncation").is_some_and(|v| v.truthy());
        let max_length = match take("max_length").filter(|_| truncation) {
            None => None,
            Some(Value::Bool(b)) => Some(b as i64),
            // Beyond 64 bits only the sign matters.
            Some(Value::Int(digits)) => Some(digits.parse().unwrap_or({
                if digits.starts_with('-') {
                    i64::MIN
                } else {
                    i64::MAX
                }
            })),
            Some(_) => {
                return Err(ClientError::new(
                    "slice indices must be integers or None or have an __index__ method",
                ))
            }
        };
        Ok(Self {
            tools,
            encode: EncodeOptions {
                add_generation_prompt: options.add_generation_prompt,
                enable_thinking: enable_thinking.unwrap_or(Value::None),
                reasoning_effort: reasoning_effort.unwrap_or(Value::None),
                preserve_thinking: preserve_thinking.unwrap_or(Value::Bool(true)),
            },
            max_length,
        })
    }
}

fn unsupported_kwarg(key: &str) -> ClientError {
    ClientError::of(
        "chat_template_kwargs",
        format!("chat_template_kwargs: {key:?} is not supported"),
    )
}

/// The end of Python's `ids[:end]`.
fn slice_end(len: usize, end: i64) -> usize {
    if end >= 0 {
        len.min(usize::try_from(end).unwrap_or(usize::MAX))
    } else {
        len.saturating_sub(usize::try_from(end.unsigned_abs()).unwrap_or(usize::MAX))
    }
}
