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
mod muse;

use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use sha2::{Digest, Sha256};

pub use encoder::{encode, EncodeOptions, Segment};
pub use messages::{MediaItem, MediaLimits, Modality};

use crate::error::ClientError;
use crate::params::TokenizeParams;
use crate::pyjson::{Dict, Value};
use crate::tokenizer::{Tokenizer, TokenizerError};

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

    /// What reaches the chat template or the checkpoint's encoder: the
    /// request's tools win over the server's defaults, and
    /// `chat_template_kwargs` over both.
    fn template_kwargs(&self) -> Dict {
        let mut kwargs = self.default_chat_template_kwargs.clone();
        if let Some(tools) = self.tools.as_ref().filter(|tools| **tools != Value::None) {
            kwargs.insert("tools", tools.clone());
        }
        merge_kwargs(kwargs, &self.request_kwargs())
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

/// How a checkpoint turns a chat into its prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFormat {
    /// The chat encoder that comes with Qwen4 (`Qwen4Renderer`).
    Qwen4,
    /// The chat template of Muse Glimmer 1.5 (`HfRenderer`).
    Muse,
}

impl ChatFormat {
    /// The format of the checkpoint in `dir`. A template must be the one the
    /// port implements.
    pub fn of_checkpoint(dir: &Path) -> Result<Self, TokenizerError> {
        let path = dir.join("chat_template.jinja");
        let template = match std::fs::read(&path) {
            Ok(template) => template,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Self::Qwen4),
            Err(e) => return Err(TokenizerError::Read(path, e)),
        };
        let hash = Sha256::digest(&template);
        let hash: String = hash.iter().map(|b| format!("{b:02x}")).collect();
        if hash == muse::TEMPLATE_SHA256 {
            return Ok(Self::Muse);
        }
        let what = format!("the port does not know this chat template (SHA-256 {hash})");
        Err(TokenizerError::Invalid(path, what))
    }
}

/// Renders the prompts of chats (`vllm/renderers`).
#[derive(Debug, Clone)]
pub struct ChatRenderer {
    tokenizer: Arc<Tokenizer>,
    limits: MediaLimits,
    format: ChatFormat,
}

impl ChatRenderer {
    pub fn new(tokenizer: Arc<Tokenizer>, limits: MediaLimits, format: ChatFormat) -> Self {
        Self {
            tokenizer,
            limits,
            format,
        }
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The first half of `render_messages`: what the messages hold. The
    /// reference loads the media next, before it looks at anything else.
    pub fn parse(&self, messages: Vec<Message>) -> Result<Conversation, ClientError> {
        let (messages, media) = match self.format {
            ChatFormat::Qwen4 => {
                // Results of tools move before the media are collected, so
                // that both keep the same order.
                let messages = encoder::reorder_tool_results(messages);
                messages::parse(&messages, &self.limits, false)?
            }
            ChatFormat::Muse => messages::parse(&messages, &self.limits, true)?,
        };
        Ok(Conversation { messages, media })
    }

    /// The second half: the conversation as token ids, cut and checked by
    /// `params`.
    pub fn encode(
        &self,
        conversation: Conversation,
        options: &ChatOptions,
        params: &TokenizeParams,
    ) -> Result<RenderedChat, ClientError> {
        let messages = conversation.messages;
        let last_message = messages.last().cloned();
        let token_ids = match self.format {
            ChatFormat::Qwen4 => params.apply(self.encode_qwen4(messages, options)?)?,
            ChatFormat::Muse => {
                let text = self.muse_text(messages, options)?;
                params.encode(&self.tokenizer, &text)?
            }
        };
        Ok(RenderedChat {
            token_ids,
            last_message,
        })
    }

    fn encode_qwen4(
        &self,
        messages: Vec<Dict>,
        options: &ChatOptions,
    ) -> Result<Vec<u32>, ClientError> {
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
        Ok(token_ids)
    }

    /// `safe_apply_chat_template`: the prompt as text.
    fn muse_text(&self, messages: Vec<Dict>, options: &ChatOptions) -> Result<String, ClientError> {
        let mut kwargs = options.template_kwargs();
        if kwargs.contains_key("conversation") {
            return Err(ClientError::new(
                "safe_apply_chat_template() got multiple values for argument 'conversation'",
            ));
        }
        if messages.is_empty() {
            return Err(ClientError::new(
                "Cannot apply chat template to an empty conversation. Provide at least one \
                 message.",
            ));
        }
        let tools = kwargs.remove("tools");
        if let Some(tools) = &tools {
            let is_dict = |tool: &Value| matches!(tool, Value::Dict(_));
            if !matches!(tools, Value::List(tools) if tools.iter().all(is_dict)) {
                return Err(ClientError::new(
                    "Tools should either be a JSON schema, or a callable function with type \
                     hints and a docstring suitable for auto-conversion to a schema.",
                ));
            }
        }
        if kwargs.contains_key("messages") {
            return Err(ClientError::new(
                "jinja2.environment.Template.render() got multiple values for keyword argument \
                 'messages'",
            ));
        }
        if let Some(clock) = kwargs.get("strftime_now") {
            return Err(ClientError::new(format!(
                "'{}' object is not callable",
                clock.type_name()
            )));
        }
        let bos_token = || {
            let id = self.tokenizer.bos_token_id();
            let name = id.and_then(|id| self.tokenizer.token_str(id));
            Value::Str(name.unwrap_or_default())
        };
        let vars = muse::Variables {
            bos_token: kwargs.remove("bos_token").unwrap_or_else(bos_token),
            tools,
            add_generation_prompt: options.add_generation_prompt,
            reasoning_effort: kwargs.remove("reasoning_effort"),
            cutoff_date: kwargs.remove("cutoff_date"),
            current_date: kwargs
                .remove("current_date")
                .unwrap_or_else(|| Value::Str(today())),
            deferred_render_mode: kwargs.remove("deferred_render_mode"),
            response_format: kwargs.remove("response_format"),
        };
        if options.continue_final_message {
            muse::render_unfinished(messages, &vars)
        } else {
            muse::render(&messages, &vars)
        }
    }
}

/// The date in UTC, as `strftime_now('%Y-%m-%d')` gives it in the reference's
/// container.
fn today() -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    let (year, month, day) = civil_date(now.map_or(0, |now| now.as_secs() / 86_400));
    format!("{year:04}-{month:02}-{day:02}")
}

/// Year, month and day, `days` after 1970-01-01 (Gregorian calendar).
fn civil_date(days: u64) -> (u64, u64, u64) {
    // Counted from 0000-03-01, so that a leap day ends its year.
    let days = days + 719_468;
    let era = days / 146_097;
    let day_of_era = days % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1_460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = (month_from_march + 2) % 12 + 1;
    let year = 400 * era + year_of_era + u64::from(month <= 2);
    (year, month, day)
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
        let mut kwargs = options.template_kwargs();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        for (days, date) in [
            (0, (1970, 1, 1)),
            (58, (1970, 2, 28)),
            (59, (1970, 3, 1)),
            (11_016, (2000, 2, 29)),
            (11_017, (2000, 3, 1)),
            (20_815, (2026, 12, 28)),
            (20_818, (2026, 12, 31)),
            (20_819, (2027, 1, 1)),
            (47_540, (2100, 2, 28)),
            (47_541, (2100, 3, 1)),
        ] {
            assert_eq!(civil_date(days), date, "{days}");
        }
    }
}
