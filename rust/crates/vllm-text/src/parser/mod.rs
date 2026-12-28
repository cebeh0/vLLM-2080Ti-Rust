// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Answers to reasoning, content and tool calls: `--reasoning-parser` and
//! `--tool-call-parser` with `--enable-auto-tool-choice` of the reference
//! (`parser/abstract_parser.py`), for the parsers `qwen4`
//! (`parser/engine/adapters.py`, `parser/qwen4.py`) and `muse_glimmer`
//! ([`muse`]), with what the chat route does around the parser
//! (`stream_processor.py` and `message_assembly.py`).
//!
//! With `qwen4`, a tool choice that has to be forced on the model needs a
//! grammar for the sampler. This port has none, so
//! [`ChatParsers::check_tools`] refuses those requests. With `muse_glimmer`
//! the reference forces nothing: the model decides, as with `auto`.

mod arguments;
mod engine;
mod events;
mod grammar;
mod lexer;
mod message;
mod muse;
mod scanner;
mod schema;

use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use vllm_core::FinishReason;

pub use message::{ChatMessage, DeltaFunctionCall, DeltaMessage, DeltaToolCall, ToolCall};

use crate::chat::{ChatFormat, ChatOptions};
use crate::error::ClientError;
use crate::pydantic::{self, Finding};
use crate::pyjson::{JsonError, Value};
use crate::response::chat_finish_reason;
use crate::tokenizer::Tokenizer;
use engine::ParserEngine;
use grammar::{Grammar, State};
use message::append;
use muse::MuseStream;
use schema::ToolSchemas;

/// An answer the reference's parser fails on; the request ends with an error.
#[derive(Debug, Clone, PartialEq)]
pub enum ParserError {
    /// `parameters.properties` of the tool is not an object but of the type
    /// `found`, which has no such attribute in Python.
    Schema {
        found: &'static str,
        attribute: &'static str,
    },
    /// A call written as JSON names its tool with something else than text.
    Name(Value),
    /// A call written as JSON holds an integer with too many digits.
    Json(JsonError),
}

impl fmt::Display for ParserError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Schema { found, attribute } => {
                write!(f, "'{found}' object has no attribute '{attribute}'")
            }
            Self::Name(name) => f.write_str(&pydantic::error_text(
                "FunctionCall",
                &[Finding {
                    place: "name".into(),
                    kind: "string_type",
                    message: "Input should be a valid string".into(),
                    input: name.clone(),
                }],
            )),
            Self::Json(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ParserError {}

/// `random_uuid`: 64 random bits as 16 hexadecimal digits.
pub fn random_id() -> String {
    // The standard library seeds every `RandomState` for its hash maps from
    // the system's random numbers.
    let mut hasher = RandomState::new().build_hasher();
    hasher.write_u8(0);
    format!("{:016x}", hasher.finish())
}

/// `make_tool_call_id`.
fn tool_call_id() -> String {
    format!("chatcmpl-tool-{}", random_id())
}

/// The parsers the server was started with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserConfig {
    /// Whose answers they read: `qwen4` or `muse_glimmer`.
    pub format: ChatFormat,
    /// `--reasoning-parser`.
    pub reasoning: bool,
    /// `--tool-call-parser` with `--enable-auto-tool-choice`.
    pub tools: bool,
    /// `VLLM_ENFORCE_STRICT_TOOL_CALLING`, on by default.
    pub strict_tools: bool,
}

impl ParserConfig {
    /// Whether a request may limit its reasoning (`thinking_token_budget`).
    /// The reference needs the strings that start and end it for this
    /// (`ReasoningConfig.enabled`), and its parser of Muse Glimmer names none.
    pub fn limits_reasoning(&self) -> bool {
        self.reasoning && self.format == ChatFormat::Qwen4
    }
}

/// `tool_choice` of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolChoice {
    /// `null`.
    Null,
    None,
    Auto,
    Required,
    /// The named function.
    Function(String),
}

/// A tool choice that needs no grammar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolMode {
    /// `tool_choice` is `null`: calls are read but not returned.
    Null,
    None,
    Auto,
    /// `muse_glimmer` only.
    Required,
    /// A named function; `muse_glimmer` only, and any function can be called.
    Function,
}

impl ToolMode {
    fn is_forced(self) -> bool {
        matches!(self, Self::Required | Self::Function)
    }

    /// `keeps_tool_calls`: whether the client gets the calls.
    fn keeps_calls(self) -> bool {
        self == Self::Auto || self.is_forced()
    }
}

/// What the parser reads of a request.
#[derive(Debug, Clone)]
pub struct ParserRequest {
    mode: ToolMode,
    tools: Arc<ToolSchemas>,
    thinking: bool,
    include_reasoning: bool,
    /// `parallel_tool_calls` is `false`.
    single_call: bool,
}

impl ParserRequest {
    /// `options` as the chat encoder gets them.
    pub fn new(
        mode: ToolMode,
        options: &ChatOptions,
        include_reasoning: bool,
        parallel_tool_calls: Option<bool>,
    ) -> Self {
        Self {
            mode,
            tools: Arc::new(ToolSchemas::new(options.tools.as_ref())),
            thinking: thinking(options),
            include_reasoning,
            single_call: parallel_tool_calls == Some(false),
        }
    }

    /// Whether the model thinks before it answers, as far as the request
    /// decides (Qwen4; Muse always does).
    pub fn thinking(&self) -> bool {
        self.thinking
    }

    fn finish_reason(&self, engine: Option<FinishReason>, has_calls: bool) -> &'static str {
        chat_finish_reason(engine, has_calls, self.mode == ToolMode::Function)
    }
}

/// `Qwen4Parser.__init__` on the keyword arguments of `build_chat_params`.
fn thinking(options: &ChatOptions) -> bool {
    let kwargs = options.parser_kwargs();
    let toggle = kwargs
        .get("thinking")
        .or_else(|| kwargs.get("enable_thinking"));
    let effort = kwargs.get_str("reasoning_effort");
    toggle != Some(&Value::Bool(false)) && !matches!(effort, Some("off" | "none"))
}

/// A complete answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedChat {
    pub message: ChatMessage,
    pub finish_reason: &'static str,
    pub reasoning_tokens: usize,
}

/// One step of a streamed answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatStreamStep {
    /// `None` if there is nothing to send yet.
    pub delta: Option<DeltaMessage>,
    /// Set with the last step.
    pub finish_reason: Option<&'static str>,
}

/// Makes the parsers of the server's requests.
#[derive(Debug, Clone)]
pub struct ChatParsers {
    config: ParserConfig,
    tokenizer: Arc<Tokenizer>,
    grammar: Arc<Grammar>,
}

impl ChatParsers {
    pub fn new(tokenizer: Arc<Tokenizer>, config: ParserConfig) -> Self {
        Self {
            config,
            grammar: Arc::new(Grammar::new(&tokenizer)),
            tokenizer,
        }
    }

    pub fn config(&self) -> ParserConfig {
        self.config
    }

    /// Refuses the tool choices this server cannot follow. `tools` as the
    /// request's models dump them, after their validation.
    pub fn check_tools(
        &self,
        tools: Option<&Value>,
        choice: &ToolChoice,
        parallel_tool_calls: Option<bool>,
    ) -> Result<ToolMode, ClientError> {
        let without_parser = |choice: String| {
            ClientError::new(format!("{choice} requires --tool-call-parser to be set"))
        };
        let without_grammar = |parameter: &'static str, what: &str| {
            ClientError::of(
                parameter,
                format!("{what} needs guided decoding, which this server does not support."),
            )
        };
        match choice {
            ToolChoice::Null => Ok(ToolMode::Null),
            ToolChoice::None => Ok(ToolMode::None),
            ToolChoice::Auto if !self.config.tools => Err(ClientError::new(
                "\"auto\" tool choice requires --enable-auto-tool-choice and \
                 --tool-call-parser to be set",
            )),
            ToolChoice::Required if !self.config.tools => {
                Err(without_parser("tool_choice=\"required\"".into()))
            }
            ToolChoice::Function(name) if !self.config.tools => {
                Err(without_parser(format!("tool_choice=function \"{name}\"")))
            }
            ToolChoice::Auto if self.config.format == ChatFormat::Muse => Ok(ToolMode::Auto),
            ToolChoice::Required if self.config.format == ChatFormat::Muse => {
                Ok(ToolMode::Required)
            }
            ToolChoice::Function(_) if self.config.format == ChatFormat::Muse => {
                Ok(ToolMode::Function)
            }
            ToolChoice::Required => Err(without_grammar("tool_choice", "tool_choice=\"required\"")),
            ToolChoice::Function(_) => Err(without_grammar(
                "tool_choice",
                "A named function in tool_choice",
            )),
            ToolChoice::Auto if self.config.strict_tools && has_strict_tool(tools) => {
                Err(without_grammar("tools", "A tool with \"strict\": true"))
            }
            ToolChoice::Auto if self.config.strict_tools && parallel_tool_calls == Some(false) => {
                Err(without_grammar(
                    "parallel_tool_calls",
                    "parallel_tool_calls=false with tool_choice=\"auto\"",
                ))
            }
            ToolChoice::Auto => Ok(ToolMode::Auto),
        }
    }

    /// `adjust_request`: the parser needs the special tokens in the text, and
    /// without spaces around them unless the request asks for these. (Muse's
    /// parser leaves the spaces alone; its tokenizer writes none.)
    pub fn adjust_output(
        &self,
        mode: ToolMode,
        skip_special_tokens: &mut bool,
        spaces_between_special_tokens: &mut bool,
        spaces_requested: bool,
    ) {
        if self.config.reasoning || (self.config.tools && mode != ToolMode::None) {
            *skip_special_tokens = false;
            if self.config.format == ChatFormat::Qwen4 {
                *spaces_between_special_tokens &= spaces_requested;
            }
        }
    }

    /// Takes a complete answer apart: `text` without the stop token, `ids`
    /// with it.
    pub fn parse(
        &self,
        request: &ParserRequest,
        prompt: &[u32],
        text: &str,
        ids: &[u32],
        finish_reason: Option<FinishReason>,
    ) -> Result<ParsedChat, ParserError> {
        let (mut reasoning, mut content, mut tool_calls);
        // Muse's parser counts no reasoning tokens.
        let mut reasoning_tokens = 0;
        match self.config.format {
            ChatFormat::Qwen4 => {
                let mut parser = ChatParser::new(self, request, prompt);
                (reasoning, content) = parser.split_reasoning(text);
                (tool_calls, content) = parser.split_tool_calls(content)?;
                reasoning_tokens = parser.count_reasoning(ids)?;
            }
            ChatFormat::Muse => {
                let parts = muse::parse(self.config, request.mode, &request.tools, text);
                (reasoning, content) = (parts.reasoning, parts.content);
                tool_calls = parts.tool_calls;
            }
        }
        if !request.include_reasoning {
            reasoning = None;
        }
        if !request.mode.keeps_calls() {
            tool_calls.clear();
        } else if request.single_call {
            tool_calls.truncate(1);
        }
        if request.mode.is_forced() {
            content.get_or_insert_with(String::new);
        }
        Ok(ParsedChat {
            finish_reason: request.finish_reason(finish_reason, !tool_calls.is_empty()),
            message: ChatMessage {
                content,
                tool_calls,
                reasoning,
            },
            reasoning_tokens,
        })
    }

    /// The parser of one streamed answer.
    pub fn stream(&self, request: &ParserRequest, prompt: &[u32]) -> ChatStream {
        let parser = match self.config.format {
            ChatFormat::Qwen4 => {
                StreamParser::Qwen4(Box::new(ChatParser::new(self, request, prompt)))
            }
            ChatFormat::Muse => StreamParser::Muse(MuseStream::new(
                self.tokenizer.clone(),
                self.config,
                request.mode,
                request.tools.clone(),
                prompt,
            )),
        };
        ChatStream {
            parser,
            config: self.config,
            request: request.clone(),
            ids: Vec::new(),
            call_started: false,
            saw_tokens: false,
            sent_calls: false,
        }
    }

    fn engine(&self, tools: Arc<ToolSchemas>, start: State) -> ParserEngine {
        ParserEngine::new(&self.tokenizer, &self.grammar, tools, start)
    }
}

/// Whether a tool's arguments have to follow its schema exactly.
fn has_strict_tool(tools: Option<&Value>) -> bool {
    let Some(Value::List(tools)) = tools else {
        return false;
    };
    tools.iter().any(|tool| match tool {
        Value::Dict(tool) => match tool.get("function") {
            Some(Value::Dict(function)) => function.get("strict") == Some(&Value::Bool(true)),
            _ => false,
        },
        _ => false,
    })
}

/// `DelegatingParser` with the parsers of Qwen4, which share an engine: a
/// reasoning pass, then a tool pass over the content.
#[derive(Debug)]
struct ChatParser {
    shared: ChatParsers,
    request: ParserRequest,
    reasoning: Option<ParserEngine>,
    tools: Option<ParserEngine>,
    /// Where the answer starts: `Content` if the prompt closed the thinking
    /// block, or if the model does not think.
    start: State,
    /// The stream is past the reasoning.
    reasoning_ended: bool,
}

impl ChatParser {
    fn new(shared: &ChatParsers, request: &ParserRequest, prompt: &[u32]) -> Self {
        let config = shared.config;
        let start = if shared.grammar.ends_reasoning(prompt, request.thinking) {
            State::Content
        } else {
            State::Reasoning
        };
        let reasoning = config.reasoning.then(|| {
            let mut engine = shared.engine(Arc::default(), start);
            engine.set_skip_tools();
            engine
        });
        let tools = config.tools.then(|| {
            let mut engine = shared.engine(request.tools.clone(), State::Content);
            if !config.reasoning {
                engine.set_skip_reasoning();
            }
            engine.suppress_tools = request.mode == ToolMode::None && !request.tools.is_empty();
            engine
        });
        Self {
            shared: shared.clone(),
            request: request.clone(),
            reasoning_ended: reasoning.is_none() || start == State::Content,
            reasoning,
            tools,
            start,
        }
    }

    fn split_reasoning(&mut self, text: &str) -> (Option<String>, Option<String>) {
        match &mut self.reasoning {
            Some(engine) if self.request.thinking => engine.split_reasoning(text),
            _ => (None, Some(text.to_owned())),
        }
    }

    fn split_tool_calls(
        &mut self,
        content: Option<String>,
    ) -> Result<(Vec<ToolCall>, Option<String>), ParserError> {
        let Some(engine) = &mut self.tools else {
            return Ok((Vec::new(), content));
        };
        let parsed = engine.parse(&content.unwrap_or_default(), &[])?;
        Ok((parsed.tool_calls, parsed.content))
    }

    /// The reasoning tokens of a complete answer, by its token ids.
    fn count_reasoning(&self, ids: &[u32]) -> Result<usize, ParserError> {
        if self.reasoning.is_none() || ids.is_empty() {
            return Ok(0);
        }
        // Without tools: only the number matters.
        let mut engine = self.shared.engine(Arc::default(), self.start);
        let text = self.shared.tokenizer.decode(ids).unwrap_or_default();
        engine.parse(&text, ids)?;
        Ok(engine.reasoning_tokens())
    }

    /// `parse_delta`.
    fn step(
        &mut self,
        text: &str,
        ids: &[u32],
        last: bool,
    ) -> Result<Option<DeltaMessage>, ParserError> {
        let mut delta: Option<DeltaMessage> = None;
        let mut transitioned = false;
        let mut content = text.to_owned();
        let mut content_ids = ids;
        if let Some(engine) = self.reasoning.as_mut().filter(|_| !self.reasoning_ended) {
            delta = engine.step(text, ids)?;
            if engine.reasoning_ended() {
                self.reasoning_ended = true;
                transitioned = true;
                content_ids = self.shared.grammar.content_ids(ids);
                // The start of a marker may still wait in the engine.
                let mut rest = delta.as_mut().and_then(|d| d.content.take());
                append(&mut rest, engine.finish()?.and_then(|d| d.content));
                content = rest.flatten().unwrap_or_default();
                if self.tools.is_none() && !content.is_empty() {
                    delta.get_or_insert_with(DeltaMessage::default).content =
                        Some(Some(content.clone()));
                }
            }
        }
        if let Some(engine) = self.tools.as_mut().filter(|_| self.reasoning_ended) {
            let reasoning = delta.and_then(|d| d.reasoning);
            delta = engine.step(&content, content_ids)?;
            if self.request.mode == ToolMode::None {
                if let Some(delta) = &mut delta {
                    delta.tool_calls.clear();
                }
            }
            if reasoning.is_some() {
                delta.get_or_insert_with(DeltaMessage::default).reasoning = reasoning;
            }
        } else if delta.is_none() && self.reasoning_ended && !transitioned {
            // Past the reasoning without a tool parser: the text as it is.
            delta = Some(DeltaMessage::of_content(text));
        }
        if last {
            delta = self.finish(delta)?;
        }
        Ok(delta)
    }

    /// The last delta with what the engines still hold.
    fn finish(
        &mut self,
        mut delta: Option<DeltaMessage>,
    ) -> Result<Option<DeltaMessage>, ParserError> {
        if self.tools.is_some() {
            // `_append_unstreamed_tool_args`: sets the field even if there is
            // nothing to append.
            let call = delta.as_mut().and_then(|d| d.tool_calls.last_mut());
            if let Some(call) = call {
                call.function.arguments.get_or_insert_with(String::new);
            }
        }
        let reasoning = self.reasoning.as_mut().filter(|_| !self.reasoning_ended);
        for engine in reasoning.into_iter().chain(&mut self.tools) {
            let Some(rest) = engine.finish()? else {
                continue;
            };
            match &mut delta {
                None => delta = Some(rest),
                Some(delta) => {
                    append(&mut delta.content, rest.content);
                    append(&mut delta.reasoning, rest.reasoning);
                    delta.tool_calls.extend(rest.tool_calls);
                }
            }
        }
        Ok(delta)
    }
}

#[derive(Debug)]
enum StreamParser {
    Qwen4(Box<ChatParser>),
    Muse(MuseStream),
}

/// `ChatStreamProcessor`: the parser of one streamed answer.
#[derive(Debug)]
pub struct ChatStream {
    parser: StreamParser,
    config: ParserConfig,
    request: ParserRequest,
    /// The answer so far, if only a second look at it counts its reasoning
    /// tokens.
    ids: Vec<u32>,
    /// There is a `<tool_call>` in `ids`.
    call_started: bool,
    saw_tokens: bool,
    sent_calls: bool,
}

impl ChatStream {
    /// Logprobs and token ids would show the reasoning the request does not
    /// want to see.
    pub fn hides_metadata(&self) -> bool {
        (self.config.reasoning || self.config.tools) && !self.request.include_reasoning
    }

    /// `count_reasoning_tokens`: the reasoning tokens so far. If the prompt
    /// closed the thinking block there are none, but the reference parses
    /// the whole answer again to find that out and can fail on a malformed
    /// tool call, even one that nobody gets to see. Without a call there is
    /// nothing to fail on.
    pub fn reasoning_tokens(&self) -> Result<usize, ParserError> {
        let StreamParser::Qwen4(parser) = &self.parser else {
            return Ok(0);
        };
        if self.call_started {
            return parser.count_reasoning(&self.ids);
        }
        let engine = parser.reasoning.as_ref();
        Ok(engine.map_or(0, ParserEngine::reasoning_tokens))
    }

    /// The next output of the engine.
    pub fn step(
        &mut self,
        text: &str,
        ids: &[u32],
        finish_reason: Option<FinishReason>,
    ) -> Result<ChatStreamStep, ParserError> {
        let mut delta = if text.is_empty() && ids.is_empty() && !self.saw_tokens {
            // The answer ended without output.
            Some(DeltaMessage::default())
        } else {
            let last = finish_reason.is_some();
            let delta = match &mut self.parser {
                StreamParser::Qwen4(parser) => parser.step(text, ids, last)?,
                StreamParser::Muse(parser) => parser.step(text, ids, last),
            };
            if self.hides_metadata() {
                delta.and_then(|mut delta| {
                    delta.reasoning = Some(None);
                    (delta.has_content() || !delta.tool_calls.is_empty()).then_some(delta)
                })
            } else {
                delta
            }
        };
        self.saw_tokens |= !ids.is_empty();
        if let StreamParser::Qwen4(parser) = &self.parser {
            if parser.reasoning.is_some() && parser.start == State::Content {
                let grammar = &parser.shared.grammar;
                self.call_started |= ids.iter().any(|&id| grammar.starts_call(id));
                self.ids.extend(ids);
            }
        }
        if let Some(message) = delta.as_mut().filter(|d| !d.tool_calls.is_empty()) {
            if self.request.mode.keeps_calls() {
                self.sent_calls = true;
                if self.request.single_call {
                    message.tool_calls.retain(|call| call.index == 0);
                }
            } else {
                message.tool_calls.clear();
                if !message.has_content() && !message.has_reasoning() {
                    delta = None;
                }
            }
        }
        Ok(ChatStreamStep {
            delta,
            finish_reason: finish_reason
                .map(|reason| self.request.finish_reason(Some(reason), self.sent_calls)),
        })
    }
}
