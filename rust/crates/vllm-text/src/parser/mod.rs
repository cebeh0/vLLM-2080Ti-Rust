// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Answers to reasoning, content and tool calls: `--reasoning-parser qwen4`
//! and `--tool-call-parser qwen4 --enable-auto-tool-choice` of the reference
//! (`parser/abstract_parser.py`, `parser/engine/adapters.py`,
//! `parser/qwen4.py`), with what the chat route does around the parser
//! (`stream_processor.py` and `message_assembly.py`).
//!
//! A tool choice that has to be forced on the model needs a grammar for the
//! sampler. This port has none, so [`ChatParsers::check_tools`] refuses those
//! requests.

mod arguments;
mod engine;
mod events;
mod grammar;
mod lexer;
mod message;
mod scanner;
mod schema;

use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use vllm_core::FinishReason;

pub use message::{ChatMessage, DeltaFunctionCall, DeltaMessage, DeltaToolCall, ToolCall};

use crate::chat::ChatOptions;
use crate::error::ClientError;
use crate::pydantic::{self, Finding};
use crate::pyjson::{JsonError, Value};
use crate::response::chat_finish_reason;
use crate::tokenizer::Tokenizer;
use engine::ParserEngine;
use grammar::{Grammar, State};
use message::append;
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

/// The parsers the server was started with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParserConfig {
    /// `--reasoning-parser qwen4`.
    pub reasoning: bool,
    /// `--tool-call-parser qwen4 --enable-auto-tool-choice`.
    pub tools: bool,
    /// `VLLM_ENFORCE_STRICT_TOOL_CALLING`, on by default.
    pub strict_tools: bool,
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
    /// decides.
    pub fn thinking(&self) -> bool {
        self.thinking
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
    /// without spaces around them unless the request asks for these.
    pub fn adjust_output(
        &self,
        mode: ToolMode,
        skip_special_tokens: &mut bool,
        spaces_between_special_tokens: &mut bool,
        spaces_requested: bool,
    ) {
        if self.config.reasoning || (self.config.tools && mode != ToolMode::None) {
            *skip_special_tokens = false;
            *spaces_between_special_tokens &= spaces_requested;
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
        let mut parser = ChatParser::new(self, request, prompt);
        let (mut reasoning, content) = parser.split_reasoning(text);
        let (mut tool_calls, content) = parser.split_tool_calls(content)?;
        let reasoning_tokens = parser.count_reasoning(ids)?;
        if !request.include_reasoning {
            reasoning = None;
        }
        if request.mode != ToolMode::Auto {
            tool_calls.clear();
        } else if request.single_call {
            tool_calls.truncate(1);
        }
        Ok(ParsedChat {
            finish_reason: chat_finish_reason(finish_reason, !tool_calls.is_empty(), false),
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
        ChatStream {
            parser: ChatParser::new(self, request, prompt),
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

/// `DelegatingParser`: a reasoning pass, then a tool pass over the content.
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
        let has_parser = self.reasoning.is_some() || self.tools.is_some();
        if has_parser && !self.request.include_reasoning {
            delta = delta.and_then(|mut delta| {
                delta.reasoning = Some(None);
                (delta.has_content() || !delta.tool_calls.is_empty()).then_some(delta)
            });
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

/// `ChatStreamProcessor`: the parser of one streamed answer.
#[derive(Debug)]
pub struct ChatStream {
    parser: ChatParser,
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
        let config = self.parser.shared.config;
        (config.reasoning || config.tools) && !self.parser.request.include_reasoning
    }

    /// `count_reasoning_tokens`: the reasoning tokens so far. If the prompt
    /// closed the thinking block there are none, but the reference parses
    /// the whole answer again to find that out and can fail on a malformed
    /// tool call, even one that nobody gets to see. Without a call there is
    /// nothing to fail on.
    pub fn reasoning_tokens(&self) -> Result<usize, ParserError> {
        if self.call_started {
            return self.parser.count_reasoning(&self.ids);
        }
        let engine = self.parser.reasoning.as_ref();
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
            self.parser.step(text, ids, finish_reason.is_some())?
        };
        self.saw_tokens |= !ids.is_empty();
        if self.parser.reasoning.is_some() && self.parser.start == State::Content {
            let grammar = &self.parser.shared.grammar;
            self.call_started |= ids.iter().any(|&id| grammar.starts_call(id));
            self.ids.extend(ids);
        }
        if let Some(message) = delta.as_mut().filter(|d| !d.tool_calls.is_empty()) {
            if self.parser.request.mode == ToolMode::Auto {
                self.sent_calls = true;
                if self.parser.request.single_call {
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
                .map(|reason| chat_finish_reason(Some(reason), self.sent_calls, false)),
        })
    }
}
