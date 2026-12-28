// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `POST /v1/chat/completions` (`entrypoints/openai/chat_completion/serving.py`,
//! with `render_chat` of `renderers/online_renderer.py`).

use std::collections::VecDeque;
use std::sync::Arc;

use serde::Serialize;
use vllm_core::{DraftMetrics, FinishReason};
use vllm_media::processor::PromptImage;
use vllm_text::output::{CompletionOutput, StopReason};
use vllm_text::params::TokenizeRequest;
use vllm_text::parser::{ChatStream, DeltaMessage, ParserError, ParserRequest, ToolChoice};
use vllm_text::pydantic::{self, Finding};
use vllm_text::pyjson::{Dict, Value};
use vllm_text::response::{
    ChatCompletionLogProbs, CompletionTokenUsageInfo, LogprobStyle, PerRequestMetrics,
    PromptLogprobs, PromptTokenUsageInfo, UsageInfo,
};
use vllm_text::{ChatOptions, ClientError, RequestOutput, TokenizeParams};

use crate::body::{to_int, ValidRequest};
use crate::completion::{decode, only_drafts};
use crate::error::{ApiError, Failure};
use crate::frontend::Job;
use crate::json;
use crate::sampling::{process_inputs, verify_token_ids, Asked, Sampling};
use crate::service::{
    base_request_id, event, now, refuse_mm_kwargs, stream, truncation_side, Events, Reply, Service,
    UsageOptions,
};

impl From<ParserError> for Failure {
    fn from(error: ParserError) -> Self {
        match error {
            ParserError::Schema { .. } => Self::Internal(error.to_string()),
            ParserError::Name(_) | ParserError::Json(_) => {
                Self::Client(ClientError::new(error.to_string()))
            }
        }
    }
}

pub(crate) async fn create(
    service: &Arc<Service>,
    mut request: ValidRequest,
    request_id: Option<&str>,
) -> Result<Reply, ApiError> {
    service.check_model(&request)?;
    service.frontend.check_alive()?;
    let mode = service.parsers.check_tools(
        request.get("tools"),
        &tool_choice(&request),
        request.boolean("parallel_tool_calls"),
    )?;
    let options = options(service, &request);
    options.check_template()?;
    let role = if options.add_generation_prompt {
        Some("assistant")
    } else {
        let last = request.messages.last();
        last.map(|last| last.fields.get_str("role").unwrap_or_default())
    };
    let role = role.map(str::to_owned);
    let rendered = render(service, &mut request, &options).await?;
    if request.flag("use_beam_search") {
        return Err(ClientError::of(
            "use_beam_search",
            "This server does not support beam search.",
        )
        .into());
    }

    let mut skip_special_tokens = request.boolean("skip_special_tokens").unwrap_or(true);
    let mut spaces_between_special_tokens = request.flag("spaces_between_special_tokens");
    service.parsers.adjust_output(
        mode,
        &mut skip_special_tokens,
        &mut spaces_between_special_tokens,
        request.sets("spaces_between_special_tokens"),
    );

    let include_reasoning = request.flag("include_reasoning");
    let parser = ParserRequest::new(
        mode,
        &options,
        include_reasoning,
        request.boolean("parallel_tool_calls"),
    );
    let id = format!("chatcmpl-{}", base_request_id(request_id, &request));
    let answer = Answer::new(service, &request, id, role, parser, &rendered)?;
    let Rendered { prompt, images, .. } = rendered;
    let (max_tokens, _) = max_tokens(&request);
    let truncate = request.int("truncate_prompt_tokens");
    let top_logprobs = request.int("top_logprobs");
    let asked = Asked {
        max_tokens: service
            .route
            .max_tokens(max_tokens, prompt.len(), truncate)?,
        logprobs: top_logprobs.filter(|_| answer.logprobs && !answer.names_candidates),
        prompt_logprobs: request
            .int("prompt_logprobs")
            .or(top_logprobs.filter(|_| answer.echo)),
        skip_special_tokens,
        spaces_between_special_tokens,
    };
    let mut sampling = Sampling::new(&request, asked, &service.route)?;

    let submit = || {
        sampling.params = process_inputs(service, &request, (&prompt, &images), sampling.params)?;
        service.frontend.submit(vec![Job {
            id: answer.id.clone(),
            prompt,
            images,
            sampling,
            cache_salt: request.text("cache_salt").map(str::to_owned),
        }])
    };
    let outputs = submit();
    if request.flag("stream") {
        return Ok(stream(outputs, ChatEvents::new(&request, answer)));
    }
    let mut outputs = outputs?;
    let mut last = None;
    while let Some((_, output)) = outputs.next().await? {
        last = Some(output);
    }
    match last {
        Some(output) => Ok(Reply::Json(answer.complete(&output)?)),
        None => Err(ApiError::internal("No output received from the engine.")),
    }
}

fn tool_choice(request: &ValidRequest) -> ToolChoice {
    match request.get("tool_choice") {
        None => ToolChoice::Null,
        Some(Value::Dict(named)) => {
            let name = match named.get("function") {
                Some(Value::Dict(function)) => function.get_str("name"),
                _ => None,
            };
            ToolChoice::Function(name.unwrap_or_default().to_owned())
        }
        Some(choice) => match choice.to_str().as_str() {
            "none" => ToolChoice::None,
            "required" => ToolChoice::Required,
            _ => ToolChoice::Auto,
        },
    }
}

/// What the chat encoder gets, for `/tokenize` as well.
fn options(service: &Service, request: &ValidRequest) -> ChatOptions {
    ChatOptions {
        tools: request.get("tools").cloned(),
        reasoning_effort: request.text("reasoning_effort").map(str::to_owned),
        add_generation_prompt: request.flag("add_generation_prompt"),
        continue_final_message: request.flag("continue_final_message"),
        chat_template: request.text("chat_template").map(str::to_owned),
        chat_template_kwargs: request
            .dict("chat_template_kwargs")
            .cloned()
            .unwrap_or_default(),
        default_chat_template_kwargs: service.config.default_chat_template_kwargs.clone(),
    }
}

/// The limit of the output, and the field it comes from.
fn max_tokens(request: &ValidRequest) -> (Option<i64>, &'static str) {
    match request.int("max_completion_tokens") {
        Some(max) => (Some(max), "max_completion_tokens"),
        None => (request.int("max_tokens"), "max_tokens"),
    }
}

struct Rendered {
    prompt: Vec<i64>,
    images: Vec<PromptImage>,
    last_message: Option<Dict>,
}

/// `preprocess_chat`: the messages as token ids.
async fn render(
    service: &Service,
    request: &mut ValidRequest,
    options: &ChatOptions,
) -> Result<Rendered, Failure> {
    refuse_mm_kwargs(request)?;
    let (max_tokens, param) = max_tokens(request);
    let tokenize = TokenizeParams::new(TokenizeRequest {
        max_total_tokens: Some(service.max_model_len()),
        max_output_tokens: max_tokens.map(|n| usize::try_from(n).unwrap_or(0)),
        max_output_tokens_param: Some(param),
        truncate_prompt_tokens: request.int("truncate_prompt_tokens"),
        truncation_side: truncation_side(request),
        add_special_tokens: Some(request.flag("add_special_tokens")),
    })?;
    if let Some(prompt) = forwarded_ids(service, request)? {
        return Ok(Rendered {
            prompt,
            images: Vec::new(),
            last_message: None,
        });
    }
    render_messages(service, request, options, &tokenize).await
}

async fn render_messages(
    service: &Service,
    request: &mut ValidRequest,
    options: &ChatOptions,
    tokenize: &TokenizeParams,
) -> Result<Rendered, Failure> {
    let messages = std::mem::take(&mut request.messages);
    let mut chat = service.renderer.parse(messages)?;
    let media = std::mem::take(&mut chat.media);
    let media = service.media.load(media).await?;
    let rendered = service.renderer.encode(chat, options, tokenize)?;
    let ids = rendered.token_ids;
    let (ids, images) = service
        .media
        .place(service.tokenizer(), ids, media, tokenize)?;
    Ok(Rendered {
        prompt: ids.into_iter().map(i64::from).collect(),
        images,
        last_message: rendered.last_message,
    })
}

/// The ids of a chat for `/tokenize`.
pub(crate) async fn tokenize_ids(
    service: &Service,
    request: &mut ValidRequest,
) -> Result<Vec<i64>, Failure> {
    let options = options(service, request);
    options.check_template()?;
    refuse_mm_kwargs(request)?;
    let tokenize = TokenizeParams::new(TokenizeRequest {
        max_output_tokens: Some(0),
        add_special_tokens: Some(request.flag("add_special_tokens")),
        ..TokenizeRequest::default()
    })?;
    if let Some(prompt) = forwarded_ids(service, request)? {
        return Ok(prompt);
    }
    let rendered = render_messages(service, request, &options, &tokenize).await?;
    Ok(rendered.prompt)
}

/// `_reused_prompt_token_ids`: the prompt another server has tokenized. The
/// validation has dropped the ids if the messages have media.
fn forwarded_ids(
    service: &Service,
    request: &mut ValidRequest,
) -> Result<Option<Vec<i64>>, ClientError> {
    const PARAMETER: &str = "kv_transfer_params.prompt_token_ids";
    let ids = request.take_prompt_ids();
    let Some(ids) = ids.filter(|ids| *ids != Value::None) else {
        return Ok(None);
    };
    if request.attribute("echo").is_some_and(Value::truthy) {
        return Ok(None);
    }
    let read = match &ids {
        Value::List(ids) => ids
            .iter()
            .map(|id| match id {
                Value::Int(_) => to_int(id).filter(|&id| id >= 0),
                _ => None,
            })
            .collect::<Option<Vec<i64>>>(),
        _ => None,
    };
    let Some(ids) = read.filter(|ids| !ids.is_empty()) else {
        return Err(ClientError::of(
            PARAMETER,
            "`kv_transfer_params['prompt_token_ids']` must be a non-empty list of non-negative \
             integers.",
        ));
    };
    let route = &service.route;
    verify_token_ids(&ids, route.tokenizer(), route.vocab_size(), Some(PARAMETER))?;
    Ok(Some(ids))
}

/// What the outputs need to become an answer.
#[derive(Debug)]
struct Answer {
    service: Arc<Service>,
    id: String,
    created: u64,
    /// None if it is the role of the last message and there is none.
    role: Option<String>,
    /// The content of the last message, for `echo`.
    last_content: Vec<Value>,
    echo: bool,
    logprobs: bool,
    /// The request says itself whose logprobs it wants
    /// (`logprob_token_ids`).
    names_candidates: bool,
    style: LogprobStyle,
    return_token_ids: bool,
    prompt: Vec<u32>,
    /// How many of its tokens are those of images, with the ones that Muse
    /// Glimmer has around each (`PlaceholderRange.length`).
    image_tokens: usize,
    /// With `return_prompt_text`.
    prompt_text: Option<String>,
    include_reasoning: bool,
    parser: ParserRequest,
}

impl Answer {
    fn new(
        service: &Arc<Service>,
        request: &ValidRequest,
        id: String,
        role: Option<String>,
        parser: ParserRequest,
        rendered: &Rendered,
    ) -> Result<Self, Failure> {
        let prompt = &rendered.prompt;
        let echo = request.flag("echo");
        let return_token_ids = request.flag("return_token_ids");
        // The reference has the text only if an echo makes it decode the ids.
        let has_text = request.flag("return_prompt_text") && echo && !return_token_ids;
        let names_candidates = request.get("logprob_token_ids").is_some_and(Value::truthy);
        Ok(Self {
            service: service.clone(),
            id,
            created: now(),
            last_content: rendered
                .last_message
                .as_ref()
                .filter(|message| echo && message.get_str("role") == role.as_deref())
                .and_then(|message| match message.get("content") {
                    // The renderer makes parts of every content.
                    Some(Value::List(parts)) => Some(parts.clone()),
                    _ => None,
                })
                .unwrap_or_default(),
            role,
            echo,
            logprobs: request.flag("logprobs"),
            names_candidates,
            style: LogprobStyle::chat(
                request.int("top_logprobs"),
                names_candidates,
                request.flag("return_tokens_as_token_ids"),
            ),
            return_token_ids,
            image_tokens: rendered.images.iter().map(PromptImage::len).sum(),
            // An id outside of the vocabulary goes no further.
            prompt: prompt
                .iter()
                .filter_map(|&id| u32::try_from(id).ok())
                .collect(),
            prompt_text: match has_text {
                true => Some(decode(service.tokenizer(), prompt)?),
                false => None,
            },
            include_reasoning: request.flag("include_reasoning"),
            parser,
        })
    }

    fn logprobs(&self, output: &CompletionOutput) -> Option<ChatCompletionLogProbs> {
        // The engine has them for every token: `top_logprobs` is never null.
        let positions = output.logprobs.as_deref().unwrap_or_default();
        self.logprobs
            .then(|| ChatCompletionLogProbs::new(positions, self.style))
    }

    /// The usage of the whole request.
    fn usage(&self, completion_tokens: usize, reasoning_tokens: usize) -> UsageInfo {
        let details = self.service.config.parsers.reasoning;
        UsageInfo {
            completion_tokens_details: details
                .then_some(CompletionTokenUsageInfo { reasoning_tokens }),
            ..UsageInfo::new(self.prompt.len(), completion_tokens)
        }
    }

    /// `_make_prompt_tokens_details`.
    fn prompt_details(&self, output: &RequestOutput) -> Option<PromptTokenUsageInfo> {
        let shown = self.service.config.enable_prompt_tokens_details;
        shown.then(|| PromptTokenUsageInfo {
            cached_tokens: Some(output.num_cached_tokens),
            created_cache_tokens: Some(output.num_cache_creation_tokens),
            multimodal_tokens: match self.image_tokens {
                0 => Vec::new(),
                tokens => vec![("image".to_owned(), tokens)],
            },
        })
    }

    /// `chat_completion_full_generator`, from the output on.
    fn complete(&self, output: &RequestOutput) -> Result<String, Failure> {
        let role = self.role()?;
        let parsers = &self.service.parsers;
        let config = parsers.config();
        let hidden = (config.reasoning || config.tools) && !self.include_reasoning;
        let echoed = if self.echo {
            Some(join_parts(&self.last_content)?)
        } else {
            None
        };
        let mut messages = Vec::with_capacity(output.outputs.len());
        let mut reasoning_tokens = 0;
        for piece in &output.outputs {
            check(piece)?;
            let logprobs = self.logprobs(piece);
            let ids = &piece.token_ids;
            let mut parsed = parsers.parse(
                &self.parser,
                &self.prompt,
                &piece.text,
                ids,
                piece.finish_reason,
            )?;
            reasoning_tokens += parsed.reasoning_tokens;
            if let Some(echoed) = &echoed {
                let content = parsed.message.content.take().unwrap_or_default();
                parsed.message.content = Some(format!("{echoed}{content}"));
            }
            messages.push((parsed, logprobs.filter(|_| !hidden)));
        }
        let choices = output
            .outputs
            .iter()
            .zip(&messages)
            .map(|(piece, (parsed, logprobs))| Choice {
                index: piece.index,
                message: parsed.message.with_role(role),
                logprobs: logprobs.as_ref(),
                finish_reason: parsed.finish_reason,
                stop_reason: piece.stop_reason.as_ref(),
                token_ids: (self.return_token_ids && !hidden).then_some(&piece.token_ids),
                routed_experts: (),
                weight_versions: (),
            })
            .collect();
        let tokens = output.outputs.iter().map(|o| o.token_ids.len()).sum();
        let body = json::response(&ChatCompletion {
            id: &self.id,
            object: "chat.completion",
            created: self.created,
            model: self.service.model_name(),
            choices,
            service_tier: (),
            system_fingerprint: &self.service.config.system_fingerprint,
            usage: UsageInfo {
                prompt_tokens_details: self.prompt_details(output),
                ..self.usage(tokens, reasoning_tokens)
            },
            prompt_logprobs: output.prompt_logprobs.as_deref().map(PromptLogprobs),
            prompt_token_ids: self.return_token_ids.then_some(&self.prompt),
            prompt_text: self.prompt_text.as_deref(),
            kv_transfer_params: (),
            ec_transfer_params: (),
            metrics: PerRequestMetrics::new(only_drafts(output)),
        });
        Ok(body)
    }

    /// `get_chat_request_role`: `messages[-1]`, looked at only now.
    fn role(&self) -> Result<&str, Failure> {
        let role = self.role.as_deref();
        role.ok_or_else(|| Failure::Internal("list index out of range".into()))
    }
}

/// `_raise_if_error`.
fn check(output: &CompletionOutput) -> Result<(), Failure> {
    match output.finish_reason {
        Some(FinishReason::Error) => Err(Failure::Internal("Internal server error".into())),
        _ => Ok(()),
    }
}

/// The text parts of a message, one per line.
fn join_parts(parts: &[Value]) -> Result<String, Failure> {
    let texts = parts
        .iter()
        .map(|part| match part {
            Value::Dict(part) => part
                .get("text")
                .map(Value::to_str)
                .ok_or_else(|| Failure::Internal("'text'".into())),
            _ => Err(Failure::Client(ClientError::new(format!(
                "{} indices must be integers or slices, not str",
                part.type_name()
            )))),
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok(texts.join("\n"))
}

/// `ChatCompletionResponse`. The fields without a type are those this server
/// has no values for.
#[derive(Serialize)]
struct ChatCompletion<'a, M> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<Choice<'a, M>>,
    service_tier: (),
    system_fingerprint: &'a str,
    usage: UsageInfo,
    prompt_logprobs: Option<PromptLogprobs<'a>>,
    prompt_token_ids: Option<&'a Vec<u32>>,
    prompt_text: Option<&'a str>,
    kv_transfer_params: (),
    ec_transfer_params: (),
    metrics: Option<PerRequestMetrics<'a>>,
}

#[derive(Serialize)]
struct Choice<'a, M> {
    index: usize,
    message: M,
    logprobs: Option<&'a ChatCompletionLogProbs>,
    finish_reason: &'static str,
    stop_reason: Option<&'a StopReason>,
    token_ids: Option<&'a Vec<u32>>,
    routed_experts: (),
    weight_versions: (),
}

/// `ChatCompletionStreamResponse`. The reference leaves out what it never
/// set; what it set to nothing is `Some(None)` here.
#[derive(Serialize)]
struct Chunk<'a, U> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: &'a [StreamChoice<'a>],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<U>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_fingerprint: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_token_ids: Option<Option<&'a Vec<u32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_text: Option<Option<&'a str>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<PerRequestMetrics<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_transfer_params: Option<()>,
}

#[derive(Serialize)]
struct StreamChoice<'a> {
    index: usize,
    delta: DeltaMessage,
    logprobs: Option<ChatCompletionLogProbs>,
    finish_reason: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stop_reason: Option<Option<&'a StopReason>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    token_ids: Option<Option<&'a Vec<u32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    weight_versions: Option<()>,
}

impl StreamChoice<'_> {
    /// A choice from before the first token.
    fn opening(index: usize, delta: DeltaMessage) -> Self {
        Self {
            index,
            delta,
            logprobs: None,
            finish_reason: None,
            stop_reason: None,
            token_ids: None,
            weight_versions: None,
        }
    }
}

/// `chat_completion_stream_generator`.
#[derive(Debug)]
struct ChatEvents {
    usage: UsageOptions,
    choices: Vec<ChoiceState>,
    /// Of the first output, which opens the answer.
    prompt_details: Option<Option<PromptTokenUsageInfo>>,
    /// Of the last output, if the request has one answer.
    drafts: Option<DraftMetrics>,
    answer: Answer,
}

#[derive(Debug)]
struct ChoiceState {
    parser: ChatStream,
    tokens: usize,
    reasoning_tokens: usize,
    finished: bool,
}

impl ChatEvents {
    fn new(request: &ValidRequest, answer: Answer) -> Self {
        let n = request
            .int("n")
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(1);
        let parsers = &answer.service.parsers;
        Self {
            usage: UsageOptions::new(request),
            choices: (0..n)
                .map(|_| ChoiceState {
                    parser: parsers.stream(&answer.parser, &answer.prompt),
                    tokens: 0,
                    reasoning_tokens: 0,
                    finished: false,
                })
                .collect(),
            prompt_details: None,
            drafts: None,
            answer,
        }
    }

    fn chunk<'a, U>(&'a self, choices: &'a [StreamChoice<'a>]) -> Chunk<'a, U> {
        Chunk {
            id: &self.answer.id,
            object: "chat.completion.chunk",
            created: self.answer.created,
            model: self.answer.service.model_name(),
            choices,
            usage: None,
            system_fingerprint: None,
            prompt_token_ids: None,
            prompt_text: None,
            metrics: None,
            kv_transfer_params: None,
        }
    }

    /// What comes before the first token: the role, and with `echo` the last
    /// message.
    fn open(&self, events: &mut VecDeque<String>) -> Result<(), Failure> {
        let answer = &self.answer;
        let role = answer.role()?;
        let usage = || self.usage.continuous.then(|| answer.usage(0, 0));
        for index in 0..self.choices.len() {
            let delta = DeltaMessage {
                role: Some(role.to_owned()),
                content: Some(Some(String::new())),
                ..DeltaMessage::default()
            };
            let choices = [StreamChoice::opening(index, delta)];
            let chunk = Chunk {
                usage: usage().map(|usage| UsageInfo {
                    prompt_tokens_details: self.prompt_details.clone().flatten(),
                    ..usage
                }),
                prompt_token_ids: Some(answer.return_token_ids.then_some(&answer.prompt)),
                prompt_text: Some(answer.prompt_text.as_deref()),
                ..self.chunk(&choices)
            };
            events.push_back(event(&json::stream(&chunk)));
        }
        if answer.last_content.is_empty() {
            return Ok(());
        }
        // An echo that streams fails: the delta of the reference takes no
        // parts.
        let message = pydantic::error_text(
            "DeltaMessage",
            &[Finding {
                place: "content".into(),
                kind: "string_type",
                message: "Input should be a valid string".into(),
                input: Value::List(answer.last_content.clone()),
            }],
        );
        Err(ClientError::new(message).into())
    }

    /// The chunk of an output, if it has something to show.
    fn piece(&mut self, output: &CompletionOutput) -> Result<Option<String>, Failure> {
        let state = &mut self.choices[output.index];
        if state.finished {
            return Ok(None);
        }
        check(output)?;
        let answer = &self.answer;
        let mut logprobs = answer.logprobs(output);
        let ids = &output.token_ids;
        let last = output.finish_reason.is_some();
        if output.text.is_empty() && ids.is_empty() && state.tokens == 0 && !last {
            return Ok(None);
        }
        let step = state.parser.step(&output.text, ids, output.finish_reason)?;
        state.tokens += ids.len();
        if self.usage.continuous {
            state.reasoning_tokens = state.parser.reasoning_tokens()?;
        }
        let hidden = state.parser.hides_metadata();
        if hidden {
            logprobs = None;
        }
        let shows_ids = answer.return_token_ids && !hidden;
        let delta = match step.delta {
            Some(delta) => delta,
            // The other fields still have something to say.
            None if last || logprobs.is_some() || shows_ids => DeltaMessage::default(),
            None => return Ok(None),
        };
        state.finished = last;
        let usage = answer.usage(state.tokens, state.reasoning_tokens);
        let choices = [StreamChoice {
            index: output.index,
            delta,
            logprobs,
            finish_reason: step.finish_reason,
            stop_reason: last.then_some(output.stop_reason.as_ref()),
            token_ids: Some(shows_ids.then_some(ids)),
            weight_versions: last.then_some(()),
        }];
        // The last chunk carries the fingerprint: the one with the usage, if
        // there is one.
        let fingerprint = &answer.service.config.system_fingerprint;
        let chunk = Chunk {
            usage: self.usage.continuous.then_some(usage),
            system_fingerprint: (last && !self.usage.include).then_some(fingerprint),
            kv_transfer_params: Some(()),
            ..self.chunk(&choices)
        };
        Ok(Some(event(&json::stream(&chunk))))
    }
}

impl Events for ChatEvents {
    fn output(
        &mut self,
        _prompt: usize,
        output: RequestOutput,
        events: &mut VecDeque<String>,
    ) -> Result<(), Failure> {
        if self.prompt_details.is_none() {
            self.prompt_details = Some(self.answer.prompt_details(&output));
            self.open(events)?;
        }
        if self.choices.len() == 1 {
            self.drafts = only_drafts(&output).cloned();
        }
        for piece in &output.outputs {
            events.extend(self.piece(piece)?);
        }
        Ok(())
    }

    fn end(&mut self, events: &mut VecDeque<String>) -> Result<(), Failure> {
        // Can fail, so it comes first, with or without a use for it.
        if !self.usage.continuous {
            for state in &mut self.choices {
                state.reasoning_tokens = state.parser.reasoning_tokens()?;
            }
        }
        if !self.usage.include {
            return Ok(());
        }
        let tokens = self.choices.iter().map(|choice| choice.tokens).sum();
        let reasoning = self.choices.iter().map(|choice| choice.reasoning_tokens);
        let usage = UsageInfo {
            prompt_tokens_details: self.prompt_details.clone().flatten(),
            ..self.answer.usage(tokens, reasoning.sum())
        };
        let chunk = Chunk {
            usage: Some(usage.without_nulls()),
            system_fingerprint: Some(&self.answer.service.config.system_fingerprint),
            metrics: PerRequestMetrics::new(self.drafts.as_ref())
                .map(PerRequestMetrics::without_nulls),
            ..self.chunk(&[])
        };
        events.push_back(event(&json::stream(&chunk)));
        Ok(())
    }

    fn error(&self, error: &ApiError) -> String {
        error.to_json()
    }
}
