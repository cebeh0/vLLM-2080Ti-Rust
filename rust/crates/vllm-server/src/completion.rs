// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `POST /v1/completions` (`entrypoints/openai/completion/serving.py`, with
//! `render_completion` of `renderers/online_renderer.py`).

use std::collections::VecDeque;
use std::sync::Arc;

use serde::Serialize;
use vllm_core::{DraftMetrics, FinishReason};
use vllm_text::logprobs::Position;
use vllm_text::output::{CompletionOutput, StopReason};
use vllm_text::params::TokenizeRequest;
use vllm_text::pyjson::Value;
use vllm_text::response::{
    CompletionLogProbs, LogprobStyle, PerRequestMetrics, PromptLogprobs, PromptTokenUsageInfo,
    UsageInfo,
};
use vllm_text::{ClientError, RequestOutput, TokenizeParams, Tokenizer};

use crate::body::{to_int, ValidRequest};
use crate::error::{ApiError, Failure};
use crate::frontend::Job;
use crate::json;
use crate::sampling::{process_inputs, Asked, Sampling};
use crate::service::{
    base_request_id, event, now, refuse_mm_kwargs, stream, truncation_side, Events, Reply, Service,
    UsageOptions,
};

/// A prompt after its rendering.
#[derive(Debug)]
struct Prompt {
    ids: Vec<i64>,
    /// What `echo` puts in front of the answer.
    text: String,
}

pub(crate) async fn create(
    service: &Arc<Service>,
    request: &ValidRequest,
    request_id: Option<&str>,
) -> Result<Reply, ApiError> {
    let streamed = request.flag("stream");
    let beams = request.flag("use_beam_search");
    if streamed && beams {
        return Err(
            ClientError::new("Streaming is not currently supported with beam search").into(),
        );
    }
    service.check_model(request)?;
    service.frontend.check_alive()?;
    let prompts = render(service, request)?;
    if beams {
        return Err(ClientError::of(
            "use_beam_search",
            "This server does not support beam search.",
        )
        .into());
    }

    let id = format!("cmpl-{}", base_request_id(request_id, request));
    let answer = Answer::new(service, request, id, &prompts);
    let max_tokens = request.int("max_tokens");
    let truncate = request.int("truncate_prompt_tokens");
    let mut samplings = Vec::with_capacity(prompts.len());
    for prompt in &prompts {
        let budget = service
            .route
            .max_tokens(max_tokens, prompt.ids.len(), truncate)?;
        let asked = Asked {
            // An echo alone still needs a token to get the logprobs.
            max_tokens: if answer.echo && max_tokens == Some(0) {
                1
            } else {
                budget
            },
            logprobs: answer.logprobs.filter(|_| !answer.names_candidates),
            prompt_logprobs: request
                .int("prompt_logprobs")
                .or(answer.logprobs.filter(|_| answer.echo)),
            skip_special_tokens: request.boolean("skip_special_tokens").unwrap_or(true),
            spaces_between_special_tokens: request.flag("spaces_between_special_tokens"),
        };
        samplings.push(Sampling::new(request, asked, &service.route)?);
    }

    let submit = || {
        let jobs = prompts
            .into_iter()
            .zip(samplings)
            .enumerate()
            .map(|(i, (prompt, mut sampling))| {
                sampling.params =
                    process_inputs(service, request, (&prompt.ids, &[]), sampling.params)?;
                Ok(Job {
                    id: format!("{}-{i}", answer.id),
                    prompt: prompt.ids,
                    images: Vec::new(),
                    sampling,
                    cache_salt: request.text("cache_salt").map(str::to_owned),
                })
            })
            .collect::<Result<Vec<_>, Failure>>()?;
        service.frontend.submit(jobs)
    };
    let outputs = submit();
    if streamed {
        return Ok(stream(outputs, CompletionEvents::new(request, answer)));
    }
    let mut outputs = outputs?;
    let mut finals: Vec<Option<RequestOutput>> = answer.prompts.iter().map(|_| None).collect();
    while let Some((prompt, output)) = outputs.next().await? {
        finals[prompt] = Some(output);
    }
    let finals: Vec<RequestOutput> = finals.into_iter().flatten().collect();
    Ok(Reply::Json(answer.complete(&finals)?))
}

/// `render_completion`: the prompts as token ids.
fn render(service: &Service, request: &ValidRequest) -> Result<Vec<Prompt>, ApiError> {
    let refuse = |message| Err(ApiError::of("suffix", message));
    let prompt = request.get("prompt");
    let embeds = request.get("prompt_embeds").is_some();
    let echo = request.flag("echo");
    if request.get("suffix").is_some() {
        if echo {
            return refuse("Echo is unsupported with suffix.");
        }
        if embeds {
            return refuse("suffix is not supported with prompt_embeds");
        }
        if request.get("truncate_prompt_tokens").is_some() {
            return refuse("suffix is not supported with truncate_prompt_tokens");
        }
        match prompt {
            // No text needs the rendering the model does not have.
            Some(Value::List(prompts)) if prompts.is_empty() => {}
            Some(Value::Str(_)) => {
                return refuse("suffix is only supported for models with FIM completion rendering")
            }
            Some(Value::List(prompts)) if prompts.iter().all(|p| matches!(p, Value::Str(_))) => {
                return refuse("suffix is only supported for models with FIM completion rendering")
            }
            _ => return refuse("suffix requires text prompt input for FIM completion rendering"),
        }
    }
    if echo && embeds {
        return Err(ClientError::new("Echo is unsupported with prompt embeds.").into());
    }
    if request.get("prompt_logprobs").is_some() && embeds {
        return Err(
            ClientError::new("prompt_logprobs is not compatible with prompt embeds.").into(),
        );
    }

    refuse_mm_kwargs(request)?;
    // `prompt_to_seq`: a list of ids is one prompt.
    let prompts: &[Value] = match prompt {
        Some(Value::List(list)) if !matches!(list.first(), Some(Value::Int(_))) => list,
        Some(prompt) => std::slice::from_ref(prompt),
        None => &[],
    };
    let tokenize = TokenizeParams::new(TokenizeRequest {
        max_total_tokens: Some(service.max_model_len()),
        max_output_tokens: Some(
            request
                .int("max_tokens")
                .and_then(|n| usize::try_from(n).ok())
                .unwrap_or(0),
        ),
        max_output_tokens_param: Some("max_tokens"),
        truncate_prompt_tokens: request.int("truncate_prompt_tokens"),
        truncation_side: truncation_side(request),
        add_special_tokens: Some(request.flag("add_special_tokens")),
    })?;
    if embeds {
        return Err(ClientError::of(
            "prompt_embeds",
            "You must set `--enable-prompt-embeds` to input `prompt_embeds`.",
        )
        .into());
    }
    let needs_text = echo && !request.flag("return_token_ids");
    let prompts = tokenize_prompts(service.tokenizer(), prompts, &tokenize, needs_text)?;
    Ok(prompts)
}

/// The prompts of `/v1/completions` and `/tokenize`. `needs_text`: also the
/// text of those that are token ids.
fn tokenize_prompts(
    tokenizer: &Tokenizer,
    prompts: &[Value],
    params: &TokenizeParams,
    needs_text: bool,
) -> Result<Vec<Prompt>, Failure> {
    if prompts.is_empty() {
        return Err(ClientError::of("prompt", "You must pass at least one prompt").into());
    }
    prompts
        .iter()
        .map(|prompt| {
            if let Value::Str(text) = prompt {
                let text = params.cut_text(tokenizer, text)?;
                let ids = params.encode(tokenizer, text)?;
                return Ok(Prompt {
                    ids: ids.into_iter().map(i64::from).collect(),
                    text: text.to_owned(),
                });
            }
            let ids = match prompt {
                Value::List(ids) => ids.iter().filter_map(to_int).collect(),
                _ => Vec::new(),
            };
            let ids = params.apply(ids)?;
            let text = if needs_text {
                decode(tokenizer, &ids)?
            } else {
                String::new()
            };
            Ok(Prompt { ids, text })
        })
        .collect()
}

/// The ids of all prompts of `/tokenize`, one behind the other.
pub(crate) fn tokenize_ids(service: &Service, request: &ValidRequest) -> Result<Vec<i64>, Failure> {
    refuse_mm_kwargs(request)?;
    let prompt = request.get("prompt").map_or(&[][..], std::slice::from_ref);
    let params = TokenizeParams::new(TokenizeRequest {
        max_output_tokens: Some(0),
        add_special_tokens: Some(request.flag("add_special_tokens")),
        ..TokenizeRequest::default()
    })?;
    let prompts = tokenize_prompts(service.tokenizer(), prompt, &params, false)?;
    Ok(prompts.into_iter().flat_map(|prompt| prompt.ids).collect())
}

/// `tokenizer.decode` with its errors.
pub(crate) fn decode(tokenizer: &Tokenizer, ids: &[i64]) -> Result<String, Failure> {
    let ids = ids
        .iter()
        .map(|&id| u32::try_from(id))
        .collect::<Result<Vec<u32>, _>>()
        .map_err(|_| ClientError::new("out of range integral type conversion attempted"))?;
    tokenizer
        .decode(&ids)
        .map_err(|id| Failure::Internal(format!("'Invalid token for decoding: {id}'")))
}

/// What the outputs need to become an answer.
#[derive(Debug)]
struct Answer {
    service: Arc<Service>,
    id: String,
    created: u64,
    echo: bool,
    /// `max_tokens` of the request.
    max_tokens: Option<i64>,
    logprobs: Option<i64>,
    /// The request says itself whose logprobs it wants
    /// (`logprob_token_ids`).
    names_candidates: bool,
    style: LogprobStyle,
    return_token_ids: bool,
    /// Prompts with their text for `echo`.
    prompts: Vec<(Vec<u32>, String)>,
}

impl Answer {
    fn new(service: &Arc<Service>, request: &ValidRequest, id: String, prompts: &[Prompt]) -> Self {
        let logprobs = request.int("logprobs");
        let names_candidates = request.get("logprob_token_ids").is_some_and(Value::truthy);
        let as_token_ids = request.flag("return_tokens_as_token_ids");
        let return_token_ids = request.flag("return_token_ids");
        Self {
            service: service.clone(),
            id,
            created: now(),
            echo: request.flag("echo"),
            max_tokens: request.int("max_tokens"),
            logprobs,
            names_candidates,
            style: LogprobStyle::completion(logprobs, names_candidates, as_token_ids),
            return_token_ids,
            prompts: prompts
                .iter()
                .map(|prompt| {
                    // An id outside of the vocabulary goes no further.
                    let ids = prompt.ids.iter().filter_map(|&id| u32::try_from(id).ok());
                    let text = if return_token_ids { "" } else { &prompt.text };
                    (ids.collect(), text.to_owned())
                })
                .collect(),
        }
    }

    /// The errors the reference meets when it looks at an output.
    fn check(&self, output: &CompletionOutput) -> Result<(), Failure> {
        if output.finish_reason == Some(FinishReason::Error) {
            return Err(Failure::Internal("Internal server error".into()));
        }
        Ok(())
    }

    /// `_create_completion_logprobs`. A position can be missing, or lack the
    /// token: with an echo of `n` > 1 answers only the first one's outputs
    /// bring the prompt's logprobs.
    fn logprobs(
        &self,
        ids: &[u32],
        positions: &[Option<&Position>],
        offset: usize,
    ) -> Result<CompletionLogProbs, Failure> {
        for (i, id) in ids.iter().enumerate() {
            match positions.get(i) {
                None => return Err(Failure::Internal("list index out of range".into())),
                Some(Some(position)) if !position.iter().any(|entry| entry.token_id == *id) => {
                    return Err(Failure::Internal(id.to_string()));
                }
                Some(_) => {}
            }
        }
        let positions = positions.iter().copied();
        Ok(CompletionLogProbs::new(
            self.service.tokenizer(),
            ids,
            positions,
            offset,
            self.style,
        ))
    }

    /// Text, tokens and logprobs of an output with its prompt in front.
    fn echoed<'a>(
        &self,
        prompt: usize,
        output: &'a CompletionOutput,
        prompt_logprobs: Option<&'a [Option<Position>]>,
    ) -> (String, Vec<u32>, Vec<Option<&'a Position>>) {
        let (prompt_ids, prompt_text) = &self.prompts[prompt];
        let (mut text, mut ids) = (prompt_text.clone(), prompt_ids.clone());
        let mut positions: Vec<_> = prompt_logprobs
            .into_iter()
            .flatten()
            .map(Option::as_ref)
            .collect();
        if self.max_tokens != Some(0) {
            text.push_str(&output.text);
            ids.extend(&output.token_ids);
            positions.extend(own_positions(output));
        }
        (text, ids, positions)
    }

    /// `request_output_to_completion_response`.
    fn complete(&self, outputs: &[RequestOutput]) -> Result<String, Failure> {
        let mut choices = Vec::new();
        let mut completion_tokens = 0;
        for (prompt, output) in outputs.iter().enumerate() {
            let prompt_logprobs = output.prompt_logprobs.as_deref();
            for answer in &output.outputs {
                self.check(answer)?;
                let (text, ids, positions) = if self.echo {
                    self.echoed(prompt, answer, prompt_logprobs)
                } else {
                    (
                        answer.text.clone(),
                        answer.token_ids.clone(),
                        own_positions(answer).collect(),
                    )
                };
                let logprobs = match self.logprobs {
                    Some(_) => Some(self.logprobs(&ids, &positions, 0)?),
                    None => None,
                };
                choices.push(Choice {
                    index: choices.len(),
                    text,
                    logprobs,
                    finish_reason: answer.finish_reason.map(FinishReason::as_str),
                    stop_reason: answer.stop_reason.as_ref(),
                    token_ids: self.return_token_ids.then_some(&answer.token_ids),
                    prompt_logprobs: prompt_logprobs.map(PromptLogprobs),
                    prompt_token_ids: self.return_token_ids.then_some(&self.prompts[prompt].0),
                    routed_experts: (),
                    weight_versions: (),
                });
                completion_tokens += answer.token_ids.len();
            }
        }
        let cached = outputs.last().map(|output| output.num_cached_tokens);
        // The drafts belong to one answer.
        let drafts = match outputs {
            [output] => only_drafts(output),
            _ => None,
        };
        Ok(json::response(&Completion {
            id: &self.id,
            object: "text_completion",
            created: self.created,
            model: self.service.model_name(),
            choices,
            service_tier: (),
            system_fingerprint: &self.service.config.system_fingerprint,
            usage: self.usage(completion_tokens, cached),
            kv_transfer_params: (),
            ec_transfer_params: (),
            metrics: PerRequestMetrics::new(drafts),
        }))
    }

    /// The usage of the whole request.
    fn usage(&self, completion_tokens: usize, cached: Option<usize>) -> UsageInfo {
        let prompt_tokens = self.prompts.iter().map(|(ids, _)| ids.len()).sum();
        let details = self.service.config.enable_prompt_tokens_details;
        UsageInfo {
            prompt_tokens_details: cached
                .filter(|_| details)
                .map(|cached| PromptTokenUsageInfo {
                    cached_tokens: Some(cached),
                    ..PromptTokenUsageInfo::default()
                }),
            ..UsageInfo::new(prompt_tokens, completion_tokens)
        }
    }
}

/// The drafts of a request with one answer.
pub(crate) fn only_drafts(output: &RequestOutput) -> Option<&DraftMetrics> {
    match &output.outputs[..] {
        [answer] => answer.draft_metrics.as_ref(),
        _ => None,
    }
}

fn own_positions(output: &CompletionOutput) -> impl Iterator<Item = Option<&Position>> {
    output.logprobs.iter().flatten().map(Some)
}

/// `CompletionResponse`. The fields without a type are those this server has
/// no values for.
#[derive(Serialize)]
struct Completion<'a> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: Vec<Choice<'a>>,
    service_tier: (),
    system_fingerprint: &'a str,
    usage: UsageInfo,
    kv_transfer_params: (),
    ec_transfer_params: (),
    metrics: Option<PerRequestMetrics<'a>>,
}

#[derive(Serialize)]
struct Choice<'a> {
    index: usize,
    text: String,
    logprobs: Option<CompletionLogProbs>,
    finish_reason: Option<&'static str>,
    stop_reason: Option<&'a StopReason>,
    token_ids: Option<&'a Vec<u32>>,
    prompt_logprobs: Option<PromptLogprobs<'a>>,
    prompt_token_ids: Option<&'a Vec<u32>>,
    routed_experts: (),
    weight_versions: (),
}

/// `CompletionStreamResponse` with a choice.
#[derive(Serialize)]
struct Chunk<'a, U> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [StreamChoice<'a>; 1],
    #[serde(skip_serializing_if = "Option::is_none")]
    usage: Option<U>,
    #[serde(skip_serializing_if = "Option::is_none")]
    system_fingerprint: Option<&'a str>,
    kv_transfer_params: (),
}

#[derive(Serialize)]
struct StreamChoice<'a> {
    index: usize,
    text: String,
    logprobs: Option<CompletionLogProbs>,
    finish_reason: Option<&'static str>,
    stop_reason: Option<&'a StopReason>,
    prompt_token_ids: Option<&'a Vec<u32>>,
    token_ids: Option<&'a Vec<u32>>,
    weight_versions: (),
}

/// The last chunk, which only has the usage.
#[derive(Serialize)]
struct UsageChunk<'a, U> {
    id: &'a str,
    object: &'static str,
    created: u64,
    model: &'a str,
    choices: [(); 0],
    usage: U,
    system_fingerprint: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    metrics: Option<PerRequestMetrics<'a>>,
}

/// `completion_stream_generator`.
#[derive(Debug)]
struct CompletionEvents {
    answer: Answer,
    usage: UsageOptions,
    /// Answers per prompt.
    n: usize,
    /// Those of all prompts.
    streams: Vec<StreamState>,
    /// Of the first output.
    cached: Option<usize>,
    /// Of the last output, if the request has one answer.
    drafts: Option<DraftMetrics>,
}

#[derive(Debug, Clone, Copy, Default)]
struct StreamState {
    /// The prompt, or its ids, went out.
    echoed: bool,
    tokens: usize,
    /// Where the next token starts, in characters.
    offset: usize,
}

impl CompletionEvents {
    fn new(request: &ValidRequest, answer: Answer) -> Self {
        let n = request
            .int("n")
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(1);
        Self {
            usage: UsageOptions::new(request),
            n,
            streams: vec![StreamState::default(); n * answer.prompts.len()],
            cached: None,
            drafts: None,
            answer,
        }
    }

    /// The chunk of an output, if it has something to show.
    fn chunk(
        &mut self,
        prompt: usize,
        output: &CompletionOutput,
        prompt_logprobs: Option<&[Option<Position>]>,
    ) -> Result<Option<String>, Failure> {
        let answer = &self.answer;
        answer.check(output)?;
        let index = output.index + prompt * self.n;
        let state = &mut self.streams[index];
        let prompt_ids = &answer.prompts[prompt].0;
        let first = !state.echoed;
        let (text, ids, positions) = if answer.echo && first {
            answer.echoed(prompt, output, prompt_logprobs)
        } else {
            let empty = output.text.is_empty() && output.token_ids.is_empty();
            if answer.return_token_ids {
                state.echoed = true;
            }
            if empty && state.tokens == 0 && output.finish_reason.is_none() {
                return Ok(None);
            }
            (
                output.text.clone(),
                output.token_ids.clone(),
                own_positions(output).collect(),
            )
        };
        let shows_prompt = first && (answer.echo || answer.return_token_ids);
        state.echoed |= shows_prompt;
        let logprobs = match answer.logprobs {
            Some(_) => Some(answer.logprobs(&ids, &positions, state.offset)?),
            None => None,
        };
        if let Some(logprobs) = &logprobs {
            if let (Some(at), Some(token)) = (logprobs.text_offset.last(), logprobs.tokens.last()) {
                state.offset = at + token.chars().count();
            }
        }
        state.tokens += output.token_ids.len();
        let usage = UsageInfo::new(prompt_ids.len(), state.tokens);
        let service = &answer.service;
        // The last chunk carries the fingerprint: the one with the usage, if
        // there is one.
        let last = output.finish_reason.is_some() && !self.usage.include;
        let chunk = Chunk {
            id: &answer.id,
            object: "text_completion",
            created: answer.created,
            model: service.model_name(),
            choices: [StreamChoice {
                index,
                text,
                logprobs,
                finish_reason: output.finish_reason.map(FinishReason::as_str),
                stop_reason: output.stop_reason.as_ref(),
                prompt_token_ids: shows_prompt.then_some(prompt_ids),
                token_ids: answer.return_token_ids.then_some(&output.token_ids),
                weight_versions: (),
            }],
            usage: self.usage.continuous.then(|| usage.without_nulls()),
            system_fingerprint: last.then_some(&service.config.system_fingerprint),
            kv_transfer_params: (),
        };
        Ok(Some(event(&json::stream(&chunk))))
    }
}

impl Events for CompletionEvents {
    fn output(
        &mut self,
        prompt: usize,
        output: RequestOutput,
        events: &mut VecDeque<String>,
    ) -> Result<(), Failure> {
        self.cached.get_or_insert(output.num_cached_tokens);
        if self.streams.len() == 1 {
            self.drafts = only_drafts(&output).cloned();
        }
        for piece in &output.outputs {
            events.extend(self.chunk(prompt, piece, output.prompt_logprobs.as_deref())?);
        }
        Ok(())
    }

    fn end(&mut self, events: &mut VecDeque<String>) -> Result<(), Failure> {
        if !self.usage.include {
            return Ok(());
        }
        let answer = &self.answer;
        let tokens = self.streams.iter().map(|state| state.tokens).sum();
        let usage = answer.usage(tokens, self.cached);
        let chunk = UsageChunk {
            id: &answer.id,
            object: "text_completion",
            created: answer.created,
            model: answer.service.model_name(),
            choices: [],
            usage: usage.without_nulls(),
            system_fingerprint: &answer.service.config.system_fingerprint,
            metrics: PerRequestMetrics::new(self.drafts.as_ref())
                .map(PerRequestMetrics::without_nulls),
        };
        events.push_back(event(&json::stream(&chunk)));
        Ok(())
    }

    fn error(&self, error: &ApiError) -> String {
        error.to_spaced_json()
    }
}
