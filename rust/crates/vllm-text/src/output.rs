// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the engine returns, turned into what a request's reader gets
//! (`v1/engine/output_processor.py`, `v1/engine/parallel_sampling.py`):
//! text, stop strings, logprobs, and the `n` answers of one request.
//!
//! The processor only keeps state. The caller feeds it the engine's outputs,
//! hands its outputs to the readers and aborts in the engine what
//! [`Processed::to_abort`] names.

use std::collections::HashMap;
use std::sync::Arc;

use vllm_core::{DraftMetrics, FinishReason, PrefillStats, StopReason as EngineStop};

use crate::detokenizer::Detokenizer;
use crate::error::ClientError;
use crate::logprobs::{LogprobsProcessor, Position, PromptLogprobRows};
use crate::tokenizer::Tokenizer;

/// The part of `SamplingParams` that shapes the output.
#[derive(Debug, Clone, PartialEq)]
pub struct OutputParams {
    /// Answers to return.
    pub n: usize,
    /// Whether the reader gets the answer in pieces (`DELTA`) or at its end
    /// (`FINAL_ONLY`).
    pub stream: bool,
    /// Tokens per piece at least; the first token and the end always go out.
    pub stream_interval: usize,
    pub stop: Vec<String>,
    pub include_stop_str_in_output: bool,
    /// No stop string ends the request before it has more tokens than this.
    pub min_tokens: usize,
    pub skip_special_tokens: bool,
    /// Whether added tokens in the text are set off with spaces.
    pub spaces_between_special_tokens: bool,
    pub logprobs: bool,
    /// Likely tokens per prompt position; -1 for all the engine returns.
    pub prompt_logprobs: Option<i64>,
}

impl Default for OutputParams {
    fn default() -> Self {
        Self {
            n: 1,
            stream: false,
            stream_interval: 1,
            stop: Vec::new(),
            include_stop_str_in_output: false,
            min_tokens: 0,
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            logprobs: false,
            prompt_logprobs: None,
        }
    }
}

impl OutputParams {
    /// The checks of `SamplingParams._verify_args` on these fields.
    pub fn verify(&self) -> Result<(), ClientError> {
        if self.stop.iter().any(String::is_empty) {
            return Err(ClientError::new("stop cannot contain an empty string."));
        }
        Ok(())
    }
}

/// What the engine returns for a request in a step (`EngineCoreOutput`).
#[derive(Debug, Clone, PartialEq)]
pub struct EngineOutput {
    pub request_id: String,
    pub new_token_ids: Vec<u32>,
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<EngineStop>,
    /// Per new token its candidates, the sampled one first and none twice;
    /// empty when the request wants none.
    pub logprobs: Vec<Vec<(u32, f64)>>,
    pub prompt_logprobs: Option<PromptLogprobRows>,
    /// Comes with the request's first output.
    pub prefill_stats: Option<PrefillStats>,
    /// Comes with the request's last output, if the engine counts drafts.
    pub draft_metrics: Option<DraftMetrics>,
}

/// Why a request stopped, beyond the finish reason (`stop_reason`): nothing
/// for the end-of-text token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    Token(u32),
    String(String),
    RepetitionDetected,
}

impl From<EngineStop> for StopReason {
    fn from(stop: EngineStop) -> Self {
        match stop {
            EngineStop::Token(id) => Self::Token(id),
            EngineStop::RepetitionDetected => Self::RepetitionDetected,
        }
    }
}

/// One answer, or its next piece (`CompletionOutput`).
#[derive(Debug, Clone, PartialEq)]
pub struct CompletionOutput {
    pub index: usize,
    pub text: String,
    pub token_ids: Vec<u32>,
    pub logprobs: Option<Vec<Position>>,
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<StopReason>,
    /// The answer's drafts, with its last piece. An answer that a stop string
    /// ended has none: the engine did not end it.
    pub draft_metrics: Option<DraftMetrics>,
}

/// What a request's reader gets (`RequestOutput`).
#[derive(Debug, Clone, PartialEq)]
pub struct RequestOutput {
    pub outputs: Vec<CompletionOutput>,
    /// Whether this is the request's last output.
    pub finished: bool,
    /// One entry per prompt token, none for the first. When streaming, an
    /// answer's first piece carries it and the later ones an empty list.
    pub prompt_logprobs: Option<Vec<Option<Position>>>,
    /// Prompt tokens read from the prefix cache.
    pub num_cached_tokens: usize,
    /// Prompt tokens computed and written to the prefix cache.
    pub num_cache_creation_tokens: usize,
}

impl RequestOutput {
    /// Appends the pieces that arrived before the reader took this one
    /// (`RequestOutput.add` when streaming).
    pub fn merge(&mut self, next: Self) {
        self.finished |= next.finished;
        for piece in next.outputs {
            let Some(own) = self.outputs.iter_mut().find(|o| o.index == piece.index) else {
                self.outputs.push(piece);
                continue;
            };
            own.text.push_str(&piece.text);
            own.token_ids.extend(piece.token_ids);
            if let (Some(own), Some(new)) = (&mut own.logprobs, piece.logprobs) {
                own.extend(new);
            }
            own.finish_reason = piece.finish_reason;
            own.stop_reason = piece.stop_reason;
            if piece.draft_metrics.is_some() {
                own.draft_metrics = piece.draft_metrics;
            }
        }
    }
}

/// What [`OutputProcessor::process`] makes of a step.
#[derive(Debug, Default, PartialEq)]
pub struct Processed {
    /// Outputs with the id of the request they belong to.
    pub outputs: Vec<(String, RequestOutput)>,
    /// Engine requests that a stop string ended: the engine does not know.
    pub to_abort: Vec<String>,
    /// For the statistics (`IterationStats`): the tokens of the prompts whose
    /// first output this is, also those from the cache.
    pub prompt_tokens: usize,
    /// The tokens of the engine, also those behind a stop string.
    pub generation_tokens: usize,
    /// Why engine requests ended, one entry for each.
    pub finished: Vec<FinishReason>,
}

/// One answer in progress (`RequestState`).
#[derive(Debug)]
struct Answer {
    request_id: String,
    index: usize,
    stream: bool,
    stream_interval: usize,
    detokenizer: Detokenizer,
    logprobs: LogprobsProcessor,
    num_cached_tokens: usize,
    num_cache_creation_tokens: usize,
    draft_metrics: Option<DraftMetrics>,
    /// Tokens handed out.
    sent: usize,
}

/// A request's answers (`ParentRequest`; here also for `n` = 1).
#[derive(Debug)]
struct Group {
    /// Engine requests still running.
    running: Vec<String>,
    /// Without streaming, the finished answers: they go out together.
    done: Vec<CompletionOutput>,
}

#[derive(Debug)]
pub struct OutputProcessor {
    tokenizer: Arc<Tokenizer>,
    /// By the engine's request id.
    answers: HashMap<String, Answer>,
    /// By the request's own id.
    groups: HashMap<String, Group>,
}

impl OutputProcessor {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Self {
        Self {
            tokenizer,
            answers: HashMap::new(),
            groups: HashMap::new(),
        }
    }

    pub fn has_unfinished_requests(&self) -> bool {
        !self.answers.is_empty()
    }

    /// Expects outputs for a request from now on, under an id no running
    /// request has (the server makes them up). Returns the ids to give the
    /// engine, one per answer: with `n` > 1 the engine computes each answer
    /// as a request of its own, the seed raised by the answer's index.
    pub fn add_request(
        &mut self,
        request_id: &str,
        prompt_token_ids: &[u32],
        params: &OutputParams,
    ) -> Vec<String> {
        let ids: Vec<String> = match params.n {
            1 => vec![request_id.to_owned()],
            n => (0..n).map(|i| format!("{i}_{request_id}")).collect(),
        };
        for (index, id) in ids.iter().enumerate() {
            let answer = Answer {
                request_id: request_id.to_owned(),
                index,
                stream: params.stream,
                stream_interval: params.stream_interval,
                detokenizer: Detokenizer::new(self.tokenizer.clone(), prompt_token_ids, params),
                logprobs: LogprobsProcessor::new(self.tokenizer.clone(), params),
                num_cached_tokens: 0,
                num_cache_creation_tokens: 0,
                draft_metrics: None,
                sent: 0,
            };
            self.answers.insert(id.clone(), answer);
        }
        let group = Group {
            running: ids.clone(),
            done: Vec::new(),
        };
        self.groups.insert(request_id.to_owned(), group);
        ids
    }

    /// Takes the outputs of an engine step (`process_outputs`). Outputs of
    /// requests that are gone are ignored.
    pub fn process(&mut self, outputs: Vec<EngineOutput>) -> Processed {
        let mut processed = Processed::default();
        for mut output in outputs {
            let engine_id = output.request_id;
            let Some(answer) = self.answers.get_mut(&engine_id) else {
                continue;
            };
            if let Some(stats) = output.prefill_stats {
                answer.num_cached_tokens = stats.num_cached_tokens;
                answer.num_cache_creation_tokens = stats.num_cache_creation_tokens;
                processed.prompt_tokens += stats.num_prompt_tokens;
            }
            if output.draft_metrics.is_some() {
                answer.draft_metrics = output.draft_metrics;
            }
            processed.generation_tokens += output.new_token_ids.len();
            let mut finish_reason = output.finish_reason;
            let mut stop_reason = output.stop_reason.map(StopReason::from);
            let num_previous = answer.detokenizer.token_ids().len();
            let stop = answer.detokenizer.update(
                &output.new_token_ids,
                finish_reason == Some(FinishReason::Stop),
            );
            if let Some(stop) = stop {
                finish_reason = Some(FinishReason::Stop);
                stop_reason = Some(StopReason::String(stop));
                let kept = answer.detokenizer.token_ids().len() - num_previous;
                output.logprobs.truncate(kept);
                if output.finish_reason.is_none() {
                    processed.to_abort.push(engine_id.clone());
                }
            }
            answer.logprobs.add_sampled(&output.logprobs);
            if let Some(rows) = &output.prompt_logprobs {
                answer.logprobs.add_prompt(rows);
            }
            processed.finished.extend(finish_reason);
            let made = self.make_output(&engine_id, finish_reason, stop_reason);
            processed.outputs.extend(made);
        }
        processed
    }

    /// Ends a request its reader gave up (`abort_requests`). Returns the
    /// engine requests to abort and the request's last output.
    pub fn abort(&mut self, request_id: &str) -> (Vec<String>, Option<RequestOutput>) {
        let ids = match self.groups.get(request_id) {
            Some(group) => group.running.clone(),
            None => return (Vec::new(), None),
        };
        let mut last: Option<RequestOutput> = None;
        for id in &ids {
            let made = self.make_output(id, Some(FinishReason::Abort), None);
            if let Some((_, next)) = made {
                match &mut last {
                    Some(last) => last.merge(next),
                    None => last = Some(next),
                }
            }
        }
        (ids, last)
    }

    /// Forgets an engine request that the engine refused. Returns the id of
    /// the request whose reader gets the error.
    pub fn reject(&mut self, engine_id: &str) -> Option<String> {
        let answer = self.answers.remove(engine_id)?;
        if let Some(group) = self.groups.get_mut(&answer.request_id) {
            group.running.retain(|id| id != engine_id);
            if group.running.is_empty() {
                self.groups.remove(&answer.request_id);
            }
        }
        Some(answer.request_id)
    }

    /// `make_request_output`: the output an engine request has for its
    /// reader now, if any. With a finish reason the answer ends.
    fn make_output(
        &mut self,
        engine_id: &str,
        finish_reason: Option<FinishReason>,
        stop_reason: Option<StopReason>,
    ) -> Option<(String, RequestOutput)> {
        let finished = finish_reason.is_some();
        let answer = self.answers.get_mut(engine_id)?;
        let num_tokens = answer.detokenizer.token_ids().len();
        let due = answer.stream
            && (answer.sent == 0 || num_tokens - answer.sent >= answer.stream_interval);
        if !finished && !due {
            return None;
        }
        let piece = CompletionOutput {
            index: answer.index,
            text: answer.detokenizer.next_text(finished),
            token_ids: answer.detokenizer.token_ids()[answer.sent..].to_vec(),
            logprobs: answer.logprobs.take_sampled(),
            finish_reason,
            stop_reason,
            draft_metrics: answer.draft_metrics.take().filter(|_| finished),
        };
        answer.sent = num_tokens;
        let mut output = RequestOutput {
            outputs: vec![piece],
            finished: false,
            prompt_logprobs: answer.logprobs.take_prompt(),
            num_cached_tokens: answer.num_cached_tokens,
            num_cache_creation_tokens: answer.num_cache_creation_tokens,
        };
        let (request_id, stream) = (answer.request_id.clone(), answer.stream);
        if !finished {
            return Some((request_id, output));
        }

        self.answers.remove(engine_id);
        let group = self.groups.get_mut(&request_id)?;
        group.running.retain(|id| id != engine_id);
        output.finished = group.running.is_empty();
        if !stream {
            group.done.append(&mut output.outputs);
            if !output.finished {
                return None;
            }
            group.done.sort_by_key(|o| o.index);
            output.outputs = std::mem::take(&mut group.done);
        }
        if output.finished {
            self.groups.remove(&request_id);
        }
        Some((request_id, output))
    }
}
