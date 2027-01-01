// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Parts of a response that come straight from a request's output: logprobs
//! in the format of the completions and the chat API, usage and the finish
//! reason (`entrypoints/generate/base/serving.py`,
//! `entrypoints/serve/engine/protocol.py` and the `serving.py` of both
//! routes).

use serde::ser::{SerializeMap, SerializeSeq, SerializeStruct};
use serde::{Serialize, Serializer};
use vllm_core::{DraftMetrics, FinishReason};

use crate::logprobs::{Logprob, Position};
use crate::output::StopReason;
use crate::tokenizer::Tokenizer;

/// JSON has no infinity; OpenAI's value for a token that cannot come.
const FLOOR: f64 = -9999.0;

/// Which candidates a response shows, and how.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogprobStyle {
    /// Candidates per position; `None` shows all.
    pub top: Option<usize>,
    /// `return_tokens_as_token_ids`: `token_id:123` in place of the text.
    pub as_token_ids: bool,
}

impl LogprobStyle {
    /// For `logprobs` of the completions API, which shows the sampled token
    /// beside the likely ones. `all` when the request names the tokens itself
    /// (`logprob_token_ids`).
    pub fn completion(logprobs: Option<i64>, all: bool, as_token_ids: bool) -> Self {
        Self {
            top: match logprobs {
                Some(n) if n != -1 && !all => {
                    Some(usize::try_from(n.saturating_add(1)).unwrap_or(0))
                }
                _ => None,
            },
            as_token_ids,
        }
    }

    /// For `top_logprobs` of the chat API.
    pub fn chat(top_logprobs: Option<i64>, all: bool, as_token_ids: bool) -> Self {
        let top = top_logprobs.unwrap_or(0);
        Self {
            top: (top != -1 && !all).then(|| usize::try_from(top).unwrap_or(0)),
            as_token_ids,
        }
    }

    fn token(&self, entry: &Logprob) -> String {
        if self.as_token_ids {
            placeholder(entry.token_id)
        } else {
            entry.text.clone()
        }
    }

    fn shown<'a>(&self, position: &'a Position) -> &'a [Logprob] {
        &position[..self.top.map_or(position.len(), |n| n.min(position.len()))]
    }
}

fn placeholder(token_id: u32) -> String {
    format!("token_id:{token_id}")
}

/// Logprobs by the text of their token. Tokens with the same text share the
/// place of the first and take the value of the last.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TopLogprobs(Vec<(String, f64)>);

impl Serialize for TopLogprobs {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(token, logprob)| (token, logprob)))
    }
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct CompletionLogProbs {
    /// Where each token starts, in characters.
    pub text_offset: Vec<usize>,
    pub token_logprobs: Vec<Option<f64>>,
    pub tokens: Vec<String>,
    pub top_logprobs: Vec<Option<TopLogprobs>>,
}

impl CompletionLogProbs {
    /// `_create_completion_logprobs`: `positions` has one entry per token,
    /// `None` for the first token of a prompt that is echoed.
    pub fn new<'a>(
        tokenizer: &Tokenizer,
        token_ids: &[u32],
        positions: impl IntoIterator<Item = Option<&'a Position>>,
        initial_text_offset: usize,
        style: LogprobStyle,
    ) -> Self {
        let mut made = Self::default();
        let mut offset = initial_text_offset;
        for (&token_id, position) in token_ids.iter().zip(positions) {
            let sampled = position.and_then(|p| p.iter().find(|entry| entry.token_id == token_id));
            let token = match sampled {
                Some(entry) => style.token(entry),
                None if style.as_token_ids => placeholder(token_id),
                None => tokenizer.decode(&[token_id]).unwrap_or_default(),
            };
            made.text_offset.push(offset);
            offset += token.chars().count();
            made.tokens.push(token);
            made.token_logprobs
                .push(sampled.map(|entry| entry.logprob.max(FLOOR)));
            made.top_logprobs.push(position.map(|position| {
                let mut top: Vec<(String, f64)> = Vec::new();
                for entry in style.shown(position) {
                    let (token, logprob) = (style.token(entry), entry.logprob.max(FLOOR));
                    match top.iter_mut().find(|(t, _)| *t == token) {
                        Some((_, value)) => *value = logprob,
                        None => top.push((token, logprob)),
                    }
                }
                TopLogprobs(top)
            }));
        }
        made
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatCompletionLogProb {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatCompletionLogProbsContent {
    pub token: String,
    pub logprob: f64,
    pub bytes: Vec<u8>,
    pub top_logprobs: Vec<ChatCompletionLogProb>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ChatCompletionLogProbs {
    pub content: Vec<ChatCompletionLogProbsContent>,
}

impl ChatCompletionLogProbs {
    /// `_create_chat_logprobs`. The sampled token leads each position.
    pub fn new(positions: &[Position], style: LogprobStyle) -> Self {
        let content = positions
            .iter()
            .filter_map(|position| {
                let sampled = position.first()?;
                Some(ChatCompletionLogProbsContent {
                    token: style.token(sampled),
                    logprob: sampled.logprob.max(FLOOR),
                    // The token's own text, also beside a placeholder.
                    bytes: sampled.text.clone().into_bytes(),
                    top_logprobs: style
                        .shown(position)
                        .iter()
                        .map(|entry| {
                            let token = style.token(entry);
                            ChatCompletionLogProb {
                                logprob: entry.logprob.max(FLOOR),
                                bytes: token.clone().into_bytes(),
                                token,
                            }
                        })
                        .collect(),
                })
            })
            .collect();
        Self { content }
    }
}

/// `prompt_logprobs` of a response: per prompt token an object from token id
/// to logprob, rank and text.
#[derive(Debug, Clone, Copy)]
pub struct PromptLogprobs<'a>(pub &'a [Option<Position>]);

impl Serialize for PromptLogprobs<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Candidates<'a>(&'a Position);

        #[derive(Serialize)]
        struct Candidate<'a> {
            logprob: f64,
            rank: Option<i64>,
            decoded_token: &'a str,
        }

        impl Serialize for Candidates<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(Some(self.0.len()))?;
                for entry in self.0 {
                    let value = Candidate {
                        // `clamp_prompt_logprobs`.
                        logprob: match entry.logprob {
                            f64::NEG_INFINITY => FLOOR,
                            logprob => logprob,
                        },
                        rank: entry.rank,
                        decoded_token: &entry.text,
                    };
                    map.serialize_entry(&entry.token_id, &value)?;
                }
                map.end()
            }
        }

        let mut seq = serializer.serialize_seq(Some(self.0.len()))?;
        for position in self.0 {
            seq.serialize_element(&position.as_ref().map(Candidates))?;
        }
        seq.end()
    }
}

/// `stop_reason` of a response: the token id or the stop string.
impl Serialize for StopReason {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Token(id) => serializer.serialize_u32(*id),
            Self::String(stop) => serializer.serialize_str(stop),
            Self::RepetitionDetected => serializer.serialize_str("repetition_detected"),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PromptTokenUsageInfo {
    pub cached_tokens: Option<usize>,
    pub created_cache_tokens: Option<usize>,
    /// Prompt tokens per modality, in the reference's order.
    #[serde(serialize_with = "modalities")]
    pub multimodal_tokens: Vec<(String, usize)>,
}

fn modalities<S: Serializer>(tokens: &[(String, usize)], serializer: S) -> Result<S::Ok, S::Error> {
    if tokens.is_empty() {
        return serializer.serialize_none();
    }
    ByModality(tokens).serialize(serializer)
}

struct ByModality<'a>(&'a [(String, usize)]);

impl Serialize for ByModality<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(modality, n)| (modality, n)))
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct CompletionTokenUsageInfo {
    pub reasoning_tokens: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
    pub completion_tokens: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokenUsageInfo>,
    pub completion_tokens_details: Option<CompletionTokenUsageInfo>,
}

impl UsageInfo {
    pub fn new(prompt_tokens: usize, completion_tokens: usize) -> Self {
        Self {
            prompt_tokens,
            total_tokens: prompt_tokens + completion_tokens,
            completion_tokens,
            ..Self::default()
        }
    }

    /// As the last chunk of a stream shows it: without the fields that have
    /// no value.
    pub fn without_nulls(&self) -> impl Serialize + '_ {
        UsageWithoutNulls(self)
    }
}

/// `metrics` of a response (`PerRequestMetrics`). The times are those of
/// `--enable-per-request-metrics`, which no route sets; what is left are the
/// request's drafts.
#[derive(Debug, Clone, Copy)]
pub struct PerRequestMetrics<'a> {
    drafts: &'a DraftMetrics,
    nulls: bool,
}

impl<'a> PerRequestMetrics<'a> {
    /// Of the only answer of a request, if the engine counted its drafts.
    pub fn new(drafts: Option<&'a DraftMetrics>) -> Option<Self> {
        drafts.map(|drafts| Self {
            drafts,
            nulls: true,
        })
    }

    /// As the last chunk of a stream shows it.
    pub fn without_nulls(self) -> Self {
        Self {
            nulls: false,
            ..self
        }
    }
}

/// `SpeculativeDecodingMetrics`, as `RequestSpecDecodeMetrics.to_dict` fills
/// it.
struct SpeculativeDecoding<'a>(PerRequestMetrics<'a>);

/// Serializes the fields that have a value, and with `nulls` the others as
/// `null`.
macro_rules! optional_field {
    ($s:expr, $nulls:expr, $name:expr, $value:expr) => {
        match $value {
            Some(value) => $s.serialize_field($name, &value)?,
            None if $nulls => $s.serialize_field($name, &())?,
            None => $s.skip_field($name)?,
        }
    };
}

impl Serialize for PerRequestMetrics<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut s = serializer.serialize_struct("PerRequestMetrics", 6)?;
        for time in [
            "time_to_first_token_ms",
            "generation_time_ms",
            "queue_time_ms",
            "mean_itl_ms",
            "tokens_per_second",
        ] {
            optional_field!(s, self.nulls, time, None::<f64>);
        }
        s.serialize_field("speculative_decoding", &SpeculativeDecoding(*self))?;
        s.end()
    }
}

impl Serialize for SpeculativeDecoding<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let PerRequestMetrics { drafts, nulls } = self.0;
        let steps: usize = drafts.histogram.iter().sum();
        let accepted = drafts.histogram.iter().enumerate();
        let accepted: usize = accepted.map(|(j, count)| j * count).sum();
        let share = |of: usize| match of {
            0 => 0.0,
            of => accepted as f64 / of as f64,
        };
        let mut s = serializer.serialize_struct("SpeculativeDecodingMetrics", 9)?;
        // The token after the drafts counts here.
        s.serialize_field("mean_acceptance_length", &(1.0 + share(steps)))?;
        s.serialize_field("draft_acceptance_rate", &share(drafts.num_draft_tokens))?;
        s.serialize_field("acceptance_histogram", &drafts.histogram)?;
        s.serialize_field("num_spec_steps", &steps)?;
        s.serialize_field("num_accepted_draft_tokens", &accepted)?;
        s.serialize_field("num_draft_tokens", &drafts.num_draft_tokens)?;
        s.serialize_field("num_spec_tokens", &drafts.histogram.len().saturating_sub(1))?;
        let detailed = !drafts.per_step_accepted.is_empty();
        let accepted = detailed.then_some(&drafts.per_step_accepted);
        optional_field!(s, nulls, "per_step_accepted", accepted);
        let drafted = detailed.then_some(&drafts.per_step_drafted);
        optional_field!(s, nulls, "per_step_drafted", drafted);
        s.end()
    }
}

struct UsageWithoutNulls<'a>(&'a UsageInfo);

impl Serialize for UsageWithoutNulls<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        struct Details<'a>(&'a PromptTokenUsageInfo);

        impl Serialize for Details<'_> {
            fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
                let mut map = serializer.serialize_map(None)?;
                for (name, tokens) in [
                    ("cached_tokens", self.0.cached_tokens),
                    ("created_cache_tokens", self.0.created_cache_tokens),
                ] {
                    if let Some(tokens) = tokens {
                        map.serialize_entry(name, &tokens)?;
                    }
                }
                if !self.0.multimodal_tokens.is_empty() {
                    let tokens = ByModality(&self.0.multimodal_tokens);
                    map.serialize_entry("multimodal_tokens", &tokens)?;
                }
                map.end()
            }
        }

        let usage = self.0;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("prompt_tokens", &usage.prompt_tokens)?;
        map.serialize_entry("total_tokens", &usage.total_tokens)?;
        map.serialize_entry("completion_tokens", &usage.completion_tokens)?;
        if let Some(details) = &usage.prompt_tokens_details {
            map.serialize_entry("prompt_tokens_details", &Details(details))?;
        }
        if let Some(details) = &usage.completion_tokens_details {
            map.serialize_entry("completion_tokens_details", details)?;
        }
        map.end()
    }
}

/// `finish_reason` of a chat answer (`resolve_finish_reason`). `named_tool`
/// when the request named the one function to call.
pub fn chat_finish_reason(
    engine: Option<FinishReason>,
    tool_calls_made: bool,
    named_tool: bool,
) -> &'static str {
    match engine.map_or("stop", FinishReason::as_str) {
        "stop" if tool_calls_made && !named_tool => "tool_calls",
        reason => reason,
    }
}
