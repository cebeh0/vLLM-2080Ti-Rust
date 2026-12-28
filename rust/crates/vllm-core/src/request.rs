// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A request as the scheduler and the KV-cache manager see it
//! (`vllm/v1/request.py`): its tokens, its progress, its block hashes and
//! what the engine's stop check reads of its sampling parameters.

use std::sync::Arc;

use crate::kv::hash::{BlockHash, BlockHasher};
use crate::sched::DraftMetrics;

/// `RequestStatus` of the reference, without the statuses of structured
/// output, KV connectors and streaming input, which the port does not
/// carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RequestStatus {
    Waiting,
    Running,
    Preempted,
    FinishedStopped,
    FinishedLengthCapped,
    FinishedAborted,
    FinishedIgnored,
    FinishedError,
    FinishedRepetition,
}

/// `FinishReason` of the engine-core outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Abort,
    Error,
    Repetition,
}

impl FinishReason {
    /// `FinishReason.__str__`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Abort => "abort",
            Self::Error => "error",
            Self::Repetition => "repetition",
        }
    }
}

/// Where the tokens of a request's prefill came from (`PrefillStats`,
/// `v1/metrics/stats.py`; without KV connectors).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PrefillStats {
    pub num_prompt_tokens: usize,
    /// Read from the prefix cache.
    pub num_cached_tokens: usize,
    /// Computed and written to the prefix cache.
    pub num_cache_creation_tokens: usize,
}

impl RequestStatus {
    pub fn is_finished(self) -> bool {
        self.finish_reason().is_some()
    }

    /// `_FINISHED_REASON_MAP`: ignored requests (prompt too long) finish
    /// with `length`, as in the OpenAI API.
    pub fn finish_reason(self) -> Option<FinishReason> {
        match self {
            Self::Waiting | Self::Running | Self::Preempted => None,
            Self::FinishedStopped => Some(FinishReason::Stop),
            Self::FinishedLengthCapped | Self::FinishedIgnored => Some(FinishReason::Length),
            Self::FinishedAborted => Some(FinishReason::Abort),
            Self::FinishedError => Some(FinishReason::Error),
            Self::FinishedRepetition => Some(FinishReason::Repetition),
        }
    }
}

/// `RepetitionDetectionParams`: a tail of `min_count` repetitions of a
/// pattern of `min_pattern_size..=max_pattern_size` tokens stops the
/// request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RepetitionDetection {
    pub max_pattern_size: usize,
    pub min_pattern_size: usize,
    pub min_count: usize,
}

/// What `check_stop` reads of the request's sampling parameters: the eos
/// the input processor set (none with `ignore_eos`), the stop token ids,
/// `max_tokens` (which the input processor caps at the model's length),
/// `min_tokens` and the repetition detection. Stop strings need the
/// detokenizer and are the frontend's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StopParams {
    pub max_tokens: usize,
    pub eos_token_id: Option<u32>,
    pub stop_token_ids: Vec<u32>,
    pub min_tokens: usize,
    pub repetition: Option<RepetitionDetection>,
}

impl StopParams {
    /// A request that stops at its length only.
    pub fn max_tokens(max_tokens: usize) -> Self {
        Self {
            max_tokens,
            eos_token_id: None,
            stop_token_ids: Vec::new(),
            min_tokens: 0,
            repetition: None,
        }
    }
}

/// `Request.get_prefix_cache_hit_limit` with the default of
/// `SamplingParams.skip_reading_prefix_cache` (on with prompt logprobs or
/// prompt-token logprobs): `Some(0)` skips prefix-cache reads; a request
/// that reads the cache despite prompt logprobs reads it up to its first
/// scored prompt row; `None` is unbounded.
pub fn prefix_cache_hit_limit(
    prompt_logprobs: bool,
    prompt_logprob_start: Option<usize>,
    skip_reading_prefix_cache: Option<bool>,
) -> Option<usize> {
    if skip_reading_prefix_cache.unwrap_or(prompt_logprobs) {
        return Some(0);
    }
    prompt_logprobs.then(|| prompt_logprob_start.unwrap_or(0))
}

/// `Request.stop_reason`: the stop token, or `"repetition_detected"`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Token(u32),
    RepetitionDetected,
}

/// The tokens of the prompt that stand for an image (`MultiModalFeatureSpec`
/// with its `PlaceholderRange`): one for each of its embeddings, and with some
/// models a frame around them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PromptSpan {
    /// What tells the image from others. Images with the same one share their
    /// embeddings and the prefix cache.
    pub identifier: Arc<str>,
    /// The place of the first token.
    pub offset: usize,
    pub length: usize,
    /// How many tokens at each end only frame the image: they have no
    /// embeddings of it (`PlaceholderRange.is_embed`).
    pub frame: usize,
}

impl PromptSpan {
    /// The place after the last token.
    pub fn end(&self) -> usize {
        self.offset + self.length
    }

    /// How many embeddings the image has (`get_num_embeds`).
    pub fn embeds(&self) -> usize {
        self.length - 2 * self.frame
    }

    /// Whether tokens in `start..end` stand for embeddings of the image
    /// (`get_embeds_indices_in_range`).
    pub fn has_embeds_in(&self, start: usize, end: usize) -> bool {
        let first = self.offset + self.frame;
        first.max(start) < (first + self.embeds()).min(end)
    }

    /// The first and the end of the spans, sorted by place, that have tokens
    /// in `start..end` (`get_mm_features_in_window`).
    pub fn in_window(spans: &[Self], start: usize, end: usize) -> std::ops::Range<usize> {
        let low = spans.partition_point(|span| span.end() <= start);
        let high = spans.partition_point(|span| span.offset < end);
        low..high.max(low)
    }
}

#[derive(Clone, Debug)]
pub struct Request {
    pub request_id: String,
    all_token_ids: Vec<u32>,
    num_prompt_tokens: usize,
    /// The images of the prompt, sorted by place.
    images: Vec<PromptSpan>,
    /// Tokens whose KV is computed or scheduled (advanced at scheduling).
    pub num_computed_tokens: usize,
    /// Scheduled tokens whose step has not reported back yet (asynchronous
    /// scheduling).
    pub num_in_flight_tokens: usize,
    /// Sampled tokens and drafts scheduled but not yet appended or rejected
    /// (asynchronous scheduling).
    pub num_output_placeholders: usize,
    /// The drafts the request's next step verifies (`spec_token_ids`: the
    /// scheduler knows only how many, the worker keeps them).
    pub num_spec_tokens: usize,
    /// The block-aligned end of a shared prefix that a state group has not
    /// cached yet (`get_computed_blocks`), 0 if none.
    pub shared_prefix_boundary: usize,
    pub status: RequestStatus,
    /// Leading tokens that may be read from the prefix cache: `Some(0)` when
    /// the request skips cache reads, the first scored prompt row with prompt
    /// logprobs, `None` when unbounded.
    pub prefix_cache_hit_limit: Option<usize>,
    pub stop: StopParams,
    pub stop_reason: Option<StopReason>,
    /// Tokens of steps scheduled before a preemption that have not reported
    /// back yet: their output still arrives and is appended, but the
    /// request waits until it has.
    pub num_stale_output_tokens: usize,
    /// The first step that may schedule the request's next decode (with
    /// asynchronous scheduling, the step after the last one).
    pub next_decode_eligible_step: u64,
    /// Whether the last scheduled chunk ends before the request's tokens
    /// (no token is sampled for it).
    pub is_prefill_chunk: bool,
    pub num_preemptions: usize,
    /// Set when the request is first scheduled, taken with its first output.
    pub prefill_stats: Option<PrefillStats>,
    /// The counts of its drafts, if the scheduler keeps them.
    pub draft_metrics: Option<DraftMetrics>,
    cache_salt: Option<String>,
    block_hashes: Vec<BlockHash>,
    hasher: Option<BlockHasher>,
}

impl Request {
    pub fn new(
        request_id: impl Into<String>,
        prompt_token_ids: Vec<u32>,
        stop: StopParams,
        cache_salt: Option<String>,
        prefix_cache_hit_limit: Option<usize>,
        hasher: Option<BlockHasher>,
    ) -> Self {
        let num_prompt_tokens = prompt_token_ids.len();
        let mut req = Self {
            request_id: request_id.into(),
            all_token_ids: prompt_token_ids,
            num_prompt_tokens,
            images: Vec::new(),
            num_computed_tokens: 0,
            num_in_flight_tokens: 0,
            num_output_placeholders: 0,
            num_spec_tokens: 0,
            shared_prefix_boundary: 0,
            status: RequestStatus::Waiting,
            prefix_cache_hit_limit,
            stop,
            stop_reason: None,
            num_stale_output_tokens: 0,
            next_decode_eligible_step: 0,
            is_prefill_chunk: false,
            num_preemptions: 0,
            prefill_stats: None,
            draft_metrics: None,
            cache_salt,
            block_hashes: Vec::new(),
            hasher,
        };
        req.update_block_hashes();
        req
    }

    /// The request with the images of its prompt, sorted by place.
    pub fn with_images(mut self, images: Vec<PromptSpan>) -> Self {
        self.images = images;
        self.block_hashes.clear();
        self.update_block_hashes();
        self
    }

    /// Appends sampled tokens and hashes the blocks they complete.
    pub fn append_output_token_ids(&mut self, token_ids: &[u32]) {
        self.all_token_ids.extend_from_slice(token_ids);
        self.update_block_hashes();
    }

    fn update_block_hashes(&mut self) {
        if let Some(hasher) = &self.hasher {
            let new = hasher.hash_new_blocks(
                &self.all_token_ids,
                &self.block_hashes,
                &self.images,
                self.cache_salt.as_deref(),
            );
            self.block_hashes.extend(new);
        }
    }

    pub fn num_tokens(&self) -> usize {
        self.all_token_ids.len()
    }

    pub fn num_prompt_tokens(&self) -> usize {
        self.num_prompt_tokens
    }

    pub fn num_output_tokens(&self) -> usize {
        self.all_token_ids.len() - self.num_prompt_tokens
    }

    pub fn images(&self) -> &[PromptSpan] {
        &self.images
    }

    pub fn all_token_ids(&self) -> &[u32] {
        &self.all_token_ids
    }

    pub fn output_token_ids(&self) -> &[u32] {
        &self.all_token_ids[self.num_prompt_tokens..]
    }

    pub fn block_hashes(&self) -> &[BlockHash] {
        &self.block_hashes
    }

    pub fn cache_salt(&self) -> Option<&str> {
        self.cache_salt.as_deref()
    }

    /// The longest prefix-cache hit allowed, optionally tightened by
    /// `bound`: the last token is always recomputed for its logits.
    pub fn get_max_cache_hit_length(&self, bound: Option<usize>) -> usize {
        let mut limit = self.num_tokens().saturating_sub(1);
        if let Some(l) = self.prefix_cache_hit_limit {
            limit = limit.min(l);
        }
        if let Some(b) = bound {
            limit = limit.min(b);
        }
        limit
    }
}
