// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What a scheduler step hands to the worker (`SchedulerOutput`,
//! `v1/core/sched/output.py`), what comes back (`ModelRunnerOutput`, the
//! sampled tokens) and what the engine core returns (`EngineCoreOutput`).

use std::collections::BTreeSet;
use std::sync::Arc;

use crate::kv::{KvBlocks, NewBlockIds};
use crate::request::{FinishReason, PrefillStats, StopReason};

use super::drafts::DraftMetrics;

/// A request scheduled for the first time, or again after a preemption
/// (`NewRequestData`). The worker gets its sampling parameters from the
/// engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NewRequestData {
    pub req_id: String,
    /// All tokens to prefill: the prompt, plus the outputs on a resumption.
    pub prefill_token_ids: Vec<u32>,
    /// All of the request's blocks per group, its prefix hit included.
    pub block_ids: KvBlocks,
    /// Tokens already computed: the prefix hit.
    pub num_computed_tokens: usize,
}

/// A running request scheduled again (`CachedRequestData`, one row).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedRequestData {
    pub req_id: String,
    /// Blocks allocated in this step per group; `None` when there are none
    /// in any group.
    pub new_block_ids: Option<KvBlocks>,
    pub num_computed_tokens: usize,
    /// Outputs including those still in flight (placeholders).
    pub num_output_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerOutput {
    pub scheduled_new_reqs: Vec<NewRequestData>,
    pub scheduled_cached_reqs: Vec<CachedRequestData>,
    /// Tokens per request in plan order: running requests first, then new
    /// ones.
    pub num_scheduled_tokens: Vec<(String, usize)>,
    pub total_num_scheduled_tokens: usize,
    /// Of these tokens, the rows for drafts (`scheduled_spec_decode_tokens`),
    /// in plan order, for the requests that have any. The worker puts in the
    /// drafts it made in the request's step before; a request without one is
    /// padded, and its rows accept nothing.
    pub num_scheduled_drafts: Vec<(String, usize)>,
    /// No request of the step can use drafts made after it: the worker makes
    /// none.
    pub skip_drafts: bool,
    /// Requests preempted since the last plan; the worker drops their state.
    pub preempted_req_ids: BTreeSet<String>,
    /// Requests finished since the last plan; the worker drops their state.
    pub finished_req_ids: BTreeSet<String>,
    /// The images whose embeddings this step computes: requests in plan
    /// order, each with the places of the images among its own.
    pub scheduled_encoder_inputs: Vec<(String, Vec<usize>)>,
    /// The embeddings the worker drops (`free_encoder_mm_hashes`).
    pub free_encoder_mm_hashes: Vec<Arc<str>>,
    /// Attention blocks allocated in this step, to be zeroed before use;
    /// `None` when there are none or the cache needs no zeroing.
    pub new_block_ids_to_zero: Option<NewBlockIds>,
}

/// The worker's answer to a plan: per row, the accepted drafts and the token
/// sampled after them (none for a prefill chunk).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelRunnerOutput {
    pub req_ids: Vec<String>,
    pub sampled_token_ids: Vec<Vec<u32>>,
}

/// A request's new tokens and, at its end, why it finished
/// (`EngineCoreOutput`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineCoreOutput {
    pub request_id: String,
    /// The tokens kept: a stop drops the tokens sampled after it.
    pub new_token_ids: Vec<u32>,
    pub finish_reason: Option<FinishReason>,
    pub stop_reason: Option<StopReason>,
    /// With the request's first output only.
    pub prefill_stats: Option<PrefillStats>,
    /// With the request's last output only, if the scheduler counts them.
    pub draft_metrics: Option<DraftMetrics>,
    /// The request's row in the worker's output, where its sample and
    /// prompt logprobs are: the engine takes the first
    /// `new_token_ids.len()` sample logprobs of the row
    /// (`logprobs.slice_request`). Prompt logprobs come only with the
    /// row's first sampled token (the worker returns no partial prefill
    /// output). `None` for a request that ends without a step of its own.
    pub row: Option<usize>,
}
