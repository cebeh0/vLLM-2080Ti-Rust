// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The model runner of one TP rank, as the reference's model runner v2 runs
//! a step of the scheduler (`execute_model` and `sample_tokens`): it drops
//! the state of finished requests and frees
//! their slots in sorted order, gives each new request the last free slot
//! (`free_indices.pop()`), orders the step's requests with the decodes
//! first (`sort_batch_req_ids`), zeroes their new attention pages, prepares
//! every request's inputs and metadata, runs the model, computes the logits
//! of each request's last scheduled token and samples every row. The row of
//! a prompt chunk that does not finish its prompt gives no token: the
//! reference samples it as well and discards the result, and so does the
//! port, because a batch's rows decide the sampler's path and its logprob
//! columns.
//!
//! A step that starts an image first embeds it with the vision tower
//! ([`crate::images`]); the embeddings take the places of its placeholders,
//! and its tokens get the positions of [`vllm_model::rope`].
//!
//! [`Runner::step`] runs the scheduler's plan of one step ([`StepPlan`]).
//! [`Runner::generate`] runs one request alone, as the reference's
//! scheduler runs it with chunked prefill and without prefix caching: each
//! step schedules `min(remaining prompt, budget)` tokens, then one token per
//! step, until the engine core's stop check ([`vllm_core::sched::check_stop`])
//! ends it. Every rank
//! runs the same steps; the sampled tokens agree because the logits are
//! all-gathered and every rank's sampler draws the same numbers.
//!
//! With prefix caching the reference keeps the GDN and PLE states in mode
//! `align`: a request's state lives in the block of its last computed
//! token, the copy kernels of [`crate::align`] move it to the next block
//! before a step that crosses a block boundary, and the runner gathers the
//! state index of every state group into one buffer
//! (`get_aligned_state_indices_multi_group`, `[state groups, max_num_seqs,
//! 1]`) whose rows the GDN layers read: the block of each request's last
//! token after the step. A new request may then start from a prefix-cache
//! hit of whole blocks, whose last state block holds the state at the hit.
//!
//! With speculative decoding a request that decodes computes its last token
//! and its drafts in one step ([`StepPlan::num_draft_tokens`]), and the
//! logits of all of them say which drafts hold. The layers with states keep
//! one per token ([`vllm_model::drafts`]), and the runner keeps how many
//! tokens each request accepted ([`crate::align::AcceptedTokens`]), from
//! which the next step finds its state. The state index buffer has a column
//! per token then. The scheduler plans a step before it knows what the one
//! before accepted: its count of computed tokens may be ahead by the drafts
//! that did not hold, and the runner goes by its own.
//! [`Runner::verify_given`] runs such a step with drafts and accepted
//! tokens from outside; no step samples them yet.
//!
//! [`Runner::generate`] schedules without prefix caching and gives each
//! state group one block, so in mode `align` it runs only requests within
//! their first block.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vllm_core::sched::check_stop;
use vllm_core::{Request, RequestStatus};
use vllm_model::drafts::DraftStep;
use vllm_model::gdn::{GdnMetadata, GdnRequest};
use vllm_model::model::{ModelOutput, ModelStep, TextModel};
use vllm_model::ngram::ngram_context;
use vllm_model::ops;
use vllm_model::ple::{PleMetadata, PleRequest};
use vllm_model::qsa::{QsaDrafts, QsaMetadata, QsaRequest};
use vllm_model::rope::{SlotPositions, StepPositions};
use vllm_model::sampler::logprob::compute_prompt_logprobs_with_chunking;
use vllm_model::sampler::{
    compute_topk_scores, Logprobs, Sampler, SamplerConfig, SamplingParams, StepRows,
};
use vllm_model::vision::VisionTower;
use vllm_model::Runtime;
use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::{Error, Result, Tensor};

use crate::align::{idx_mapping, AcceptedTokens, AlignStates};
use crate::blocks::{BlockPools, GroupKind, RequestBlocks};
use crate::images::{EncodeImage, Images, RequestImage, RequestImages};
use crate::kv_cache::{GroupRole, KvCache, KvLayout};
use crate::parity::FinishReason;
use crate::sample::served_entries;
use crate::stop::stop_params;

/// The request id under which [`Runner::generate`] runs its request.
const GENERATE_ID: &str = "generate";

/// `PAD_SLOT_ID`: the aligned state index of a row without a request.
const PAD_SLOT_ID: i32 = -1;

/// The block id of a block-table column without a block.
const NULL_BLOCK_ID: i32 = 0;

/// The scheduler and sampler settings of the route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerConfig {
    /// `max_num_batched_tokens`: the token budget of a step.
    pub max_num_batched_tokens: i64,
    /// `max_model_len`: prompt and output together.
    pub max_model_len: i64,
    /// The eos the n-gram context pads with (`text_config.eos_token_id`).
    pub ngram_eos_token_id: i64,
    /// The tokens of the n-gram context (`ngram_size - 1`).
    pub ngram_context_len: usize,
    /// Whether the GDN and PLE states are kept in mode `align` (prefix
    /// caching on, see the module docs).
    pub mamba_align: bool,
    /// The sampler; its `max_num_reqs` is `max_num_seqs`, the runner's
    /// slots.
    pub sampler: SamplerConfig,
}

/// One sampled position as the port's sampler saw it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepRecord {
    /// The token the sampler drew; with forced tokens it may differ from
    /// the output token.
    pub own_token: i64,
    /// Whether the FlashInfer sampler drew it (else the Gumbel path).
    pub fused: bool,
    /// sha256 of the bytes of the request's row of the logits the token
    /// was drawn from
    /// ([`vllm_model::sampler::SamplerOutput::processed_logits`]).
    pub processed_sha256: String,
}

/// What one request generated.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub output_token_ids: Vec<i64>,
    pub finish_reason: FinishReason,
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
    pub wall_s: f64,
    /// Per output position when the request asked for records, else empty.
    pub steps: Vec<StepRecord>,
}

/// One request: its prompt and finalized sampling parameters (with the
/// generation config's eos applied).
#[derive(Debug, Clone, Copy)]
pub struct GenerateRequest<'a> {
    pub prompt_token_ids: &'a [i64],
    pub params: &'a SamplingParams,
    /// Teacher forcing: commit these tokens instead of the sampled ones,
    /// and compute the logprobs for them. Generation still stops where the
    /// stop checks say; more output than given is an error.
    pub forced_output: Option<&'a [i64]>,
    /// Record each position's [`StepRecord`].
    pub record: bool,
}

/// A request the scheduler admits in a step, for the first time or again
/// after a preemption (`NewRequestData`).
#[derive(Debug, Clone, PartialEq)]
pub struct NewRequest {
    pub id: String,
    /// The tokens to prefill (`prefill_token_ids`): the prompt, then on a
    /// resumption the outputs so far.
    pub prefill_token_ids: Vec<i64>,
    /// The prompt's tokens at the start of `prefill_token_ids`.
    pub prompt_len: i64,
    /// The images of the prompt, in their order (`mm_features`).
    pub images: Vec<RequestImage>,
    /// Finalized sampling parameters.
    pub params: SamplingParams,
    /// Each KV-cache group's blocks, in table order.
    pub block_ids: Vec<Vec<i32>>,
    /// The tokens the scheduler counts as computed: a prefix-cache hit of
    /// whole blocks in mode `align`, else 0.
    pub num_computed_tokens: i64,
    /// Teacher forcing: output tokens to commit instead of the sampled
    /// ones, with their logprobs; past its end the sampled tokens are used.
    pub forced_output: Option<Vec<i64>>,
    /// Record each output position's [`StepRecord`].
    pub record: bool,
}

/// A running request of a step (`CachedRequestData`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedRequest {
    pub id: String,
    /// The tokens the scheduler counts as computed; the runner checks them
    /// against its own count, which they may pass by the drafts of the step
    /// before.
    pub num_computed_tokens: i64,
    /// Each group's blocks added in this step, if any.
    pub new_block_ids: Option<Vec<Vec<i32>>>,
}

/// One step of the scheduler as the runner reads it (`SchedulerOutput`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepPlan {
    pub new: Vec<NewRequest>,
    pub cached: Vec<CachedRequest>,
    /// `num_scheduled_tokens` in the scheduler's order.
    pub num_scheduled_tokens: Vec<(String, i64)>,
    /// `scheduled_spec_decode_tokens`: how many of a request's scheduled
    /// tokens are drafts, the last ones, for the requests with any.
    pub num_draft_tokens: Vec<(String, i64)>,
    /// `finished_req_ids`: the requests whose state the runner drops before
    /// the step, in any order.
    pub finished: Vec<String>,
    /// `preempted_req_ids`: dropped together with the finished ones.
    pub preempted: Vec<String>,
    /// `new_block_ids_to_zero`: the blocks whose attention pages are
    /// cleared before the step. `None` when no scheduler planned the step:
    /// the runner then clears the attention blocks the plan adds, short of
    /// a new request's prefix-cache hit.
    pub zero_block_ids: Option<ZeroBlocks>,
    /// `scheduled_encoder_inputs`: the images the step embeds before the
    /// forward, in the scheduler's order.
    pub encode: Vec<EncodeImage>,
    /// `free_encoder_mm_hashes`: the images whose embeddings are dropped
    /// before the step.
    pub free_images: Vec<Arc<str>>,
}

/// The blocks a scheduler lists for zeroing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZeroBlocks {
    /// Blocks of the pool all groups share.
    Shared(Vec<i32>),
    /// One list per group, of its own pool's blocks.
    PerGroup(Vec<Vec<i32>>),
}

impl ZeroBlocks {
    fn is_empty(&self) -> bool {
        match self {
            Self::Shared(ids) => ids.is_empty(),
            Self::PerGroup(groups) => groups.iter().all(Vec::is_empty),
        }
    }
}

/// A request's prompt logprobs (`LogprobsTensors` of the prompt): per
/// prompt position after the first, the prompt token and the top tokens,
/// their logprobs, and the prompt token's rank.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptLogprobs {
    /// Columns per row: the prompt token, then the top `prompt_logprobs`.
    pub width: usize,
    /// `[rows, width]`, row-major.
    pub token_ids: Vec<i64>,
    /// `[rows, width]`, row-major; -inf at padding columns.
    pub logprobs: Vec<f32>,
    /// Per row: how many logits are at least the prompt token's.
    pub ranks: Vec<i64>,
}

impl PromptLogprobs {
    pub fn num_rows(&self) -> usize {
        self.ranks.len()
    }
}

/// What a step sampled for one request.
#[derive(Debug, Clone, PartialEq)]
pub struct SampledRow {
    pub id: String,
    /// The request's output token: the forced one if it has one, else the
    /// sampled one; `None` for a prompt chunk that does not finish the
    /// prompt.
    pub token: Option<i64>,
    /// The token the sampler drew for the row.
    pub own_token: i64,
    /// The served top logprobs of the output token, for a request that
    /// wants them.
    pub top_logprobs: Option<Vec<(i64, f64)>>,
    /// The row's [`StepRecord`], for an output token of a request that
    /// asked for records.
    pub record: Option<StepRecord>,
    /// The prompt logprobs of a request that asked for them, with its
    /// first output token (`compute_prompt_logprobs`; none when the prompt
    /// has one token).
    pub prompt_logprobs: Option<PromptLogprobs>,
}

/// The drafts a request verifies in a step and what the step sampled for
/// it, given from outside ([`Runner::verify_given`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GivenDrafts {
    pub id: String,
    /// The drafts, as many as the plan schedules.
    pub drafts: Vec<i64>,
    /// The accepted drafts and the token after them; empty for a chunk that
    /// does not end its prompt.
    pub sampled: Vec<i64>,
}

/// A scheduled request of a step.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BatchRequest {
    id: String,
    /// Its tokens in the step, drafts included.
    query_len: i64,
    /// The last of them, if they are drafts.
    drafts: Vec<i64>,
}

impl BatchRequest {
    fn num_drafts(&self) -> i64 {
        self.drafts.len() as i64
    }
}

/// The runner's state of a request (`RequestState` and the block tables of
/// its slot).
#[derive(Debug)]
struct RequestState {
    slot: usize,
    prompt_len: i64,
    /// The tokens of the latest (re)fill: the prompt, plus the outputs so
    /// far on a resumption after preemption.
    prefill_len: i64,
    /// The prompt, then the output tokens.
    tokens: Vec<i64>,
    num_computed_tokens: i64,
    /// The scheduler's count of them (`num_computed_tokens_np`), at least
    /// as high ([`CachedRequest::num_computed_tokens`]).
    planned_computed_tokens: i64,
    /// Each group's blocks, in table order.
    blocks: Vec<Vec<i32>>,
    images: RequestImages,
    num_logprobs: Option<i64>,
    /// `prompt_logprobs` of the sampling parameters.
    num_prompt_logprobs: Option<i64>,
    /// The prompt logprobs of the chunks so far
    /// (`in_progress_prompt_logprobs`).
    prompt_logprobs: PromptLogprobs,
    forced_output: Option<Vec<i64>>,
    record: bool,
}

impl RequestState {
    fn num_outputs(&self) -> usize {
        self.tokens.len().saturating_sub(self.prompt_len as usize)
    }

    /// The runner's `is_prefilling`, cleared for a last prefill chunk of
    /// one token besides drafts after earlier ones
    /// (`prefill_runs_as_decode`). A whole prompt of one token stays a
    /// prefill, and its placeholder drafts with it: the reference takes
    /// them into the request's state.
    fn is_prefilling(&self, query_len: i64, num_drafts: i64) -> bool {
        self.num_computed_tokens < self.prefill_len
            && !(query_len - num_drafts == 1 && self.num_computed_tokens > 0)
    }

    /// Whether the step computes prompt logprobs for the request: it asked
    /// for them, the step holds prompt tokens, and it is not a resumption,
    /// whose prompt logprobs came before its preemption.
    fn needs_prompt_logprobs(&self) -> bool {
        self.num_prompt_logprobs.is_some()
            && self.num_computed_tokens < self.prompt_len
            && self.prompt_len >= self.prefill_len
    }

    /// The request's only block of group `g`: the QSA ring's, and the
    /// state groups' without mode `align`.
    fn state_block(&self, g: usize) -> Result<i32> {
        self.blocks
            .get(g)
            .and_then(|blocks| blocks.first())
            .copied()
            .ok_or_else(|| Error::new(format!("a request without a block in group {g}")))
    }

    /// The block of state group `g` that the step reads and writes: in mode
    /// `align` that of the request's last token after the step
    /// (`block_table[g][(seq_len - 1) // block_size]`), else the only one.
    fn step_state_block(&self, g: usize, seq_len: i64, align: Option<&AlignStates>) -> Result<i32> {
        let Some(align) = align else {
            return self.state_block(g);
        };
        let column = align.column(seq_len);
        usize::try_from(column)
            .ok()
            .and_then(|c| self.blocks.get(g).and_then(|blocks| blocks.get(c)))
            .copied()
            .ok_or_else(|| {
                Error::new(format!(
                    "a request of {seq_len} tokens without a block in column {column} of \
                     group {g}"
                ))
            })
    }

    /// The `slots` blocks of state group `g` for a step with drafts, from
    /// the one that holds the request's state on (its columns of the block
    /// table; the null block past the request's blocks). The first `used`
    /// must be the request's own.
    fn step_state_slots(
        &self,
        g: usize,
        seq_len: i64,
        align: Option<&AlignStates>,
        slots: usize,
        used: usize,
    ) -> Result<Vec<i32>> {
        let first = align.map_or(0, |align| align.column(seq_len));
        let first = usize::try_from(first).map_err(|_| Error::new("negative state column"))?;
        let blocks = self
            .blocks
            .get(g)
            .ok_or_else(|| Error::new(format!("a request without blocks in group {g}")))?;
        let row: Vec<i32> = (first..first + slots)
            .map(|column| blocks.get(column).copied().unwrap_or(NULL_BLOCK_ID))
            .collect();
        if used > slots || row[..used].contains(&NULL_BLOCK_ID) {
            return Err(Error::new(format!(
                "{used} states of a request of {seq_len} tokens in blocks {row:?} of group {g}"
            )));
        }
        Ok(row)
    }
}

/// `free_indices` of `RequestState`: a new request takes the last free
/// slot, a finished one appends its own.
#[derive(Debug)]
struct Slots {
    free: Vec<usize>,
}

impl Slots {
    fn new(max_num_reqs: usize) -> Self {
        Self {
            free: (0..max_num_reqs).collect(),
        }
    }

    fn take(&mut self) -> Option<usize> {
        self.free.pop()
    }

    fn give_back(&mut self, slot: usize) {
        self.free.push(slot);
    }
}

/// The runner of one rank.
#[derive(Debug)]
pub struct Runner<'m, 'w, 'c> {
    model: &'m TextModel<'w, 'c>,
    rt: &'m Runtime,
    comm: &'m TpCommunicator,
    /// This rank's DCP group, with decode context parallelism.
    dcp: Option<&'m GroupCommunicator>,
    kv: KvCache,
    /// The block pools [`Runner::generate`] allocates from.
    pools: BlockPools,
    sampler: Sampler,
    config: RunnerConfig,
    requests: HashMap<String, RequestState>,
    slots: Slots,
    images: Images<'m, 'w>,
    /// The per-slot state of mode `align`.
    align: Option<AlignStates>,
    accepted: AcceptedTokens,
    /// The prompt positions of each slot, also those of requests before.
    positions: Vec<SlotPositions>,
}

/// The prompt logprobs of the memory profile's requests: the server's
/// `max_logprobs` (`ModelConfig.max_logprobs`, 20).
pub const PROFILE_PROMPT_LOGPROBS: i64 = 20;

/// The token counts of the memory profile's requests (`_dummy_run` with
/// `is_profile`, `InputBatch.make_dummy`): the step's budget spread over
/// `max_num_seqs` requests, one more token each for the last of them that
/// the remainder covers. In align mode no request's chunk passes a Mamba
/// block, as the scheduler splits it there
/// (`need_mamba_block_aligned_split`).
pub fn profile_request_lens(config: &RunnerConfig, layout: &KvLayout) -> Result<Vec<i64>> {
    let budget = config.max_num_batched_tokens;
    let max_num_reqs = i64::try_from(config.sampler.max_num_reqs)
        .map_err(|_| Error::new("max_num_reqs too large"))?;
    let num_reqs = budget.min(max_num_reqs);
    if num_reqs <= 0 {
        return Err(Error::new(format!(
            "a profile run of {budget} tokens over {max_num_reqs} requests"
        )));
    }
    let mut lens = vec![budget / num_reqs; num_reqs as usize];
    let extra = (budget % num_reqs) as usize;
    let first_extra = lens.len() - extra;
    for len in &mut lens[first_extra..] {
        *len += 1;
    }
    if config.mamba_align {
        let block = layout.block_size * layout.dcp_size;
        for len in &mut lens {
            *len = (*len).min(block);
        }
    }
    Ok(lens)
}

/// The blocks of the memory profile's pool: those of its requests and the
/// null block.
pub fn profile_run_blocks(config: &RunnerConfig, layout: &KvLayout) -> Result<usize> {
    Ok(profile_request_lens(config, layout)?
        .iter()
        .map(|&len| layout.run_blocks(len))
        .sum::<usize>()
        + 1)
}

/// The tokens a step schedules: the rest of the prompt up to the budget,
/// then one.
fn schedule(prompt_len: i64, num_computed_tokens: i64, budget: i64) -> i64 {
    if num_computed_tokens < prompt_len {
        (prompt_len - num_computed_tokens).min(budget)
    } else {
        1
    }
}

/// `sort_batch_req_ids`: the requests with drafts first, then those of
/// `decode_query_len` tokens, then by their tokens; ties keep the
/// scheduler's order (Python's sort is stable).
fn batch_order(mut batch: Vec<BatchRequest>, decode_query_len: i64) -> Vec<BatchRequest> {
    batch.sort_by_key(|r| {
        (
            r.drafts.is_empty(),
            r.query_len != decode_query_len,
            r.query_len,
        )
    });
    batch
}

/// The finish reason the API reports for the status an engine stop sets.
fn finish_reason(status: RequestStatus) -> Result<FinishReason> {
    match status {
        RequestStatus::FinishedStopped => Ok(FinishReason::Stop),
        RequestStatus::FinishedLengthCapped => Ok(FinishReason::Length),
        RequestStatus::FinishedRepetition => Ok(FinishReason::Repetition),
        other => Err(Error::new(format!("a stop check that set {other:?}"))),
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The logprob columns of every row, read back once.
struct ServedRows {
    token_ids: Vec<i64>,
    logprobs: Vec<f32>,
    columns: usize,
}

impl ServedRows {
    fn new(scores: &Logprobs) -> Result<Self> {
        let columns = *scores
            .token_ids
            .sizes()?
            .last()
            .ok_or_else(|| Error::new("logprobs without columns"))?;
        Ok(Self {
            token_ids: scores.token_ids.to_vec::<i64>()?,
            logprobs: scores.logprobs.to_vec::<f32>()?,
            columns: usize::try_from(columns).map_err(|_| Error::new("negative columns"))?,
        })
    }

    /// The served top logprobs of row `row`.
    fn row(&self, row: usize, num_logprobs: i64) -> Result<Vec<(i64, f64)>> {
        let range = row * self.columns..(row + 1) * self.columns;
        match (self.token_ids.get(range.clone()), self.logprobs.get(range)) {
            (Some(ids), Some(logprobs)) => Ok(served_entries(ids, logprobs, num_logprobs)),
            _ => Err(Error::new(format!("no logprobs for row {row}"))),
        }
    }
}

impl<'m, 'w, 'c> Runner<'m, 'w, 'c> {
    /// A runner on `kv`; without `vision` it takes no images.
    pub fn new(
        model: &'m TextModel<'w, 'c>,
        vision: Option<&'m VisionTower<'w>>,
        rt: &'m Runtime,
        comm: &'m TpCommunicator,
        dcp: Option<&'m GroupCommunicator>,
        kv: KvCache,
        config: RunnerConfig,
    ) -> Result<Self> {
        if config.max_num_batched_tokens <= 0 || config.max_model_len <= 0 {
            return Err(Error::new(format!("invalid runner config {config:?}")));
        }
        // The DCP group must be the one the layout splits the KV for.
        let layout = kv.layout();
        let wanted = (layout.dcp_size > 1).then(|| {
            (
                usize::try_from(layout.dcp_size).ok(),
                usize::try_from(layout.dcp_rank).ok(),
            )
        });
        let group = dcp.map(|g| (Some(g.world_size()), Some(g.rank())));
        if group != wanted {
            return Err(Error::new(format!(
                "a KV layout of DCP rank {} of {} with DCP group {group:?}",
                layout.dcp_rank, layout.dcp_size
            )));
        }
        if layout.mamba_align != config.mamba_align {
            return Err(Error::new(format!(
                "a KV layout with mode align {} for a runner with {}",
                layout.mamba_align, config.mamba_align
            )));
        }
        if config.sampler.max_num_reqs == 0
            || i64::try_from(config.sampler.max_model_len).ok() != Some(config.max_model_len)
        {
            return Err(Error::new(format!(
                "the runner needs a sampler with slots and max_model_len {}, not {:?}",
                config.max_model_len, config.sampler
            )));
        }
        let num_spec = layout.spec.map_or(0, |spec| spec.num_tokens);
        if i64::try_from(config.sampler.num_spec_tokens).ok() != Some(num_spec) {
            return Err(Error::new(format!(
                "a KV layout for {num_spec} drafts for a sampler with {}",
                config.sampler.num_spec_tokens
            )));
        }
        // compile_or_warm_up_model: the sampler's warm-up runs the model on
        // min(max_num_seqs, max_num_batched_tokens) tokens before the first
        // request; with DCP its correction kernels keep that run's variant.
        if let Some(group) = dcp {
            let max_num_seqs = i64::try_from(config.sampler.max_num_reqs)
                .map_err(|_| Error::new("max_num_reqs too large"))?;
            let warm_up = max_num_seqs.min(config.max_num_batched_tokens);
            model.prime_dcp_contexts(rt, group, warm_up)?;
        }
        let align = config
            .mamba_align
            .then(|| {
                AlignStates::new(
                    &kv,
                    config.max_model_len,
                    config.sampler.max_num_reqs,
                    rt.device(),
                )
            })
            .transpose()?;
        Ok(Self {
            align,
            accepted: AcceptedTokens::new(config.sampler.max_num_reqs, rt.device())?,
            positions: vec![SlotPositions::default(); config.sampler.max_num_reqs],
            pools: kv.block_pools()?,
            sampler: Sampler::new(&config.sampler, rt.device())?,
            slots: Slots::new(config.sampler.max_num_reqs),
            requests: HashMap::new(),
            images: Images::new(vision),
            model,
            rt,
            comm,
            dcp,
            kv,
            config,
        })
    }

    /// The rank's kernels (for observers and replays).
    pub fn runtime(&self) -> &'m Runtime {
        self.rt
    }

    /// The rank's KV cache (for tests that plan the blocks themselves).
    pub fn kv_cache(&self) -> &KvCache {
        &self.kv
    }

    /// `num_speculative_tokens`: the most drafts of a request in a step.
    fn num_spec_tokens(&self) -> i64 {
        self.kv.layout().spec.map_or(0, |spec| spec.num_tokens)
    }

    /// Each slot's accepted tokens and, in mode `align`, state column, read
    /// back (for tests).
    pub fn state_counters(&self) -> Result<(Vec<i32>, Option<Vec<i32>>)> {
        let columns = (self.align.as_ref())
            .map(AlignStates::state_columns)
            .transpose()?;
        Ok((self.accepted.to_vec()?, columns))
    }

    /// The sampler, for tests that set its random state.
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    /// The slot of a running request.
    pub fn slot_of(&self, id: &str) -> Option<usize> {
        self.requests.get(id).map(|r| r.slot)
    }

    /// A running request's blocks per KV-cache group, in the order of its
    /// block tables (for tests).
    pub fn blocks_of(&self, id: &str) -> Option<&[Vec<i32>]> {
        self.requests.get(id).map(|r| r.blocks.as_slice())
    }

    /// The tokens a running request has computed.
    pub fn num_computed_tokens(&self, id: &str) -> Option<i64> {
        self.requests.get(id).map(|r| r.num_computed_tokens)
    }

    /// How many images the runner keeps the embeddings of.
    pub fn num_embedded_images(&self) -> usize {
        self.images.len()
    }

    fn state(&self, id: &str) -> Result<&RequestState> {
        self.requests
            .get(id)
            .ok_or_else(|| Error::new(format!("request {id} is not running")))
    }

    /// Runs one step of the scheduler's plan, without drafts. Returns a row
    /// per scheduled request in batch order, none when the plan schedules no
    /// tokens.
    pub fn step(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        if !plan.num_draft_tokens.is_empty() {
            return Err(Error::new(
                "a step with drafts, which the runner cannot sample",
            ));
        }
        let batch = self.start(plan, &[])?;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let output = self.forward(&batch)?;
        self.sample(&batch, &output.hidden_states)
    }

    /// Runs one step of the scheduler's plan with the drafts and the
    /// sampled tokens of `given`, one entry per scheduled request in any
    /// order: the teacher forcing of a recorded run with speculative
    /// decoding. The logits of every request's last token before its drafts
    /// and of the drafts are computed as for sampling (an observer sees
    /// them), and each request goes on with the given tokens. Returns the
    /// model's output.
    pub fn verify_given(
        &mut self,
        plan: &StepPlan,
        given: &[GivenDrafts],
    ) -> Result<Option<ModelOutput>> {
        let batch = self.start(plan, given)?;
        if batch.is_empty() {
            return Ok(None);
        }
        let output = self.forward(&batch)?;
        // With drafts in the step a row per draft and one before them, else
        // one per request: logits_indices of prepare_inputs.
        let mut rows = Vec::new();
        let mut end = 0i64;
        for r in &batch {
            end += r.query_len;
            rows.extend(end - 1 - r.num_drafts()..end);
        }
        let rows = Tensor::from_slice(&rows, &[rows.len() as i64], self.rt.device())?;
        self.model
            .compute_logits(self.rt, self.comm, &output.hidden_states, &rows)?;
        let sampled = batch
            .iter()
            .map(|r| {
                let tokens = given
                    .iter()
                    .find(|g| g.id == r.id)
                    .map_or(&[][..], |g| &g.sampled);
                let state = self.state(&r.id)?;
                let first = state.num_computed_tokens + r.query_len - r.num_drafts();
                let complete = first >= state.prefill_len;
                if tokens.is_empty() == complete || tokens.len() as i64 > r.num_drafts() + 1 {
                    return Err(Error::new(format!(
                        "request {}: {} sampled tokens for {} drafts after {first} tokens",
                        r.id,
                        tokens.len(),
                        r.num_drafts()
                    )));
                }
                Ok(tokens.to_vec())
            })
            .collect::<Result<Vec<_>>>()?;
        self.finish_step(&batch, &sampled)?;
        Ok(Some(output))
    }

    /// The part of a step before its forward: the finished, new and running
    /// requests of the plan, their blocks and images. Returns the scheduled
    /// requests in batch order, with their drafts from `given`.
    fn start(&mut self, plan: &StepPlan, given: &[GivenDrafts]) -> Result<Vec<BatchRequest>> {
        let batch = self.batch(plan, given)?;
        // finish_requests: the finished and the preempted requests, sorted
        // so that every rank frees the slots in the same order.
        let mut finished: Vec<&str> = plan
            .finished
            .iter()
            .chain(&plan.preempted)
            .map(String::as_str)
            .collect();
        finished.sort_unstable();
        finished.dedup();
        for id in finished {
            self.finish_request(id);
        }
        self.images.free(&plan.free_images);
        let kinds = self.kv.group_kinds();
        let mut to_zero = vec![Vec::new(); kinds.len()];
        for new in &plan.new {
            self.add_request(new, &kinds, &mut to_zero)?;
        }
        for cached in &plan.cached {
            self.update_request(cached, &kinds, &mut to_zero)?;
        }
        self.sampler.apply_staged_writes(self.rt)?;
        if batch.is_empty() {
            return Ok(batch);
        }
        // The new attention pages are zeroed before the forward: those the
        // scheduler lists, else those the runner counted.
        match &plan.zero_block_ids {
            Some(ids) if !ids.is_empty() => self.kv.zero_listed_blocks(self.rt, ids)?,
            Some(_) => {}
            None if to_zero.iter().any(|ids| !ids.is_empty()) => {
                self.kv.zero_blocks(self.rt, &to_zero)?;
            }
            None => {}
        }
        self.images.encode(self.rt, self.comm, &plan.encode)?;
        Ok(batch)
    }

    /// The plan's scheduled requests in batch order.
    fn batch(&self, plan: &StepPlan, given: &[GivenDrafts]) -> Result<Vec<BatchRequest>> {
        let num_spec = self.num_spec_tokens();
        let mut left = plan.num_draft_tokens.len();
        let mut batch = Vec::with_capacity(plan.num_scheduled_tokens.len());
        for (id, query_len) in &plan.num_scheduled_tokens {
            let planned = plan.num_draft_tokens.iter().find(|(d, _)| d == id);
            left -= usize::from(planned.is_some());
            let planned = planned.map_or(0, |&(_, n)| n);
            let drafts = given
                .iter()
                .find(|g| g.id == *id)
                .map_or_else(Vec::new, |g| g.drafts.clone());
            if drafts.len() as i64 != planned || planned > num_spec || planned >= *query_len {
                return Err(Error::new(format!(
                    "request {id}: {} drafts for {planned} planned among {query_len} tokens, \
                     at most {num_spec}",
                    drafts.len()
                )));
            }
            batch.push(BatchRequest {
                id: id.clone(),
                query_len: *query_len,
                drafts,
            });
        }
        if left != 0 {
            return Err(Error::new("drafts of a request the step does not schedule"));
        }
        Ok(batch_order(batch, 1 + num_spec))
    }

    /// `_remove_request`: drops the request's state, and its slot goes to
    /// the end of the free list; an unknown request is ignored, as in the
    /// reference.
    fn finish_request(&mut self, id: &str) {
        if let Some(state) = self.requests.remove(id) {
            self.slots.give_back(state.slot);
        }
    }

    /// `add_requests` for one request; its paged groups' blocks join
    /// `to_zero`.
    fn add_request(
        &mut self,
        new: &NewRequest,
        kinds: &[GroupKind],
        to_zero: &mut [Vec<i32>],
    ) -> Result<()> {
        let id = &new.id;
        let prompt_len = new.prompt_len;
        let prefill_len = new.prefill_token_ids.len() as i64;
        if prompt_len <= 0 || prompt_len > prefill_len {
            return Err(Error::new(format!(
                "request {id}: a prompt of {prompt_len} of {prefill_len} prefill tokens"
            )));
        }
        if prefill_len >= self.config.max_model_len {
            return Err(Error::new(format!(
                "request {id}: {prefill_len} prefill tokens leave no room in {}",
                self.config.max_model_len
            )));
        }
        if new.forced_output.is_some() && new.params.logprob_token_ids.is_some() {
            return Err(Error::new(format!(
                "request {id}: forced tokens with logprob_token_ids"
            )));
        }
        let (images, positions) = self
            .images
            .of_request(&new.images, prompt_len)
            .map_err(|e| Error::new(format!("request {id}: {e}")))?;
        let block_size = self.kv.layout().block_size;
        let hit = new.num_computed_tokens;
        let whole_blocks = hit % block_size == 0;
        if hit < 0 || hit >= prefill_len || (hit > 0 && (self.align.is_none() || !whole_blocks)) {
            return Err(Error::new(format!(
                "request {id}: {hit} tokens from the prefix cache of {prefill_len} to prefill; \
                 hits are whole blocks of {block_size} in mode align, short of the end"
            )));
        }
        if new.block_ids.len() != kinds.len() {
            return Err(Error::new(format!(
                "request {id}: blocks of {} groups for {}",
                new.block_ids.len(),
                kinds.len()
            )));
        }
        self.pools
            .check_ids(&new.block_ids)
            .map_err(|e| Error::new(format!("request {id}: {e}")))?;
        if self.requests.contains_key(id) {
            return Err(Error::new(format!("request {id} is already running")));
        }
        let slot = self.slots.take().ok_or_else(|| {
            Error::new(format!(
                "request {id}: all {} slots are taken",
                self.config.sampler.max_num_reqs
            ))
        })?;
        if let Err(e) = self.sampler.add_request(
            slot,
            &new.params,
            prompt_len as usize,
            &new.prefill_token_ids,
        ) {
            self.slots.give_back(slot);
            return Err(e);
        }
        // The blocks of the hit are cached pages: only the new ones are
        // zeroed (the manager's take_new_block_ids).
        for ((kind, ids), zero) in kinds.iter().zip(&new.block_ids).zip(to_zero.iter_mut()) {
            if let GroupKind::Paged { block_size } = kind {
                let cached = usize::try_from(hit / block_size).unwrap_or(0);
                zero.extend(ids.iter().skip(cached));
            }
        }
        let mut seeded = self.accepted.reset(slot);
        if let Some(align) = &self.align {
            seeded = seeded
                .and_then(|()| align.add_request(slot, hit))
                .and_then(|()| align.write_tables(slot, &new.block_ids));
        }
        if let Err(e) = seeded {
            self.slots.give_back(slot);
            return Err(e);
        }
        self.positions[slot].write(prefill_len, positions);
        self.requests.insert(
            id.clone(),
            RequestState {
                slot,
                prompt_len,
                prefill_len,
                tokens: new.prefill_token_ids.clone(),
                num_computed_tokens: hit,
                planned_computed_tokens: hit,
                blocks: new.block_ids.clone(),
                images,
                num_logprobs: new.params.num_logprobs(),
                num_prompt_logprobs: new.params.prompt_logprobs,
                prompt_logprobs: PromptLogprobs::default(),
                forced_output: new.forced_output.clone(),
                record: new.record,
            },
        );
        Ok(())
    }

    /// `update_requests` for one running request: its new blocks; those of
    /// paged groups join `to_zero`.
    fn update_request(
        &mut self,
        cached: &CachedRequest,
        kinds: &[GroupKind],
        to_zero: &mut [Vec<i32>],
    ) -> Result<()> {
        let id = &cached.id;
        let num_spec = self.num_spec_tokens();
        let state = self
            .requests
            .get_mut(id)
            .ok_or_else(|| Error::new(format!("request {id} is not running")))?;
        let ahead = cached.num_computed_tokens - state.num_computed_tokens;
        if !(0..=num_spec).contains(&ahead) {
            return Err(Error::new(format!(
                "request {id}: the scheduler counts {} computed tokens, the runner {}",
                cached.num_computed_tokens, state.num_computed_tokens
            )));
        }
        state.planned_computed_tokens = cached.num_computed_tokens;
        if let Some(new_ids) = &cached.new_block_ids {
            if new_ids.len() != kinds.len() {
                return Err(Error::new(format!(
                    "request {id}: new blocks of {} groups for {}",
                    new_ids.len(),
                    kinds.len()
                )));
            }
            self.pools
                .check_ids(new_ids)
                .map_err(|e| Error::new(format!("request {id}: {e}")))?;
            for (((kind, ids), have), zero) in kinds
                .iter()
                .zip(new_ids)
                .zip(&mut state.blocks)
                .zip(to_zero.iter_mut())
            {
                have.extend(ids);
                if matches!(kind, GroupKind::Paged { .. }) {
                    zero.extend(ids);
                }
            }
            if let Some(align) = &self.align {
                align.write_tables(state.slot, &state.blocks)?;
            }
        }
        Ok(())
    }

    /// `profile_run` of the memory profile: the vision tower embeds `images`
    /// (a grid of patches each, `profile_encoder_cache`), and while their
    /// embeddings are there, one step runs the requests of
    /// [`profile_request_lens`] (token 0, nothing computed before, the
    /// sampler's default parameters), each sampling a token
    /// (`_dummy_sampler_run`); then comes the step that finishes them.
    ///
    /// Unlike the reference's run, the requests also ask for prompt
    /// logprobs ([`PROFILE_PROMPT_LOGPROBS`]): they take logits of every
    /// token of the step in chunks of 1 024 rows (`PromptLogprobsWorker`),
    /// more than the forward's own peak, and a step with them must fit the
    /// pool the profile leaves.
    pub fn profile_run(&mut self, images: &[[usize; 3]]) -> Result<()> {
        let lens = profile_request_lens(&self.config, self.kv.layout())?;
        let kinds = self.kv.group_kinds();
        let mut held = Vec::with_capacity(lens.len());
        let encode: Vec<EncodeImage> = images
            .iter()
            .enumerate()
            .map(|(i, &grid)| {
                Ok(EncodeImage {
                    identifier: format!("profile-run-{i}").into(),
                    patches: Arc::new(self.images.blank(grid)?),
                })
            })
            .collect::<Result<_>>()?;
        let free_images = encode.iter().map(|e| e.identifier.clone()).collect();
        let mut plan = StepPlan {
            encode,
            ..StepPlan::default()
        };
        let mut taken = Ok(());
        for (i, &len) in lens.iter().enumerate() {
            let id = format!("profile-run-{i}");
            let mut blocks = RequestBlocks::new(&kinds);
            if let Err(e) = blocks.grow(&mut self.pools, len) {
                taken = Err(e);
                held.push(blocks);
                break;
            }
            let block_ids = (0..kinds.len()).map(|g| blocks.group(g).to_vec()).collect();
            held.push(blocks);
            let mut params = SamplingParams::default();
            params.prompt_logprobs = Some(PROFILE_PROMPT_LOGPROBS);
            plan.new.push(NewRequest {
                id: id.clone(),
                prefill_token_ids: vec![0; len as usize],
                prompt_len: len,
                images: Vec::new(),
                params,
                block_ids,
                num_computed_tokens: 0,
                forced_output: None,
                record: false,
            });
            plan.num_scheduled_tokens.push((id, len));
        }
        let ran = taken.and_then(|()| self.step(&plan).map(drop));
        let finished = plan.new.iter().map(|r| r.id.clone()).collect();
        let done = self.step(&StepPlan {
            finished,
            free_images,
            ..StepPlan::default()
        });
        for mut blocks in held {
            blocks.free(&mut self.pools);
        }
        ran?;
        done.map(drop)
    }

    /// Generates until the engine's stop checks end the request; its slot
    /// and blocks are free again afterwards.
    pub fn generate(&mut self, request: &GenerateRequest<'_>) -> Result<Generation> {
        let start = Instant::now();
        if self.requests.contains_key(GENERATE_ID) {
            return Err(Error::new("a generation is already running"));
        }
        let mut blocks = RequestBlocks::new(&self.kv.group_kinds());
        let result = self.generate_steps(request, &mut blocks);
        self.finish_request(GENERATE_ID);
        blocks.free(&mut self.pools);
        let mut generation = result?;
        generation.wall_s = start.elapsed().as_secs_f64();
        Ok(generation)
    }

    /// The steps of [`Runner::generate`]; `wall_s` is left to the caller.
    fn generate_steps(
        &mut self,
        request: &GenerateRequest<'_>,
        blocks: &mut RequestBlocks,
    ) -> Result<Generation> {
        let params = request.params;
        let prompt_len = request.prompt_token_ids.len() as i64;
        let max_model_len = usize::try_from(self.config.max_model_len)
            .map_err(|_| Error::new("negative max_model_len"))?;
        // The engine core's view of the request, for its stop check.
        let prompt = request
            .prompt_token_ids
            .iter()
            .map(|&t| u32::try_from(t).map_err(|_| Error::new(format!("token id {t}"))))
            .collect::<Result<Vec<_>>>()?;
        let stop = stop_params(params, prompt.len(), max_model_len)?;
        let mut core = Request::new(GENERATE_ID, prompt, stop, None, None, None);
        let num_groups = self.kv.group_roles().len();
        let mut outputs = Vec::new();
        let mut top_logprobs = Vec::new();
        let mut steps = Vec::new();
        let mut num_computed = 0i64;
        loop {
            let query_len = schedule(prompt_len, num_computed, self.config.max_num_batched_tokens);
            let seq_len = num_computed + query_len;
            // The scheduler: blocks for the step's tokens.
            let held: Vec<usize> = (0..num_groups).map(|g| blocks.group(g).len()).collect();
            blocks.grow(&mut self.pools, seq_len)?;
            let added: Vec<Vec<i32>> = held
                .iter()
                .enumerate()
                .map(|(g, &n)| blocks.group(g)[n..].to_vec())
                .collect();
            let mut plan = StepPlan {
                num_scheduled_tokens: vec![(GENERATE_ID.to_string(), query_len)],
                ..StepPlan::default()
            };
            if num_computed == 0 {
                plan.new.push(NewRequest {
                    id: GENERATE_ID.to_string(),
                    prefill_token_ids: request.prompt_token_ids.to_vec(),
                    prompt_len,
                    images: Vec::new(),
                    params: params.clone(),
                    block_ids: added,
                    num_computed_tokens: 0,
                    forced_output: request.forced_output.map(<[i64]>::to_vec),
                    record: request.record,
                });
            } else {
                let any_added = added.iter().any(|ids| !ids.is_empty());
                plan.cached.push(CachedRequest {
                    id: GENERATE_ID.to_string(),
                    num_computed_tokens: num_computed,
                    new_block_ids: any_added.then_some(added),
                });
            }
            let row = self
                .step(&plan)?
                .into_iter()
                .next()
                .ok_or_else(|| Error::new("the step sampled no row"))?;
            num_computed = seq_len;
            let Some(token) = row.token else {
                continue;
            };
            if let Some(forced) = request.forced_output {
                if outputs.len() >= forced.len() {
                    return Err(Error::new(format!(
                        "the forced output ends after {} tokens, the request goes on",
                        forced.len()
                    )));
                }
            }
            outputs.push(token);
            top_logprobs.extend(row.top_logprobs);
            steps.extend(row.record);
            let core_token =
                u32::try_from(token).map_err(|_| Error::new(format!("token id {token}")))?;
            core.append_output_token_ids(&[core_token]);
            if let Some((status, _)) = check_stop(&core, max_model_len) {
                return Ok(Generation {
                    output_token_ids: outputs,
                    finish_reason: finish_reason(status)?,
                    top_logprobs,
                    wall_s: 0.0,
                    steps,
                });
            }
        }
    }

    /// One step's forward over `batch`, the requests in batch order.
    fn forward(&self, batch: &[BatchRequest]) -> Result<ModelOutput> {
        let device = self.rt.device();
        let max_reqs = self.config.sampler.max_num_reqs;
        if batch.len() > max_reqs {
            return Err(Error::new(format!(
                "{} requests in a step of at most {max_reqs}",
                batch.len()
            )));
        }
        let align = self.align.as_ref();
        let mut requests = Vec::with_capacity(batch.len());
        for r in batch {
            let (id, query_len) = (&r.id, r.query_len);
            let state = self.state(id)?;
            let seq_len = state.num_computed_tokens + query_len;
            if query_len <= r.num_drafts() || seq_len - r.num_drafts() > state.tokens.len() as i64 {
                return Err(Error::new(format!(
                    "request {id}: {query_len} tokens with {} drafts after {} computed of {}",
                    r.num_drafts(),
                    state.num_computed_tokens,
                    state.tokens.len()
                )));
            }
            if seq_len > self.config.max_model_len {
                return Err(Error::new(format!(
                    "request {id}: {seq_len} tokens past max_model_len {}",
                    self.config.max_model_len
                )));
            }
            requests.push((state, query_len, r.drafts.as_slice()));
        }

        // The input ids, then the n-gram embedding's query_start_loc and
        // context, which keep max_num_seqs rows: the unused entries of
        // query_start_loc hold the step's tokens, unused context rows eos.
        let context_len = self.config.ngram_context_len;
        let eos = self.config.ngram_eos_token_id;
        let eos_i32 = i32::try_from(eos).map_err(|_| Error::new(format!("eos token id {eos}")))?;
        let mut ids = Vec::new();
        let mut query_start_loc = vec![0i32];
        let mut context = Vec::with_capacity(max_reqs * context_len);
        let mut positions = StepPositions::default();
        let mut images = Vec::new();
        for &(state, query_len, drafts) in &requests {
            let first = usize::try_from(state.num_computed_tokens)
                .map_err(|_| Error::new("negative position"))?;
            let len = usize::try_from(query_len).map_err(|_| Error::new("negative query"))?;
            let computed = state.num_computed_tokens;
            let of_request = &state.images;
            self.positions[state.slot].extend(computed, query_len, &mut positions);
            self.images.gather(
                of_request,
                computed,
                query_len,
                ids.len() as i64,
                &mut images,
            )?;
            for &t in state.tokens[first..first + len - drafts.len()]
                .iter()
                .chain(drafts)
            {
                ids.push(i32::try_from(t).map_err(|_| Error::new(format!("token id {t}")))?);
            }
            let end = i32::try_from(ids.len())
                .map_err(|_| Error::new("step of more than 2^31 tokens"))?;
            query_start_loc.push(end);
            context.extend(ngram_context(&state.tokens, first, context_len, eos)?);
        }
        let num_tokens = ids.len() as i64;
        let max_reqs_i64 = max_reqs as i64;
        let total = *query_start_loc.last().unwrap_or(&0);
        query_start_loc.resize(max_reqs + 1, total);
        context.resize(max_reqs * context_len, eos_i32);
        let input_ids = Tensor::from_slice(&ids, &[num_tokens], device)?;
        let query_start_loc = Tensor::from_slice(&query_start_loc, &[max_reqs_i64 + 1], device)?;
        let ngram = Tensor::from_slice(&context, &[max_reqs_i64, context_len as i64], device)?;
        let positions = positions.to_tensor(self.config.max_num_batched_tokens, device)?;

        // preprocess_state: the states that change block move before the
        // forward, and their accepted tokens become 1.
        let slots: Vec<usize> = requests.iter().map(|(state, ..)| state.slot).collect();
        let idx_mapping = idx_mapping(&slots, device)?;
        if let Some(align) = align {
            let computed: Vec<i64> = requests
                .iter()
                .map(|(state, ..)| state.num_computed_tokens)
                .collect();
            align.preprocess(
                self.rt,
                &self.accepted,
                &slots,
                &computed,
                &idx_mapping,
                &query_start_loc,
            )?;
        }

        let roles = self.kv.group_roles();
        // align: the state indices of every GDN and PLE group in one
        // buffer, in group order, a row per slot and a column per token a
        // step may verify; the layers read views of it.
        let num_spec = self.num_spec_tokens();
        let state_slots =
            usize::try_from(1 + num_spec).map_err(|_| Error::new("negative drafts"))?;
        let state_groups: Vec<usize> = (0..roles.len())
            .filter(|&g| matches!(roles[g], GroupRole::Gdn | GroupRole::Ple))
            .collect();
        // num_decode_draft_tokens >= 0
        let verifies: Vec<bool> = requests
            .iter()
            .map(|&(state, query_len, drafts)| {
                num_spec > 0
                    && query_len <= 1 + num_spec
                    && !state.is_prefilling(query_len, drafts.len() as i64)
            })
            .collect();
        let slots_of = |g: usize| -> Result<Vec<i32>> {
            let mut rows = Vec::with_capacity(requests.len() * state_slots);
            for (&(state, query_len, _), &verifies) in requests.iter().zip(&verifies) {
                let used = if verifies { query_len as usize } else { 1 };
                rows.extend(state.step_state_slots(
                    g,
                    state.num_computed_tokens + query_len,
                    align,
                    state_slots,
                    used,
                )?);
            }
            Ok(rows)
        };
        let aligned = match align {
            None => None,
            Some(_) => {
                let group = max_reqs * state_slots;
                let mut values = vec![PAD_SLOT_ID; state_groups.len() * group];
                for (k, &g) in state_groups.iter().enumerate() {
                    let rows = slots_of(g)?;
                    values[k * group..k * group + rows.len()].copy_from_slice(&rows);
                }
                let sizes = [
                    state_groups.len() as i64,
                    max_reqs as i64,
                    state_slots as i64,
                ];
                Some(Tensor::from_slice(&values, &sizes, device)?)
            }
        };
        // int32 [requests, 1 + num_spec] of state group g
        let state_rows = |g: usize| -> Result<Tensor> {
            let n = requests.len() as i64;
            match &aligned {
                None => Tensor::from_slice(&slots_of(g)?, &[n, state_slots as i64], device),
                Some(buffer) => {
                    let k = state_groups
                        .iter()
                        .position(|&s| s == g)
                        .ok_or_else(|| Error::new("a state group without state indices"))?;
                    ops::slice(&ops::select(buffer, 0, k as i64)?, 0, None, Some(n))
                }
            }
        };
        let num_accepted = match num_spec {
            0 => None,
            _ => Some(self.accepted.of_batch(&idx_mapping)?),
        };
        let ring_group = roles.iter().position(|r| *r == GroupRole::QsaRing);
        let mut gdn = Vec::new();
        let mut ple = None;
        let mut qsa = None;
        for (g, role) in roles.iter().enumerate() {
            match role {
                GroupRole::Gdn => {
                    let gdn_requests = requests
                        .iter()
                        .map(|&(state, query_len, drafts)| {
                            let seq_len = state.num_computed_tokens + query_len;
                            Ok(GdnRequest {
                                query_len,
                                num_computed_tokens: state.num_computed_tokens,
                                is_prefilling: state.is_prefilling(query_len, drafts.len() as i64),
                                state_index: state.step_state_block(g, seq_len, align)?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    gdn.push(match (&num_accepted, &aligned) {
                        (Some(num_accepted), _) => {
                            let step = DraftStep {
                                state_slots: &state_rows(g)?,
                                num_accepted,
                                verifies: &verifies,
                            };
                            GdnMetadata::with_drafts(&gdn_requests, &step, device)?
                        }
                        (None, None) => GdnMetadata::new(&gdn_requests, device)?,
                        (None, Some(_)) => {
                            let view = ops::select(&state_rows(g)?, 1, 0)?;
                            GdnMetadata::with_state_indices(&gdn_requests, view, device)?
                        }
                    });
                }
                GroupRole::Ple => {
                    let ple_requests = requests
                        .iter()
                        .map(|&(state, query_len, _)| {
                            let seq_len = state.num_computed_tokens + query_len;
                            Ok(PleRequest {
                                query_len,
                                num_computed_tokens: state.num_computed_tokens,
                                state_index: state.step_state_block(g, seq_len, align)?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    ple = Some(match &num_accepted {
                        Some(num_accepted) => {
                            let step = DraftStep {
                                state_slots: &state_rows(g)?,
                                num_accepted,
                                verifies: &verifies,
                            };
                            PleMetadata::with_drafts(&ple_requests, &step, device)?
                        }
                        None => PleMetadata::new(&ple_requests, device)?,
                    });
                }
                // The draft model's K/V, which the target does not read.
                GroupRole::QsaRing | GroupRole::Draft => {}
                GroupRole::QsaMain => {
                    let ring_group = ring_group
                        .ok_or_else(|| Error::new("QSA layers without a raw-key ring"))?;
                    let qsa_requests = requests
                        .iter()
                        .map(|&(state, query_len, _)| {
                            Ok(QsaRequest {
                                query_len,
                                num_computed_tokens: state.num_computed_tokens,
                                blocks: &state.blocks[g],
                                ring_block: state.state_block(ring_group)?,
                            })
                        })
                        .collect::<Result<Vec<_>>>()?;
                    let layout = self.kv.qsa_layout()?;
                    let dims = self.kv.qsa_dims();
                    let pages = self.kv.qsa_compressed_pages()?;
                    let width = self.kv.layout().table_width;
                    qsa = Some(if num_spec == 0 {
                        QsaMetadata::new(&qsa_requests, layout, dims, &pages, width, device)?
                    } else {
                        let max_seq_len = requests
                            .iter()
                            .map(|(state, query_len, _)| state.planned_computed_tokens + query_len)
                            .max()
                            .unwrap_or(0);
                        let drafts = QsaDrafts {
                            num_spec_tokens: num_spec,
                            max_seq_len,
                        };
                        QsaMetadata::with_drafts(
                            &qsa_requests,
                            layout,
                            dims,
                            &pages,
                            width,
                            drafts,
                            device,
                        )?
                    });
                }
            }
        }
        let step = ModelStep {
            input_ids: &input_ids,
            query_start_loc: &query_start_loc,
            ngram_context: &ngram,
            positions: &positions,
            images: &images,
            gdn: &gdn,
            ple: ple.as_ref(),
            qsa: qsa.as_ref(),
            dcp: self.dcp,
        };
        self.model
            .forward(self.rt, self.comm, self.kv.layer_caches(), &step)
    }

    /// `sample_tokens`: the logits of each request's last scheduled token,
    /// one sampled row per request, then `_post_update`: the computed
    /// tokens advance, and a request whose prompt is complete appends its
    /// output token.
    fn sample(&mut self, batch: &[BatchRequest], hidden: &Tensor) -> Result<Vec<SampledRow>> {
        let device = self.rt.device();
        let rows = batch.len();
        let mut logits_indices = Vec::with_capacity(rows);
        let mut slots = Vec::with_capacity(rows);
        let mut positions = Vec::with_capacity(rows);
        let mut last_tokens = Vec::with_capacity(rows);
        let mut end = 0i64;
        for BatchRequest { id, query_len, .. } in batch {
            let state = self.state(id)?;
            end += query_len;
            logits_indices.push(end - 1);
            let last = state.num_computed_tokens + query_len - 1;
            slots.push(state.slot);
            positions.push(last);
            last_tokens.push(state.tokens[last as usize]);
        }
        let logits_indices = Tensor::from_slice(&logits_indices, &[rows as i64], device)?;
        let logits = self
            .model
            .compute_logits(self.rt, self.comm, hidden, &logits_indices)?;
        let step_rows = StepRows::new(slots, &positions, &last_tokens, device)?;
        let out = self.sampler.sample(self.rt, &logits, &step_rows)?;
        let own_tokens = out.sampled.to_vec::<i64>()?;
        if own_tokens.len() != rows {
            return Err(Error::new(format!(
                "the sampler returned {} tokens for {rows} rows",
                own_tokens.len()
            )));
        }
        let mut prompt_rows = self.prompt_logprobs(batch, hidden)?;

        // Each row's output token: the forced one while the request has
        // one, else the sampled one; none for an unfinished prompt.
        let mut tokens = Vec::with_capacity(rows);
        let mut wants = Vec::with_capacity(rows);
        for (BatchRequest { id, query_len, .. }, &own) in batch.iter().zip(&own_tokens) {
            let state = self.state(id)?;
            let complete = state.num_computed_tokens + query_len >= state.prefill_len;
            tokens.push(complete.then(|| {
                state
                    .forced_output
                    .as_ref()
                    .and_then(|forced| forced.get(state.num_outputs()).copied())
                    .unwrap_or(own)
            }));
            wants.push(state.num_logprobs);
        }
        // A forced token gets its own logprobs, as the reference's trace
        // replay overwrites the sampled tokens before computing them.
        let replaced: Vec<bool> = tokens
            .iter()
            .zip(&own_tokens)
            .map(|(token, own)| token.is_some_and(|t| t != *own))
            .collect();
        let replaced_wants: Vec<i64> = wants
            .iter()
            .zip(&replaced)
            .filter_map(|(n, r)| n.filter(|_| *r))
            .collect();
        let forced_scores = match replaced_wants.iter().max() {
            None => None,
            Some(&max) => {
                let n = if replaced_wants.contains(&-1) {
                    -1
                } else {
                    max
                };
                let values: Vec<i64> = tokens
                    .iter()
                    .zip(&own_tokens)
                    .map(|(token, own)| token.unwrap_or(*own))
                    .collect();
                let sampled = Tensor::from_slice(&values, &[rows as i64], device)?;
                Some(ServedRows::new(&compute_topk_scores(
                    self.rt, &logits, n, &sampled, None,
                )?)?)
            }
        };
        let sampled_scores = match &out.logprobs {
            Some(scores) => Some(ServedRows::new(scores)?),
            None => None,
        };

        let mut sampled_rows = Vec::with_capacity(rows);
        for (row, BatchRequest { id, .. }) in batch.iter().enumerate() {
            let state = self.state(id)?;
            let token = tokens[row];
            let own_token = own_tokens[row];
            let top_logprobs = match (token, wants[row]) {
                (Some(_), Some(n)) => {
                    let scores = if replaced[row] {
                        forced_scores.as_ref()
                    } else {
                        sampled_scores.as_ref()
                    };
                    let scores =
                        scores.ok_or_else(|| Error::new("the sampler returned no logprobs"))?;
                    Some(scores.row(row, n)?)
                }
                _ => None,
            };
            let record = match token.is_some() && state.record {
                false => None,
                true => {
                    let processed =
                        ops::contiguous(&ops::select(&out.processed_logits, 0, row as i64)?)?;
                    Some(StepRecord {
                        own_token,
                        fused: out.fused,
                        processed_sha256: sha256_hex(&processed.to_bytes()?),
                    })
                }
            };
            sampled_rows.push(SampledRow {
                id: id.clone(),
                token,
                own_token,
                top_logprobs,
                record,
                prompt_logprobs: prompt_rows[row].take(),
            });
        }
        let sampled: Vec<Vec<i64>> = tokens
            .into_iter()
            .map(|token| token.into_iter().collect())
            .collect();
        self.finish_step(batch, &sampled)?;
        Ok(sampled_rows)
    }

    /// `postprocess_sampled`: each request goes on with its sampled tokens,
    /// its accepted drafts and the token after them (none for a chunk that
    /// does not end its prompt). Its computed tokens advance by those of
    /// the step short of the rejected drafts. With speculative decoding the
    /// accepted tokens are kept for the next step, and a state at a block
    /// boundary among them for the prefix cache.
    fn finish_step(&mut self, batch: &[BatchRequest], sampled: &[Vec<i64>]) -> Result<()> {
        let mut slots = Vec::with_capacity(batch.len());
        let mut computed = Vec::with_capacity(batch.len());
        let mut num_sampled = Vec::with_capacity(batch.len());
        for (r, tokens) in batch.iter().zip(sampled) {
            let id = &r.id;
            let state = self
                .requests
                .get_mut(id)
                .ok_or_else(|| Error::new(format!("request {id} is not running")))?;
            let num_rejected = match tokens.len() as i64 {
                0 => 0,
                n => r.num_drafts() + 1 - n,
            };
            state.num_computed_tokens += r.query_len - num_rejected;
            for &token in tokens {
                self.sampler.commit(state.slot, token)?;
                state.tokens.push(token);
            }
            slots.push(state.slot);
            computed.push(state.num_computed_tokens);
            num_sampled
                .push(i32::try_from(tokens.len()).map_err(|_| Error::new("sampled tokens"))?);
        }
        if self.num_spec_tokens() == 0 {
            return Ok(());
        }
        let device = self.rt.device();
        let idx_mapping = idx_mapping(&slots, device)?;
        let num_sampled = Tensor::from_slice(&num_sampled, &[batch.len() as i64], device)?;
        self.accepted.store(self.rt, &idx_mapping, &num_sampled)?;
        match &self.align {
            None => Ok(()),
            Some(align) => {
                align.postprocess(self.rt, &self.accepted, &slots, &computed, &idx_mapping)
            }
        }
    }

    /// `compute_prompt_logprobs` (with `prompt_logprob_start` 0, which the
    /// API server cannot change): for the requests that want them, the
    /// logprobs of each prompt token after the first. As in the reference
    /// the logits of every token of the step are computed in chunks,
    /// ranked by the largest `prompt_logprobs` of the step, and each
    /// request keeps the first `prompt_logprobs + 1` columns. A request's
    /// rows accumulate over its prompt chunks and come back with the chunk
    /// that completes the prompt, without the prompt's last row (it
    /// predicts the first output token).
    fn prompt_logprobs(
        &mut self,
        batch: &[BatchRequest],
        hidden: &Tensor,
    ) -> Result<Vec<Option<PromptLogprobs>>> {
        let mut needs = Vec::with_capacity(batch.len());
        let mut wanted = Vec::new();
        for BatchRequest { id, .. } in batch {
            let state = self.state(id)?;
            let needed = state.needs_prompt_logprobs();
            if needed {
                wanted.extend(state.num_prompt_logprobs);
            }
            needs.push(needed);
        }
        let Some(&max) = wanted.iter().max() else {
            return Ok(vec![None; batch.len()]);
        };
        let max = if wanted.contains(&-1) { -1 } else { max };
        // get_prompt_logprobs_token_ids: each token's successor. The token
        // after a request's last one is not known yet; its row is never
        // returned, and a row's rank is the only result its target changes.
        let mut targets = Vec::new();
        for BatchRequest { id, query_len, .. } in batch {
            let state = self.state(id)?;
            let first = usize::try_from(state.num_computed_tokens + 1)
                .map_err(|_| Error::new("negative position"))?;
            let len = usize::try_from(*query_len).map_err(|_| Error::new("negative query"))?;
            targets.extend((first..first + len).map(|k| state.tokens.get(k).copied().unwrap_or(0)));
        }
        let num_tokens = targets.len() as i64;
        let device = self.rt.device();
        let targets = Tensor::from_slice(&targets, &[num_tokens], device)?;
        let hidden = ops::slice(hidden, 0, Some(0), Some(num_tokens))?;
        let (model, rt, comm) = (self.model, self.rt, self.comm);
        let (token_ids, logprobs, ranks) = compute_prompt_logprobs_with_chunking(
            rt,
            &targets,
            &hidden,
            &mut |rows| model.local_logits(rt, rows),
            &mut |local| model.gather_logits(comm, local),
            max,
        )?;
        let columns = usize::try_from(token_ids.sizes()?[1])
            .map_err(|_| Error::new("negative prompt logprob columns"))?;
        let token_ids = token_ids.to_vec::<i32>()?;
        let logprobs = logprobs.to_vec::<f32>()?;
        let ranks = ranks.to_vec::<i64>()?;
        let mut out = Vec::with_capacity(batch.len());
        let mut row_start = 0usize;
        for (BatchRequest { id, query_len, .. }, needed) in batch.iter().zip(needs) {
            let len = *query_len as usize;
            let rows = row_start..row_start + len;
            row_start += len;
            if !needed {
                out.push(None);
                continue;
            }
            let state = self
                .requests
                .get_mut(id)
                .ok_or_else(|| Error::new(format!("request {id} is not running")))?;
            let chunked = state.num_computed_tokens + query_len < state.prompt_len;
            let end = if chunked { rows.end } else { rows.end - 1 };
            let width = match state.num_prompt_logprobs {
                Some(n) if n >= 0 => (n as usize + 1).min(columns),
                _ => columns,
            };
            let acc = &mut state.prompt_logprobs;
            acc.width = width;
            for (r, &rank) in ranks.iter().enumerate().take(end).skip(rows.start) {
                let cells = r * columns..r * columns + width;
                acc.token_ids
                    .extend(token_ids[cells.clone()].iter().map(|&t| i64::from(t)));
                acc.logprobs.extend_from_slice(&logprobs[cells]);
                acc.ranks.push(rank);
            }
            out.push((!chunked && acc.num_rows() > 0).then(|| std::mem::take(acc)));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_are_chunked_by_the_budget() {
        // raw-repeat-9k: 4096, 4096, 1088, then decode.
        let mut nc = 0;
        let mut chunks = Vec::new();
        while nc < 9280 {
            let q = schedule(9280, nc, 4096);
            chunks.push(q);
            nc += q;
        }
        assert_eq!(chunks, [4096, 4096, 1088]);
        assert_eq!(schedule(9280, 9280, 4096), 1);
        // very-long-64k: the last two chunks.
        assert_eq!(schedule(64_029, 57_344, 4096), 4096);
        assert_eq!(schedule(64_029, 61_440, 4096), 2589);
    }

    #[test]
    fn decodes_lead_the_batch() {
        // Requests by name, tokens and drafts, put in batch order.
        let order = |requests: &[(&'static str, i64, usize)], decode_query_len: i64| {
            let batch = requests
                .iter()
                .map(|&(id, query_len, drafts)| BatchRequest {
                    id: id.to_string(),
                    query_len,
                    drafts: vec![0; drafts],
                })
                .collect();
            batch_order(batch, decode_query_len)
                .into_iter()
                .map(|r| r.id)
                .collect::<Vec<_>>()
                .concat()
        };
        // multi-short step 2: the scheduler's order is already the batch's.
        assert_eq!(order(&[("b", 1, 0), ("a", 28, 0), ("c", 35, 0)], 1), "bac");
        // A prompt before decodes goes behind them; ties keep their order.
        let mixed = [("x", 47, 0), ("y", 1, 0), ("z", 1, 0), ("w", 35, 0)];
        assert_eq!(order(&mixed, 1), "yzwx");
        let ties = [("a", 1500, 0), ("b", 1500, 0), ("c", 1, 0)];
        assert_eq!(order(&ties, 1), "cab");
        // With drafts: the requests that have some, then whoever else has
        // eight tokens, then by length.
        let drafts = [
            ("a", 8, 0),
            ("b", 1, 0),
            ("c", 8, 7),
            ("d", 5, 4),
            ("e", 71, 0),
        ];
        assert_eq!(order(&drafts, 8), "cdabe");
    }

    #[test]
    fn slots_are_taken_from_the_back_and_freed_to_it() {
        // multi-short: B, A, C and D take 3, 2, 1, 0; D and A finish (in
        // sorted id order) and E takes A's slot.
        let mut slots = Slots::new(4);
        let taken: Vec<_> = (0..4).map(|_| slots.take().unwrap()).collect();
        assert_eq!(taken, [3, 2, 1, 0]);
        assert_eq!(slots.take(), None);
        slots.give_back(0);
        slots.give_back(2);
        assert_eq!(slots.take(), Some(2));
    }

    #[test]
    fn engine_stops_map_to_api_finish_reasons() {
        let reason = |status| finish_reason(status).unwrap();
        assert_eq!(reason(RequestStatus::FinishedStopped), FinishReason::Stop);
        assert_eq!(
            reason(RequestStatus::FinishedLengthCapped),
            FinishReason::Length
        );
        assert_eq!(
            reason(RequestStatus::FinishedRepetition),
            FinishReason::Repetition
        );
        assert!(finish_reason(RequestStatus::Running).is_err());
    }

    #[test]
    fn hashes_are_lower_hex_sha256() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
