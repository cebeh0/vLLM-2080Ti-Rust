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
//! The tokens of a step never come from the host once a request runs: the
//! request state on the GPU ([`vllm_model::sampler::requests`]) moves on
//! with what a step sampled, and [`vllm_model::input_batch`] builds the next
//! step's inputs from it. The host copies each step's output tokens behind
//! the sampler and keeps the same state for what it builds itself (the
//! n-gram contexts, positions of images, the metadata of GDN, PLE and QSA).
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
//! logits of all of them say which drafts hold ([`Sampler::verify`]). The
//! layers with states keep one per token ([`vllm_model::drafts`]), and the
//! runner keeps how many tokens each request accepted
//! ([`crate::align::AcceptedTokens`]), from which the next step finds its
//! state. The state index buffer has a column per token then. After the
//! sampling the draft model ([`vllm_model::dflash`]) follows the step and
//! proposes the drafts of the next one, which stay on the GPU. The scheduler
//! plans a step before it knows what the one before accepted: its count of
//! computed tokens may be ahead by the drafts that did not hold, and the
//! runner goes by its own.
//!
//! [`Runner::generate`] schedules without prefix caching and gives each
//! state group one block, so in mode `align` it runs only requests within
//! their first block.

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vllm_core::sched::check_stop;
use vllm_core::{Request, RequestStatus};
use vllm_model::dflash::{DraftModel, TargetStep};
use vllm_model::input_batch::{BatchEntry, InputBatch, InputBuffers, StepResult};
use vllm_model::model::{EmbedBuffers, ModelOutput, ModelStep, StepEmbeds, StepTokens, TextModel};
use vllm_model::ngram::ngram_context;
use vllm_model::ops;
use vllm_model::rope::{RopeBuffer, SlotPositions, StepPositions};
use vllm_model::sampler::logprob::{
    compute_prompt_logprobs_with_chunking, prompt_logprobs_token_ids,
};
use vllm_model::sampler::{Logprobs, Sampler, SamplerConfig, SamplingParams};
use vllm_model::step_buffer::{StepBuffer, StepSignature};
use vllm_model::vision::VisionTower;
use vllm_model::Runtime;
use vllm_sys::dist::{GraphInputs, GroupCommunicator, ProcessGroup, TpCommunicator};
use vllm_sys::{cuda, DType, Error, GraphPool, Result, Stream, Tensor};

use crate::align::{AcceptedTokens, AlignStates};
use crate::blocks::{BlockPools, GroupKind, RequestBlocks};
use crate::graphs::{Capture, Graphs};
use crate::images::{EncodeImage, Images, RequestImage, RequestImages};
use crate::kv_cache::{KvCache, KvLayout};
use crate::parity::FinishReason;
use crate::sampled::{HostCopy, HostTokens};
use crate::step_metadata::{MetadataBuffers, StepMetadata, StepRequest};
use crate::stop::stop_params;

/// The request id under which [`Runner::generate`] runs its request.
const GENERATE_ID: &str = "generate";

/// The prompt of the requests [`Runner::capture_graphs`] runs: short, and
/// neither one token nor a multiple of 16, for which the Triton kernels have
/// variants of their own.
const CAPTURE_PROMPT_LEN: i64 = 17;

/// The parameters of a start-up request. It draws no random numbers: the first
/// request gets the ones it would get without the start-up run.
fn unseen_params() -> SamplingParams {
    let mut params = SamplingParams::default();
    params.temperature = 0.0;
    params.seed = Some(0);
    params
}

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
    /// Whether the mode runs steps in full CUDA graphs
    /// (`cudagraph_mode.has_full_cudagraphs()`: `fast` and `aggressive`).
    /// The steps then have the shapes of the reference's graphs, and those
    /// that a graph can run get their inputs in the same place every time.
    /// They run without graphs until [`Runner::capture_graphs`].
    pub full_graphs: bool,
    /// Whether the mode runs the other steps of up to
    /// [`RunnerConfig::broken_graph_rows`] tokens in broken graphs
    /// (`cudagraph_mode.has_piecewise_cudagraphs()`: `normal` and
    /// `aggressive`). Such a step then has the rows of its graph, also
    /// without graphs.
    pub broken_graphs: bool,
    /// The sampler; its `max_num_reqs` is `max_num_seqs`, the runner's
    /// slots.
    pub sampler: SamplerConfig,
}

impl RunnerConfig {
    /// Whether the mode has CUDA graphs at all.
    pub fn has_graphs(&self) -> bool {
        self.full_graphs || self.broken_graphs
    }

    /// The rows of the broken graphs, the fewest first; none in a mode without
    /// them.
    pub fn broken_graph_rows(&self) -> Vec<i64> {
        if !self.broken_graphs {
            return Vec::new();
        }
        let step = self.sampler.max_num_reqs as i64 * (1 + self.sampler.num_spec_tokens as i64);
        capture_sizes(step, self.max_num_batched_tokens)
    }
}

/// `cudagraph_capture_sizes` by default: up to two steps of `step` tokens, all
/// requests with all their drafts.
fn capture_sizes(step: i64, max_num_batched_tokens: i64) -> Vec<i64> {
    let most = (2 * step).min(512).min(max_num_batched_tokens);
    ([1, 2, 4].into_iter().chain((8..256).step_by(8)))
        .chain((256..=512).step_by(16))
        .take_while(|&rows| rows <= most)
        .collect()
}

/// `is_padding`: which of `rows` rows no token of the step takes.
fn padding_mask(num_tokens: i64, rows: i64) -> Vec<u8> {
    (0..rows).map(|row| u8::from(row >= num_tokens)).collect()
}

/// One sampled position as the port's sampler saw it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepRecord {
    /// The token the sampler drew; with forced tokens it may differ from
    /// the output token, or there is none, where the sampler itself had
    /// rejected an earlier draft of the step.
    pub own_token: Option<i64>,
    /// Whether the FlashInfer sampler drew it (else the Gumbel path).
    pub fused: bool,
    /// sha256 of the bytes of the token's row of the logits it was drawn
    /// from ([`vllm_model::sampler::SamplerOutput::processed_logits`]).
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
    /// `skip_drafts`: the next step verifies no drafts, so the draft model
    /// only follows this one.
    pub skip_drafts: bool,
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

impl StepPlan {
    /// Schedules a new request of `len` tokens 0, its whole prompt.
    fn add_blank(&mut self, id: &str, len: i64, params: SamplingParams, blocks: Vec<Vec<i32>>) {
        self.new.push(NewRequest {
            id: id.to_owned(),
            prefill_token_ids: vec![0; len as usize],
            prompt_len: len,
            images: Vec::new(),
            params,
            block_ids: blocks,
            num_computed_tokens: 0,
            forced_output: None,
            record: false,
        });
        self.num_scheduled_tokens.push((id.to_owned(), len));
    }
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
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SampledRow {
    pub id: String,
    /// The request's output tokens: its accepted drafts and the token after
    /// them, the forced ones as long as it has any. None for a prompt chunk
    /// that does not finish the prompt.
    pub tokens: Vec<i64>,
    /// The tokens the sampler drew. The row of a prompt chunk that does not
    /// finish the prompt has one, too.
    pub own_tokens: Vec<i64>,
    /// The served top logprobs of each output token, for a request that
    /// wants them.
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
    /// The output tokens' [`StepRecord`]s, for a request that asked for
    /// records.
    pub records: Vec<StepRecord>,
    /// The prompt logprobs of a request that asked for them, with its
    /// first output token (`compute_prompt_logprobs`; none when the prompt
    /// has one token).
    pub prompt_logprobs: Option<PromptLogprobs>,
}

/// A scheduled request of a step.
#[derive(Debug, Clone, PartialEq, Eq)]
struct BatchRequest {
    id: String,
    /// Its tokens in the step, drafts included.
    query_len: i64,
    /// The last of them, if they are drafts.
    num_drafts: i64,
}

/// What a step's forward reads.
#[derive(Debug)]
struct StepInputs {
    input: InputBatch,
    positions: Tensor,
    meta: StepMetadata,
    embeds: StepEmbeds,
    /// `is_padding` of a step for a broken graph.
    padding: Option<Tensor>,
    /// The step's tokens.
    num_tokens: i64,
    /// The CUDA graph that can run the step.
    graph: Option<StepGraph>,
}

/// Which CUDA graph runs a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum StepGraph {
    /// A full one of so many requests, which all verify their drafts.
    Full(usize),
    /// A broken one of so many rows.
    Broken(i64),
}

impl StepInputs {
    fn model_step<'a>(&'a self, dcp: Option<&'a GroupCommunicator>) -> ModelStep<'a> {
        ModelStep {
            embeds: &self.embeds,
            positions: &self.positions,
            padding: self.padding.as_ref(),
            gdn: &self.meta.gdn,
            ple: self.meta.ple.as_ref(),
            qsa: self.meta.qsa.as_ref(),
            dcp,
        }
    }
}

/// A step between its forward and its sampling.
#[derive(Debug)]
struct RunningStep {
    /// The scheduled requests in batch order.
    batch: Vec<BatchRequest>,
    input: InputBatch,
    output: ModelOutput,
}

/// What a step sampled (`SamplerOutput`), on the GPU.
#[derive(Debug)]
struct Sampled {
    /// int64 `[requests, tokens per request]`: the output tokens.
    tokens: Tensor,
    /// int32 `[requests]`: how many they are, 0 for a chunk that does not
    /// end its prompt.
    num_sampled: Tensor,
    /// int32 `[requests]`: the drafts to take back.
    num_rejected: Tensor,
    /// The sampler's own tokens, a row per request like `tokens`, and how
    /// many they are, if an output was forced.
    drawn: Option<(Vec<i64>, Vec<i32>)>,
    logprobs: Option<Logprobs>,
    processed_logits: Tensor,
    fused: bool,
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

    /// The rest of the request's forced output in a step of `r`; empty
    /// without one, or for a chunk that does not end its prompt.
    fn forced_rest(&self, r: &BatchRequest) -> &[i64] {
        let complete = self.num_computed_tokens + r.query_len - r.num_drafts >= self.prefill_len;
        self.forced_output
            .as_ref()
            .filter(|_| complete)
            .and_then(|forced| forced.get(self.num_outputs()..))
            .unwrap_or(&[])
    }

    /// The request goes on with a step's output tokens: its accepted drafts
    /// and the token after them, or none for a chunk that does not end its
    /// prompt.
    fn advance(&mut self, r: &BatchRequest, tokens: &[i64]) -> Result<()> {
        let first = self.num_computed_tokens + r.query_len - r.num_drafts;
        let complete = first >= self.prefill_len;
        let n = tokens.len() as i64;
        if (n > 0) != complete || n > r.num_drafts + 1 {
            return Err(Error::new(format!(
                "request {}: {n} sampled tokens for {} drafts after {first} of {} tokens",
                r.id, r.num_drafts, self.prefill_len
            )));
        }
        let num_rejected = if complete { r.num_drafts + 1 - n } else { 0 };
        self.num_computed_tokens += r.query_len - num_rejected;
        self.tokens.extend_from_slice(tokens);
        Ok(())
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

/// What a rank's runners run on.
#[derive(Debug, Clone, Copy)]
pub struct RankModel<'m, 'w, 'c> {
    pub model: &'m TextModel<'w, 'c>,
    /// Without it the runner takes no images.
    pub vision: Option<&'m VisionTower<'w>>,
    pub rt: &'m Runtime,
    pub comm: &'m TpCommunicator,
    /// This rank's DCP group, with decode context parallelism.
    pub dcp: Option<&'m GroupCommunicator>,
}

/// What the runner keeps per slot on the GPU, read back (for tests).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotCounters {
    pub computed: Vec<i32>,
    pub accepted: Vec<i32>,
    /// The state columns of mode `align`.
    pub columns: Option<Vec<i32>>,
}

/// The runner of one rank.
#[derive(Debug)]
pub struct Runner<'m, 'w, 'c> {
    /// The captured graphs. First, so that they are gone before the buffers
    /// they use.
    graphs: Option<Graphs>,
    model: &'m TextModel<'w, 'c>,
    rt: &'m Runtime,
    comm: &'m TpCommunicator,
    dcp: Option<&'m GroupCommunicator>,
    kv: KvCache,
    /// The draft model, with speculative decoding. Its K/V are in `kv`.
    draft: Option<DraftModel<'w>>,
    inputs: InputBuffers,
    /// int32 `[max_num_reqs, ngram_size - 1]`.
    ngram_context: StepBuffer,
    rope: RopeBuffer,
    embeds: EmbedBuffers,
    metadata: MetadataBuffers,
    /// [`RunnerConfig::broken_graph_rows`].
    broken_rows: Vec<i64>,
    /// `is_padding` for a step in a broken graph.
    padding: StepBuffer,
    /// Of each graph the step it was captured in, or without graphs the first
    /// step it could run, and how many such steps ran.
    graph_steps: RefCell<BTreeMap<StepGraph, (StepSignature, usize)>>,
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

/// The blocks of the memory profile's pool: those of its requests, with the
/// places the draft model writes behind their tokens, and the null block.
pub fn profile_run_blocks(config: &RunnerConfig, layout: &KvLayout) -> Result<usize> {
    let ahead = layout.num_lookahead_tokens();
    Ok(profile_request_lens(config, layout)?
        .iter()
        .map(|&len| layout.run_blocks(len + ahead))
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
            r.num_drafts == 0,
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

impl<'m, 'w, 'c> Runner<'m, 'w, 'c> {
    /// A runner on `kv`, with the `draft` model a cache for drafts needs.
    pub fn new(
        rank: RankModel<'m, 'w, 'c>,
        kv: KvCache,
        draft: Option<DraftModel<'w>>,
        config: RunnerConfig,
    ) -> Result<Self> {
        let RankModel {
            model,
            vision,
            rt,
            comm,
            dcp,
        } = rank;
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
        if draft.is_some() != (num_spec > 0) {
            return Err(Error::new(format!(
                "a KV layout for {num_spec} drafts, and a draft model: {}",
                draft.is_some()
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
        let broken_rows = config.broken_graph_rows();
        let draft = match config.full_graphs {
            true => draft.map(|d| d.for_graphs(rt)).transpose()?,
            false => draft,
        };
        Ok(Self {
            graphs: None,
            align,
            draft,
            inputs: InputBuffers::new(
                config.sampler.max_num_reqs,
                config.max_num_batched_tokens,
                config.sampler.num_spec_tokens,
                rt.device(),
            )?,
            ngram_context: StepBuffer::new(
                (config.sampler.max_num_reqs * config.ngram_context_len) as i64,
                DType::I32,
                rt.device(),
            )?,
            rope: RopeBuffer::new(config.max_num_batched_tokens, rt.device())?,
            embeds: model.embed_buffers(config.max_num_batched_tokens, rt.device())?,
            metadata: MetadataBuffers::new(
                kv.layout(),
                config.sampler.max_num_reqs,
                config.max_num_batched_tokens,
                config.full_graphs,
                rt.device(),
            )?,
            padding: StepBuffer::new(
                broken_rows.last().copied().unwrap_or(0),
                DType::Bool,
                rt.device(),
            )?,
            broken_rows,
            graph_steps: RefCell::default(),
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

    /// [`TpCommunicator::all_reduce_backends`] of the rank.
    pub fn all_reduce_backends(&self) -> Vec<&'static str> {
        self.comm.all_reduce_backends()
    }

    /// The rank's KV cache (for tests that plan the blocks themselves).
    pub fn kv_cache(&self) -> &KvCache {
        &self.kv
    }

    /// `num_speculative_tokens`: the most drafts of a request in a step.
    fn num_spec_tokens(&self) -> i64 {
        self.kv.layout().spec.map_or(0, |spec| spec.num_tokens)
    }

    /// What the runner keeps per slot on the GPU, read back (for tests).
    pub fn slot_counters(&self) -> Result<SlotCounters> {
        let columns = (self.align.as_ref())
            .map(AlignStates::state_columns)
            .transpose()?;
        Ok(SlotCounters {
            computed: self.sampler.requests.num_computed_tokens().to_vec()?,
            accepted: self.accepted.to_vec()?,
            columns,
        })
    }

    /// The drafts a running request verifies next, read back (for tests).
    pub fn next_drafts(&self, id: &str) -> Result<Vec<i64>> {
        let slot = self.state(id)?.slot as i64;
        ops::select(self.sampler.requests.draft_tokens(), 0, slot)?.to_vec()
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

    fn state_mut(&mut self, id: &str) -> Result<&mut RequestState> {
        self.requests
            .get_mut(id)
            .ok_or_else(|| Error::new(format!("request {id} is not running")))
    }

    /// Runs one step of the scheduler's plan and, with speculative decoding,
    /// proposes the drafts of the next. Returns a row per scheduled request
    /// in batch order, none when the plan schedules no tokens.
    pub fn step(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        let batch = self.start(plan)?;
        if batch.is_empty() {
            return Ok(Vec::new());
        }
        let step = self.forward(batch)?;
        let sampled = self.sample(&step)?;
        let prompt_rows = self.prompt_logprobs(&step)?;
        let copy = HostCopy::start(
            self.rt,
            &sampled.tokens,
            &sampled.num_sampled,
            sampled.logprobs.as_ref(),
        )?;
        self.post_update(&step.input, &sampled)?;
        self.propose(&step, &sampled, plan.skip_drafts)?;
        self.finish_step(&step, &sampled, &copy.wait()?, prompt_rows)
    }

    /// The part of a step before its forward: the finished, new and running
    /// requests of the plan, their blocks and images. Returns the scheduled
    /// requests in batch order.
    fn start(&mut self, plan: &StepPlan) -> Result<Vec<BatchRequest>> {
        let batch = self.batch(plan)?;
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
    fn batch(&self, plan: &StepPlan) -> Result<Vec<BatchRequest>> {
        let num_spec = self.num_spec_tokens();
        let mut left = plan.num_draft_tokens.len();
        let mut batch = Vec::with_capacity(plan.num_scheduled_tokens.len());
        for (id, query_len) in &plan.num_scheduled_tokens {
            let planned = plan.num_draft_tokens.iter().find(|(d, _)| d == id);
            left -= usize::from(planned.is_some());
            let num_drafts = planned.map_or(0, |&(_, n)| n);
            if !(0..=num_spec).contains(&num_drafts) || num_drafts >= *query_len {
                return Err(Error::new(format!(
                    "request {id}: {num_drafts} drafts among {query_len} tokens, at most \
                     {num_spec}"
                )));
            }
            batch.push(BatchRequest {
                id: id.clone(),
                query_len: *query_len,
                num_drafts,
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
            hit as usize,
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
        let requests: Vec<(String, i64)> = (profile_request_lens(&self.config, self.kv.layout())?)
            .into_iter()
            .enumerate()
            .map(|(i, len)| (format!("profile-run-{i}"), len))
            .collect();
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
        let free_images: Vec<_> = encode.iter().map(|e| e.identifier.clone()).collect();
        let ran = self.with_blocks(&requests, |runner, block_ids| {
            let mut plan = StepPlan {
                encode,
                ..StepPlan::default()
            };
            for ((id, len), blocks) in requests.iter().zip(block_ids) {
                let mut params = SamplingParams::default();
                params.prompt_logprobs = Some(PROFILE_PROMPT_LOGPROBS);
                plan.add_blank(id, *len, params, blocks);
            }
            runner.step(&plan).map(drop)
        });
        self.images.free(&free_images);
        ran
    }

    /// Runs `work` with blocks for `requests` of the given lengths and the
    /// places behind their tokens, those of each request per group. The
    /// requests `work` started are over afterwards, and the slots and blocks
    /// are as before the first request. So are the positions in the slots: the
    /// drafts behind a prompt of one token read what is left there.
    fn with_blocks<T>(
        &mut self,
        requests: &[(String, i64)],
        work: impl FnOnce(&mut Self, Vec<Vec<Vec<i32>>>) -> Result<T>,
    ) -> Result<T> {
        if !self.requests.is_empty() {
            return Err(Error::new("a start-up run beside running requests"));
        }
        let ahead = self.kv.layout().num_lookahead_tokens();
        let kinds = self.kv.group_kinds();
        let result = (requests.iter())
            .map(|(_, len)| {
                let mut blocks = RequestBlocks::new(&kinds);
                blocks.grow(&mut self.pools, len + ahead)?;
                Ok((0..kinds.len()).map(|g| blocks.group(g).to_vec()).collect())
            })
            .collect::<Result<Vec<_>>>()
            .and_then(|block_ids| work(self, block_ids));
        for (id, _) in requests {
            self.finish_request(id);
        }
        self.slots = Slots::new(self.config.sampler.max_num_reqs);
        self.positions.fill(SlotPositions::default());
        self.pools = self.kv.block_pools()?;
        result
    }

    /// Generates until the engine's stop checks end the request; its slot
    /// and blocks are free again afterwards.
    pub fn generate(&mut self, request: &GenerateRequest<'_>) -> Result<Generation> {
        let start = Instant::now();
        if self.draft.is_some() {
            // Its steps give no blocks to the places behind their tokens.
            return Err(Error::new("a runner with a draft model needs the engine"));
        }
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
            let Some(&token) = row.tokens.first() else {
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
            steps.extend(row.records);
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

    /// Sets up the all-reduce over PCIe IPC for the steps the graphs are
    /// captured for, unless a runner before this one has
    /// ([`TpCommunicator::set_up_pcie_ipc`]). All ranks of `group` do so
    /// together, before [`Runner::capture_graphs`].
    pub fn set_up_pcie_ipc(&self, group: &ProcessGroup) -> Result<()> {
        if self.comm.pcie_ipc_all_reduce().is_some() {
            return Ok(());
        }
        let rows: Vec<i64> = (1..=self.config.sampler.max_num_reqs as i64)
            .map(|n| n * (1 + self.num_spec_tokens()))
            .collect();
        self.comm
            .set_up_pcie_ipc(group, self.model.hidden_size(), &rows)
    }

    /// Captures the CUDA graphs of the mode (`capture_model`): the broken ones
    /// of the target, then its full ones and those of the draft model, one per
    /// number of requests. All ranks of `group` do so together, before the
    /// first request.
    ///
    /// The reference captures with placeholders for requests. Here the broken
    /// graphs see the first tokens of a prompt. For the full ones requests of
    /// a few tokens run a step and stand before the next, which verifies their
    /// drafts: the graphs see a step as every later one.
    pub fn capture_graphs(&mut self, group: &ProcessGroup, inputs: GraphInputs) -> Result<()> {
        if !self.config.has_graphs() || self.draft.is_none() {
            return Err(Error::new(
                "CUDA graphs are captured in a mode that has them, with a draft model",
            ));
        }
        if self.dcp.is_some() {
            return Err(Error::new(
                "CUDA graphs with decode context parallelism are not built",
            ));
        }
        if self.graphs.is_some() || !self.requests.is_empty() {
            return Err(Error::new(
                "the graphs are captured once, before the first request",
            ));
        }
        let pool = GraphPool::new(Stream::from_pool(self.comm.device(), 0)?)?;
        let mut capture = Capture::new(&pool);
        let comm = self.comm;
        comm.graph_capture(group, inputs, &pool, || {
            if self.config.broken_graphs {
                self.capture_broken(&mut capture)?;
            }
            if self.config.full_graphs {
                self.with_drafted_requests(|runner, batch| {
                    cuda::without_expandable_segments(|| runner.capture_full(&mut capture, batch))
                })?;
            }
            Ok(())
        })?;
        for (_, steps) in self.graph_steps.borrow_mut().values_mut() {
            *steps = 0;
        }
        self.graphs = Some(capture.finish());
        Ok(())
    }

    /// Captures the broken graphs in steps over the first tokens of one
    /// prompt, the one with the most rows first.
    fn capture_broken(&mut self, capture: &mut Capture<'_>) -> Result<()> {
        let longest = self.broken_rows.last().copied().unwrap_or(0);
        let request = ("graph-capture".to_owned(), longest + 1);
        self.with_blocks(std::slice::from_ref(&request), |runner, block_ids| {
            let (id, len) = &request;
            let mut plan = StepPlan::default();
            for blocks in block_ids {
                plan.add_blank(id, *len, unseen_params(), blocks);
            }
            runner.start(&plan)?;
            for &rows in runner.broken_rows.iter().rev() {
                let inputs = runner.prepare(&[BatchRequest {
                    id: id.clone(),
                    query_len: rows,
                    num_drafts: 0,
                }])?;
                let step = inputs.model_step(runner.dcp);
                runner.check_graph_step(StepGraph::Broken(rows), &step)?;
                let (model, rt, comm) = (runner.model, runner.rt, runner.comm);
                let caches = runner.kv.layer_caches();
                cuda::without_expandable_segments(|| {
                    capture.broken(
                        rows,
                        || model.forward(rt, comm, caches, &step),
                        |recorder| model.forward_in_pieces(rt, comm, caches, &step, recorder),
                    )
                })?;
            }
            Ok(())
        })
    }

    /// Runs the prompts of as many short requests as the runner takes and
    /// then `work` with the step behind, which verifies their drafts.
    fn with_drafted_requests<T>(
        &mut self,
        work: impl FnOnce(&Self, &[BatchRequest]) -> Result<T>,
    ) -> Result<T> {
        let verified = CAPTURE_PROMPT_LEN + 1 + self.num_spec_tokens();
        let requests: Vec<(String, i64)> = (0..self.config.sampler.max_num_reqs)
            .map(|i| (format!("graph-capture-{i}"), verified))
            .collect();
        self.with_blocks(&requests, |runner, block_ids| {
            let mut plan = StepPlan::default();
            for ((id, _), blocks) in requests.iter().zip(block_ids) {
                plan.add_blank(id, CAPTURE_PROMPT_LEN, unseen_params(), blocks);
            }
            runner.step(&plan)?;
            let batch = runner.start(&runner.verifying_step(&requests))?;
            work(runner, &batch)
        })
    }

    /// The scheduler's plan of the step behind the prompts of `requests`.
    fn verifying_step(&self, requests: &[(String, i64)]) -> StepPlan {
        let num_spec = self.num_spec_tokens();
        let of_each = |n: i64| requests.iter().map(|(id, _)| (id.clone(), n)).collect();
        StepPlan {
            cached: (requests.iter())
                .map(|(id, _)| CachedRequest {
                    id: id.clone(),
                    num_computed_tokens: CAPTURE_PROMPT_LEN,
                    new_block_ids: None,
                })
                .collect(),
            num_scheduled_tokens: of_each(1 + num_spec),
            num_draft_tokens: of_each(num_spec),
            ..StepPlan::default()
        }
    }

    /// Captures the full graphs in the step `batch`, which verifies the drafts
    /// of the running requests: those for fewer requests with the first of
    /// them.
    fn capture_full(&self, capture: &mut Capture<'_>, batch: &[BatchRequest]) -> Result<()> {
        let draft = (self.draft.as_ref()).ok_or_else(|| Error::new("no draft model"))?;
        for n in (1..=batch.len()).rev() {
            let inputs = self.prepare(&batch[..n])?;
            let step = inputs.model_step(self.dcp);
            self.check_graph_step(StepGraph::Full(n), &step)?;
            capture.target(inputs.num_tokens, || {
                (self.model).forward(self.rt, self.comm, self.kv.layer_caches(), &step)
            })?;
        }
        for n in (1..=batch.len()).rev() {
            let blocks = (batch[..n].iter())
                .map(|r| Ok(&self.state(&r.id)?.blocks[..]))
                .collect::<Result<Vec<_>>>()?;
            let table = self.metadata.draft_table(&blocks)?;
            capture.draft(|| draft.graph_pass(self.rt, self.comm, &table, n as i64))?;
        }
        Ok(())
    }

    /// Whether the runner has graphs.
    pub fn has_graphs(&self) -> bool {
        self.graphs.is_some()
    }

    /// Drops the graphs; the steps run without them from now on, in the same
    /// shapes.
    pub fn release_graphs(&mut self) {
        self.graphs = None;
    }

    /// Drops the target's full graphs and keeps the others: a target without
    /// them can replay a recorded block selection. A broken graph can, too:
    /// the selection belongs to a core.
    pub fn release_target_graphs(&mut self) {
        if let Some(graphs) = &mut self.graphs {
            graphs.release_target();
        }
    }

    /// The device memory that the graphs of the runner take
    /// (`profile_cudagraph_memory`, which captures two of the target's and
    /// extrapolates; this captures them all). They are gone again afterwards.
    pub fn measure_graphs(&mut self, group: &ProcessGroup) -> Result<i64> {
        // The device keeps memory for the kernels the prompts launch first.
        // It is not the graphs': any request's prompt would take it.
        self.with_drafted_requests(|_, _| Ok(()))?;
        let before = self.free_memory()?;
        // The other rank must not have memory open that this one frees here:
        // copied inputs lie in buffers that stay.
        self.capture_graphs(group, GraphInputs::Copied)?;
        let held = before - self.free_memory()?;
        self.release_graphs();
        Ok(held)
    }

    /// The device's free memory, without what the allocators keep.
    pub(crate) fn free_memory(&self) -> Result<i64> {
        let device = self.comm.device();
        cuda::synchronize(device)?;
        cuda::empty_cache()?;
        cuda::host_empty_cache()?;
        Ok(cuda::mem_get_info(device)?.free_bytes)
    }

    /// Prepares a step of `batch`, the requests in batch order: everything
    /// its forward reads.
    fn prepare(&self, batch: &[BatchRequest]) -> Result<StepInputs> {
        let max_reqs = self.config.sampler.max_num_reqs;
        if batch.len() > max_reqs {
            return Err(Error::new(format!(
                "{} requests in a step of at most {max_reqs}",
                batch.len()
            )));
        }
        let mut requests = Vec::with_capacity(batch.len());
        let mut entries = Vec::with_capacity(batch.len());
        for r in batch {
            let (id, query_len) = (&r.id, r.query_len);
            let state = self.state(id)?;
            let seq_len = state.num_computed_tokens + query_len;
            if query_len <= r.num_drafts || seq_len - r.num_drafts > state.tokens.len() as i64 {
                return Err(Error::new(format!(
                    "request {id}: {query_len} tokens with {} drafts after {} computed of {}",
                    r.num_drafts,
                    state.num_computed_tokens,
                    state.tokens.len()
                )));
            }
            // The token behind the step has a place in the slot's token ids.
            if seq_len >= self.config.max_model_len {
                return Err(Error::new(format!(
                    "request {id}: a step up to {seq_len} tokens with max_model_len {}",
                    self.config.max_model_len
                )));
            }
            entries.push(BatchEntry {
                slot: state.slot,
                num_tokens: query_len,
                num_drafts: r.num_drafts,
            });
            requests.push((state, query_len, r.num_drafts));
        }
        let has_prefill = requests
            .iter()
            .any(|(state, ..)| state.num_computed_tokens < state.prefill_len);
        let input = self
            .inputs
            .prepare(self.rt, &self.sampler.requests, &entries, has_prefill)?;

        // The n-gram embedding's context keeps max_num_seqs rows: unused
        // ones are eos.
        let context_len = self.config.ngram_context_len;
        let eos = self.config.ngram_eos_token_id;
        let eos_i32 = i32::try_from(eos).map_err(|_| Error::new(format!("eos token id {eos}")))?;
        let mut num_tokens = 0i64;
        let mut context = Vec::with_capacity(max_reqs * context_len);
        let mut positions = StepPositions::default();
        let mut images = Vec::new();
        for &(state, query_len, _) in &requests {
            let computed = state.num_computed_tokens;
            let first = usize::try_from(computed).map_err(|_| Error::new("negative position"))?;
            self.positions[state.slot].extend(computed, query_len, &mut positions);
            self.images
                .gather(&state.images, computed, query_len, num_tokens, &mut images)?;
            num_tokens += query_len;
            context.extend(ngram_context(&state.tokens, first, context_len, eos)?);
        }
        context.resize(max_reqs * context_len, eos_i32);
        let sizes = [max_reqs as i64, context_len as i64];
        let ngram_context = self.ngram_context.put(&context, &sizes)?;
        let positions = self.rope.put(&positions)?;

        // preprocess_state: the states that change block move before the
        // forward, and their accepted tokens become 1.
        if let Some(align) = &self.align {
            align.preprocess(
                self.rt,
                &self.accepted,
                self.sampler.requests.num_computed_tokens(),
                &input.idx_mapping,
                &input.query_start_loc,
            )?;
        }

        let step_requests: Vec<StepRequest<'_>> = requests
            .iter()
            .map(|&(state, query_len, num_drafts)| StepRequest {
                query_len,
                num_computed_tokens: state.num_computed_tokens,
                planned_computed_tokens: state.planned_computed_tokens,
                is_prefilling: state.is_prefilling(query_len, num_drafts),
                blocks: &state.blocks,
            })
            .collect();
        let num_accepted = match self.num_spec_tokens() {
            0 => None,
            _ => Some(self.accepted.of_batch(&input.idx_mapping)?),
        };
        let meta = self.metadata.build(
            self.kv.layout(),
            &step_requests,
            &input.query_start_loc,
            num_accepted.as_ref(),
        )?;
        let tokens = StepTokens {
            input_ids: &input.input_ids,
            query_start_loc: &input.query_start_loc,
            ngram_context: &ngram_context,
            images: &images,
        };
        let embeds = (self.model).embed(self.rt, self.comm, &tokens, &self.embeds)?;
        let graph = match self.metadata.graph_requests(&step_requests) {
            Some(requests) => Some(StepGraph::Full(requests)),
            None => (self.broken_rows.iter().find(|&&rows| rows >= num_tokens))
                .map(|&rows| StepGraph::Broken(rows)),
        };
        let (embeds, positions, padding) = match graph {
            Some(StepGraph::Broken(rows)) => {
                // What earlier steps left behind the tokens stands for no
                // token: the MoE leaves these rows out, and no other row
                // reads them.
                (
                    self.embeds.with_rows(&embeds, rows)?,
                    self.rope.front(rows)?,
                    Some(
                        self.padding
                            .put_bytes(&padding_mask(num_tokens, rows), &[rows])?,
                    ),
                )
            }
            _ => (embeds, positions, None),
        };
        Ok(StepInputs {
            graph,
            input,
            positions,
            padding,
            num_tokens,
            meta,
            embeds,
        })
    }

    /// One step's forward over `batch`, the requests in batch order.
    fn forward(&self, batch: Vec<BatchRequest>) -> Result<RunningStep> {
        let inputs = self.prepare(&batch)?;
        let step = inputs.model_step(self.dcp);
        if let Some(graph) = inputs.graph {
            self.check_graph_step(graph, &step)?;
        }
        let caches = self.kv.layer_caches();
        let output = match (&self.graphs, inputs.graph) {
            (Some(graphs), Some(StepGraph::Full(requests))) if graphs.has_target() => {
                graphs.run_target(requests)?
            }
            (Some(graphs), Some(StepGraph::Broken(rows))) => graphs
                .run_broken(rows, |layer, core| {
                    (self.model).run_core(self.rt, self.comm, caches, &step, layer, core)
                })?,
            _ => (self.model).forward(self.rt, self.comm, caches, &step)?,
        };
        let output = match inputs.graph {
            Some(StepGraph::Broken(_)) => output.first(inputs.num_tokens)?,
            _ => output,
        };
        Ok(RunningStep {
            batch,
            input: inputs.input,
            output,
        })
    }

    /// The step looks to `graph` like every other it is for: captured in one
    /// of them, it can run the step.
    fn check_graph_step(&self, graph: StepGraph, step: &ModelStep<'_>) -> Result<()> {
        let signature = match graph {
            StepGraph::Full(requests) => step.signature()?.ok_or_else(|| {
                Error::new(format!(
                    "a step of {requests} requests that all verify drafts has metadata of its own"
                ))
            })?,
            StepGraph::Broken(_) => step.piece_signature()?,
        };
        let mut seen = self.graph_steps.borrow_mut();
        let (first, steps) = seen.entry(graph).or_insert((signature.clone(), 0));
        let differences = first.differences(&signature);
        if !differences.is_empty() {
            return Err(Error::new(format!(
                "the graph {graph:?} cannot run the step: {}",
                differences.join("; ")
            )));
        }
        *steps += 1;
        Ok(())
    }

    /// With [`RunnerConfig::full_graphs`], how many steps full CUDA graphs ran
    /// or could have run, by their number of requests.
    pub fn graph_steps(&self) -> BTreeMap<usize, usize> {
        self.steps_in(|graph| match graph {
            StepGraph::Full(requests) => Some(requests),
            StepGraph::Broken(_) => None,
        })
    }

    /// With [`RunnerConfig::broken_graphs`], how many steps broken graphs ran
    /// or could have run, by their number of rows.
    pub fn broken_graph_steps(&self) -> BTreeMap<i64, usize> {
        self.steps_in(|graph| match graph {
            StepGraph::Full(_) => None,
            StepGraph::Broken(rows) => Some(rows),
        })
    }

    /// The number of steps in the graphs that `key` names.
    fn steps_in<K: Ord>(&self, key: impl Fn(StepGraph) -> Option<K>) -> BTreeMap<K, usize> {
        (self.graph_steps.borrow().iter())
            .filter(|(_, &(_, steps))| steps > 0)
            .filter_map(|(&graph, &(_, steps))| Some((key(graph)?, steps)))
            .collect()
    }

    /// The logits of a step's rows: each request's last token before its
    /// drafts, and the drafts.
    fn logits(&self, step: &RunningStep) -> Result<Tensor> {
        self.model.compute_logits(
            self.rt,
            self.comm,
            &step.output.hidden_states,
            &step.input.logits_indices,
        )
    }

    /// `sample`: a step with drafts verifies them, for the whole batch; else
    /// each request samples a token. A request with a forced output gets its
    /// tokens instead, with their logprobs, as in the reference's trace
    /// replay.
    fn sample(&mut self, step: &RunningStep) -> Result<Sampled> {
        let logits = self.logits(step)?;
        let input = &step.input;
        // Not through self.state: the sampler is borrowed apart from it.
        let requests = &self.requests;
        let forced = step
            .batch
            .iter()
            .map(|r| requests.get(&r.id).map_or(&[][..], |s| s.forced_rest(r)))
            .collect::<Vec<_>>();
        let any_forced = forced.iter().any(|f| !f.is_empty());
        if input.num_drafts > 0 {
            let forced = if any_forced { &forced[..] } else { &[] };
            let out = self.sampler.verify(self.rt, &logits, input, forced)?;
            return Ok(Sampled {
                tokens: out.sampled,
                num_sampled: out.num_sampled,
                num_rejected: out.num_rejected,
                drawn: out.drawn,
                logprobs: out.logprobs,
                processed_logits: out.processed_logits,
                fused: false,
            });
        }
        let first: Vec<Option<i64>> = match any_forced {
            true => forced.iter().map(|f| f.first().copied()).collect(),
            false => Vec::new(),
        };
        let rows = input.rows(self.rt.device())?;
        let out = self.sampler.sample(self.rt, &logits, &rows, &first)?;
        let (num_sampled, num_rejected) = input.one_sampled(self.rt, &self.sampler.requests)?;
        let drawn = match any_forced {
            true => Some((out.drawn.to_vec::<i64>()?, vec![1; first.len()])),
            false => None,
        };
        Ok(Sampled {
            tokens: ops::view(&out.sampled, &[-1, 1])?,
            num_sampled,
            num_rejected,
            drawn,
            logprobs: out.logprobs,
            processed_logits: out.processed_logits,
            fused: out.fused,
        })
    }

    /// `postprocess_sampled`: the request state on the GPU goes on with the
    /// sampled tokens. With speculative decoding the accepted tokens are
    /// kept for the next step, and a state at a block boundary among them
    /// for the prefix cache.
    fn post_update(&self, input: &InputBatch, sampled: &Sampled) -> Result<()> {
        self.sampler.post_update(
            self.rt,
            &StepResult {
                idx_mapping: &input.idx_mapping,
                query_start_loc: &input.query_start_loc,
                sampled: &sampled.tokens,
                num_sampled: &sampled.num_sampled,
                num_rejected: &sampled.num_rejected,
            },
        )?;
        if self.num_spec_tokens() == 0 {
            return Ok(());
        }
        self.accepted
            .store(self.rt, &input.idx_mapping, &sampled.num_sampled)?;
        match &self.align {
            None => Ok(()),
            Some(align) => align.postprocess(
                self.rt,
                &self.accepted,
                self.sampler.requests.num_computed_tokens(),
                &input.idx_mapping,
            ),
        }
    }

    /// The draft model follows the step and proposes the drafts each request
    /// of the batch verifies next; with `skip_drafts` it only follows, and
    /// the drafts become -1.
    fn propose(&self, step: &RunningStep, sampled: &Sampled, skip_drafts: bool) -> Result<()> {
        let Some(draft) = &self.draft else {
            return Ok(());
        };
        let device = self.rt.device();
        let input = &step.input;
        let requests = &self.sampler.requests;
        let num_tokens: Vec<i64> = step.batch.iter().map(|r| r.query_len).collect();
        let blocks = (step.batch.iter())
            .map(|r| Ok(&self.state(&r.id)?.blocks[..]))
            .collect::<Result<Vec<_>>>()?;
        let rows = step.batch.len() as i64;
        let target = TargetStep {
            num_tokens: &num_tokens,
            aux_hidden_states: &step.output.aux_hidden_states,
            positions: &input.positions,
            query_start_loc: &input.query_start_loc,
            idx_mapping: &input.idx_mapping,
            num_sampled: &sampled.num_sampled,
            num_rejected: &sampled.num_rejected,
            last_sampled: requests.last_sampled_tokens(),
            next_prefill_tokens: requests.next_prefill_tokens(),
            temperature: self.sampler.states.temperature.gpu(),
            seeds: self.sampler.states.seeds.gpu(),
            block_table: &self.metadata.draft_table(&blocks)?,
        };
        let drafts = if skip_drafts {
            draft.store_context(self.rt, &target)?;
            let sizes = [rows, self.num_spec_tokens()];
            ops::full(&sizes, -1.0, DType::I64, device)?
        } else if self.config.full_graphs {
            draft.prepare_graph(self.rt, &target)?;
            match &self.graphs {
                Some(graphs) => graphs.run_draft(step.batch.len())?,
                None => draft.graph_pass(self.rt, self.comm, target.block_table, rows)?,
            }
        } else {
            draft.propose(self.rt, self.comm, &target)?
        };
        requests.set_draft_tokens(&input.idx_mapping, &drafts)
    }

    /// The host's part of a step's end: its requests go on with their output
    /// tokens. Returns the rows of the batch.
    fn finish_step(
        &mut self,
        step: &RunningStep,
        sampled: &Sampled,
        host: &HostTokens,
        prompt_rows: Vec<Option<PromptLogprobs>>,
    ) -> Result<Vec<SampledRow>> {
        let mut rows = Vec::with_capacity(step.batch.len());
        for ((i, r), prompt_logprobs) in step.batch.iter().enumerate().zip(prompt_rows) {
            let tokens = host.tokens(i)?.to_vec();
            let own_tokens = match &sampled.drawn {
                None => host.drawn(i)?.to_vec(),
                Some((drawn, counts)) => {
                    let width = drawn.len() / step.batch.len();
                    let n = usize::try_from(counts[i]).map_err(|_| Error::new("drawn tokens"))?;
                    drawn[i * width..i * width + n].to_vec()
                }
            };
            let state = self.state_mut(&r.id)?;
            let top_logprobs = match state.num_logprobs.filter(|_| !tokens.is_empty()) {
                None => Vec::new(),
                Some(n) => {
                    let (Some(scores), Some(served)) = (&sampled.logprobs, &host.logprobs) else {
                        return Err(Error::new("the sampler returned no logprobs"));
                    };
                    scores
                        .rows_of(i, tokens.len())?
                        .map(|row| served.row(row, n))
                        .collect::<Result<_>>()?
                }
            };
            let first_row = i64::from(step.input.cu_num_logits[i]);
            let records = (0..tokens.len())
                .filter(|_| state.record)
                .map(|k| {
                    let row = ops::select(&sampled.processed_logits, 0, first_row + k as i64)?;
                    Ok(StepRecord {
                        own_token: own_tokens.get(k).copied(),
                        fused: sampled.fused,
                        processed_sha256: sha256_hex(&ops::contiguous(&row)?.to_bytes()?),
                    })
                })
                .collect::<Result<_>>()?;
            state.advance(r, &tokens)?;
            rows.push(SampledRow {
                id: r.id.clone(),
                tokens,
                own_tokens,
                top_logprobs,
                records,
                prompt_logprobs,
            });
        }
        Ok(rows)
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
    fn prompt_logprobs(&mut self, step: &RunningStep) -> Result<Vec<Option<PromptLogprobs>>> {
        let batch = &step.batch;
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
        // Each token's successor. What follows a request's last token is not
        // known yet; its row is never returned.
        let num_tokens: i64 = batch.iter().map(|r| r.query_len).sum();
        let targets = prompt_logprobs_token_ids(
            self.rt,
            num_tokens,
            &step.input.query_start_loc,
            &step.input.idx_mapping,
            &self.sampler.requests,
        )?;
        let hidden = ops::slice(&step.output.hidden_states, 0, Some(0), Some(num_tokens))?;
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
            let state = self.state_mut(id)?;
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

    /// The outputs of a step do not show a wrong mask: every row is computed
    /// by itself, also by the experts.
    #[test]
    fn rows_behind_the_tokens_are_padding() {
        assert_eq!(padding_mask(5, 8), [0, 0, 0, 0, 0, 1, 1, 1]);
        assert_eq!(padding_mask(8, 8), [0; 8]);
    }

    #[test]
    fn broken_graphs_cover_two_steps() {
        // Of one and of four requests with seven drafts: the 5 and 11 graphs
        // that the reference captures.
        assert_eq!(capture_sizes(8, 4096), [1, 2, 4, 8, 16]);
        let sizes = capture_sizes(32, 4096);
        assert_eq!(sizes[..5], [1, 2, 4, 8, 16]);
        assert_eq!((sizes.len(), sizes.last()), (11, Some(&64)));
        assert_eq!(
            capture_sizes(200, 4096)[33..],
            [248, 256, 272, 288, 304, 320, 336, 352, 368, 384, 400]
        );
        assert_eq!(capture_sizes(400, 4096).last(), Some(&512));
        assert_eq!(capture_sizes(8, 10), [1, 2, 4, 8]);
    }

    #[test]
    fn a_start_up_request_draws_no_random_numbers() {
        assert!(!SamplingParams::default().is_greedy());
        assert!(unseen_params().is_greedy());
    }

    #[test]
    fn decodes_lead_the_batch() {
        // Requests by name, tokens and drafts, put in batch order.
        let order = |requests: &[(&'static str, i64, i64)], decode_query_len: i64| {
            let batch = requests
                .iter()
                .map(|&(id, query_len, num_drafts)| BatchRequest {
                    id: id.to_string(),
                    query_len,
                    num_drafts,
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
