// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The scheduler (`v1/core/sched/scheduler.py` with `async_scheduler.py`)
//! for the configurations the launcher's routes run: first come, first
//! served; asynchronous scheduling with one sampled token per step and one
//! pipeline stage; chunked prefill with the long-prefill threshold and the
//! prefill interval; Mamba `align` splits; preemption by recompute;
//! speculative decoding with the same number of drafts in every step.
//!
//! The engine core runs it with two steps in flight
//! (`step_with_batch_queue`): step N+1 is planned before the output of N is
//! back. A request whose last chunk ends its tokens holds a placeholder for
//! the token being sampled, so the next plan already decodes it; a request
//! that stops is planned once more before its output says so (the extra
//! step), except at `max_tokens`, which the plan foresees; and a finished
//! request's id reaches the worker with the plan after the one that
//! reported its end.
//!
//! With drafts ([`SpecDecoding`]) a decode has a row for the last token and
//! one for each draft. The drafts stay with the worker; the scheduler plans
//! as if all of them were accepted, and takes back those that were not when
//! the step's output arrives. By then the next step is planned: its counts
//! are upper bounds, and the worker corrects them. A waiting request with a
//! single token to compute is padded to the same number of rows if it joins
//! decodes, so that the step keeps the shape of a graph.
//!
//! The embeddings of a prompt's images are computed in the step that gets to
//! the image's first token, as far as the encoder's budget and cache
//! ([`EncoderCacheManager`]) allow.
//!
//! [`SchedulerConfig`] has no way to express what the routes do not use:
//! drafts of other numbers per step, KV and encoder connectors, LoRA, images
//! that are never split between steps, structured output, streaming input,
//! pause states, data-parallel prefill throttling, cache-aware admission,
//! the adaptive threshold, the priority policy and synchronous scheduling.
//! Requests never hold blocks while waiting, so the waiting queues of the
//! reference that need connectors or streaming input are not carried either.

mod drafts;
mod images;
mod output;
mod stop;

pub use drafts::{DraftMetrics, DraftMetricsLevel, DraftTotals, SpecDecoding};
pub use output::{
    CachedRequestData, EngineCoreOutput, ModelRunnerOutput, NewRequestData, SchedulerOutput,
};
pub use stop::{check_sequence_repetition, check_stop};

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;

use crate::encoder_cache::EncoderCacheManager;
use crate::kv::{
    AllocateArgs, GroupKind, KvBlocks, KvCacheConfig, KvCacheManager, KvError, ManagerConfig,
};
use crate::request::{PrefillStats, Request, RequestStatus};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedError {
    Kv(KvError),
    /// A configuration the port does not carry (see the module).
    Unsupported(String),
    /// A configuration or call the reference rejects, or a broken
    /// invariant.
    Invalid(String),
}

impl fmt::Display for SchedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Kv(e) => write!(f, "{e}"),
            Self::Unsupported(what) => write!(f, "unsupported scheduler configuration: {what}"),
            Self::Invalid(what) => write!(f, "invalid scheduler call: {what}"),
        }
    }
}

impl std::error::Error for SchedError {}

impl From<KvError> for SchedError {
    fn from(e: KvError) -> Self {
        Self::Kv(e)
    }
}

fn invalid(what: impl Into<String>) -> SchedError {
    SchedError::Invalid(what.into())
}

/// The scheduler's settings (`SchedulerConfig`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SchedulerConfig {
    /// `max_num_seqs`: the worker's request slots.
    pub max_num_seqs: usize,
    /// `max_num_active_seqs`: admissions into the running set; `None`
    /// admits `max_num_seqs`.
    pub max_num_active_seqs: Option<usize>,
    pub max_num_batched_tokens: usize,
    /// The token budget of a step; `None` is `max_num_batched_tokens`.
    pub max_num_scheduled_tokens: Option<usize>,
    /// The most tokens a prefill chunk gets while more than one request
    /// is running or waiting; 0 is off.
    pub long_prefill_token_threshold: usize,
    /// `prefill_schedule_interval`: while another request decodes, only every
    /// so many steps compute prompts, so that decodes run undisturbed in
    /// between. 1 is off. Not if the last such step left requests waiting.
    pub prefill_schedule_interval: usize,
    pub enable_chunked_prefill: bool,
    /// `scheduler_reserve_full_isl`: admit a waiting request only if its
    /// whole sequence fits in the cache.
    pub scheduler_reserve_full_isl: bool,
    /// The most image embeddings a step computes
    /// (`max_num_encoder_input_tokens`), and
    pub max_num_encoder_input_tokens: usize,
    /// the space for them, in embeddings. Both 0 without images.
    pub encoder_cache_size: usize,
    /// Speculative decoding, if on. The KV cache must be laid out for it.
    pub spec: Option<SpecDecoding>,
}

/// `math.lcm` of two block sizes.
fn lcm(a: usize, b: usize) -> usize {
    fn gcd(a: usize, b: usize) -> usize {
        if b == 0 {
            a
        } else {
            gcd(b, a % b)
        }
    }
    a / gcd(a, b) * b
}

#[derive(Debug)]
pub struct Scheduler {
    config: SchedulerConfig,
    max_model_len: usize,
    max_num_scheduled_tokens: usize,
    max_num_active_reqs: usize,
    /// `mamba_block_size` when Mamba groups cache in `align` mode
    /// (`need_mamba_block_aligned_split`).
    mamba_align_block: Option<usize>,
    needs_kv_cache_zeroing: bool,
    kv: KvCacheManager,
    encoder_cache: EncoderCacheManager,
    /// Requests with an image whose identifier stands for another size.
    encoder_mismatches: BTreeSet<String>,
    requests: HashMap<String, Request>,
    waiting: VecDeque<String>,
    running: Vec<String>,
    finished_req_ids: BTreeSet<String>,
    reset_preempted_req_ids: BTreeSet<String>,
    /// Waiting requests that a step passed over (`deferred_waiting`).
    deferred: HashSet<String>,
    /// Whether the last step that could compute prompts left requests waiting
    /// that it had not passed over (`prefill_capacity_bound`).
    prefill_capacity_bound: bool,
    /// The steps with tokens so far (`num_executed_steps`), and
    num_executed_steps: usize,
    /// the last of them that computed a prompt (`last_prefill_step`); `None`
    /// if none did.
    last_prefill_step: Option<usize>,
    current_step: u64,
    totals: SchedulerTotals,
}

/// Counts since the start, for the server's metrics.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SchedulerTotals {
    /// Tokens of admitted requests that were looked up in the prefix cache.
    pub prefix_cache_queries: usize,
    /// Those of them that were found.
    pub prefix_cache_hits: usize,
    pub preemptions: usize,
    /// Tokens of prompts that finished steps have computed. Not a metric of
    /// the reference; the status page shows it.
    pub prefill_tokens: usize,
    pub drafts: DraftTotals,
}

impl Scheduler {
    pub fn new(
        config: SchedulerConfig,
        kv_config: KvCacheConfig,
        settings: &ManagerConfig,
    ) -> Result<Self, SchedError> {
        let max_model_len = settings.max_model_len;
        // `SchedulerConfig.verify_max_model_len`, and the fields' bounds.
        if config.max_num_seqs == 0 || config.max_num_batched_tokens == 0 {
            return Err(invalid(
                "max_num_seqs and max_num_batched_tokens must be positive",
            ));
        }
        if config.max_num_batched_tokens < max_model_len && !config.enable_chunked_prefill {
            return Err(invalid(format!(
                "max_num_batched_tokens ({}) is smaller than max_model_len ({max_model_len}) \
                 without chunked prefill",
                config.max_num_batched_tokens
            )));
        }
        if config.max_num_batched_tokens < config.max_num_seqs {
            return Err(invalid(format!(
                "max_num_batched_tokens ({}) must be at least max_num_seqs ({})",
                config.max_num_batched_tokens, config.max_num_seqs
            )));
        }
        let mut max_num_active_reqs = config.max_num_active_seqs.unwrap_or(config.max_num_seqs);
        if max_num_active_reqs == 0 || max_num_active_reqs > config.max_num_seqs {
            return Err(invalid(format!(
                "max_num_active_seqs ({max_num_active_reqs}) must be in 1..=max_num_seqs ({})",
                config.max_num_seqs
            )));
        }
        let mut totals = SchedulerTotals::default();
        if let Some(spec) = &config.spec {
            spec.check(config.max_num_batched_tokens)?;
            max_num_active_reqs =
                max_num_active_reqs.min(spec.max_num_seqs(config.max_num_batched_tokens));
            totals.drafts = DraftTotals::new(spec.num_tokens);
        }
        if config.long_prefill_token_threshold > max_model_len {
            return Err(invalid(format!(
                "long_prefill_token_threshold ({}) cannot be greater than max_model_len \
                 ({max_model_len})",
                config.long_prefill_token_threshold
            )));
        }
        if config.prefill_schedule_interval == 0 {
            return Err(invalid("prefill_schedule_interval must be positive"));
        }
        let max_num_scheduled_tokens = config
            .max_num_scheduled_tokens
            .unwrap_or(config.max_num_batched_tokens);
        if max_num_scheduled_tokens == 0 {
            return Err(invalid("max_num_scheduled_tokens must be positive"));
        }
        let mamba: Vec<(bool, usize)> = kv_config
            .groups
            .iter()
            .filter_map(|g| match g.kind {
                GroupKind::Mamba { align, .. } => Some((align, g.block_size)),
                _ => None,
            })
            .collect();
        let align = mamba.first().is_some_and(|&(align, _)| align);
        if mamba.iter().any(|&(a, _)| a != align) {
            return Err(SchedError::Unsupported(
                "Mamba groups in different cache modes".into(),
            ));
        }
        let mamba_align_block =
            align.then(|| mamba.iter().fold(1, |acc, &(_, size)| lcm(acc, size)));
        let needs_kv_cache_zeroing = kv_config.needs_kv_cache_zeroing;
        let kv = KvCacheManager::new(kv_config, settings)?;
        let encoder_cache = EncoderCacheManager::new(config.encoder_cache_size);
        Ok(Self {
            config,
            max_model_len,
            max_num_scheduled_tokens,
            max_num_active_reqs,
            mamba_align_block,
            needs_kv_cache_zeroing,
            kv,
            encoder_cache,
            encoder_mismatches: BTreeSet::new(),
            requests: HashMap::new(),
            waiting: VecDeque::new(),
            running: Vec::new(),
            finished_req_ids: BTreeSet::new(),
            reset_preempted_req_ids: BTreeSet::new(),
            deferred: HashSet::new(),
            prefill_capacity_bound: false,
            num_executed_steps: 0,
            last_prefill_step: None,
            current_step: 0,
            totals,
        })
    }

    pub fn totals(&self) -> &SchedulerTotals {
        &self.totals
    }

    /// `num_spec_tokens`: the drafts of a step.
    fn num_spec_tokens(&self) -> usize {
        self.config.spec.as_ref().map_or(0, |s| s.num_tokens)
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn max_num_scheduled_tokens(&self) -> usize {
        self.max_num_scheduled_tokens
    }

    pub fn max_num_active_reqs(&self) -> usize {
        self.max_num_active_reqs
    }

    /// The block size `align` splits chunks at, if Mamba groups cache in
    /// `align` mode.
    pub fn mamba_align_block(&self) -> Option<usize> {
        self.mamba_align_block
    }

    pub fn kv_cache_manager(&self) -> &KvCacheManager {
        &self.kv
    }

    pub fn encoder_cache(&self) -> &EncoderCacheManager {
        &self.encoder_cache
    }

    /// An unfinished request.
    pub fn request(&self, request_id: &str) -> Option<&Request> {
        self.requests.get(request_id)
    }

    /// Unfinished requests in no particular order.
    pub fn requests(&self) -> impl Iterator<Item = &Request> {
        self.requests.values()
    }

    pub fn running(&self) -> &[String] {
        &self.running
    }

    pub fn waiting(&self) -> impl Iterator<Item = &str> {
        self.waiting.iter().map(String::as_str)
    }

    /// Whether a plan is due: unfinished requests, or finished ones the
    /// worker has not heard of.
    pub fn has_requests(&self) -> bool {
        !self.running.is_empty() || !self.waiting.is_empty() || !self.finished_req_ids.is_empty()
    }

    /// Queues a new request (`add_request`).
    pub fn add_request(&mut self, mut req: Request) -> Result<(), SchedError> {
        if self.requests.contains_key(&req.request_id) {
            return Err(invalid(format!("duplicate request id {}", req.request_id)));
        }
        if req.num_prompt_tokens() == 0 || req.num_tokens() != req.num_prompt_tokens() {
            return Err(invalid(format!(
                "request {} needs a prompt and no outputs",
                req.request_id
            )));
        }
        if req.status != RequestStatus::Waiting {
            return Err(invalid(format!(
                "request {} is not waiting",
                req.request_id
            )));
        }
        // The engine's check of a new request (`_validate_model_input`): such
        // an image would never get its turn.
        let most = (self.config.encoder_cache_size).min(self.config.max_num_encoder_input_tokens);
        if let Some(image) = req.images().iter().find(|image| image.embeds() > most) {
            return Err(invalid(format!(
                "request {}: an image of {} embeddings exceeds the encoder cache of {most}",
                req.request_id,
                image.embeds()
            )));
        }
        req.draft_metrics = match &self.config.spec {
            Some(spec) if spec.metrics != DraftMetricsLevel::None => {
                Some(DraftMetrics::new(spec.num_tokens))
            }
            _ => None,
        };
        self.waiting.push_back(req.request_id.clone());
        self.requests.insert(req.request_id.clone(), req);
        Ok(())
    }

    /// Finishes requests from outside the scheduler, e.g. aborts
    /// (`finish_requests`): the ids that were unfinished, in the given
    /// order. (The reference goes through a set of the ids; with more than
    /// one id its order, and so the order of the freed blocks, is Python's
    /// set order.)
    pub fn finish_requests(
        &mut self,
        request_ids: &[&str],
        status: RequestStatus,
    ) -> Result<Vec<String>, SchedError> {
        if !status.is_finished() {
            return Err(invalid(format!("{status:?} is not a finished status")));
        }
        let mut valid: Vec<String> = Vec::new();
        for &id in request_ids {
            if valid.iter().any(|v| v == id) {
                continue;
            }
            if self
                .requests
                .get(id)
                .is_some_and(|r| !r.status.is_finished())
            {
                valid.push(id.to_owned());
            }
        }
        let running: HashSet<&str> = valid
            .iter()
            .filter(|id| self.requests[id.as_str()].status == RequestStatus::Running)
            .map(String::as_str)
            .collect();
        let waiting: HashSet<&str> = valid
            .iter()
            .map(String::as_str)
            .filter(|id| !running.contains(id))
            .collect();
        self.running.retain(|id| !running.contains(id.as_str()));
        self.waiting.retain(|id| !waiting.contains(id.as_str()));
        self.deferred.retain(|id| !waiting.contains(id.as_str()));
        for id in &valid {
            if let Some(req) = self.requests.get_mut(id) {
                req.status = status;
            }
            self.free_request(id);
        }
        Ok(valid)
    }

    /// `_free_request`: the worker learns of the end with the next plan.
    fn free_request(&mut self, request_id: &str) {
        self.finished_req_ids.insert(request_id.to_owned());
        self.kv.free(request_id);
        if let Some(req) = self.requests.remove(request_id) {
            self.encoder_cache.free(&req);
        }
    }

    /// `_preempt_request`: the request gives up its blocks and waits at the
    /// queue's head to be computed again. Output still in flight is stale:
    /// it is appended when it arrives, and the request waits for it.
    fn preempt_request(&mut self, request_id: &str) -> Result<(), SchedError> {
        let req = self
            .requests
            .get_mut(request_id)
            .ok_or_else(|| invalid(format!("no request {request_id} to preempt")))?;
        if req.status != RequestStatus::Running {
            return Err(invalid(format!(
                "only running requests can be preempted, {request_id} is {:?}",
                req.status
            )));
        }
        self.kv.free(request_id);
        self.encoder_cache.free(req);
        req.status = RequestStatus::Preempted;
        req.num_computed_tokens = 0;
        req.num_stale_output_tokens = req.num_in_flight_tokens;
        req.num_output_placeholders = 0;
        req.num_spec_tokens = 0;
        req.num_preemptions += 1;
        self.totals.preemptions += 1;
        self.waiting.push_front(request_id.to_owned());
        self.reset_preempted_req_ids.insert(request_id.to_owned());
        Ok(())
    }

    /// `_mamba_block_aligned_split`: clips a prefill chunk so that it ends
    /// where the Mamba state must be cached: at a block boundary, at the
    /// last cacheable boundary of the request, or at a shared-prefix
    /// junction. The prompt's last chunk is exempt from the alignment. A
    /// block wider than the prefill limit advances in sub-block chunks and
    /// re-aligns at the next boundary. (No partial-hash hits, prefill
    /// checkpoint blocks or eagle block drop in the port: the checkpoint at
    /// the prompt's partial tail and the internal checkpoint do not occur.)
    fn mamba_block_aligned_split(
        &self,
        req: &Request,
        num_new_tokens: usize,
        num_new_local_computed_tokens: usize,
        block_size: usize,
    ) -> usize {
        let start = req.num_computed_tokens + num_new_local_computed_tokens;
        // Resumed requests replay their outputs too.
        let prefill_end = req.num_prompt_tokens().max(req.num_tokens() - 1);
        if start >= prefill_end {
            return num_new_tokens;
        }
        // `get_mamba_prefill_checkpoint_position(num_tokens, block_size)`:
        // the last token is recomputed for its logits.
        let last_cache_position = (req.num_tokens() - 1) / block_size * block_size;
        let mut end = start + num_new_tokens;
        if end < prefill_end {
            let mut max_prefill_tokens = self.max_num_scheduled_tokens;
            let threshold = self.config.long_prefill_token_threshold;
            if threshold > 0 {
                max_prefill_tokens = max_prefill_tokens.min(threshold);
            }
            let aligned_end = end / block_size * block_size;
            if aligned_end > start || block_size <= max_prefill_tokens {
                end = aligned_end;
            }
        }
        let next_block_boundary = (start / block_size + 1) * block_size;
        let junction = req.shared_prefix_boundary;
        let stops = [
            // A chunk starting mid-block stops at the boundary.
            if start % block_size != 0 {
                next_block_boundary
            } else {
                0
            },
            last_cache_position,
            // A shared-prefix junction, floored to a block.
            if start < junction && junction < end {
                start + (junction - start) / block_size * block_size
            } else {
                0
            },
        ];
        end = stops
            .into_iter()
            .filter(|&s| start < s && s < end)
            .min()
            .unwrap_or(end);
        end.saturating_sub(start)
    }

    /// Whether this step computes no prompts, so that the decodes run
    /// undisturbed (`defer_prefills`).
    fn holds_prefills_back(&self) -> bool {
        // This is step `num_executed_steps + 1` if it computes anything.
        let is_early = self.last_prefill_step.is_some_and(|last| {
            self.num_executed_steps + 1 - last < self.config.prefill_schedule_interval
        });
        let decodes = |id: &String| self.requests.get(id).is_some_and(|r| !r.is_prefill_chunk);
        is_early && !self.prefill_capacity_bound && self.running.iter().any(decodes)
    }

    /// Plans a step (`schedule`): first the running requests in order,
    /// preempting from the back when the cache is full, then, if nobody was
    /// preempted, waiting requests from the front while slots, budget and
    /// blocks last.
    pub fn schedule(&mut self) -> Result<SchedulerOutput, SchedError> {
        self.current_step += 1;
        let mut token_budget = self.max_num_scheduled_tokens;
        let mut input_budget = self.config.max_num_batched_tokens;
        let mut encoder_budget = self.config.max_num_encoder_input_tokens;
        let mut scheduled_encoder_inputs: Vec<(String, Vec<usize>)> = Vec::new();
        let mut scheduled_new: Vec<String> = Vec::new();
        let mut scheduled_running: Vec<String> = Vec::new();
        let mut num_preempted = 0usize;
        let mut new_blocks_of: HashMap<String, KvBlocks> = HashMap::new();
        let mut num_scheduled: Vec<(String, usize)> = Vec::new();
        let num_spec_tokens = self.num_spec_tokens();
        let (num_lookahead_tokens, image_lookahead) = (self.config.spec.as_ref())
            .map_or((0, 0), |s| {
                (s.num_lookahead_tokens, s.num_prefill_lookahead_tokens)
            });
        let mut num_scheduled_drafts: Vec<(String, usize)> = Vec::new();
        // A drafter without a pass of its own always drafts.
        let mut drafts_needed = num_lookahead_tokens == 0;
        // Whether a running request is still in its prefill.
        let mut prefill_scheduled = false;
        // Whether a waiting request was admitted with a prompt to compute.
        let mut prefill_admitted = false;
        self.kv.new_step_starts();
        let defer_prefills = self.holds_prefills_back();

        let num_eligible_reqs = self.running.len() + self.waiting.len();
        let threshold = if self.config.enable_chunked_prefill && num_eligible_reqs > 1 {
            self.config.long_prefill_token_threshold
        } else {
            0
        };

        // The running requests.
        let mut req_index = 0;
        while req_index < self.running.len() && token_budget > 0 {
            if input_budget == 0 {
                break;
            }
            let id = self.running[req_index].clone();
            let req = self
                .requests
                .get(&id)
                .ok_or_else(|| invalid(format!("running request {id} is unknown")))?;
            // The token in flight reaches max_tokens, even if every draft of
            // its step is rejected: no extra step.
            if req.num_output_placeholders > 0
                && req.num_computed_tokens + 2
                    >= (req.num_prompt_tokens() + req.num_output_placeholders)
                        .saturating_add(req.stop.max_tokens)
            {
                req_index += 1;
                continue;
            }
            if self.current_step < req.next_decode_eligible_step
                || defer_prefills && req.is_prefill_chunk
            {
                req_index += 1;
                continue;
            }
            let mut n = (req.num_tokens() + req.num_spec_tokens + req.num_output_placeholders)
                .checked_sub(req.num_computed_tokens)
                .ok_or_else(|| invalid(format!("{id} computed past its tokens")))?;
            if 0 < threshold && threshold < n {
                n = threshold;
            }
            n = n.min(token_budget).min(input_budget);
            // One sampled token per step must still fit: the last steps
            // before the model's length verify fewer drafts.
            let room = self
                .max_model_len
                .checked_sub(req.num_computed_tokens + 1)
                .ok_or_else(|| invalid(format!("{id} computed past max_model_len")))?;
            n = n.min(room);
            if let Some(block_size) = self.mamba_align_block {
                n = self.mamba_block_aligned_split(req, n, 0, block_size);
            }
            let images = images::plan(
                &mut self.encoder_cache,
                req,
                req.num_computed_tokens,
                n,
                image_lookahead,
                encoder_budget,
            );
            if images.mismatch {
                self.encoder_mismatches.insert(id.clone());
            }
            n = images.num_new_tokens;
            if n == 0 {
                req_index += 1;
                continue;
            }
            let mut new_blocks = None;
            loop {
                let req = &self.requests[&id];
                let args = AllocateArgs {
                    num_lookahead_tokens,
                    ..AllocateArgs::default()
                };
                if let Some(blocks) = self.kv.allocate_slots(req, n, args)? {
                    new_blocks = Some(blocks);
                    break;
                }
                // The cache is full: preempt the last running request.
                let victim = self
                    .running
                    .pop()
                    .ok_or_else(|| invalid("no running request to preempt"))?;
                self.preempt_request(&victim)?;
                num_preempted += 1;
                if victim == id {
                    break;
                }
            }
            let Some(blocks) = new_blocks else {
                break;
            };
            if !images.inputs.is_empty() {
                images::allocate(&mut self.encoder_cache, &self.requests[&id], &images);
                encoder_budget = images.budget;
                scheduled_encoder_inputs.push((id.clone(), images.inputs));
            }
            let req = self
                .requests
                .get_mut(&id)
                .ok_or_else(|| invalid(format!("running request {id} is unknown")))?;
            prefill_scheduled |= req.is_prefill_chunk;
            drafts_needed |= !drafts::unused(req, req.num_computed_tokens, n);
            // The rows after the last sampled token are for drafts.
            let rows = (n + req.num_computed_tokens)
                .saturating_sub(req.num_tokens() + req.num_output_placeholders)
                .min(std::mem::take(&mut req.num_spec_tokens));
            if rows > 0 {
                num_scheduled_drafts.push((id.clone(), rows));
            }
            scheduled_running.push(id.clone());
            new_blocks_of.insert(id.clone(), blocks);
            num_scheduled.push((id, n));
            token_budget -= n;
            input_budget -= n;
            req_index += 1;
        }

        // The waiting requests, unless the cache is short.
        if num_preempted == 0 {
            let mut skipped: Vec<String> = Vec::new();
            loop {
                if self.running.len() >= self.max_num_active_reqs || token_budget == 0 {
                    break;
                }
                let Some(id) = self.waiting.front().cloned() else {
                    break;
                };
                if input_budget == 0 {
                    break;
                }
                let req = self
                    .requests
                    .get(&id)
                    .ok_or_else(|| invalid(format!("waiting request {id} is unknown")))?;
                // Output from before a preemption is still in flight.
                if req.num_stale_output_tokens > 0 {
                    self.waiting.pop_front();
                    self.deferred.insert(id.clone());
                    skipped.push(id);
                    continue;
                }
                let (hit, num_new_local_computed_tokens, num_computed_tokens) =
                    if req.num_computed_tokens == 0 {
                        let hit = self.kv.get_computed_blocks(req, None);
                        let n = hit.num_computed_tokens;
                        (Some(hit), n, n)
                    } else {
                        (None, 0, req.num_computed_tokens)
                    };
                let hit_blocks = match hit {
                    Some(hit) => {
                        if let Some(r) = self.requests.get_mut(&id) {
                            r.shared_prefix_boundary = hit.shared_prefix_boundary;
                        }
                        Some(hit.blocks)
                    }
                    None => None,
                };
                let req = &self.requests[&id];
                // A single token is a decode.
                let has_prompt = num_computed_tokens + 1 < req.num_tokens();
                if defer_prefills && has_prompt {
                    break;
                }
                let request_token_budget = token_budget.min(input_budget);
                let mut n = req
                    .num_tokens()
                    .checked_sub(num_computed_tokens)
                    .ok_or_else(|| invalid(format!("{id}: hit past its tokens")))?;
                // A single token, next to decodes or after a prefix hit, gets
                // the rows of a decode, if a sampled token still fits.
                let rows = 1 + num_spec_tokens;
                let mut padded = num_spec_tokens > 0
                    && n == 1
                    && !prefill_scheduled
                    && (!scheduled_running.is_empty() || num_computed_tokens > 0)
                    && num_computed_tokens + rows < self.max_model_len;
                if padded {
                    // Rather later than without the rows.
                    if rows > request_token_budget {
                        break;
                    }
                    n = rows;
                }
                if 0 < threshold && threshold < n {
                    n = threshold;
                }
                if !self.config.enable_chunked_prefill && n > request_token_budget {
                    break;
                }
                n = n.min(request_token_budget);
                if n == 0 {
                    return Err(invalid(format!("{id}: nothing to schedule")));
                }
                if let Some(block_size) = self.mamba_align_block {
                    n = self.mamba_block_aligned_split(
                        req,
                        n,
                        num_new_local_computed_tokens,
                        block_size,
                    );
                    if n == 0 {
                        break;
                    }
                    if padded && n != rows {
                        n = 1;
                        padded = false;
                    }
                }
                let images = images::plan(
                    &mut self.encoder_cache,
                    req,
                    num_computed_tokens,
                    n,
                    image_lookahead,
                    encoder_budget,
                );
                if images.mismatch {
                    self.encoder_mismatches.insert(id.clone());
                }
                n = images.num_new_tokens;
                // Without chunks an image that has to wait holds back the
                // whole prompt.
                if !self.config.enable_chunked_prefill
                    && !req.images().is_empty()
                    && 0 < n
                    && n < req.num_tokens() - num_computed_tokens
                {
                    self.encoder_cache.free(req);
                    n = 0;
                }
                if n == 0 {
                    // Its images have no space: the requests behind it go on.
                    self.waiting.pop_front();
                    self.deferred.insert(id.clone());
                    skipped.push(id);
                    continue;
                }
                let args = AllocateArgs {
                    num_new_computed_tokens: num_new_local_computed_tokens,
                    new_computed_blocks: hit_blocks.as_deref(),
                    num_lookahead_tokens,
                    delay_cache_blocks: false,
                    full_sequence_must_fit: self.config.scheduler_reserve_full_isl,
                    reserved_blocks: 0,
                    has_scheduled_reqs: !self.running.is_empty(),
                };
                if self.kv.allocate_slots(req, n, args)?.is_none() {
                    self.encoder_cache.free(req);
                    break;
                }
                if !images.inputs.is_empty() {
                    images::allocate(&mut self.encoder_cache, req, &images);
                    encoder_budget = images.budget;
                    scheduled_encoder_inputs.push((id.clone(), images.inputs));
                }
                // Counted at admission, and only for the first one.
                if hit_blocks.is_some()
                    && req.num_preemptions == 0
                    && self.kv.prefix_cache_lookup_enabled(req)
                {
                    self.totals.prefix_cache_queries += req.num_tokens();
                    self.totals.prefix_cache_hits += num_new_local_computed_tokens;
                }
                self.waiting.pop_front();
                self.deferred.remove(&id);
                self.running.push(id.clone());
                prefill_admitted |= has_prompt;
                let req = self
                    .requests
                    .get_mut(&id)
                    .ok_or_else(|| invalid(format!("waiting request {id} is unknown")))?;
                if !matches!(
                    req.status,
                    RequestStatus::Waiting | RequestStatus::Preempted
                ) {
                    return Err(invalid(format!("{id}: invalid status {:?}", req.status)));
                }
                req.status = RequestStatus::Running;
                req.num_computed_tokens = num_computed_tokens;
                drafts_needed |= !drafts::unused(req, num_computed_tokens, n);
                if padded {
                    num_scheduled_drafts.push((id.clone(), num_spec_tokens));
                }
                // The first prefill counts, not one after a preemption.
                if req.num_preemptions == 0 {
                    req.prefill_stats = Some(PrefillStats {
                        num_prompt_tokens: req.num_prompt_tokens(),
                        num_cached_tokens: num_new_local_computed_tokens,
                        num_cache_creation_tokens: 0,
                    });
                }
                scheduled_new.push(id.clone());
                new_blocks_of.insert(id.clone(), self.kv.get_blocks(&id));
                num_scheduled.push((id, n));
                token_budget -= n;
                input_budget -= n;
            }
            // Skipped requests keep their places.
            for id in skipped.into_iter().rev() {
                self.waiting.push_front(id);
            }
            if !defer_prefills {
                self.prefill_capacity_bound = self.waiting.len() > self.deferred.len();
            }
        }

        let total_num_scheduled_tokens = num_scheduled.iter().map(|(_, n)| n).sum();
        self.num_executed_steps += usize::from(total_num_scheduled_tokens > 0);
        if prefill_scheduled || prefill_admitted {
            self.last_prefill_step = Some(self.num_executed_steps);
        }
        debug_assert!(total_num_scheduled_tokens <= self.max_num_scheduled_tokens);
        debug_assert!(self.running.len() <= self.config.max_num_seqs);
        let scheduled_new_reqs = scheduled_new
            .iter()
            .map(|id| {
                let req = &self.requests[id];
                NewRequestData {
                    req_id: id.clone(),
                    prefill_token_ids: req.all_token_ids().to_vec(),
                    block_ids: new_blocks_of.remove(id).unwrap_or_default(),
                    num_computed_tokens: req.num_computed_tokens,
                }
            })
            .collect();
        let scheduled_cached_reqs = scheduled_running
            .iter()
            .map(|id| {
                let req = &self.requests[id];
                let blocks = new_blocks_of.remove(id).unwrap_or_default();
                CachedRequestData {
                    req_id: id.clone(),
                    new_block_ids: blocks.iter().any(|g| !g.is_empty()).then_some(blocks),
                    num_computed_tokens: req.num_computed_tokens,
                    num_output_tokens: req.num_output_tokens() + req.num_output_placeholders,
                }
            })
            .collect();
        // Only KV connectors read the boundary states.
        self.kv.take_boundary_state_offloads();
        let zero = self.kv.take_new_block_ids();
        let new_block_ids_to_zero =
            (self.needs_kv_cache_zeroing && !zero.is_empty()).then_some(zero);
        let output = SchedulerOutput {
            scheduled_new_reqs,
            scheduled_cached_reqs,
            num_scheduled_tokens: num_scheduled,
            total_num_scheduled_tokens,
            num_scheduled_drafts,
            skip_drafts: !drafts_needed,
            preempted_req_ids: std::mem::take(&mut self.reset_preempted_req_ids),
            finished_req_ids: std::mem::take(&mut self.finished_req_ids),
            scheduled_encoder_inputs,
            free_encoder_mm_hashes: self.encoder_cache.take_freed(),
            new_block_ids_to_zero,
        };

        // `_update_after_schedule`: the scheduled tokens count as computed
        // and in flight; a request past its last chunk gets placeholders for
        // the token being sampled and the drafts being verified, and its next
        // step verifies the drafts made in this one.
        let mut drafts = output.num_scheduled_drafts.iter().peekable();
        for (id, n) in &output.num_scheduled_tokens {
            let rows = drafts.next_if(|(of, _)| of == id).map_or(0, |(_, n)| *n);
            let req = self
                .requests
                .get_mut(id)
                .ok_or_else(|| invalid(format!("scheduled request {id} is unknown")))?;
            req.num_computed_tokens += n;
            req.num_in_flight_tokens += n;
            req.is_prefill_chunk =
                req.num_computed_tokens < req.num_tokens() + req.num_output_placeholders;
            if !req.is_prefill_chunk {
                req.num_output_placeholders += 1 + rows;
                req.num_spec_tokens = num_spec_tokens;
                req.next_decode_eligible_step = self.current_step + 1;
            }
        }
        Ok(output)
    }

    /// Takes a step's output back (`update_from_output`): takes back the
    /// rejected drafts, appends the sampled tokens, checks them for a stop,
    /// publishes the states the step completed and frees finished requests.
    /// Returns the outputs in plan order, then those of requests that cannot
    /// go on.
    pub fn update_from_output(
        &mut self,
        scheduler_output: &SchedulerOutput,
        model_output: &ModelRunnerOutput,
    ) -> Result<Vec<EngineCoreOutput>, SchedError> {
        let rows: HashMap<&str, usize> = model_output
            .req_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();
        let mut stopped_running: HashSet<String> = HashSet::new();
        let mut stopped_preempted: HashSet<String> = HashSet::new();
        let mut outputs = Vec::new();
        let detailed = (self.config.spec.as_ref())
            .is_some_and(|spec| spec.metrics == DraftMetricsLevel::Detailed);
        let mut drafts = scheduler_output.num_scheduled_drafts.iter().peekable();
        for (id, num_tokens_scheduled) in &scheduler_output.num_scheduled_tokens {
            let num_drafts = drafts.next_if(|(of, _)| of == id).map_or(0, |(_, n)| *n);
            // Finished (and aborted) requests are gone.
            let Some(req) = self.requests.get_mut(id) else {
                continue;
            };
            let computed = |req: &Request| {
                let computed = req.num_computed_tokens;
                let computed = computed.saturating_sub(req.num_in_flight_tokens);
                computed.min(req.num_prompt_tokens())
            };
            let before = computed(req);
            req.num_in_flight_tokens = req
                .num_in_flight_tokens
                .checked_sub(*num_tokens_scheduled)
                .ok_or_else(|| invalid(format!("{id}: more tokens back than in flight")))?;
            self.totals.prefill_tokens += computed(req) - before;
            let mut stale = false;
            if req.num_stale_output_tokens > 0 {
                stale = true;
                req.num_stale_output_tokens = req
                    .num_stale_output_tokens
                    .checked_sub(*num_tokens_scheduled)
                    .ok_or_else(|| invalid(format!("{id}: stale share underflow")))?;
            }
            if req.status.is_finished() {
                continue;
            }
            let row = *rows
                .get(id.as_str())
                .ok_or_else(|| invalid(format!("{id} has no row in the worker's output")))?;
            let mut new_token_ids = if model_output.sampled_token_ids.is_empty() {
                Vec::new()
            } else {
                model_output
                    .sampled_token_ids
                    .get(row)
                    .cloned()
                    .ok_or_else(|| invalid(format!("{id}: no sampled row {row}")))?
            };
            if num_drafts > 0 && !new_token_ids.is_empty() {
                let accepted = new_token_ids.len() - 1;
                let rejected = num_drafts.checked_sub(accepted).ok_or_else(|| {
                    invalid(format!("{id}: {accepted} drafts accepted of {num_drafts}"))
                })?;
                // The preemption that made an output stale has taken back
                // the step as a whole.
                if !stale {
                    let back = |count: usize| {
                        count.checked_sub(rejected).ok_or_else(|| {
                            invalid(format!("{id}: {rejected} drafts rejected of {count} rows"))
                        })
                    };
                    req.num_computed_tokens = back(req.num_computed_tokens)?;
                    req.num_output_placeholders = back(req.num_output_placeholders)?;
                }
                self.totals.drafts.observe(num_drafts, accepted);
                if let Some(metrics) = &mut req.draft_metrics {
                    metrics.observe(num_drafts, accepted, detailed);
                }
            }
            // The step is done: images whose tokens are all in the KV cache
            // are no longer needed.
            let done = (req.num_computed_tokens).saturating_sub(req.num_output_placeholders);
            self.encoder_cache.free_before(req, done);
            let status_before_stop = req.status;
            let mut stopped = false;
            if !new_token_ids.is_empty() {
                let has_output_placeholders = req.num_output_placeholders > 0;
                stopped =
                    update_request_with_output(req, &mut new_token_ids, stale, self.max_model_len)?;
                if !stale && status_before_stop == RequestStatus::Running && has_output_placeholders
                {
                    // Publish the states the step completed.
                    let computed = req
                        .num_computed_tokens
                        .checked_sub(req.num_in_flight_tokens)
                        .ok_or_else(|| invalid(format!("{id}: in flight past computed")))?;
                    self.kv.cache_blocks(req, computed);
                }
            }
            let emit = !new_token_ids.is_empty() || stopped;
            let finish_reason = if stopped {
                req.status.finish_reason()
            } else {
                None
            };
            let stop_reason = req.stop_reason;
            let draft_metrics = if stopped {
                req.draft_metrics.take()
            } else {
                None
            };
            let mut prefill_stats = None;
            if emit {
                prefill_stats = req.prefill_stats.take();
                if let Some(stats) = &mut prefill_stats {
                    let cached = self.kv.estimate_cached_tokens(id);
                    stats.num_cache_creation_tokens = cached
                        .min(stats.num_prompt_tokens)
                        .saturating_sub(stats.num_cached_tokens);
                }
            }
            if stopped {
                self.free_request(id);
                if status_before_stop == RequestStatus::Running {
                    stopped_running.insert(id.clone());
                } else {
                    stopped_preempted.insert(id.clone());
                }
            }
            if emit {
                outputs.push(EngineCoreOutput {
                    request_id: id.clone(),
                    new_token_ids,
                    finish_reason,
                    stop_reason,
                    prefill_stats,
                    draft_metrics,
                    row: Some(row),
                });
            }
        }
        if !stopped_running.is_empty() {
            self.running.retain(|id| !stopped_running.contains(id));
        }
        if !stopped_preempted.is_empty() {
            self.waiting.retain(|id| !stopped_preempted.contains(id));
            self.deferred.retain(|id| !stopped_preempted.contains(id));
        }
        let mismatches = std::mem::take(&mut self.encoder_mismatches);
        let ids: Vec<&str> = mismatches.iter().map(String::as_str).collect();
        let status = RequestStatus::FinishedError;
        for request_id in self.finish_requests(&ids, status)? {
            outputs.push(EngineCoreOutput {
                request_id,
                new_token_ids: Vec::new(),
                finish_reason: status.finish_reason(),
                stop_reason: None,
                prefill_stats: None,
                draft_metrics: None,
                row: None,
            });
        }
        Ok(outputs)
    }
}

/// `_update_request_with_output`: appends the tokens one by one until one
/// stops the request, drops those after it, and resolves the placeholders
/// of the returned tokens (stale output had its placeholders dropped with
/// the preemption). Returns whether the request stopped.
fn update_request_with_output(
    req: &mut Request,
    new_token_ids: &mut Vec<u32>,
    is_stale: bool,
    max_model_len: usize,
) -> Result<bool, SchedError> {
    let num_new_tokens = new_token_ids.len();
    let mut stopped = false;
    for (i, &token) in new_token_ids.iter().enumerate() {
        req.append_output_token_ids(&[token]);
        if let Some((status, stop_reason)) = check_stop(req, max_model_len) {
            req.status = status;
            req.stop_reason = stop_reason;
            stopped = true;
            let num_new = i + 1;
            // The computed tokens cover all new tokens but the last one.
            if !is_stale {
                req.num_computed_tokens -= num_new_tokens - num_new;
            }
            new_token_ids.truncate(num_new);
            break;
        }
    }
    if !is_stale && req.num_output_placeholders > 0 {
        req.num_output_placeholders = req
            .num_output_placeholders
            .checked_sub(num_new_tokens)
            .ok_or_else(|| invalid(format!("{}: more tokens than placeholders", req.request_id)))?;
    }
    Ok(stopped)
}
