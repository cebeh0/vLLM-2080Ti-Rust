// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The GPU model runner's sampler (`v1/worker/gpu/sample/sampler.py`) as
//! the route configures it: `raw_logprobs`, float32 Gumbel noise, no
//! sampling mask, no custom logits processors, no watermark, no NaN count.
//!
//! One step: if any request of the batch needs it, copy the logits to
//! float32 and apply logit bias (with allowed tokens and the min-tokens
//! mask), penalties, bad words and the thinking budget, then temperature
//! and min-p. Then either FlashInfer's top-k/top-p sampler (when the route
//! uses it and every request of the batch is random, unseeded and filtered)
//! or top-k/top-p masking and Gumbel-max sampling. Logprobs come from the
//! raw logits.
//!
//! A request can have its output forced (`trace_replay.py`): its tokens
//! replace the sampled ones before the logprobs are computed.
//!
//! A step with drafts takes [`Sampler::verify`] ([`rejection`]) instead, for
//! the whole batch.

pub mod bad_words;
pub mod buffers;
pub mod flashinfer;
pub mod gumbel;
pub mod logit_bias;
pub mod logprob;
pub mod params;
pub mod penalties;
pub mod rejection;
pub mod requests;
pub mod states;
pub mod thinking_budget;
pub mod topk_topp;

use vllm_sys::{Arg, DType, Device, Error, Result, Tensor};

pub use gumbel::gumbel_sample;
pub use logprob::{compute_topk_scores, Logprobs, TokenIdColumns};
pub use params::{RequestedSampling, SamplingDefaults, SamplingParams};
pub use rejection::VerifiedOutput;
pub use thinking_budget::ReasoningMarkers;

use bad_words::BadWordsState;
use buffers::len_i64;
use flashinfer::{FlashInferSampler, PhiloxGenerator};
use logit_bias::LogitBiasState;
use logprob::LogprobTokenIdsState;
use penalties::PenaltiesState;
use requests::RequestTokens;
use states::{SamplingStates, NO_LOGPROBS};
use thinking_budget::ThinkingBudgetState;
use topk_topp::TopKTopPCache;

use crate::input_batch::{post_update, StepResult};
use crate::ops;
use crate::runtime::Runtime;

/// What the sampler of one rank is built for.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SamplerConfig {
    pub max_num_reqs: usize,
    pub max_model_len: usize,
    pub vocab_size: i64,
    /// `ModelConfig.seed` (0 on the route): seeds unseeded requests and the
    /// FlashInfer generator.
    pub engine_seed: u64,
    /// `flashinfer_sampler_supported()`: on for the FP8-KV route, off where
    /// the route sets `VLLM_USE_FLASHINFER_SAMPLER=0` (NVFP4-KV).
    pub use_flashinfer: bool,
    /// The reasoning parser's markers; `None` disables the thinking budget.
    pub reasoning: Option<ReasoningMarkers>,
    /// `num_speculative_tokens`: the most drafts of a request in a step; 0
    /// without speculative decoding.
    pub num_spec_tokens: usize,
}

/// One step's logits rows. A request has one row, or with drafts one for
/// the token before them and one for each.
#[derive(Debug)]
pub struct StepRows {
    /// The requests' slots in batch order (`idx_mapping_np`).
    pub slots: Vec<usize>,
    /// int64 `[requests]`: the slots.
    pub idx_mapping: Tensor,
    /// int64 `[rows]`: each row's slot. `idx_mapping` itself with one row
    /// per request.
    pub expanded_idx_mapping: Tensor,
    /// int32 `[rows]`: the row's place among its request's.
    pub expanded_local_pos: Tensor,
    /// int64 `[rows]`: `positions[logits_indices]`.
    pub pos: Tensor,
    /// int32 `[rows]`: `input_ids[logits_indices]`. A processor counts those
    /// of a request's earlier rows as its output.
    pub input_ids: Tensor,
}

impl StepRows {
    /// The rows of `slots` in a step without drafts, whose last scheduled
    /// tokens are `input_ids` at `positions`.
    pub fn new(
        slots: Vec<usize>,
        positions: &[i64],
        input_ids: &[i64],
        device: Device,
    ) -> Result<Self> {
        if positions.len() != slots.len() || input_ids.len() != slots.len() {
            return Err(Error::new("one position and input token per request"));
        }
        let rows = len_i64(slots.len())?;
        let idx: Vec<i64> = slots.iter().map(|&s| len_i64(s)).collect::<Result<_>>()?;
        let ids = input_ids
            .iter()
            .map(|&t| {
                i32::try_from(t).map_err(|_| Error::new(format!("token id {t} out of range")))
            })
            .collect::<Result<Vec<i32>>>()?;
        let idx_mapping = Tensor::from_slice_async(&idx, &[rows], device)?;
        Ok(Self {
            slots,
            expanded_idx_mapping: idx_mapping.shallow_clone()?,
            idx_mapping,
            expanded_local_pos: ops::full(&[rows], 0.0, DType::I32, device)?,
            pos: Tensor::from_slice_async(positions, &[rows], device)?,
            input_ids: Tensor::from_slice_async(&ids, &[rows], device)?,
        })
    }
}

/// `SamplerOutput` of one step.
#[derive(Debug)]
pub struct SamplerOutput {
    /// int64 `[rows]`: the output tokens.
    pub sampled: Tensor,
    /// int64 `[rows]`: the tokens drawn; `sampled` itself unless one was
    /// forced.
    pub drawn: Tensor,
    pub logprobs: Option<Logprobs>,
    /// The logits the token was sampled from: the raw logits when no
    /// request needs processing, else float32 after processing, and on the
    /// Gumbel path also after top-k/top-p masking.
    pub processed_logits: Tensor,
    /// Whether the FlashInfer sampler drew the tokens (else the Gumbel
    /// path).
    pub fused: bool,
}

#[derive(Debug)]
pub struct Sampler {
    pub requests: RequestTokens,
    pub states: SamplingStates,
    logit_bias: LogitBiasState,
    penalties: PenaltiesState,
    bad_words: BadWordsState,
    thinking_budget: ThinkingBudgetState,
    logprob_token_ids: LogprobTokenIdsState,
    needs_logits_processing: Vec<bool>,
    /// Whether a slot's request can have logits of -inf after processing.
    may_mask_logits: Vec<bool>,
    topk_topp: TopKTopPCache,
    flashinfer: Option<FlashInferSampler>,
    num_spec_tokens: usize,
}

/// `torch.empty_like(logits, dtype=torch.float32).copy_(logits)`.
fn float32_copy(logits: &Tensor) -> Result<Tensor> {
    let out = ops::call_tensor(
        "aten::empty_like",
        "",
        &[
            Arg::Tensor(logits),
            Arg::ScalarType(DType::F32),
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
        ],
    )?;
    ops::copy_(&out, logits, false)?;
    Ok(out)
}

/// `apply_trace_tokens`: `sampled` `[rows]` with the forced tokens in
/// place.
fn force_tokens(sampled: &Tensor, forced: &[Option<i64>]) -> Result<Tensor> {
    if forced.iter().all(Option::is_none) {
        return sampled.shallow_clone();
    }
    let mut tokens = sampled.to_vec::<i64>()?;
    if tokens.len() != forced.len() {
        return Err(Error::new(format!(
            "forced tokens for {} of {} rows",
            forced.len(),
            tokens.len()
        )));
    }
    for (token, forced) in tokens.iter_mut().zip(forced) {
        *token = forced.unwrap_or(*token);
    }
    Tensor::from_slice(&tokens, &sampled.sizes()?, sampled.device()?)
}

impl Sampler {
    pub fn new(config: &SamplerConfig, device: Device) -> Result<Self> {
        let slots = config.max_num_reqs;
        let flashinfer = config.use_flashinfer.then(|| {
            FlashInferSampler::new(PhiloxGenerator::new(i64::from_ne_bytes(
                config.engine_seed.to_ne_bytes(),
            )))
        });
        Ok(Self {
            requests: RequestTokens::new(
                slots,
                config.max_model_len,
                config.num_spec_tokens,
                device,
            )?,
            states: SamplingStates::new(slots, config.vocab_size, config.engine_seed, device)?,
            logit_bias: LogitBiasState::new(slots, device)?,
            penalties: PenaltiesState::new(slots, config.vocab_size, device)?,
            bad_words: BadWordsState::new(slots, device)?,
            thinking_budget: ThinkingBudgetState::new(slots, config.reasoning.as_ref(), device)?,
            logprob_token_ids: LogprobTokenIdsState::new(slots, device)?,
            needs_logits_processing: vec![false; slots],
            may_mask_logits: vec![false; slots],
            topk_topp: TopKTopPCache::default(),
            flashinfer,
            num_spec_tokens: config.num_spec_tokens,
        })
    }

    /// `RequestState.add_request` and `Sampler.add_request` of a request in
    /// `slot`: `all_token_ids` are its prefill (prompt plus any earlier
    /// output), of which the first `prompt_len` are the prompt and the first
    /// `num_computed_tokens` are computed. `params` must be finalized.
    pub fn add_request(
        &mut self,
        slot: usize,
        params: &SamplingParams,
        prompt_len: usize,
        all_token_ids: &[i64],
        num_computed_tokens: usize,
    ) -> Result<()> {
        self.requests
            .add_request(slot, prompt_len, all_token_ids, num_computed_tokens)?;
        let needs_processing = self.states.add_request(slot, params)?;
        let mut may_mask = self.states.masks_logits(slot);
        may_mask |= self.thinking_budget.add_request(slot, params);
        // The built-in processors in pipeline order.
        may_mask |= self.logit_bias.add_request(slot, params, &self.requests)?;
        may_mask |= self.penalties.add_request(slot, params);
        may_mask |= self.bad_words.add_request(slot, params)?;
        self.needs_logits_processing[slot] = needs_processing || may_mask;
        self.may_mask_logits[slot] = may_mask;
        self.logprob_token_ids.add_request(slot, params)
    }

    /// `RequestState.apply_staged_writes` and `Sampler.apply_staged_writes`,
    /// before the step's forward.
    pub fn apply_staged_writes(&mut self, rt: &Runtime) -> Result<()> {
        self.requests.apply_staged_writes()?;
        self.states.apply_staged_writes()?;
        self.logit_bias.apply_staged_writes()?;
        self.penalties.apply_staged_writes(rt, &self.requests)?;
        self.bad_words.apply_staged_writes()?;
        self.thinking_budget.apply_staged_writes()?;
        self.logprob_token_ids.apply_staged_writes()
    }

    /// `post_update`: the requests of a batch go on with what the step
    /// sampled, their accepted drafts and the token after them.
    pub fn post_update(&self, rt: &Runtime, step: &StepResult<'_>) -> Result<()> {
        post_update(rt, &self.requests, self.penalties.output_bin_counts(), step)
    }

    /// `get_logprobs_dims`: `(num_logprobs, max_per_req_token_ids)`, or
    /// `None` when no request of the batch wants logprobs.
    fn logprobs_dims(&self, slots: &[usize]) -> Option<(i64, i32)> {
        let max_num_logprobs = self.states.max_num_logprobs(slots);
        let max_token_ids = self.logprob_token_ids.max_num_token_ids(slots);
        if max_num_logprobs == NO_LOGPROBS && max_token_ids == 0 {
            return None;
        }
        let num_logprobs = if max_num_logprobs == NO_LOGPROBS {
            0
        } else {
            i64::from(max_num_logprobs)
        };
        Some((num_logprobs, max_token_ids))
    }

    /// `Sampler.__call__`: the token of each row of `logits` `[rows,
    /// vocab]` and, if any request asked, their logprobs. `forced` holds
    /// per row the token to output instead of the drawn one; empty when no
    /// request has any.
    pub fn sample(
        &mut self,
        rt: &Runtime,
        logits: &Tensor,
        rows: &StepRows,
        forced: &[Option<i64>],
    ) -> Result<SamplerOutput> {
        let dims = self.logprobs_dims(&rows.slots);
        let processed = self.apply_sampling_params(rt, logits, rows)?;
        let vocab_size = *logits
            .sizes()?
            .last()
            .ok_or_else(|| Error::new("logits without a vocabulary dimension"))?;
        let (top_k, top_p, has_topp_only_rows) =
            self.states
                .get_top_k_top_p(&rows.expanded_idx_mapping, &rows.slots, vocab_size)?;
        // No fused sampler if no request filters, any is greedy or any has
        // its own seed (raw logprobs never rule it out).
        let fused_eligible = !((top_k.is_none() && top_p.is_none())
            || self.states.any_greedy(&rows.slots)
            || self.states.any_explicit_seed(&rows.slots));
        let (drawn, processed, fused) = match (&mut self.flashinfer, fused_eligible) {
            (Some(fused), true) => {
                let sampled = fused.sample(&processed, top_k.as_ref(), top_p.as_ref())?;
                (sampled, processed, true)
            }
            _ => {
                let processed = topk_topp::apply_top_k_top_p(
                    rt,
                    &mut self.topk_topp,
                    &processed,
                    top_k.as_ref(),
                    top_p.as_ref(),
                    has_topp_only_rows,
                )?;
                let sampled = gumbel_sample(
                    rt,
                    &processed,
                    &rows.expanded_idx_mapping,
                    self.states.temperature.gpu(),
                    self.states.seeds.gpu(),
                    &rows.pos,
                )?;
                (sampled, processed, false)
            }
        };
        let sampled = force_tokens(&drawn, forced)?;
        let logprobs = match dims {
            None => None,
            Some((num_logprobs, max_per_req_token_ids)) => Some(compute_topk_scores(
                rt,
                logits,
                num_logprobs,
                &sampled,
                Some(TokenIdColumns {
                    state: &self.logprob_token_ids,
                    expanded_idx_mapping: &rows.expanded_idx_mapping,
                    max_per_req_token_ids,
                }),
            )?),
        };
        Ok(SamplerOutput {
            sampled,
            drawn,
            logprobs,
            processed_logits: processed,
            fused,
        })
    }

    /// `apply_sampling_params(..., skip_top_k_top_p=True)`: the logits with
    /// every stage before top-k/top-p applied, or `logits` itself when no
    /// request needs processing.
    pub fn apply_sampling_params(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        rows: &StepRows,
    ) -> Result<Tensor> {
        let slots = &rows.slots;
        if !slots.iter().any(|&s| self.needs_logits_processing[s]) {
            return logits.shallow_clone();
        }
        let logits = float32_copy(logits)?;
        let idx = &rows.expanded_idx_mapping;
        self.logit_bias.apply(rt, &logits, rows)?;
        self.penalties.apply(rt, &logits, rows)?;
        self.bad_words.apply(rt, &logits, rows, &self.requests)?;
        // Forcing runs last so no processor can overwrite the forced end
        // marker.
        self.thinking_budget
            .apply(rt, &logits, rows, &self.requests)?;
        self.states.apply_temperature(rt, &logits, idx, slots)?;
        self.states.apply_min_p(rt, &logits, idx, slots)?;
        Ok(logits)
    }

    /// The FlashInfer generator, if the sampler uses FlashInfer.
    pub fn flashinfer_generator(&mut self) -> Option<&mut PhiloxGenerator> {
        self.flashinfer.as_mut().map(|f| &mut f.generator)
    }
}
