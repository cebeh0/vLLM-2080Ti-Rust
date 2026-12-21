// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Generation of one request at a time on one TP rank, as the reference's
//! scheduler and model runner v2 run the parity route (`max_num_seqs` 1,
//! chunked prefill, no prefix caching, no speculative decoding): each step
//! schedules `min(remaining prompt, budget)` tokens, then one token per
//! step; allocates and zeroes the request's blocks; prepares the step's
//! inputs and metadata; runs the model; and samples only when the prompt is
//! complete (the reference also samples earlier chunks but discards the
//! result). The sampler is the reference's ([`Sampler`]) with one slot;
//! the stop checks are the engine's ([`check_stop`]). Every rank runs the
//! same steps; the sampled tokens agree because the logits are
//! all-gathered and every rank's sampler draws the same numbers.

use std::time::Instant;

use sha2::{Digest, Sha256};
use vllm_model::gdn::{GdnMetadata, GdnRequest};
use vllm_model::model::{ModelStep, TextModel};
use vllm_model::ngram::ngram_context;
use vllm_model::ple::{PleMetadata, PleRequest};
use vllm_model::qsa::{text_rope_positions, QsaMetadata, QsaRequest};
use vllm_model::sampler::{
    compute_topk_scores, Logprobs, Sampler, SamplerConfig, SamplingParams, StepRows,
};
use vllm_model::Runtime;
use vllm_sys::dist::{GroupCommunicator, TpCommunicator};
use vllm_sys::{Error, Result, Tensor};

use crate::blocks::{BlockPools, RequestBlocks};
use crate::kv_cache::{GroupRole, KvCache};
use crate::parity::FinishReason;
use crate::sample::served_entries;
use crate::stop::{check_stop, Finished};

/// The sampler's slot: `max_num_seqs` is 1 on the route.
const SLOT: usize = 0;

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
    /// The sampler; `max_num_reqs` must be 1.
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
    /// sha256 of the bytes of the logits the token was drawn from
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

/// The runner of one rank.
#[derive(Debug)]
pub struct Runner<'m, 'w, 'c> {
    model: &'m TextModel<'w, 'c>,
    rt: &'m Runtime,
    comm: &'m TpCommunicator,
    /// This rank's DCP group, with decode context parallelism.
    dcp: Option<&'m GroupCommunicator>,
    kv: KvCache,
    pools: BlockPools,
    sampler: Sampler,
    config: RunnerConfig,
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

/// The finish reason the API reports for an engine stop.
fn finish_reason(finished: Finished) -> FinishReason {
    match finished {
        Finished::Eos | Finished::StopToken(_) => FinishReason::Stop,
        Finished::Length => FinishReason::Length,
        Finished::Repetition => FinishReason::Repetition,
    }
}

/// The input processor's `max_tokens` for a request without one.
fn max_tokens(params: &SamplingParams, prompt_len: i64, max_model_len: i64) -> i64 {
    params.max_tokens.unwrap_or(max_model_len - prompt_len)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// The served top logprobs of the first row of `scores`.
fn served(scores: &Logprobs, num_logprobs: i64) -> Result<Vec<(i64, f64)>> {
    let ids = scores.token_ids.to_vec::<i64>()?;
    let logprobs = scores.logprobs.to_vec::<f32>()?;
    Ok(served_entries(&ids, &logprobs, num_logprobs))
}

impl<'m, 'w, 'c> Runner<'m, 'w, 'c> {
    pub fn new(
        model: &'m TextModel<'w, 'c>,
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
        if config.sampler.max_num_reqs != 1
            || i64::try_from(config.sampler.max_model_len).ok() != Some(config.max_model_len)
        {
            return Err(Error::new(format!(
                "the runner runs one request in a sampler of max_model_len {}, not {:?}",
                config.max_model_len, config.sampler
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
        Ok(Self {
            pools: kv.block_pools()?,
            sampler: Sampler::new(&config.sampler, rt.device())?,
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

    /// The sampler, for tests that set its random state.
    pub fn sampler_mut(&mut self) -> &mut Sampler {
        &mut self.sampler
    }

    /// Generates until the engine's stop checks end the request; its
    /// blocks go back to the pool afterwards.
    pub fn generate(&mut self, request: &GenerateRequest<'_>) -> Result<Generation> {
        let start = Instant::now();
        let prompt_len = request.prompt_token_ids.len() as i64;
        if prompt_len == 0 {
            return Err(Error::new("empty prompt"));
        }
        if prompt_len >= self.config.max_model_len {
            return Err(Error::new(format!(
                "a prompt of {prompt_len} tokens leaves no room in {}",
                self.config.max_model_len
            )));
        }
        if request.forced_output.is_some() && request.params.logprob_token_ids.is_some() {
            return Err(Error::new("forced tokens with logprob_token_ids"));
        }
        let mut blocks = RequestBlocks::new(&self.kv.group_kinds());
        let result = self.run(request, &mut blocks);
        blocks.free(&mut self.pools);
        let mut generation = result?;
        generation.wall_s = start.elapsed().as_secs_f64();
        Ok(generation)
    }

    /// The steps of one request; `wall_s` is left to the caller.
    fn run(
        &mut self,
        request: &GenerateRequest<'_>,
        blocks: &mut RequestBlocks,
    ) -> Result<Generation> {
        let params = request.params;
        let prompt_len = request.prompt_token_ids.len() as i64;
        let max_tokens = max_tokens(params, prompt_len, self.config.max_model_len);
        let max_model_len = usize::try_from(self.config.max_model_len)
            .map_err(|_| Error::new("negative max_model_len"))?;
        let num_logprobs = params.num_logprobs();
        self.sampler.add_request(
            SLOT,
            params,
            request.prompt_token_ids.len(),
            request.prompt_token_ids,
        )?;
        self.sampler.apply_staged_writes(self.rt)?;
        let mut tokens = request.prompt_token_ids.to_vec();
        let mut outputs = Vec::new();
        let mut top_logprobs = Vec::new();
        let mut steps = Vec::new();
        let mut num_computed = 0i64;
        loop {
            let query_len = schedule(prompt_len, num_computed, self.config.max_num_batched_tokens);
            let seq_len = num_computed + query_len;
            // Scheduler: blocks for the step's tokens; the runner zeroes
            // the new attention pages before the forward.
            let new_pages = blocks.grow(&mut self.pools, seq_len)?;
            self.kv.zero_blocks(self.rt, &new_pages)?;
            let hidden = self.forward(&tokens, prompt_len, num_computed, query_len, blocks)?;
            num_computed = seq_len;
            if seq_len < prompt_len {
                continue;
            }
            let device = self.rt.device();
            let logits_indices = Tensor::from_slice(&[query_len - 1], &[1], device)?;
            let logits = self
                .model
                .compute_logits(self.rt, self.comm, &hidden, &logits_indices)?;
            let last = usize::try_from(seq_len - 1).map_err(|_| Error::new("empty step"))?;
            let rows = StepRows::new(vec![SLOT], &[seq_len - 1], &[tokens[last]], device)?;
            let out = self.sampler.sample(self.rt, &logits, &rows)?;
            let own_token = *out
                .sampled
                .to_vec::<i64>()?
                .first()
                .ok_or_else(|| Error::new("the sampler returned no token"))?;
            let token = match request.forced_output {
                None => own_token,
                Some(forced) => *forced.get(outputs.len()).ok_or_else(|| {
                    Error::new(format!(
                        "the forced output ends after {} tokens, the request goes on",
                        forced.len()
                    ))
                })?,
            };
            if let Some(n) = num_logprobs {
                let scores = if token == own_token {
                    out.logprobs
                        .ok_or_else(|| Error::new("the sampler returned no logprobs"))?
                } else {
                    let sampled = Tensor::from_slice(&[token], &[1], device)?;
                    compute_topk_scores(self.rt, &logits, n, &sampled, None)?
                };
                top_logprobs.push(served(&scores, n)?);
            }
            if request.record {
                steps.push(StepRecord {
                    own_token,
                    fused: out.fused,
                    processed_sha256: sha256_hex(&out.processed_logits.to_bytes()?),
                });
            }
            self.sampler.commit(SLOT, token)?;
            tokens.push(token);
            outputs.push(token);
            if let Some(finished) =
                check_stop(params, &outputs, tokens.len(), max_tokens, max_model_len)
            {
                return Ok(Generation {
                    output_token_ids: outputs,
                    finish_reason: finish_reason(finished),
                    top_logprobs,
                    wall_s: 0.0,
                    steps,
                });
            }
        }
    }

    /// One step's forward: `query_len` tokens of `tokens` after
    /// `num_computed` computed ones.
    fn forward(
        &self,
        tokens: &[i64],
        prompt_len: i64,
        num_computed: i64,
        query_len: i64,
        blocks: &RequestBlocks,
    ) -> Result<Tensor> {
        let device = self.rt.device();
        let first = usize::try_from(num_computed).map_err(|_| Error::new("negative position"))?;
        let ids = tokens
            .get(first..first + query_len as usize)
            .ok_or_else(|| Error::new("step past the request's tokens"))?
            .iter()
            .map(|&t| i32::try_from(t).map_err(|_| Error::new(format!("token id {t}"))))
            .collect::<Result<Vec<_>>>()?;
        let input_ids = Tensor::from_slice(&ids, &[query_len], device)?;
        let query_len_i32 =
            i32::try_from(query_len).map_err(|_| Error::new("step of more than 2^31 tokens"))?;
        let query_start_loc = Tensor::from_slice(&[0, query_len_i32], &[2], device)?;
        let context_len = self.config.ngram_context_len;
        let context = ngram_context(tokens, first, context_len, self.config.ngram_eos_token_id)?;
        let ngram = Tensor::from_slice(&context, &[1, context_len as i64], device)?;
        let positions = text_rope_positions(
            num_computed,
            query_len,
            self.config.max_num_batched_tokens,
            device,
        )?;
        // The runner's is_prefilling, cleared for a last prompt chunk of
        // one token after earlier ones (prefill_runs_as_decode).
        let is_prefilling = num_computed < prompt_len && !(query_len == 1 && num_computed > 0);

        let mut gdn = Vec::new();
        let mut ple = None;
        let mut qsa = None;
        let ring_block = self
            .kv
            .group_roles()
            .iter()
            .position(|r| *r == GroupRole::QsaRing)
            .map(|g| blocks.group(g)[0]);
        for (g, role) in self.kv.group_roles().iter().enumerate() {
            let state_index = blocks.group(g)[0];
            match role {
                GroupRole::Gdn => gdn.push(GdnMetadata::new(
                    &[GdnRequest {
                        query_len,
                        num_computed_tokens: num_computed,
                        is_prefilling,
                        state_index,
                    }],
                    device,
                )?),
                GroupRole::Ple => {
                    ple = Some(PleMetadata::new(
                        &[PleRequest {
                            query_len,
                            num_computed_tokens: num_computed,
                            state_index,
                        }],
                        device,
                    )?)
                }
                GroupRole::QsaRing => {}
                GroupRole::QsaMain => {
                    let ring_block = ring_block
                        .ok_or_else(|| Error::new("QSA layers without a raw-key ring"))?;
                    qsa = Some(QsaMetadata::new(
                        &[QsaRequest {
                            query_len,
                            num_computed_tokens: num_computed,
                            blocks: blocks.group(g),
                            ring_block,
                        }],
                        self.kv.qsa_layout()?,
                        self.kv.qsa_dims(),
                        &self.kv.qsa_compressed_pages()?,
                        self.kv.layout().table_width,
                        device,
                    )?)
                }
            }
        }
        let step = ModelStep {
            input_ids: &input_ids,
            query_start_loc: &query_start_loc,
            ngram_context: &ngram,
            positions: &positions,
            gdn: &gdn,
            ple: ple.as_ref(),
            qsa: qsa.as_ref(),
            dcp: self.dcp,
        };
        self.model
            .forward(self.rt, self.comm, self.kv.layer_caches(), &step)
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
    fn engine_stops_map_to_api_finish_reasons() {
        assert_eq!(finish_reason(Finished::Eos), FinishReason::Stop);
        assert_eq!(finish_reason(Finished::StopToken(7)), FinishReason::Stop);
        assert_eq!(finish_reason(Finished::Length), FinishReason::Length);
        assert_eq!(
            finish_reason(Finished::Repetition),
            FinishReason::Repetition
        );
        let mut unset = SamplingParams::default();
        unset.max_tokens = None;
        assert_eq!(max_tokens(&unset, 100, 1_048_576), 1_048_476);
        assert_eq!(max_tokens(&SamplingParams::default(), 100, 1_048_576), 16);
    }

    #[test]
    fn hashes_are_lower_hex_sha256() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
