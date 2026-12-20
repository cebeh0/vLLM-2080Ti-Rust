// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Greedy generation of one request at a time on one TP rank, as the
//! reference's scheduler and model runner v2 run the parity route
//! (`max_num_seqs` 1, chunked prefill, no prefix caching, no speculative
//! decoding): each step schedules `min(remaining prompt, budget)` tokens,
//! then one token per step; allocates and zeroes the request's blocks;
//! prepares the step's inputs and metadata; runs the model; and samples
//! only when the prompt is complete (the reference also samples earlier
//! chunks but discards the result). Every rank runs the same steps; the
//! sampled tokens agree because the logits are all-gathered.

use std::time::Instant;

use vllm_model::gdn::{GdnMetadata, GdnRequest};
use vllm_model::model::{ModelStep, TextModel};
use vllm_model::ngram::ngram_context;
use vllm_model::ple::{PleMetadata, PleRequest};
use vllm_model::qsa::{text_rope_positions, QsaMetadata, QsaRequest};
use vllm_model::Runtime;
use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Error, Result, Tensor};

use crate::blocks::{BlockPool, RequestBlocks};
use crate::kv_cache::{GroupRole, KvCache};
use crate::parity::FinishReason;
use crate::sample::GreedySampler;
use crate::stop::StopTokens;

/// The scheduler and sampling settings of the route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RunnerConfig {
    /// `max_num_batched_tokens`: the token budget of a step.
    pub max_num_batched_tokens: i64,
    /// `max_model_len`: prompt and output together.
    pub max_model_len: i64,
    /// Top logprobs per output token.
    pub num_logprobs: i64,
    /// The stop tokens of requests that do not ignore eos.
    pub stop: StopTokens,
    /// The eos the n-gram context pads with (`text_config.eos_token_id`).
    pub ngram_eos_token_id: i64,
    /// The tokens of the n-gram context (`ngram_size - 1`).
    pub ngram_context_len: usize,
}

/// What one request generated.
#[derive(Debug, Clone, PartialEq)]
pub struct Generation {
    pub output_token_ids: Vec<i64>,
    pub finish_reason: FinishReason,
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
    pub wall_s: f64,
}

/// One request's generation parameters.
#[derive(Debug, Clone, Copy)]
pub struct GenerateRequest<'a> {
    pub prompt_token_ids: &'a [i64],
    pub max_tokens: usize,
    pub ignore_eos: bool,
}

/// The runner of one rank.
#[derive(Debug)]
pub struct Runner<'m, 'w, 'c> {
    model: &'m TextModel<'w, 'c>,
    rt: &'m Runtime,
    comm: &'m TpCommunicator,
    kv: KvCache,
    pool: BlockPool,
    sampler: GreedySampler,
    config: RunnerConfig,
}

/// `check_stop` after a sampled token (`v1/core/sched/utils.py`).
fn check_stop(
    config: &RunnerConfig,
    request: &GenerateRequest<'_>,
    token: i64,
    num_tokens: i64,
    num_output: usize,
) -> Option<FinishReason> {
    if !request.ignore_eos && config.stop.stops(token) {
        return Some(FinishReason::Stop);
    }
    if num_tokens >= config.max_model_len || num_output >= request.max_tokens {
        return Some(FinishReason::Length);
    }
    None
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

impl<'m, 'w, 'c> Runner<'m, 'w, 'c> {
    pub fn new(
        model: &'m TextModel<'w, 'c>,
        rt: &'m Runtime,
        comm: &'m TpCommunicator,
        kv: KvCache,
        config: RunnerConfig,
    ) -> Result<Self> {
        if config.max_num_batched_tokens <= 0 || config.max_model_len <= 0 {
            return Err(Error::new(format!("invalid runner config {config:?}")));
        }
        Ok(Self {
            pool: BlockPool::new(kv.num_blocks())?,
            sampler: GreedySampler::new(rt.device(), config.num_logprobs)?,
            model,
            rt,
            comm,
            kv,
            config,
        })
    }

    /// Generates greedily until a stop token, `max_tokens` or the model
    /// length; the request's blocks go back to the pool afterwards.
    /// The rank's kernels (for observers and replays).
    pub fn runtime(&self) -> &'m Runtime {
        self.rt
    }

    pub fn generate(&mut self, request: &GenerateRequest<'_>) -> Result<Generation> {
        let start = Instant::now();
        let prompt_len = request.prompt_token_ids.len() as i64;
        if prompt_len == 0 || request.max_tokens == 0 {
            return Err(Error::new("empty prompt or max_tokens 0"));
        }
        if prompt_len >= self.config.max_model_len {
            return Err(Error::new(format!(
                "a prompt of {prompt_len} tokens leaves no room in {}",
                self.config.max_model_len
            )));
        }
        let mut blocks = RequestBlocks::new(&self.kv.group_kinds());
        let result = self.run(request, &mut blocks);
        blocks.free(&mut self.pool);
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
        let prompt_len = request.prompt_token_ids.len() as i64;
        let mut tokens = request.prompt_token_ids.to_vec();
        let mut outputs = Vec::new();
        let mut top_logprobs = Vec::new();
        let mut num_computed = 0i64;
        loop {
            let query_len = schedule(prompt_len, num_computed, self.config.max_num_batched_tokens);
            let seq_len = num_computed + query_len;
            // Scheduler: blocks for the step's tokens; the runner zeroes
            // the new attention pages before the forward.
            let new_pages = blocks.grow(&mut self.pool, seq_len)?;
            self.kv.zero_blocks(self.rt, &new_pages)?;
            let hidden = self.forward(&tokens, prompt_len, num_computed, query_len, blocks)?;
            num_computed = seq_len;
            if seq_len < prompt_len {
                continue;
            }
            let logits_indices = Tensor::from_slice(&[query_len - 1], &[1], self.rt.device())?;
            let logits = self
                .model
                .compute_logits(self.rt, self.comm, &hidden, &logits_indices)?;
            let sampled = self.sampler.sample(self.rt, &logits, seq_len - 1)?;
            tokens.push(sampled.token);
            outputs.push(sampled.token);
            top_logprobs.push(sampled.top_logprobs);
            if let Some(reason) = check_stop(
                &self.config,
                request,
                sampled.token,
                tokens.len() as i64,
                outputs.len(),
            ) {
                return Ok(Generation {
                    output_token_ids: outputs,
                    finish_reason: reason,
                    top_logprobs,
                    wall_s: 0.0,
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
                        &QsaRequest {
                            query_len,
                            num_computed_tokens: num_computed,
                            blocks: blocks.group(g),
                            ring_block,
                        },
                        self.kv.qsa_layout()?,
                        self.kv.qsa_dims(),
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
        };
        self.model
            .forward(self.rt, self.comm, self.kv.layer_caches(), &step)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> RunnerConfig {
        RunnerConfig {
            max_num_batched_tokens: 4096,
            max_model_len: 1_048_576,
            num_logprobs: 20,
            stop: StopTokens {
                eos_token_id: 248_046,
                stop_token_ids: vec![248_044],
            },
            ngram_eos_token_id: 248_044,
            ngram_context_len: 2,
        }
    }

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
    fn stop_rules_follow_check_stop() {
        let c = config();
        let req = |ignore_eos| GenerateRequest {
            prompt_token_ids: &[1, 2],
            max_tokens: 3,
            ignore_eos,
        };
        assert_eq!(
            check_stop(&c, &req(false), 248_046, 3, 1),
            Some(FinishReason::Stop)
        );
        assert_eq!(
            check_stop(&c, &req(false), 248_044, 3, 1),
            Some(FinishReason::Stop)
        );
        assert_eq!(check_stop(&c, &req(true), 248_046, 3, 1), None);
        assert_eq!(
            check_stop(&c, &req(true), 248_044, 5, 3),
            Some(FinishReason::Length)
        );
        assert_eq!(check_stop(&c, &req(false), 7, 4, 2), None);
        assert_eq!(
            check_stop(&c, &req(false), 7, 1_048_576, 2),
            Some(FinishReason::Length)
        );
    }
}
