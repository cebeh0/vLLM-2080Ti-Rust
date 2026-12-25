// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The DFlash2 draft model (`DFlash2Qwen3ForCausalLM`, `DFlash2Speculator`)
//! on one tensor-parallel rank, run without CUDA graphs.
//!
//! After every step of the target the draft follows: the target's hidden
//! states behind five of its layers become keys and values in the draft's
//! own cache ([`DraftModel::store_context`]). Then one pass over eight
//! tokens per request, the last sampled one and seven mask tokens, proposes
//! the next seven tokens at once ([`DraftModel::propose`]).

mod config;
mod inputs;
mod layers;
mod selector;
mod sm75;
mod weights;

pub use config::DraftConfig;
pub use inputs::{DraftInputs, DraftLimits, TargetStep};
pub use layers::{DraftAttention, DraftCache, DraftLayer};
pub use sm75::Mlp;
pub use weights::{ConvWeights, DraftLayerWeights, DraftWeights, SelectorWeights};

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Error, Result, Tensor};

use crate::embedding::{vocab_parallel_embedding, VocabShard};
use crate::ops;
use crate::runtime::Runtime;
use crate::weights::TpRank;
use layers::{rms_norm, rotary_embedding, AttentionBatch, KvScales, SplitKScratch};
use selector::Selector;
use sm75::ResidualNorm;

/// What the draft model shares with the target (`load_dflash_model`: its
/// checkpoint has neither an embedding nor a head).
#[derive(Debug, Clone, Copy)]
pub struct TargetHead<'w> {
    /// This rank's rows of the embedding.
    pub embed_tokens: &'w Tensor,
    /// This rank's rows of the head.
    pub lm_head: &'w Tensor,
    pub vocab: VocabShard,
    pub vocab_size: i64,
}

/// The draft model of one rank with its buffers and K/V views.
#[derive(Debug)]
pub struct DraftModel<'w> {
    config: DraftConfig,
    weights: &'w DraftWeights,
    head: TargetHead<'w>,
    limits: DraftLimits,
    kv_heads: i64,
    hidden_norm: ResidualNorm<'w>,
    layers: Vec<DraftLayer<'w>>,
    norm: ResidualNorm<'w>,
    selector: Selector<'w>,
    inputs: DraftInputs,
    scales: KvScales,
    scratch: SplitKScratch,
}

impl<'w> DraftModel<'w> {
    /// `caches`: the K/V of the draft's layers, in order.
    pub fn new(
        rt: &Runtime,
        config: &DraftConfig,
        weights: &'w DraftWeights,
        head: TargetHead<'w>,
        tp: TpRank,
        limits: DraftLimits,
        caches: Vec<DraftCache>,
    ) -> Result<Self> {
        limits.check()?;
        let n = weights.layers.len();
        let block_size = caches.first().map_or(0, |c| c.block_size);
        if caches.len() != n || caches.iter().any(|c| c.block_size != block_size) {
            return Err(Error::new(format!(
                "DFlash2: {} caches for {n} layers",
                caches.len()
            )));
        }
        // The reference would run a longer pass, too, but no such pass was
        // ever trained or validated.
        if limits.query_len() > config.block_size {
            return Err(Error::new(format!(
                "DFlash2: {} drafts per pass from a draft model for blocks of {}",
                limits.num_drafts, config.block_size
            )));
        }
        let world = i64::try_from(tp.world).map_err(|_| Error::new("TP size"))?;
        let kv_heads = config.kv_heads_per_rank(tp)?;
        let layers = weights
            .layers
            .iter()
            .zip(caches)
            .enumerate()
            .map(|(l, (w, cache))| {
                DraftLayer::new(
                    l,
                    w,
                    &weights.rotary_cos_sin,
                    config,
                    tp,
                    limits.query_len(),
                    cache,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            hidden_norm: ResidualNorm::new(&weights.hidden_norm, config.rms_norm_eps),
            norm: ResidualNorm::new(&weights.norm, config.rms_norm_eps),
            selector: Selector::new(rt, &weights.selector, head, config, limits)?,
            inputs: DraftInputs::new(rt, limits, config.mask_token_id, block_size)?,
            scales: KvScales::unit(rt)?,
            scratch: SplitKScratch::new(
                rt,
                limits.max_num_reqs * limits.query_len(),
                config.num_attention_heads / world,
                config.head_dim,
            )?,
            config: config.clone(),
            weights,
            head,
            limits,
            kv_heads,
            layers,
        })
    }

    pub fn config(&self) -> &DraftConfig {
        &self.config
    }

    pub fn inputs(&self) -> &DraftInputs {
        &self.inputs
    }

    pub fn layers(&self) -> &[DraftLayer<'w>] {
        &self.layers
    }

    /// `propose` with no drafts asked for: only the context's keys and
    /// values follow the target.
    pub fn store_context(&self, rt: &Runtime, step: &TargetStep<'_>) -> Result<()> {
        let aux = self.config.target_layer_ids.len();
        if step.aux_hidden_states.len() != aux {
            return Err(Error::new(format!(
                "DFlash2: {} hidden states of the target, the draft reads {aux}",
                step.aux_hidden_states.len()
            )));
        }
        self.inputs.prepare(rt, step)?;
        let hidden = self.combine_hidden_states(rt, step)?;
        self.write_context(rt, &hidden)
    }

    /// `DFlashSpeculator.propose` run eagerly: follows the target's step and
    /// proposes `num_drafts` tokens for each of its requests. int64
    /// `[requests, drafts]`, a view of a buffer the next pass overwrites. A
    /// request still inside its prompt gets drafts, too; they mean nothing.
    pub fn propose(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        step: &TargetStep<'_>,
    ) -> Result<Tensor> {
        self.store_context(rt, step)?;
        let num_reqs = step.num_reqs()?;
        let hidden = self.forward(rt, comm, step.block_table, num_reqs)?;
        self.selector
            .choose(rt, comm, &self.inputs, &hidden, num_reqs)
    }

    /// `combine_hidden_states`: the target's hidden states of every token
    /// side by side, projected to the draft's width.
    fn combine_hidden_states(&self, rt: &Runtime, step: &TargetStep<'_>) -> Result<Tensor> {
        let tokens = step.total_tokens();
        let states = step
            .aux_hidden_states
            .iter()
            .map(|h| ops::slice(h, 0, Some(0), Some(tokens)))
            .collect::<Result<Vec<_>>>()?;
        let joined = ops::cat(&states.iter().collect::<Vec<_>>(), -1)?;
        if joined.sizes()?[0] != tokens {
            return Err(Error::new(format!(
                "DFlash2: hidden states {:?} for {tokens} tokens",
                joined.sizes()?
            )));
        }
        let hidden = ops::linear(&joined, &self.weights.fc)?;
        rt.observe("draft.fc", &[&hidden])?;
        rt.observe("draft.combine", &[&hidden])?;
        Ok(hidden)
    }

    /// `precompute_and_store_context_kv`: keys and values of every layer
    /// from one projection, written to the layers' caches.
    fn write_context(&self, rt: &Runtime, hidden: &Tensor) -> Result<()> {
        let tokens = hidden.sizes()?[0];
        let layers = self.weights.layers.len() as i64;
        let (heads, head_dim) = (self.kv_heads, self.config.head_dim);
        let normed = self.hidden_norm.forward(rt, hidden)?;
        rt.observe("draft.hidden_norm", &[&normed])?;
        rt.observe("draft.context.norm", &[&normed])?;
        let kv = ops::linear(&normed, &self.weights.fused_kv)?;
        let kv = ops::view(&kv, &[tokens, layers, 2, heads, head_dim])?;
        let kv = ops::contiguous(&ops::permute(&kv, &[2, 1, 0, 3, 4])?)?;
        let (keys, values) = (ops::select(&kv, 0, 0)?, ops::select(&kv, 0, 1)?);
        rt.observe("draft.context.kv", &[&keys, &values])?;
        let keys = rms_norm(&keys, &self.weights.k_norms, self.config.rms_norm_eps)?;
        rt.observe("draft.context.k_norm", &[&keys])?;
        let positions = ops::slice(&self.inputs.context_positions, 0, Some(0), Some(tokens))?;
        rotary_embedding(
            &ops::repeat(&positions, &[layers])?,
            &ops::view(&keys, &[layers * tokens, -1])?,
            None,
            head_dim,
            &self.weights.rotary_cos_sin,
        )?;
        rt.observe("draft.context.k_rope", &[&keys])?;
        let slots = ops::slice(&self.inputs.context_slots, 0, Some(0), Some(tokens))?;
        for (l, layer) in (0..layers).zip(&self.layers) {
            layer.self_attn().cache().write(
                rt,
                &ops::select(&keys, 0, l)?,
                &ops::select(&values, 0, l)?,
                &slots,
                &self.scales,
            )?;
        }
        Ok(())
    }

    /// The pass over the anchor and mask tokens of `num_reqs` requests:
    /// their last hidden states, float16.
    fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        block_table: &Tensor,
        num_reqs: i64,
    ) -> Result<Tensor> {
        let tokens = num_reqs * self.limits.query_len();
        let first = |t, len| ops::slice(t, 0, Some(0), Some(len));
        let inputs = &self.inputs;
        let positions = first(&inputs.positions, tokens)?;
        let slots = first(&inputs.query_slots, tokens)?;
        let block_table = first(block_table, num_reqs)?;
        let seq_lens = first(&inputs.seq_lens, num_reqs)?;
        let query_start_loc = first(&inputs.query_start_loc, num_reqs + 1)?;
        let batch = AttentionBatch {
            num_reqs,
            positions: &positions,
            slots: &slots,
            block_table: &block_table,
            seq_lens: &seq_lens,
            query_start_loc: &query_start_loc,
            scales: &self.scales,
            scratch: &self.scratch,
        };
        let ids = first(&inputs.input_ids, tokens)?;
        let mut hidden =
            vocab_parallel_embedding(comm, &ids, self.head.embed_tokens, &self.head.vocab)?;
        let mut residual = None;
        for layer in &self.layers {
            let (h, r) = layer.forward(rt, comm, &batch, &hidden, residual.as_ref())?;
            hidden = h;
            residual = Some(r);
        }
        let residual = residual.ok_or_else(|| Error::new("DFlash2: no layers"))?;
        let (hidden, state) = self.norm.with_residual(rt, &hidden, &residual)?;
        rt.observe("draft.norm", &[&hidden, &state])?;
        rt.observe("draft.model", &[&hidden])?;
        Ok(hidden)
    }
}
