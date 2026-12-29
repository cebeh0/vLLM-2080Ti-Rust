// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The DFlash2 draft model (`DFlash2Qwen3ForCausalLM`, `DFlash2Speculator`)
//! on one tensor-parallel rank.
//!
//! After every step of the target the draft follows: the target's hidden
//! states behind five of its layers become keys and values in the draft's
//! own cache ([`DraftModel::store_context`]). Then one pass over eight
//! tokens per request, the last sampled one and seven mask tokens, proposes
//! the next seven tokens at once ([`DraftModel::propose`]).
//!
//! A mode with full CUDA graphs runs that pass in one, together with the
//! context of as many tokens as a step has in which every request verifies
//! its drafts ([`DraftModel::graph_pass`]). What else a step brings comes
//! before the graph ([`DraftModel::prepare_graph`]).

mod config;
mod inputs;
mod layers;
mod selector;
mod sm75;
mod weights;

pub use config::{DraftConfig, DraftKind};
pub use inputs::{DraftInputs, DraftLimits, TargetStep};
pub use layers::{
    unified_attention, AttentionBatch, AttentionShape, DraftAttention, DraftCache, DraftLayer,
    KvScales, SplitKScratch,
};
pub use sm75::Mlp;
pub use weights::{ConvWeights, DraftLayerWeights, DraftWeights, SelectorWeights};

use std::ops::Range;

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::embedding::{vocab_parallel_embedding, VocabShard};
use crate::humming::DenseDispatch;
use crate::linear::Linear;
use crate::muse::MuseModel;
use crate::ops;
use crate::rope::rotary_embedding;
use crate::runtime::Runtime;
use crate::weights::TpRank;
use inputs::PAD_SLOT_ID;
use layers::{of_group, rms_norm, LayerParts};
use selector::Selector;
use sm75::ResidualNorm;

/// What the draft model shares with the target (`load_dflash_model`: its
/// checkpoint has neither an embedding nor a head).
#[derive(Debug, Clone, Copy)]
pub struct TargetHead<'w> {
    pub layers: SharedLayers<'w>,
    pub vocab: VocabShard,
    pub vocab_size: i64,
}

/// The embedding and the head of a target.
#[derive(Debug, Clone, Copy)]
pub enum SharedLayers<'w> {
    /// This rank's rows of both, float16.
    Half {
        embed_tokens: &'w Tensor,
        lm_head: &'w Tensor,
    },
    Muse(&'w MuseModel<'w>),
}

impl TargetHead<'_> {
    /// `embed_input_ids` of the draft: its first hidden states. Muse
    /// Glimmer's draft gets the target's normalized embeddings. The
    /// reference has the norm in both classes of the draft model
    /// (`DFlashQwen3Model`, `DFlash2Qwen3Model`), and each runs it.
    fn embed(&self, rt: &Runtime, comm: &TpCommunicator, ids: &Tensor) -> Result<Tensor> {
        match self.layers {
            SharedLayers::Half { embed_tokens, .. } => {
                vocab_parallel_embedding(comm, ids, embed_tokens, &self.vocab)
            }
            SharedLayers::Muse(target) => target.embed_norm(rt, &target.embed(rt, comm, ids)?),
        }
    }

    /// This rank's part of the logits of `hidden`.
    fn local_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        match self.layers {
            SharedLayers::Half { lm_head, .. } => ops::linear(hidden, lm_head),
            SharedLayers::Muse(target) => target.local_logits(hidden),
        }
    }
}

/// The target's hidden states of `tokens` of the step, by layer.
fn hidden_states(step: &TargetStep<'_>, tokens: Range<i64>) -> Result<Vec<Tensor>> {
    step.aux_hidden_states
        .iter()
        .map(|h| ops::narrow(h, 0, tokens.start, tokens.end - tokens.start))
        .collect()
}

/// What a draft model of one rank refers to.
#[derive(Debug, Clone, Copy)]
pub struct DraftShared<'w> {
    pub weights: &'w DraftWeights,
    pub head: TargetHead<'w>,
    /// The Humming kernels of a draft with NVFP4 weights.
    pub dense: Option<&'w DenseDispatch>,
}

/// The draft model of one rank with its buffers and K/V views.
#[derive(Debug)]
pub struct DraftModel<'w> {
    config: DraftConfig,
    weights: &'w DraftWeights,
    head: TargetHead<'w>,
    limits: DraftLimits,
    kv_heads: i64,
    fc: Linear<'w>,
    layers: Vec<DraftLayer<'w>>,
    norm: ResidualNorm<'w>,
    selector: Selector<'w>,
    inputs: DraftInputs,
    scales: KvScales,
    /// For the attention in parts.
    scratch: Option<SplitKScratch>,
    /// `_aux_staging`: float16 `[tokens of a full step, hidden states]`, from
    /// where a graph reads the target's hidden states. Only for graphs.
    staging: Option<Tensor>,
}

impl<'w> DraftModel<'w> {
    /// `caches`: the K/V of the draft's layers, in order.
    pub fn new(
        rt: &Runtime,
        config: &DraftConfig,
        shared: DraftShared<'w>,
        tp: TpRank,
        limits: DraftLimits,
        caches: Vec<DraftCache>,
    ) -> Result<Self> {
        let DraftShared {
            weights,
            head,
            dense,
        } = shared;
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
        let groups = caches.iter().map(|c| c.group + 1).max().unwrap_or(0);
        let parts = LayerParts {
            rt,
            config,
            tp,
            cos_sin: &weights.rotary_cos_sin,
            dense,
            block_size: limits.query_len(),
        };
        let layers = (weights.layers.iter().zip(caches).enumerate())
            .map(|(l, (w, cache))| DraftLayer::new(&parts, l, w, cache))
            .collect::<Result<Vec<_>>>()?;
        let split = config.kind == DraftKind::Sm75Transport || rt.new_kernels().draft_attention;
        let scratch = split
            .then(|| {
                SplitKScratch::new(
                    rt,
                    limits.max_num_reqs * limits.query_len(),
                    config.num_attention_heads / world,
                    config.head_dim,
                )
            })
            .transpose()?;
        Ok(Self {
            fc: parts.linear(&weights.fc)?,
            norm: ResidualNorm::new(&weights.norm, config.rms_norm_eps, config.kind),
            selector: Selector::new(rt, &weights.selector, head, config, limits)?,
            inputs: DraftInputs::new(rt, limits, config.mask_token_id, block_size, groups)?,
            scales: KvScales::unit(rt)?,
            scratch,
            config: config.clone(),
            weights,
            head,
            limits,
            kv_heads,
            layers,
            staging: None,
        })
    }

    /// The draft model with the buffer its CUDA graphs read the target's
    /// hidden states from.
    pub fn for_graphs(mut self, rt: &Runtime) -> Result<Self> {
        let sizes = [
            self.graph_tokens(self.limits.max_num_reqs),
            self.config.hidden_size * self.config.target_layer_ids.len() as i64,
        ];
        self.staging = Some(ops::full(&sizes, 0.0, DType::F16, rt.device())?);
        Ok(self)
    }

    /// `_num_graph_context_tokens`: the context a graph for `num_reqs`
    /// requests follows.
    fn graph_tokens(&self, num_reqs: i64) -> i64 {
        num_reqs * self.limits.query_len()
    }

    fn staging(&self) -> Result<&Tensor> {
        (self.staging.as_ref()).ok_or_else(|| Error::new("DFlash2: a draft model without graphs"))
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
        self.prepare(rt, step)?;
        self.follow(rt, step, 0..step.total_tokens())
    }

    fn prepare(&self, rt: &Runtime, step: &TargetStep<'_>) -> Result<()> {
        let aux = self.config.target_layer_ids.len();
        if step.aux_hidden_states.len() != aux {
            return Err(Error::new(format!(
                "DFlash2: {} hidden states of the target, the draft reads {aux}",
                step.aux_hidden_states.len()
            )));
        }
        self.inputs.prepare(rt, step)
    }

    /// The context's keys and values of `tokens` of the step.
    fn follow(&self, rt: &Runtime, step: &TargetStep<'_>, tokens: Range<i64>) -> Result<()> {
        let start = tokens.start;
        let states = hidden_states(step, tokens)?;
        let joined = ops::cat(&states.iter().collect::<Vec<_>>(), -1)?;
        let hidden = self.combine_hidden_states(rt, &joined)?;
        self.write_context(rt, &hidden, start)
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
        self.draft(rt, comm, step.block_tables, step.num_reqs()?)
    }

    /// `_prepare_graph_replay`: what [`DraftModel::graph_pass`] for the
    /// step's requests reads. The graph follows the first tokens of the step,
    /// as many as a full step of its requests has; the others are followed
    /// here.
    pub fn prepare_graph(&self, rt: &Runtime, step: &TargetStep<'_>) -> Result<()> {
        let staging = self.staging()?;
        self.prepare(rt, step)?;
        let tokens = step.total_tokens();
        let in_graph = self.graph_tokens(step.num_reqs()?);
        let staged = tokens.min(in_graph);
        let states = hidden_states(step, 0..staged)?;
        ops::cat_out(
            &ops::narrow(staging, 0, 0, staged)?,
            &states.iter().collect::<Vec<_>>(),
            -1,
        )?;
        if tokens > in_graph {
            return self.follow(rt, step, in_graph..tokens);
        }
        // The rows behind a shorter step keep the hidden states and the
        // positions of an earlier one, but write no K/V.
        for slots in &self.inputs.context_slots {
            let behind = ops::narrow(slots, 0, tokens, in_graph - tokens)?;
            ops::fill_int_(&behind, PAD_SLOT_ID)?;
        }
        Ok(())
    }

    /// `_prepare_graph_forward` and the draft pass, what a CUDA graph for
    /// `num_reqs` requests holds. It reads what
    /// [`DraftModel::prepare_graph`] left, and `block_tables`, which must lie
    /// where they lay when the graph was captured. The drafts are those of
    /// [`DraftModel::propose`].
    pub fn graph_pass(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        block_tables: &[Tensor],
        num_reqs: i64,
    ) -> Result<Tensor> {
        if !(1..=self.limits.max_num_reqs).contains(&num_reqs) {
            return Err(Error::new(format!(
                "DFlash2: a graph for {num_reqs} requests with {:?}",
                self.limits
            )));
        }
        let staged = ops::narrow(self.staging()?, 0, 0, self.graph_tokens(num_reqs))?;
        let hidden = self.combine_hidden_states(rt, &staged)?;
        self.write_context(rt, &hidden, 0)?;
        self.draft(rt, comm, block_tables, num_reqs)
    }

    /// `_generate_draft`: the pass over the anchor and mask tokens and the
    /// choice of the drafts.
    fn draft(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        block_tables: &[Tensor],
        num_reqs: i64,
    ) -> Result<Tensor> {
        let hidden = self.forward(rt, comm, block_tables, num_reqs)?;
        self.selector
            .choose(rt, comm, &self.inputs, &hidden, num_reqs)
    }

    /// `combine_hidden_states`: the target's hidden states of each token,
    /// side by side in `joined`, projected to the draft's width. Muse Glimmer
    /// keeps them in float32.
    fn combine_hidden_states(&self, rt: &Runtime, joined: &Tensor) -> Result<Tensor> {
        let hidden = match joined.dtype()? {
            DType::F16 => self.fc.forward(joined)?,
            _ => self.fc.forward(&ops::to_dtype(joined, DType::F16)?)?,
        };
        rt.observe("draft.fc", &[&hidden])?;
        rt.observe("draft.combine", &[&hidden])?;
        Ok(hidden)
    }

    /// `precompute_and_store_context_kv`: keys and values of every layer,
    /// written to the layers' caches. `hidden` are the step's tokens from
    /// `start` on.
    fn write_context(&self, rt: &Runtime, hidden: &Tensor, start: i64) -> Result<()> {
        let tokens = hidden.sizes()?[0];
        let layers = self.weights.layers.len() as i64;
        let (heads, head_dim) = (self.kv_heads, self.config.head_dim);
        let (weight, eps) = (&self.weights.hidden_norm, self.config.rms_norm_eps);
        let normed = match self.config.kind {
            DraftKind::Sm75Transport => {
                let norm = ResidualNorm::new(weight, eps, self.config.kind);
                let normed = norm.forward(rt, hidden)?;
                rt.observe("draft.hidden_norm", &[&normed])?;
                normed
            }
            DraftKind::WideResidual => rms_norm(hidden, weight, eps)?,
        };
        rt.observe("draft.context.norm", &[&normed])?;
        let kv = match &self.weights.fused_kv {
            // One projection for all layers.
            Some(fused) => {
                let kv = ops::linear(&normed, fused)?;
                ops::view(&kv, &[tokens, layers, 2, heads, head_dim])?
            }
            None => {
                let of_layers = (self.layers.iter())
                    .map(|layer| {
                        let kv = layer.self_attn().project_kv(rt, &normed)?;
                        ops::view(&kv, &[tokens, 2, heads, head_dim])
                    })
                    .collect::<Result<Vec<_>>>()?;
                ops::stack(&of_layers.iter().collect::<Vec<_>>(), 1)?
            }
        };
        let kv = ops::contiguous(&ops::permute(&kv, &[2, 1, 0, 3, 4])?)?;
        let (keys, values) = (ops::select(&kv, 0, 0)?, ops::select(&kv, 0, 1)?);
        rt.observe("draft.context.kv", &[&keys, &values])?;
        let keys = rms_norm(&keys, &self.weights.k_norms, self.config.rms_norm_eps)?;
        rt.observe("draft.context.k_norm", &[&keys])?;
        let positions = ops::narrow(&self.inputs.context_positions, 0, start, tokens)?;
        rotary_embedding(
            &ops::repeat(&positions, &[layers])?,
            &ops::view(&keys, &[layers * tokens, -1])?,
            None,
            head_dim,
            &self.weights.rotary_cos_sin,
        )?;
        rt.observe("draft.context.k_rope", &[&keys])?;
        for (l, layer) in (0..layers).zip(&self.layers) {
            let cache = layer.self_attn().cache();
            let slots = of_group(&self.inputs.context_slots, cache.group)?;
            let slots = ops::narrow(slots, 0, start, tokens)?;
            cache.write(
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
        block_tables: &[Tensor],
        num_reqs: i64,
    ) -> Result<Tensor> {
        let tokens = num_reqs * self.limits.query_len();
        let first = |t: &Tensor, len| ops::slice(t, 0, Some(0), Some(len));
        let inputs = &self.inputs;
        let positions = first(&inputs.positions, tokens)?;
        let of_groups = |list: &[Tensor], len| -> Result<Vec<Tensor>> {
            list.iter().map(|t| first(t, len)).collect()
        };
        let slots = of_groups(&inputs.query_slots, tokens)?;
        let block_tables = of_groups(block_tables, num_reqs)?;
        let seq_lens = first(&inputs.seq_lens, num_reqs)?;
        let query_start_loc = first(&inputs.query_start_loc, num_reqs + 1)?;
        let batch = AttentionBatch {
            num_reqs,
            positions: &positions,
            slots: &slots,
            block_tables: &block_tables,
            seq_lens: &seq_lens,
            query_start_loc: &query_start_loc,
            scales: &self.scales,
            scratch: self.scratch.as_ref(),
        };
        let ids = first(&inputs.input_ids, tokens)?;
        let mut hidden = self.head.embed(rt, comm, &ids)?;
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
