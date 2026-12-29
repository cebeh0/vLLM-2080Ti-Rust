// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text model of Muse Glimmer 1.5 on one rank: `MuseGlimmerModel.forward`
//! and `compute_logits` (`model_executor/models/muse_glimmer.py`) as they run
//! for the NVFP4 checkpoint on two SM75 cards, with the packed embedding and
//! the norm kernel of `vllm_sm75_muse`.
//!
//! As in the reference's model runner, the token embeddings
//! (`embed_input_ids`) come before the forward.

use vllm_sys::dist::TpCommunicator;
use vllm_sys::{Arg, DType, Error, Result, Tensor};

use super::attention::{AttentionPages, AttentionPlanner, AttentionStep};
use super::own::{check_scales, FewRows, LayerSizes, Places};
use super::weights::{MuseLayerWeights, PackedEmbedding};
use super::{MuseConfig, MuseWeights};
use crate::dflash::{SharedLayers, TargetHead};
use crate::embedding::{VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use crate::humming::DenseDispatch;
use crate::linear::Nvfp4Linear;
use crate::model::{gather_logits, ModelOutput};
use crate::moe::silu_and_mul;
use crate::ops;
use crate::rope::rotary_embedding;
use crate::runtime::Runtime;
use crate::weights::TpRank;

/// Module path of the text model in the reference.
pub const MUSE_TEXT_MODEL: &str = "model";
/// Module path of the logits processor.
pub const MUSE_LOGITS_PROCESSOR: &str = "logits_processor";

/// `RMSNorm` over the last dimension with a weight of the input's dtype or
/// none (`_C::rms_norm`).
pub fn rms_norm(x: &Tensor, eps: f64) -> Result<Tensor> {
    let out = ops::empty(&x.sizes()?, x.dtype()?, x.device()?)?;
    ops::call_void(
        "_C::rms_norm",
        "",
        &[
            Arg::Tensor(&out),
            Arg::Tensor(x),
            Arg::None,
            Arg::Double(eps),
        ],
    )?;
    Ok(out)
}

/// `RMSNorm` with a float32 weight for a float16 input, which the kernel does
/// not take (`ir/ops/layernorm.py`, implementation `native`).
fn rms_norm_f32(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    let wide = ops::to_dtype(x, DType::F32)?;
    let variance = ops::mean_keepdim(&ops::pow_scalar(&wide, 2)?, -1)?;
    let scale = ops::rsqrt(&ops::add_scalar(&variance, eps)?)?;
    let normed = ops::mul(&ops::mul(&wide, &scale)?, weight)?;
    ops::to_dtype(&normed, x.dtype()?)
}

/// `vllm_sm75_muse.muse_fast.norm`: `(1 + weight) * x / rms(x)`, plus
/// `residual` if there is one.
pub fn muse_norm(
    x: &Tensor,
    weight: &Tensor,
    residual: Option<&Tensor>,
    eps: f64,
) -> Result<Tensor> {
    let out = ops::empty_like(x)?;
    ops::call_void(
        "sm75_muse::norm",
        "",
        &[
            Arg::Tensor(x),
            Arg::Tensor(weight),
            residual.map_or(Arg::None, Arg::Tensor),
            Arg::Tensor(&out),
            Arg::Double(eps),
        ],
    )?;
    Ok(out)
}

/// `VocabParallelEmbedding.forward` with `PackedMuseEmbedding`: every rank
/// looks up its own rows, the sum over the ranks has them all.
fn packed_embedding(
    comm: &TpCommunicator,
    input_ids: &Tensor,
    weight: &PackedEmbedding,
    vocab: &VocabShard,
) -> Result<Tensor> {
    // `get_masked_input_and_mask`; the vocabulary has no added part.
    let (start, end) = (vocab.org_vocab_start_index, vocab.org_vocab_end_index);
    let own = ops::logical_and(&ops::ge(input_ids, start)?, &ops::lt(input_ids, end)?)?;
    let ids = ops::mul(&own, &ops::add_int(input_ids, -start)?)?;
    let rows = input_ids.numel()?;
    let hidden = weight.weight.sizes()?[1] * 2;
    let out = ops::empty(&[rows, hidden], DType::F16, input_ids.device()?)?;
    ops::call_void(
        "sm75_muse::gather_fp4",
        "",
        &[
            Arg::Tensor(&ops::to_dtype(&ids, DType::I64)?),
            Arg::Tensor(&weight.weight),
            Arg::Tensor(&weight.weight_scale),
            Arg::Tensor(&weight.weight_scale_2),
            Arg::Tensor(&out),
        ],
    )?;
    let others = ops::unsqueeze(&ops::logical_not(&own)?, -1)?;
    ops::masked_fill_(&out, &others, 0)?;
    match comm.world_size() {
        1 => Ok(out),
        _ => comm.all_reduce(&out),
    }
}

/// The step's inputs to the text model.
#[derive(Debug, Clone, Copy)]
pub struct MuseStep<'a> {
    /// float16 `[tokens, hidden]`.
    pub embeds: &'a Tensor,
    /// int64 `[tokens]`.
    pub positions: &'a Tensor,
    /// The planner and the plan of every KV group.
    pub planners: &'a [AttentionPlanner],
    pub attention: &'a [AttentionStep],
}

/// The keys and values of one layer.
#[derive(Debug)]
pub struct MuseLayerCache {
    pub pages: AttentionPages,
    /// The layer's KV group.
    pub group: usize,
}

/// `MuseGlimmerDecoderLayer`.
#[derive(Debug)]
struct MuseLayer<'w> {
    name: String,
    weights: &'w MuseLayerWeights,
    qkv_proj: Nvfp4Linear<'w>,
    output_gate_proj: Nvfp4Linear<'w>,
    o_proj: Nvfp4Linear<'w>,
    gate_up_proj: Nvfp4Linear<'w>,
    down_proj: Nvfp4Linear<'w>,
    use_rope: bool,
}

/// `MuseGlimmerForCausalLM` without the vision tower.
#[derive(Debug)]
pub struct MuseModel<'w> {
    weights: &'w MuseWeights,
    vocab: VocabShard,
    vocab_size: i64,
    dims: LayerSizes,
    layers: Vec<MuseLayer<'w>>,
    lm_head: Nvfp4Linear<'w>,
    output_multiplier: f64,
    final_logit_softcapping: f64,
    aux_layers: Vec<usize>,
    /// The layers share the rotary module; the first with RoPE names it.
    rotary_name: String,
    /// `_k_scale` and `_v_scale` of a checkpoint without KV scales.
    kv_scale: Tensor,
}

impl<'w> MuseModel<'w> {
    /// The width of the hidden states.
    pub fn hidden_size(&self) -> i64 {
        self.dims.hidden
    }

    /// The model of rank `tp` over `weights` with the Humming kernels of
    /// `dense`.
    pub fn new(
        config: &MuseConfig,
        tp: TpRank,
        weights: &'w MuseWeights,
        dense: &'w DenseDispatch,
        rt: &Runtime,
    ) -> Result<Self> {
        if weights.layers.len() != config.num_hidden_layers {
            return Err(Error::new(format!(
                "{} layers of weights for {} layers",
                weights.layers.len(),
                config.num_hidden_layers
            )));
        }
        let world = tp.world as i64;
        let linear = |w| Nvfp4Linear::new(w, dense, rt);
        let layers = (weights.layers.iter().zip(&config.use_rope).enumerate())
            .map(|(l, (w, &use_rope))| {
                check_scales(rt, w)?;
                Ok(MuseLayer {
                    name: format!("{MUSE_TEXT_MODEL}.layers.{l}"),
                    weights: w,
                    qkv_proj: linear(&w.qkv_proj)?,
                    output_gate_proj: linear(&w.output_gate_proj)?,
                    o_proj: linear(&w.o_proj)?,
                    gate_up_proj: linear(&w.gate_up_proj)?,
                    down_proj: linear(&w.down_proj)?,
                    use_rope,
                })
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            weights,
            vocab: VocabShard::new(
                config.vocab_size,
                DEFAULT_VOCAB_PADDING_SIZE,
                tp.rank as i64,
                world,
            )?,
            vocab_size: config.vocab_size,
            dims: LayerSizes {
                hidden: config.hidden_size,
                heads: config.num_attention_heads / world,
                kv_heads: config.num_key_value_heads / world,
                head_dim: config.head_dim,
                rms_norm_eps: config.rms_norm_eps,
                post_norm_eps: config.post_norm_eps,
                qk_scale_factor: config.qk_scale_factor,
            },
            layers,
            lm_head: linear(&weights.lm_head)?,
            output_multiplier: config.output_multiplier,
            final_logit_softcapping: config.final_logit_softcapping,
            aux_layers: Vec::new(),
            rotary_name: format!(
                "{MUSE_TEXT_MODEL}.layers.{}.self_attn.rotary_emb",
                config.use_rope.iter().position(|&rope| rope).unwrap_or(0)
            ),
            kv_scale: ops::full(&[1], 1.0, DType::F32, rt.device())?,
        })
    }

    /// `set_aux_hidden_state_layers`: the forward also returns the states in
    /// front of `layers`, for a draft that names the layers before them
    /// (`target_layer_ids` of a DFlash config, one less each); 0 stands for
    /// the embeddings, the number of layers for the last one's output.
    pub fn with_aux_layers(mut self, layers: &[usize]) -> Result<Self> {
        if let Some(layer) = layers.iter().find(|&&l| l > self.layers.len()) {
            return Err(Error::new(format!(
                "auxiliary states of layer {layer} of {}",
                self.layers.len()
            )));
        }
        self.aux_layers = layers.to_vec();
        self.aux_layers.sort_unstable();
        self.aux_layers.dedup();
        Ok(self)
    }

    /// `embed_input_ids`: the embeddings of int32 or int64 `[tokens]` ids,
    /// float16 `[tokens, hidden]`.
    pub fn embed(&self, rt: &Runtime, comm: &TpCommunicator, input_ids: &Tensor) -> Result<Tensor> {
        let embeds = packed_embedding(comm, input_ids, &self.weights.embed_tokens, &self.vocab)?;
        rt.observe("model.embed_tokens", &[&embeds])?;
        self.embed_norm(rt, &embeds)
    }

    /// `embed_norm`, which the draft model shares.
    pub(crate) fn embed_norm(&self, rt: &Runtime, embeds: &Tensor) -> Result<Tensor> {
        let normed = rms_norm(embeds, self.dims.rms_norm_eps)?;
        rt.observe("model.embed_norm", &[&normed])?;
        Ok(normed)
    }

    /// The embedding and the head as a draft model shares them.
    pub fn target_head(&self) -> TargetHead<'_> {
        TargetHead {
            layers: SharedLayers::Muse(self),
            vocab: self.vocab,
            vocab_size: self.vocab_size,
        }
    }

    /// `MuseGlimmerModel.forward` of one step, which writes its keys and
    /// values into `caches` (one per layer).
    pub fn forward(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        caches: &[MuseLayerCache],
        step: &MuseStep<'_>,
    ) -> Result<ModelOutput> {
        if caches.len() != self.layers.len() {
            return Err(Error::new(format!(
                "{} layer caches for {} layers",
                caches.len(),
                self.layers.len()
            )));
        }
        let mut aux = Vec::with_capacity(self.aux_layers.len());
        let mut keep = |layer: usize, state: &Tensor| -> Result<()> {
            if self.aux_layers.binary_search(&layer).is_ok() {
                aux.push(state.shallow_clone()?);
            }
            Ok(())
        };
        let mut hidden_states = step.embeds.shallow_clone()?;
        keep(0, &hidden_states)?;
        let few = match self.layers.first() {
            Some(first) if !rt.observing() => {
                let rows = hidden_states.sizes()?[0];
                FewRows::new(rt, self.dims, first.weights, rows)?
            }
            _ => None,
        };
        if let Some(few) = few {
            hidden_states = self.few_rows(comm, &few, caches, step, hidden_states, keep)?;
        } else {
            for (l, (layer, cache)) in self.layers.iter().zip(caches).enumerate() {
                hidden_states = self.layer(rt, comm, layer, cache, step, &hidden_states)?;
                keep(l + 1, &hidden_states)?;
            }
        }
        let normed = rms_norm_f32(&hidden_states, &self.weights.norm, self.dims.rms_norm_eps)?;
        if rt.observing() {
            rt.observe("model.norm", &[&normed])?;
            let mut outputs = vec![&normed];
            outputs.extend(&aux);
            rt.observe(MUSE_TEXT_MODEL, &outputs)?;
        }
        Ok(ModelOutput {
            hidden_states: normed,
            aux_hidden_states: aux,
        })
    }

    /// All layers with this port's kernels for few rows. A norm in front of a
    /// layer comes with the sum at the end of the layer before; `keep` gets
    /// the hidden states behind every layer with their number.
    fn few_rows(
        &self,
        comm: &TpCommunicator,
        few: &FewRows<'_>,
        caches: &[MuseLayerCache],
        step: &MuseStep<'_>,
        mut hidden: Tensor,
        mut keep: impl FnMut(usize, &Tensor) -> Result<()>,
    ) -> Result<Tensor> {
        let missing = || Error::new("the norms of a layer gave no result");
        let first = self.layers.first().map(|l| &l.weights.input_layernorm);
        let (_, mut normed) = few.norms(None, &hidden, first)?;
        for (l, (layer, cache)) in self.layers.iter().zip(caches).enumerate() {
            let w = layer.weights;
            let (planner, attention) = plan_of(layer, cache, step)?;
            let to = Places {
                pages: &cache.pages,
                slots: attention.slot_mapping(),
                positions: step.positions,
                cos_sin: layer.use_rope.then_some(&self.weights.rotary_cos_sin),
            };
            let inputs = few.attention_in(w, &normed.ok_or_else(missing)?, &to)?;
            let out = planner.attend(attention, &inputs.query, cache.pages.read())?;
            let out = reduce(comm, few.attention_out(&w.o_proj, &out, &inputs.gate)?)?;
            let behind = Some((&out, &w.post_attention_layernorm));
            let (sum, x) = few.norms(behind, &hidden, Some(&w.pre_feedforward_layernorm))?;
            let act = few.mlp_in(&w.gate_up_proj, &x.ok_or_else(missing)?)?;
            let out = reduce(comm, few.mlp_out(&w.down_proj, &act)?)?;
            let behind = Some((&out, &w.post_feedforward_layernorm));
            let next = self.layers.get(l + 1).map(|l| &l.weights.input_layernorm);
            let (sum, x) = few.norms(behind, &sum.ok_or_else(missing)?, next)?;
            hidden = sum.ok_or_else(missing)?;
            normed = x;
            keep(l + 1, &hidden)?;
        }
        Ok(hidden)
    }

    /// `MuseGlimmerDecoderLayer.forward` with the norm kernel of
    /// `vllm_sm75_muse`, which also adds the residual behind attention and
    /// MLP.
    fn layer(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        layer: &MuseLayer<'_>,
        cache: &MuseLayerCache,
        step: &MuseStep<'_>,
        hidden_states: &Tensor,
    ) -> Result<Tensor> {
        let observe = |module: &str, output: &Tensor| -> Result<()> {
            match rt.observing() {
                true => rt.observe(&format!("{}.{module}", layer.name), &[output]),
                false => Ok(()),
            }
        };
        let (w, d) = (layer.weights, &self.dims);
        let x = muse_norm(hidden_states, &w.input_layernorm, None, d.rms_norm_eps)?;
        observe("input_layernorm", &x)?;
        let x = self.attention(rt, comm, layer, cache, step, &x)?;
        observe("self_attn", &x)?;
        let residual = muse_norm(
            &x,
            &w.post_attention_layernorm,
            Some(hidden_states),
            d.post_norm_eps,
        )?;
        observe("post_attention_layernorm", &residual)?;
        let x = muse_norm(
            &residual,
            &w.pre_feedforward_layernorm,
            None,
            d.rms_norm_eps,
        )?;
        observe("pre_feedforward_layernorm", &x)?;
        let gate_up = layer.gate_up_proj.forward(&x)?;
        observe("mlp.gate_up_proj", &gate_up)?;
        let x = silu_and_mul(&gate_up)?;
        observe("mlp.act_fn", &x)?;
        let x = reduce(comm, layer.down_proj.forward(&x)?)?;
        observe("mlp.down_proj", &x)?;
        observe("mlp", &x)?;
        let out = muse_norm(
            &x,
            &w.post_feedforward_layernorm,
            Some(&residual),
            d.post_norm_eps,
        )?;
        observe("post_feedforward_layernorm", &out)?;
        if rt.observing() {
            rt.observe(&layer.name, &[&out, &residual])?;
        }
        Ok(out)
    }

    /// `MuseGlimmerAttention.forward` of the normalized hidden states.
    fn attention(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        layer: &MuseLayer<'_>,
        cache: &MuseLayerCache,
        step: &MuseStep<'_>,
        x: &Tensor,
    ) -> Result<Tensor> {
        let observe = |module: &str, outputs: &[&Tensor]| -> Result<()> {
            match rt.observing() {
                true => rt.observe(&format!("{}.self_attn.{module}", layer.name), outputs),
                false => Ok(()),
            }
        };
        let d = &self.dims;
        let (planner, attention) = plan_of(layer, cache, step)?;
        let (q_size, kv_size) = (d.heads * d.head_dim, d.kv_heads * d.head_dim);
        let qkv = layer.qkv_proj.forward(x)?;
        observe("qkv_proj", &[&qkv])?;
        let parts = ops::split_with_sizes(&qkv, &[q_size, kv_size, kv_size], -1)?;
        let [q, k, v] = &parts[..] else {
            return Err(Error::new("the projection has no three parts"));
        };
        // The norm of every head's query and key, then the positions.
        let head_norm = |x: &Tensor, size: i64| -> Result<Tensor> {
            let normed = rms_norm(&ops::reshape(x, &[-1, d.head_dim])?, d.rms_norm_eps)?;
            observe("qk_norm", &[&normed])?;
            ops::reshape(&normed, &[-1, size])
        };
        let q = ops::mul_scalar(&head_norm(q, q_size)?, d.qk_scale_factor)?;
        let k = head_norm(k, kv_size)?;
        if layer.use_rope {
            let cos_sin = &self.weights.rotary_cos_sin;
            rotary_embedding(step.positions, &q, Some(&k), d.head_dim, cos_sin)?;
            rt.observe(&self.rotary_name, &[&q, &k])?;
        }
        let heads = |x: &Tensor, n: i64| ops::reshape(x, &[-1, n, d.head_dim]);
        cache.pages.store(
            attention,
            &heads(&k, d.kv_heads)?,
            &heads(v, d.kv_heads)?,
            &self.kv_scale,
        )?;
        let out = planner.attend(attention, &heads(&q, d.heads)?, cache.pages.read())?;
        let out = ops::reshape(&out, &[-1, q_size])?;
        observe("attn", &[&out])?;
        let gate = layer.output_gate_proj.forward(x)?;
        observe("output_gate_proj", &[&gate])?;
        let gated = ops::mul(&ops::sigmoid(&gate)?, &out)?;
        let out = reduce(comm, layer.o_proj.forward(&gated)?)?;
        observe("o_proj", &[&out])?;
        Ok(out)
    }

    /// `compute_logits(hidden_states[logits_indices])`: the logits `[rows,
    /// vocab_size]` of the int64 `logits_indices` rows of the forward's
    /// output.
    pub fn compute_logits(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        hidden_states: &Tensor,
        logits_indices: &Tensor,
    ) -> Result<Tensor> {
        let rows = ops::index(hidden_states, &[Some(logits_indices)])?;
        self.gather_logits(rt, comm, &self.local_logits(&rows)?)
    }

    /// This rank's part of the logits of every row of `hidden_states`.
    pub fn local_logits(&self, hidden_states: &Tensor) -> Result<Tensor> {
        self.lm_head.forward(hidden_states)
    }

    /// The logits `[rows, vocab_size]` of rows of
    /// [`MuseModel::local_logits`]: scaled, and capped at both ends.
    pub fn gather_logits(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        local: &Tensor,
    ) -> Result<Tensor> {
        let logits = gather_logits(comm, local, self.vocab_size)?;
        rt.observe(MUSE_LOGITS_PROCESSOR, &[&logits])?;
        let cap = self.final_logit_softcapping;
        let logits = ops::mul_scalar(&logits, self.output_multiplier)?;
        ops::mul_scalar(&ops::tanh(&ops::div_scalar(&logits, cap)?)?, cap)
    }
}

/// The planner and the plan of a layer's KV group.
fn plan_of<'a>(
    layer: &MuseLayer<'_>,
    cache: &MuseLayerCache,
    step: &MuseStep<'a>,
) -> Result<(&'a AttentionPlanner, &'a AttentionStep)> {
    let group = cache.group;
    (step.planners.get(group).zip(step.attention.get(group)))
        .ok_or_else(|| Error::new(format!("{}: no plan of KV group {group}", layer.name)))
}

/// The sum of a row-parallel layer's output over the ranks.
fn reduce(comm: &TpCommunicator, x: Tensor) -> Result<Tensor> {
    match comm.world_size() {
        1 => Ok(x),
        _ => comm.all_reduce(&x),
    }
}
