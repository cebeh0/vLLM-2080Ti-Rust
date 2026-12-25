// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weights of the DFlash2 draft model as one rank holds them after the
//! reference's loader and `process_weights_after_loading`: BF16 tensors
//! cast to FP16, the q/k/v and gate/up projections stacked, attention and
//! MLP split over the tensor-parallel group, everything else replicated,
//! plus what the reference derives from them once.

use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::config::DraftConfig;
use crate::ops;
use crate::weights::{rotary_cos_sin_cache, upload, TpRank, PARAM_DTYPE};

/// `DFlashGroupedConv`: the kernel both sides start from and the projection
/// that corrects it per token.
#[derive(Debug)]
pub struct ConvWeights {
    /// `[2, taps, hidden]`: side (before and after the wrapped module), tap.
    pub base_kernel: Tensor,
    /// `[2 * taps * groups, hidden]`.
    pub kernel_projection: Tensor,
}

/// One `DFlash2Qwen3DecoderLayer`.
#[derive(Debug)]
pub struct DraftLayerWeights {
    pub input_layernorm: Tensor,
    pub attention_conv: ConvWeights,
    /// `[q of this rank's heads | k | v, hidden]`.
    pub qkv_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    /// `[hidden, q size]`, this rank's columns.
    pub o_proj: Tensor,
    pub post_attention_layernorm: Tensor,
    pub mlp_conv: ConvWeights,
    /// `[gate | up, hidden]`, this rank's rows of both.
    pub gate_up_proj: Tensor,
    /// `[hidden, intermediate]`, this rank's columns.
    pub down_proj: Tensor,
    /// `initialize_down_projection_bound`: the largest L2 norm of a row of
    /// this rank's `down_proj`.
    pub down_proj_l2_bound: f64,
}

/// `CandidateSelector`.
#[derive(Debug)]
pub struct SelectorWeights {
    /// `[vocab, rank]`.
    pub predecessor_codebook: Tensor,
    pub successor_codebook: Tensor,
    /// `[rank, hidden]`.
    pub hidden_projection: Tensor,
}

/// The draft model's weights on one rank. Embedding and head are the
/// target's.
#[derive(Debug)]
pub struct DraftWeights {
    /// `fc`: `[hidden, aux states * hidden]`.
    pub fc: Tensor,
    pub hidden_norm: Tensor,
    pub layers: Vec<DraftLayerWeights>,
    pub norm: Tensor,
    pub selector: SelectorWeights,
    /// `_fused_kv_weight`: the K/V rows of every layer's `qkv_proj`,
    /// `[layers * 2 * kv size, hidden]`.
    pub fused_kv: Tensor,
    /// `_k_norm_weights`: every layer's `k_norm`, `[layers, head_dim]`.
    pub k_norms: Tensor,
    /// `rotary_emb.cos_sin_cache`, `[max_position, head_dim]`, one for all
    /// layers.
    pub rotary_cos_sin: Tensor,
}

fn size(v: i64) -> Result<usize> {
    usize::try_from(v).map_err(|_| Error::new(format!("size {v}")))
}

/// Reads the draft checkpoint for one rank and remembers what was read.
struct Loader<'a> {
    ckpt: &'a Checkpoint,
    tp: TpRank,
    device: Device,
    read: Vec<String>,
}

impl Loader<'_> {
    fn check(&self, name: &str, shape: &[i64]) -> Result<()> {
        let (_, info) = self.ckpt.info(name)?;
        let expected = shape.iter().map(|&d| size(d)).collect::<Result<Vec<_>>>()?;
        if info.shape != expected || info.dtype != DType::BF16 {
            return Err(Error::new(format!(
                "{name}: {:?} {:?}, expected {expected:?} BF16",
                info.shape, info.dtype
            )));
        }
        Ok(())
    }

    /// The runtime's FP16 parameter holding `host`.
    fn half(&self, host: &HostTensor) -> Result<Tensor> {
        upload(host, PARAM_DTYPE, self.device)
    }

    /// The whole tensor, whose shape must be `shape`.
    fn host(&mut self, name: String, shape: &[i64]) -> Result<HostTensor> {
        self.check(&name, shape)?;
        let host = self.ckpt.read(&name)?;
        self.read.push(name);
        Ok(host)
    }

    fn replicated(&mut self, name: String, shape: &[i64]) -> Result<Tensor> {
        let host = self.host(name, shape)?;
        self.half(&host)
    }

    /// This rank's part along `dim` of a tensor of `shape`.
    fn shard(&mut self, name: String, shape: &[i64], dim: usize) -> Result<HostTensor> {
        self.check(&name, shape)?;
        let (start, len) = self.tp.shard(size(shape[dim])?)?;
        let host = self.ckpt.read_narrow(&name, dim, start, len)?;
        self.read.push(name);
        Ok(host)
    }

    fn conv(&mut self, prefix: &str, c: &DraftConfig) -> Result<ConvWeights> {
        let taps = c.conv_kernel_size;
        Ok(ConvWeights {
            base_kernel: self
                .replicated(format!("{prefix}.base_kernel"), &[2, taps, c.hidden_size])?,
            kernel_projection: self.replicated(
                format!("{prefix}.kernel_projection.weight"),
                &[2 * taps * c.conv_groups(), c.hidden_size],
            )?,
        })
    }

    fn layer(&mut self, l: usize, c: &DraftConfig) -> Result<DraftLayerWeights> {
        let p = format!("layers.{l}");
        let hidden = c.hidden_size;
        let q_rows = [c.num_attention_heads * c.head_dim, hidden];
        let kv_rows = [c.num_key_value_heads * c.head_dim, hidden];
        let mlp_rows = [c.intermediate_size, hidden];
        let qkv = [
            self.shard(format!("{p}.self_attn.q_proj.weight"), &q_rows, 0)?,
            self.shard(format!("{p}.self_attn.k_proj.weight"), &kv_rows, 0)?,
            self.shard(format!("{p}.self_attn.v_proj.weight"), &kv_rows, 0)?,
        ];
        let gate_up = [
            self.shard(format!("{p}.mlp.gate_proj.weight"), &mlp_rows, 0)?,
            self.shard(format!("{p}.mlp.up_proj.weight"), &mlp_rows, 0)?,
        ];
        let o_proj = self.shard(
            format!("{p}.self_attn.o_proj.weight"),
            &[q_rows[1], q_rows[0]],
            1,
        )?;
        let down_proj = self.shard(
            format!("{p}.mlp.down_proj.weight"),
            &[mlp_rows[1], mlp_rows[0]],
            1,
        )?;
        let down_proj = self.half(&down_proj)?;
        Ok(DraftLayerWeights {
            input_layernorm: self.replicated(format!("{p}.input_layernorm.weight"), &[hidden])?,
            attention_conv: self.conv(&format!("{p}.attention_conv"), c)?,
            qkv_proj: self.half(&HostTensor::cat_rows(&qkv)?)?,
            q_norm: self.replicated(format!("{p}.self_attn.q_norm.weight"), &[c.head_dim])?,
            k_norm: self.replicated(format!("{p}.self_attn.k_norm.weight"), &[c.head_dim])?,
            o_proj: self.half(&o_proj)?,
            post_attention_layernorm: self
                .replicated(format!("{p}.post_attention_layernorm.weight"), &[hidden])?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"), c)?,
            gate_up_proj: self.half(&HostTensor::cat_rows(&gate_up)?)?,
            down_proj_l2_bound: row_l2_bound(&down_proj)?,
            down_proj,
        })
    }
}

/// `vector_norm(weight.float(), dim=1).amax().item()`.
fn row_l2_bound(weight: &Tensor) -> Result<f64> {
    let norms = ops::l2_norm(&ops::to_dtype(weight, DType::F32)?, 1)?;
    let max = ops::amax(&norms, &[])?.to_vec::<f32>()?;
    max.first()
        .map(|&m| f64::from(m))
        .ok_or_else(|| Error::new("a projection without rows"))
}

impl DraftWeights {
    /// Loads the draft checkpoint `ckpt` for rank `tp` onto `device`.
    pub fn load(
        ckpt: &Checkpoint,
        config: &DraftConfig,
        tp: TpRank,
        device: Device,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let aux = i64::try_from(config.target_layer_ids.len())
            .map_err(|_| Error::new("too many target layers"))?;
        let mut loader = Loader {
            ckpt,
            tp,
            device,
            read: Vec::new(),
        };
        let fc = loader.replicated("fc.weight".into(), &[hidden, aux * hidden])?;
        let hidden_norm = loader.replicated("hidden_norm.weight".into(), &[hidden])?;
        let norm = loader.replicated("norm.weight".into(), &[hidden])?;
        let layers = (0..config.num_hidden_layers)
            .map(|l| loader.layer(l, config))
            .collect::<Result<Vec<_>>>()?;
        let codebook = [config.vocab_size, config.selector_rank];
        let s = "candidate_selector";
        let selector = SelectorWeights {
            predecessor_codebook: loader
                .replicated(format!("{s}.predecessor_codebook"), &codebook)?,
            successor_codebook: loader.replicated(format!("{s}.successor_codebook"), &codebook)?,
            hidden_projection: loader.replicated(
                format!("{s}.hidden_projection.weight"),
                &[config.selector_rank, hidden],
            )?,
        };
        // An embedding, a head or a mask embedding of the draft's own would
        // be used by the reference in place of the target's.
        if let Some(extra) = ckpt.names().find(|n| !loader.read.iter().any(|r| r == n)) {
            return Err(Error::new(format!(
                "the draft checkpoint has {extra}, which the port does not use"
            )));
        }

        let q_rows = config.num_attention_heads * config.head_dim
            / i64::try_from(tp.world).map_err(|_| Error::new("TP size"))?;
        config.kv_heads_per_rank(tp)?;
        let kv_rows = layers
            .iter()
            .map(|l| ops::slice(&l.qkv_proj, 0, Some(q_rows), None))
            .collect::<Result<Vec<_>>>()?;
        let k_norms: Vec<&Tensor> = layers.iter().map(|l| &l.k_norm).collect();
        Ok(Self {
            fc,
            hidden_norm,
            norm,
            selector,
            fused_kv: ops::cat(&kv_rows.iter().collect::<Vec<_>>(), 0)?,
            k_norms: ops::stack(&k_norms, 0)?,
            rotary_cos_sin: rotary_cos_sin_cache(
                config.head_dim,
                config.rope_theta,
                config.max_position_embeddings,
                device,
            )?,
            layers,
        })
    }

    /// Every tensor under the reference's runtime name, then the ones it
    /// derives (`_fused_kv_weight` and `_k_norm_weights` of the model).
    pub fn named_tensors(&self) -> Vec<(String, &Tensor)> {
        let mut out: Vec<(String, &Tensor)> = vec![
            ("model.fc.weight".into(), &self.fc),
            ("model.hidden_norm.weight".into(), &self.hidden_norm),
            ("model.norm.weight".into(), &self.norm),
            (
                "model.candidate_selector.predecessor_codebook".into(),
                &self.selector.predecessor_codebook,
            ),
            (
                "model.candidate_selector.successor_codebook".into(),
                &self.selector.successor_codebook,
            ),
            (
                "model.candidate_selector.hidden_projection.weight".into(),
                &self.selector.hidden_projection,
            ),
        ];
        for (l, w) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{l}");
            let convs = [
                ("attention_conv", &w.attention_conv),
                ("mlp_conv", &w.mlp_conv),
            ];
            for (name, conv) in convs {
                out.push((format!("{p}.{name}.base_kernel"), &conv.base_kernel));
                out.push((
                    format!("{p}.{name}.kernel_projection.weight"),
                    &conv.kernel_projection,
                ));
            }
            out.extend([
                (format!("{p}.input_layernorm.weight"), &w.input_layernorm),
                (
                    format!("{p}.post_attention_layernorm.weight"),
                    &w.post_attention_layernorm,
                ),
                (format!("{p}.self_attn.qkv_proj.weight"), &w.qkv_proj),
                (format!("{p}.self_attn.q_norm.weight"), &w.q_norm),
                (format!("{p}.self_attn.k_norm.weight"), &w.k_norm),
                (format!("{p}.self_attn.o_proj.weight"), &w.o_proj),
                (format!("{p}.mlp.gate_up_proj.weight"), &w.gate_up_proj),
                (format!("{p}.mlp.down_proj.weight"), &w.down_proj),
            ]);
        }
        out.push((
            "model.layers.0.self_attn.rotary_emb.cos_sin_cache".into(),
            &self.rotary_cos_sin,
        ));
        out.push(("fused_kv_weight".into(), &self.fused_kv));
        out.push(("k_norm_weights".into(), &self.k_norms));
        out
    }
}
