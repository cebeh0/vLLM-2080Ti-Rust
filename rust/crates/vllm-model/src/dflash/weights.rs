// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weights of the DFlash2 draft model as one rank holds them after the
//! reference's loader and `process_weights_after_loading`: BF16 tensors
//! cast to FP16, NVFP4 ones repacked for the Humming GEMM, the q/k/v and
//! gate/up projections stacked, attention and MLP split over the
//! tensor-parallel group, everything else replicated, plus what the
//! reference derives from them once.

use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::config::{DraftConfig, DraftKind};
use crate::humming::WeightRepack;
use crate::linear::LinearWeight;
use crate::nvfp4;
use crate::ops;
use crate::quant::WeightQuant;
use crate::weights::{push_linear, require_repack_bits, rotary_cos_sin_cache, Source, TpRank};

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
    pub qkv_proj: LinearWeight,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    /// `[hidden, q size]`, this rank's columns.
    pub o_proj: LinearWeight,
    pub post_attention_layernorm: Tensor,
    pub mlp_conv: ConvWeights,
    /// `[gate | up, hidden]`, this rank's rows of both.
    pub gate_up_proj: LinearWeight,
    /// `[hidden, intermediate]`, this rank's columns.
    pub down_proj: LinearWeight,
    /// `initialize_down_projection_bound` of the SM75 transport: the largest
    /// L2 norm of a row of this rank's `down_proj`.
    pub down_proj_l2_bound: Option<f64>,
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
    pub fc: LinearWeight,
    pub hidden_norm: Tensor,
    pub layers: Vec<DraftLayerWeights>,
    pub norm: Tensor,
    pub selector: SelectorWeights,
    /// `_fused_kv_weight`: the K/V rows of every layer's `qkv_proj`,
    /// `[layers * 2 * kv size, hidden]`. Packed ones cannot be taken apart.
    pub fused_kv: Option<Tensor>,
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
    src: Source<'a>,
    /// The kernel that repacks NVFP4 projections; None for BF16 ones.
    repack: Option<&'a WeightRepack>,
    read: Vec<String>,
}

impl Loader<'_> {
    /// Notes the tensor `name`, which must have `shape` and `dtype`.
    fn expect(&mut self, name: &str, shape: &[usize], dtype: DType) -> Result<()> {
        let (_, info) = self.src.ckpt.info(name)?;
        if info.shape != shape || info.dtype != dtype {
            return Err(Error::new(format!(
                "{name}: {:?} {:?}, expected {shape:?} {dtype:?}",
                info.shape, info.dtype
            )));
        }
        self.read.push(name.to_owned());
        Ok(())
    }

    /// Notes the tensors of the NVFP4 projection `name`.
    fn expect_nvfp4(&mut self, name: &str, outputs: usize, inputs: usize) -> Result<()> {
        let groups = inputs / nvfp4::GROUP;
        self.expect(&format!("{name}.weight"), &[outputs, inputs / 2], DType::U8)?;
        self.expect(
            &format!("{name}.weight_scale"),
            &[outputs, groups],
            DType::F8E4M3,
        )?;
        self.expect(&format!("{name}.weight_scale_2"), &[], DType::F32)
    }

    /// The whole BF16 tensor in FP16.
    fn replicated(&mut self, name: String, shape: &[i64]) -> Result<Tensor> {
        let shape = shape.iter().map(|&d| size(d)).collect::<Result<Vec<_>>>()?;
        self.expect(&name, &shape, DType::BF16)?;
        self.src.replicated(&name, &shape)
    }

    /// The projections `parts` of `inputs`, given with their outputs, one
    /// below the other: of each this rank's outputs, or all of them.
    fn column(&mut self, parts: &[(String, i64)], inputs: i64, all: bool) -> Result<LinearWeight> {
        let inputs = size(inputs)?;
        let mut rows = Vec::with_capacity(parts.len());
        for (name, outputs) in parts {
            let outputs = size(*outputs)?;
            match self.repack {
                Some(_) => self.expect_nvfp4(name, outputs, inputs)?,
                None => self.expect(&format!("{name}.weight"), &[outputs, inputs], DType::BF16)?,
            }
            let (start, len) = match all {
                true => (0, outputs),
                false => self.src.tp.shard(outputs)?,
            };
            rows.push((name.as_str(), start, len));
        }
        if let Some(repack) = self.repack {
            let packed = nvfp4::column(&self.src, &rows, inputs, repack)?;
            return Ok(LinearWeight::Nvfp4(packed));
        }
        let rows = (rows.iter())
            .map(|&(name, start, len)| self.src.rows(&format!("{name}.weight"), start, len))
            .collect::<Result<Vec<_>>>()?;
        let weight = HostTensor::cat_rows(&rows)?;
        Ok(LinearWeight::Half(self.src.half(&weight)?))
    }

    /// The projection `name` of this rank's part of `inputs`.
    fn row(&mut self, name: &str, outputs: i64, inputs: i64) -> Result<LinearWeight> {
        let (outputs, inputs) = (size(outputs)?, size(inputs)?);
        if let Some(repack) = self.repack {
            self.expect_nvfp4(name, outputs, inputs)?;
            let packed = nvfp4::row(&self.src, name, outputs, inputs, repack)?;
            return Ok(LinearWeight::Nvfp4(packed));
        }
        let name = format!("{name}.weight");
        self.expect(&name, &[outputs, inputs], DType::BF16)?;
        let weight = self.src.sharded(&name, 1)?;
        Ok(LinearWeight::Half(self.src.half(&weight)?))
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
        let attn = |name: &str| format!("{p}.self_attn.{name}");
        let mlp = |name: &str| format!("{p}.mlp.{name}");
        let queries = c.num_attention_heads * c.head_dim;
        let keys = c.num_key_value_heads * c.head_dim;
        let qkv = [
            (attn("q_proj"), queries),
            (attn("k_proj"), keys),
            (attn("v_proj"), keys),
        ];
        let gate_up = [
            (mlp("gate_proj"), c.intermediate_size),
            (mlp("up_proj"), c.intermediate_size),
        ];
        let down_proj = self.row(&mlp("down_proj"), hidden, c.intermediate_size)?;
        Ok(DraftLayerWeights {
            input_layernorm: self.replicated(format!("{p}.input_layernorm.weight"), &[hidden])?,
            attention_conv: self.conv(&format!("{p}.attention_conv"), c)?,
            qkv_proj: self.column(&qkv, hidden, false)?,
            q_norm: self.replicated(attn("q_norm.weight"), &[c.head_dim])?,
            k_norm: self.replicated(attn("k_norm.weight"), &[c.head_dim])?,
            o_proj: self.row(&attn("o_proj"), hidden, queries)?,
            post_attention_layernorm: self
                .replicated(format!("{p}.post_attention_layernorm.weight"), &[hidden])?,
            mlp_conv: self.conv(&format!("{p}.mlp_conv"), c)?,
            gate_up_proj: self.column(&gate_up, hidden, false)?,
            down_proj_l2_bound: match c.kind {
                DraftKind::Sm75Transport => Some(row_l2_bound(down_proj.half()?)?),
                DraftKind::WideResidual => None,
            },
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
    /// Loads the draft checkpoint `ckpt` for rank `tp` onto `device`. One
    /// with NVFP4 weights needs the 4-bit `repack` kernel on that device.
    pub fn load(
        ckpt: &Checkpoint,
        config: &DraftConfig,
        tp: TpRank,
        device: Device,
        repack: Option<&WeightRepack>,
    ) -> Result<Self> {
        let hidden = config.hidden_size;
        let repack = match (config.kind, repack) {
            (DraftKind::Sm75Transport, _) => None,
            (DraftKind::WideResidual, None) => {
                return Err(Error::new("an NVFP4 draft without a repack kernel"))
            }
            (DraftKind::WideResidual, Some(repack)) => {
                require_repack_bits(repack, 4)?;
                Some(repack)
            }
        };
        let aux = i64::try_from(config.target_layer_ids.len())
            .map_err(|_| Error::new("too many target layers"))?;
        let mut loader = Loader {
            src: Source {
                ckpt,
                tp,
                device,
                quant: WeightQuant::ModelOptNvfp4,
            },
            repack,
            read: Vec::new(),
        };
        let fc = loader.column(&[("fc".to_owned(), hidden)], aux * hidden, true)?;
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
        let fused_kv = match config.kind {
            DraftKind::Sm75Transport => {
                let kv_rows = (layers.iter())
                    .map(|l| ops::slice(l.qkv_proj.half()?, 0, Some(q_rows), None))
                    .collect::<Result<Vec<_>>>()?;
                Some(ops::cat(&kv_rows.iter().collect::<Vec<_>>(), 0)?)
            }
            DraftKind::WideResidual => None,
        };
        let k_norms: Vec<&Tensor> = layers.iter().map(|l| &l.k_norm).collect();
        Ok(Self {
            fc,
            hidden_norm,
            norm,
            selector,
            fused_kv,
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
        push_linear(&mut out, "model.fc.", &self.fc);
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
                (format!("{p}.self_attn.q_norm.weight"), &w.q_norm),
                (format!("{p}.self_attn.k_norm.weight"), &w.k_norm),
            ]);
            for (name, w) in [
                ("self_attn.qkv_proj", &w.qkv_proj),
                ("self_attn.o_proj", &w.o_proj),
                ("mlp.gate_up_proj", &w.gate_up_proj),
                ("mlp.down_proj", &w.down_proj),
            ] {
                push_linear(&mut out, &format!("{p}.{name}."), w);
            }
        }
        out.push((
            "model.layers.0.self_attn.rotary_emb.cos_sin_cache".into(),
            &self.rotary_cos_sin,
        ));
        if let Some(fused_kv) = &self.fused_kv {
            out.push(("fused_kv_weight".into(), fused_kv));
        }
        out.push(("k_norm_weights".into(), &self.k_norms));
        out
    }
}
