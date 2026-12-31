// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The parameters and buffers of the Muse Glimmer 1.5 text model on one
//! tensor-parallel rank, built from a checkpoint the way the reference builds
//! them: `hf_to_vllm_mapper` of `muse_glimmer.py` and the weight loaders of the
//! linear and embedding layers. There are checkpoints in two formats.
//!
//! In NVFP4 (`modelopt.py` and `process_weights_after_loading` of
//! `HummingNvFp4LinearKernel`) every linear layer, the embedding and the output
//! layer are 4-bit
//! codes (float4_e2m1, two per byte), a float8_e4m3fn scale per 16 input
//! channels and one float32 scale per tensor. The checkpoint gives the MLP
//! layers an activation scale too (W4A4); SM75 has no kernels for that, and
//! the reference falls back to FP16 activations
//! (`check_and_fallback_input_schema`), so the scale is not read.
//!
//! The fractional INT4 one (`fractional_q4.py`, `crate::w4a8`) has an FP16
//! scale and offset for 256 input channels, and all activations are INT8.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;
use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::w4a8::PackedWeight;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::MuseConfig;
use crate::embedding::{VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use crate::humming::WeightRepack;
use crate::linear::{LinearWeight, Nvfp4Weight};
use crate::nvfp4::{self, Rows, GROUP};
use crate::quant::WeightQuant;
use crate::w4a8;
use crate::weights::{
    announce_layers, expect_shape, push_linear, push_nvfp4, push_w4a8, require_repack_bits,
    rotary_cos_sin_cache, usize_of, Source, TpRank, CKPT,
};

/// The embedding on one rank: its rows of the checkpoint, unchanged.
#[derive(Debug)]
pub struct PackedEmbedding {
    /// Two 4-bit values per byte, uint8 `[rows, hidden / 2]`.
    pub weight: Tensor,
    pub scales: EmbeddingScales,
}

/// How the 4-bit values of a [`PackedEmbedding`] become numbers.
#[derive(Debug)]
pub enum EmbeddingScales {
    /// `PackedMuseEmbedding`.
    Nvfp4 {
        /// float8_e4m3fn `[rows, hidden / 16]`.
        weight_scale: Tensor,
        /// float32 `[1]`.
        weight_scale_2: Tensor,
    },
    /// `MuseFractionalEmbeddingMethod`: both float16 `[rows, hidden / 256]`.
    W4a8 {
        weight_scale: Tensor,
        zero_point: Tensor,
    },
}

/// The matrices of a decoder layer in NVFP4, or what computes with them.
#[derive(Debug)]
pub struct Projections<W> {
    /// This rank's query rows, then its key and value rows.
    pub qkv_proj: W,
    pub output_gate_proj: W,
    pub o_proj: W,
    /// This rank's gate rows, then its up rows.
    pub gate_up_proj: W,
    pub down_proj: W,
}

impl<W> Projections<W> {
    /// Every matrix under its name in the reference's layer.
    fn named(&self) -> [(&'static str, &W); 5] {
        [
            ("self_attn.qkv_proj", &self.qkv_proj),
            ("self_attn.output_gate_proj", &self.output_gate_proj),
            ("self_attn.o_proj", &self.o_proj),
            ("mlp.gate_up_proj", &self.gate_up_proj),
            ("mlp.down_proj", &self.down_proj),
        ]
    }

    /// The matrices.
    pub fn all(&self) -> [&W; 5] {
        self.named().map(|(_, w)| w)
    }

    /// What `f` makes of each.
    pub fn try_map<'a, T>(&'a self, f: impl Fn(&'a W) -> Result<T>) -> Result<Projections<T>> {
        Ok(Projections {
            qkv_proj: f(&self.qkv_proj)?,
            output_gate_proj: f(&self.output_gate_proj)?,
            o_proj: f(&self.o_proj)?,
            gate_up_proj: f(&self.gate_up_proj)?,
            down_proj: f(&self.down_proj)?,
        })
    }
}

/// The matrices of a decoder layer in fractional INT4.
///
/// The reference has the output gate in a matrix of its own. Its product takes
/// the same inputs as that of the queries, keys and values, and with few rows
/// each of them keeps half of an SM75 card busy: a block computes 64 outputs.
/// In one matrix both take about the time of one. Every output is computed as
/// before, so the results are the same bit for bit.
#[derive(Debug)]
pub struct PackedProjections {
    /// This rank's query rows, its key and value rows, and the rows of its
    /// output gate, as many as those of the queries.
    pub qkv_gate_proj: PackedWeight,
    pub o_proj: PackedWeight,
    /// This rank's gate rows, then its up rows.
    pub gate_up_proj: PackedWeight,
    pub down_proj: PackedWeight,
}

impl PackedProjections {
    /// Every matrix under its name in the reference's layer; the first holds
    /// the reference's `qkv_proj` and, below it, its `output_gate_proj`.
    fn named(&self) -> [(&'static str, &PackedWeight); 4] {
        [
            ("self_attn.qkv_gate_proj", &self.qkv_gate_proj),
            ("self_attn.o_proj", &self.o_proj),
            ("mlp.gate_up_proj", &self.gate_up_proj),
            ("mlp.down_proj", &self.down_proj),
        ]
    }
}

/// The matrices of a decoder layer in the checkpoint's format.
#[derive(Debug)]
pub enum LayerProjections {
    Nvfp4(Projections<Nvfp4Weight>),
    W4a8(PackedProjections),
}

/// One decoder layer.
#[derive(Debug)]
pub struct MuseLayerWeights {
    /// The weights of the four norms, float16 `[hidden]`, without the one
    /// that the norm adds (`GemmaRMSNorm`).
    pub input_layernorm: Tensor,
    pub post_attention_layernorm: Tensor,
    pub pre_feedforward_layernorm: Tensor,
    pub post_feedforward_layernorm: Tensor,
    pub projections: LayerProjections,
}

impl MuseLayerWeights {
    /// The matrices of a layer in NVFP4.
    pub fn nvfp4(&self) -> Option<&Projections<Nvfp4Weight>> {
        match &self.projections {
            LayerProjections::Nvfp4(p) => Some(p),
            LayerProjections::W4a8(_) => None,
        }
    }
}

/// The text model on one rank.
#[derive(Debug)]
pub struct MuseWeights {
    pub embed_tokens: PackedEmbedding,
    pub layers: Vec<MuseLayerWeights>,
    /// `norm.weight`, float32, used as is.
    pub norm: Tensor,
    pub lm_head: LinearWeight,
    /// `rotary_emb.cos_sin_cache` `[max_position, head_dim]`, shared by the
    /// layers with RoPE.
    pub rotary_cos_sin: Tensor,
}

/// Checks that `quantization_config` of the NVFP4 checkpoint in `dir` makes
/// every layer of the text model NVFP4 with groups of [`GROUP`].
fn check_quantization(dir: &Path, layers: usize) -> Result<()> {
    let path = dir.join("config.json");
    let bad = |what: String| Error::new(format!("{}: {what}", path.display()));
    let text = std::fs::read_to_string(&path).map_err(|e| bad(e.to_string()))?;
    let json: Value = serde_json::from_str(&text).map_err(|e| bad(e.to_string()))?;
    let q = &json["quantization_config"];
    check_quantization_config(q, layers).map_err(|e| bad(e.to_string()))
}

fn check_quantization_config(q: &Value, layers: usize) -> Result<()> {
    if q["quant_method"] != "modelopt" || q["quant_algo"] != "MIXED_PRECISION" {
        return Err(Error::new(format!(
            "quant_method {}, quant_algo {}: the port implements modelopt, MIXED_PRECISION",
            q["quant_method"], q["quant_algo"]
        )));
    }
    let quantized = q["quantized_layers"]
        .as_object()
        .ok_or_else(|| Error::new("no quantized_layers"))?;
    let mut names = BTreeSet::from([format!("{CKPT}embed_tokens"), "lm_head".to_owned()]);
    for l in 0..layers {
        for proj in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
            names.insert(format!("{CKPT}layers.{l}.self_attn.{proj}"));
        }
        for proj in ["gate_proj", "up_proj", "down_proj"] {
            names.insert(format!("{CKPT}layers.{l}.mlp.{proj}"));
        }
    }
    for name in names {
        let layer = quantized
            .get(&name)
            .ok_or_else(|| Error::new(format!("{name} is not quantized")))?;
        let algo = layer["quant_algo"].as_str();
        if !matches!(algo, Some("NVFP4" | "W4A16_NVFP4")) || layer["group_size"] != GROUP {
            return Err(Error::new(format!(
                "{name} is {layer}, the port implements NVFP4 with groups of {GROUP}"
            )));
        }
    }
    Ok(())
}

/// The model dimensions the loader needs, as sizes.
#[derive(Debug)]
struct Dims {
    hidden: usize,
    intermediate: usize,
    /// `heads * head_dim` of the queries, and of the keys and values.
    queries: usize,
    keys: usize,
}

/// This rank's part of the `outputs` rows of matrix `name`.
fn rows_of(tp: TpRank, name: &str, outputs: usize) -> Result<Rows<'_>> {
    let (start, len) = tp.shard(outputs)?;
    Ok((name, start, len))
}

/// Loads the text model piece by piece.
#[derive(Debug)]
pub struct MuseWeightLoader<'a> {
    src: Source<'a>,
    config: &'a MuseConfig,
    /// The kernel that repacks NVFP4 weights; None for fractional INT4 ones.
    repack: Option<&'a WeightRepack>,
    d: Dims,
}

impl<'a> MuseWeightLoader<'a> {
    /// For rank `tp` onto `device`. An NVFP4 checkpoint needs the 4-bit
    /// `repack` kernel, loaded on the same device.
    pub fn new(
        ckpt: &'a Checkpoint,
        config: &'a MuseConfig,
        tp: TpRank,
        device: Device,
        repack: Option<&'a WeightRepack>,
    ) -> Result<Self> {
        let src = Source::new(ckpt, tp, device)?;
        let repack = if src.quant == WeightQuant::FractionalInt4 {
            None
        } else {
            check_quantization(ckpt.dir(), config.num_hidden_layers)?;
            let repack =
                repack.ok_or_else(|| Error::new("NVFP4 weights without a repack kernel"))?;
            require_repack_bits(repack, 4)?;
            Some(repack)
        };
        // More ranks than key and value heads would share them.
        if config.num_key_value_heads % i64::try_from(tp.world).unwrap_or(i64::MAX) != 0 {
            return Err(Error::new(format!(
                "{} key and value heads on {} ranks",
                config.num_key_value_heads, tp.world
            )));
        }
        let head = usize_of(config.head_dim, "head_dim")?;
        let heads = usize_of(config.num_attention_heads, "num_attention_heads")?;
        let kv_heads = usize_of(config.num_key_value_heads, "num_key_value_heads")?;
        Ok(Self {
            src,
            config,
            repack,
            d: Dims {
                hidden: usize_of(config.hidden_size, "hidden_size")?,
                intermediate: usize_of(config.intermediate_size, "intermediate_size")?,
                queries: heads * head,
                keys: kv_heads * head,
            },
        })
    }

    /// This rank's rows of the vocabulary. Muse's needs no padding.
    fn vocab_rows(&self) -> Result<(usize, usize)> {
        let shard = VocabShard::new(
            self.config.vocab_size,
            DEFAULT_VOCAB_PADDING_SIZE,
            self.src.tp.rank as i64,
            self.src.tp.world as i64,
        )?;
        if shard.num_org_vocab_padding() != 0 {
            return Err(Error::new(format!(
                "a vocabulary of {} needs padding, which the packed embedding has no loader for",
                self.config.vocab_size
            )));
        }
        let start = usize_of(shard.org_vocab_start_index, "org_vocab_start_index")?;
        let end = usize_of(shard.org_vocab_end_index, "org_vocab_end_index")?;
        Ok((start, end - start))
    }

    /// `embed_tokens`: this rank's vocabulary rows.
    pub fn embed_tokens(&self) -> Result<PackedEmbedding> {
        let (start, len) = self.vocab_rows()?;
        let name = format!("{CKPT}embed_tokens");
        let rows = [(name.as_str(), start, len)];
        if self.repack.is_none() {
            let [weight, scale, offset] = w4a8::read_rows(&self.src, &rows, self.d.hidden)?;
            return Ok(PackedEmbedding {
                weight: self.src.raw(&weight)?,
                scales: EmbeddingScales::W4a8 {
                    weight_scale: self.src.raw(&scale)?,
                    zero_point: self.src.raw(&offset)?,
                },
            });
        }
        let host = nvfp4::read_rows(&self.src, &rows, self.d.hidden)?;
        Ok(PackedEmbedding {
            weight: self.src.raw(&host.codes)?,
            scales: EmbeddingScales::Nvfp4 {
                weight_scale: self.src.raw(&host.scale)?,
                weight_scale_2: self.src.raw(&HostTensor {
                    dtype: DType::F32,
                    shape: vec![1],
                    bytes: host.global.to_le_bytes().to_vec(),
                })?,
            },
        })
    }

    /// `lm_head`: this rank's vocabulary rows.
    pub fn lm_head(&self) -> Result<LinearWeight> {
        let (start, len) = self.vocab_rows()?;
        let (rows, hidden) = ([("lm_head", start, len)], self.d.hidden);
        Ok(match self.repack {
            Some(repack) => LinearWeight::Nvfp4(nvfp4::column(&self.src, &rows, hidden, repack)?),
            None => LinearWeight::W4a8(w4a8::column(&self.src, &rows, hidden)?),
        })
    }

    /// `norm.weight`, float32.
    pub fn norm(&self) -> Result<Tensor> {
        let name = format!("{CKPT}norm.weight");
        let host = self.src.read(&name)?;
        expect_shape(&name, &host, &[self.d.hidden])?;
        self.src.upload(&host, DType::F32)
    }

    /// The `rotary_emb.cos_sin_cache` of the layers with RoPE.
    pub fn rotary_cos_sin(&self) -> Result<Tensor> {
        rotary_cos_sin_cache(
            self.config.head_dim,
            self.config.rope_theta,
            self.config.max_position_embeddings,
            self.src.device,
        )
    }

    /// The matrices of decoder layer `l`. The column-parallel ones are this
    /// rank's rows with `hidden` inputs, the row-parallel ones the `hidden`
    /// outputs of this rank's part of its inputs.
    fn projections(&self, l: usize) -> Result<LayerProjections> {
        let (src, d) = (&self.src, &self.d);
        let p = format!("{CKPT}layers.{l}.");
        let [q, k, v, gate, out] = ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"]
            .map(|name| format!("{p}self_attn.{name}"));
        let [mlp_gate, up, down] =
            ["gate_proj", "up_proj", "down_proj"].map(|name| format!("{p}mlp.{name}"));
        let queries = |name| rows_of(src.tp, name, d.queries);
        let keys = |name| rows_of(src.tp, name, d.keys);
        let inner = |name| rows_of(src.tp, name, d.intermediate);
        let qkv_gate = [queries(&q)?, keys(&k)?, keys(&v)?, queries(&gate)?];
        let gate_up = [inner(&mlp_gate)?, inner(&up)?];
        Ok(match self.repack {
            Some(repack) => {
                let column = |parts: &[Rows<'_>]| nvfp4::column(src, parts, d.hidden, repack);
                let row = |name: &str, inputs| nvfp4::row(src, name, d.hidden, inputs, repack);
                let (qkv, gate) = qkv_gate.split_at(3);
                LayerProjections::Nvfp4(Projections {
                    qkv_proj: column(qkv)?,
                    output_gate_proj: column(gate)?,
                    o_proj: row(&out, d.queries)?,
                    gate_up_proj: column(&gate_up)?,
                    down_proj: row(&down, d.intermediate)?,
                })
            }
            None => LayerProjections::W4a8(PackedProjections {
                qkv_gate_proj: w4a8::column(src, &qkv_gate, d.hidden)?,
                o_proj: w4a8::row(src, &out, d.hidden, d.queries)?,
                gate_up_proj: w4a8::column(src, &gate_up, d.hidden)?,
                down_proj: w4a8::row(src, &down, d.hidden, d.intermediate)?,
            }),
        })
    }

    /// Decoder layer `l`.
    pub fn layer(&self, l: usize) -> Result<MuseLayerWeights> {
        let (src, hidden) = (&self.src, self.d.hidden);
        let norm = |name: &str| {
            let name = format!("{CKPT}layers.{l}.{name}.weight");
            src.replicated(&name, &[hidden])
        };
        Ok(MuseLayerWeights {
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            pre_feedforward_layernorm: norm("pre_feedforward_layernorm")?,
            post_feedforward_layernorm: norm("post_feedforward_layernorm")?,
            projections: self.projections(l)?,
        })
    }
}

impl MuseWeights {
    /// Loads the text model of `config` from `ckpt` for rank `tp` onto
    /// `device`. An NVFP4 checkpoint needs the 4-bit `repack` kernel, loaded on
    /// the same device.
    pub fn load(
        ckpt: &Checkpoint,
        config: &MuseConfig,
        tp: TpRank,
        device: Device,
        repack: Option<&WeightRepack>,
    ) -> Result<Self> {
        let loader = MuseWeightLoader::new(ckpt, config, tp, device, repack)?;
        let layers = announce_layers(ckpt, config.num_hidden_layers, |l| loader.layer(l))?;
        Ok(Self {
            embed_tokens: loader.embed_tokens()?,
            layers,
            norm: loader.norm()?,
            lm_head: loader.lm_head()?,
            rotary_cos_sin: loader.rotary_cos_sin()?,
        })
    }

    /// Every tensor under the reference's runtime name. Of a layer's packed
    /// weights that is `weight`, which the reference calls `weight_packed` too.
    /// The `self_attn.qkv_gate_proj` of a layer in fractional INT4 is the
    /// port's own ([`PackedProjections`]).
    pub fn named_tensors(&self, config: &MuseConfig) -> Vec<(String, &Tensor)> {
        let [(scale, first), (other, second)] = match &self.embed_tokens.scales {
            EmbeddingScales::Nvfp4 {
                weight_scale,
                weight_scale_2,
            } => [
                ("weight_scale", weight_scale),
                ("weight_scale_2", weight_scale_2),
            ],
            EmbeddingScales::W4a8 {
                weight_scale,
                zero_point,
            } => [("weight_scale", weight_scale), ("zero_point", zero_point)],
        };
        let e = "model.embed_tokens.";
        let mut out: Vec<(String, &Tensor)> = vec![
            (format!("{e}weight"), &self.embed_tokens.weight),
            (format!("{e}{scale}"), first),
            (format!("{e}{other}"), second),
            ("model.norm.weight".to_owned(), &self.norm),
        ];
        push_linear(&mut out, "lm_head.", &self.lm_head);
        // The layers share one rotary module: the first with RoPE names it.
        if let Some(l) = config.use_rope.iter().position(|&rope| rope) {
            let name = format!("model.layers.{l}.self_attn.rotary_emb.cos_sin_cache");
            out.push((name, &self.rotary_cos_sin));
        }
        for (l, w) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            match &w.projections {
                LayerProjections::Nvfp4(matrices) => {
                    for (name, w) in matrices.named() {
                        push_nvfp4(&mut out, &format!("{p}{name}."), w);
                    }
                }
                LayerProjections::W4a8(matrices) => {
                    for (name, w) in matrices.named() {
                        push_w4a8(&mut out, &format!("{p}{name}."), w);
                    }
                }
            }
            for (name, norm) in [
                ("input_layernorm", &w.input_layernorm),
                ("post_attention_layernorm", &w.post_attention_layernorm),
                ("pre_feedforward_layernorm", &w.pre_feedforward_layernorm),
                ("post_feedforward_layernorm", &w.post_feedforward_layernorm),
            ] {
                out.push((format!("{p}{name}.weight"), norm));
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn quantization(layers: usize) -> Value {
        let mut quantized = serde_json::Map::new();
        let w4a16 = json!({"quant_algo": "W4A16_NVFP4", "group_size": 16});
        let w4a4 = json!({"quant_algo": "NVFP4", "group_size": 16});
        quantized.insert("lm_head".into(), w4a16.clone());
        quantized.insert("model.language_model.embed_tokens".into(), w4a16.clone());
        for l in 0..layers {
            let p = format!("model.language_model.layers.{l}.");
            for proj in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
                quantized.insert(format!("{p}self_attn.{proj}"), w4a16.clone());
            }
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                quantized.insert(format!("{p}mlp.{proj}"), w4a4.clone());
            }
        }
        json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null,
            "exclude_modules": ["model.vision_projection"],
            "quantized_layers": quantized,
        })
    }

    #[test]
    fn a_text_model_in_nvfp4_is_accepted() {
        check_quantization_config(&quantization(3), 3).unwrap();
    }

    #[test]
    fn other_quantizations_are_refused() {
        // A layer that is missing,
        assert!(check_quantization_config(&quantization(3), 4).is_err());
        // one with another format,
        let mut q = quantization(2);
        q["quantized_layers"]["model.language_model.layers.1.mlp.up_proj"]["quant_algo"] =
            json!("MXFP8");
        let e = check_quantization_config(&q, 2).unwrap_err().to_string();
        assert!(e.contains("layers.1.mlp.up_proj"), "{e}");
        // other groups,
        let mut q = quantization(2);
        q["quantized_layers"]["lm_head"]["group_size"] = json!(32);
        assert!(check_quantization_config(&q, 2).is_err());
        // another method.
        let mut q = quantization(2);
        q["quant_method"] = json!("compressed-tensors");
        assert!(check_quantization_config(&q, 2).is_err());
    }
}
