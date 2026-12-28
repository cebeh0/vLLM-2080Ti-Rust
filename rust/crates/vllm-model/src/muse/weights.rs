// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The parameters and buffers of the Muse Glimmer 1.5 text model on one
//! tensor-parallel rank, built from the NVFP4 checkpoint the way the
//! reference builds them: `hf_to_vllm_mapper` of `muse_glimmer.py`, the
//! weight loaders of the linear and embedding layers with ModelOpt's NVFP4
//! scheme (`modelopt.py`), and `process_weights_after_loading` of
//! `HummingNvFp4LinearKernel`.
//!
//! Every linear layer, the embedding and the output layer are NVFP4: 4-bit
//! codes (float4_e2m1, two per byte), a float8_e4m3fn scale per 16 input
//! channels and one float32 scale per tensor. The checkpoint gives the MLP
//! layers an activation scale too (W4A4); SM75 has no kernels for that, and
//! the reference falls back to FP16 activations
//! (`check_and_fallback_input_schema`), so the scale is not read.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;
use vllm_loader::{Checkpoint, HostTensor};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::MuseConfig;
use crate::embedding::{VocabShard, DEFAULT_VOCAB_PADDING_SIZE};
use crate::humming::{permute_group_scales, WeightRepack};
use crate::linear::Nvfp4Weight;
use crate::ops;
use crate::weights::{
    announce_layers, expect_shape, require_repack_bits, rotary_cos_sin_cache, usize_of, zero_rows,
    Source, TpRank, CKPT,
};

/// Input channels per group scale.
const GROUP: usize = 16;
/// `prepare_humming_linear_layer_config` pads the outputs to a multiple of
/// this,
const PAD_N: usize = 256;
/// and the inputs to a multiple of this, which the model's sizes are.
const PAD_K: usize = 128;

/// The embedding as `PackedMuseEmbedding` keeps it: this rank's rows of the
/// checkpoint, unchanged.
#[derive(Debug)]
pub struct PackedEmbedding {
    /// uint8 `[rows, hidden / 2]`.
    pub weight: Tensor,
    /// float8_e4m3fn `[rows, hidden / 16]`.
    pub weight_scale: Tensor,
    /// float32 `[1]`.
    pub weight_scale_2: Tensor,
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
    /// This rank's query rows, then its key and value rows.
    pub qkv_proj: Nvfp4Weight,
    pub output_gate_proj: Nvfp4Weight,
    pub o_proj: Nvfp4Weight,
    /// This rank's gate rows, then its up rows.
    pub gate_up_proj: Nvfp4Weight,
    pub down_proj: Nvfp4Weight,
}

/// The text model on one rank.
#[derive(Debug)]
pub struct MuseWeights {
    pub embed_tokens: PackedEmbedding,
    pub layers: Vec<MuseLayerWeights>,
    /// `norm.weight`, float32, used as is.
    pub norm: Tensor,
    pub lm_head: Nvfp4Weight,
    /// `rotary_emb.cos_sin_cache` `[max_position, head_dim]`, shared by the
    /// layers with RoPE.
    pub rotary_cos_sin: Tensor,
}

/// Checks that `quantization_config` of the checkpoint in `dir` makes every
/// layer of the text model NVFP4 with groups of [`GROUP`].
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

/// Rows of a checkpoint tensor that go into a layer: `(name, start, len)`.
type Rows<'a> = (&'a str, usize, usize);

/// The host bytes of an NVFP4 layer on this rank.
struct HostNvfp4 {
    /// uint8 `[N, K / 2]`.
    codes: HostTensor,
    /// float8_e4m3fn `[N, K / 16]`.
    scale: HostTensor,
    /// The largest `weight_scale_2` of the layer's parts.
    global: f32,
}

/// Checks the types and shapes of `h`, `n` outputs of `k` inputs.
fn check_nvfp4(name: &str, h: &HostNvfp4, n: usize, k: usize) -> Result<()> {
    if h.codes.dtype != DType::U8 || h.scale.dtype != DType::F8E4M3 {
        return Err(Error::new(format!(
            "{name}: {:?} codes and {:?} scales, expected uint8 and float8_e4m3fn",
            h.codes.dtype, h.scale.dtype
        )));
    }
    expect_shape(&format!("{name}.weight"), &h.codes, &[n, k / 2])?;
    expect_shape(&format!("{name}.weight_scale"), &h.scale, &[n, k / GROUP])
}

/// The global scale of a layer's parts (`KNvfp4Static.process`:
/// `weight_scale_2.max()`).
fn global_scale(src: &Source<'_>, names: &[&str]) -> Result<f32> {
    let mut largest = f32::NEG_INFINITY;
    for name in names {
        let name = format!("{name}.weight_scale_2");
        let host = src.read(&name)?;
        let value: [u8; 4] = match (host.dtype, host.bytes.as_slice().try_into()) {
            (DType::F32, Ok(bytes)) => bytes,
            _ => {
                return Err(Error::new(format!(
                    "{name}: {:?} {:?}, expected one float32",
                    host.dtype, host.shape
                )))
            }
        };
        largest = largest.max(f32::from_le_bytes(value));
    }
    Ok(largest)
}

/// The reference takes the reciprocal of the global scale twice on the way
/// to the kernel (`HummingNvFp4LinearKernel.process_weights_after_loading`
/// hands `1 / scale` to the compressed-tensors schema, which takes it
/// back), so some scales change in the last bit.
fn twice_inverted(scale: f32) -> f32 {
    1.0 / (1.0 / scale)
}

/// A layer from rows of its parts, all with `k` inputs.
fn read_rows(src: &Source<'_>, parts: &[Rows<'_>], k: usize) -> Result<HostNvfp4> {
    let take = |suffix: &str| -> Result<HostTensor> {
        let rows = parts
            .iter()
            .map(|&(name, start, len)| src.rows(&format!("{name}.{suffix}"), start, len))
            .collect::<Result<Vec<_>>>()?;
        HostTensor::cat_rows(&rows)
    };
    let names: Vec<&str> = parts.iter().map(|p| p.0).collect();
    let host = HostNvfp4 {
        codes: take("weight")?,
        scale: take("weight_scale")?,
        global: global_scale(src, &names)?,
    };
    let n = parts.iter().map(|p| p.2).sum();
    check_nvfp4(names[0], &host, n, k)?;
    Ok(host)
}

/// `h` with zero rows up to a multiple of [`PAD_N`]
/// (`check_and_pad_tensors`), transformed for the Humming dense GEMM.
fn to_humming(
    src: &Source<'_>,
    name: &str,
    h: HostNvfp4,
    repack: &WeightRepack,
) -> Result<Nvfp4Weight> {
    let (outputs, k) = (h.codes.shape[0], h.codes.shape[1] * 2);
    if k % PAD_K != 0 {
        return Err(Error::new(format!(
            "{name}: {k} inputs, which would need padding"
        )));
    }
    let n = outputs.next_multiple_of(PAD_N);
    let padded = |host: HostTensor| -> Result<HostTensor> {
        if n == outputs {
            return Ok(host);
        }
        let zeros = zero_rows(&host, n - outputs);
        HostTensor::cat_rows(&[host, zeros])
    };
    let (codes, scale) = (padded(h.codes)?, padded(h.scale)?);
    // The codes of a row as words: a view on int32.
    let words = src.raw(&HostTensor {
        dtype: DType::I32,
        shape: vec![1, n, k / 8],
        bytes: codes.bytes,
    })?;
    let to_i64 = |v: usize| i64::try_from(v).map_err(|_| Error::new("size out of range"));
    let weight = ops::view(&repack.repack(&words)?, &[to_i64(k / 16)?, to_i64(2 * n)?])?;
    Ok(Nvfp4Weight {
        weight,
        scale: src.raw(&HostTensor {
            dtype: DType::F8E4M3,
            shape: vec![k / GROUP, n],
            bytes: permute_group_scales(&scale.bytes, 1, n, k / GROUP, 1)?,
        })?,
        scale_2: src.raw(&HostTensor {
            dtype: DType::F32,
            shape: vec![1],
            bytes: twice_inverted(h.global).to_le_bytes().to_vec(),
        })?,
        shape_n: to_i64(n)?,
        shape_k: to_i64(k)?,
        outputs: to_i64(outputs)?,
    })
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

/// Loads the text model piece by piece.
#[derive(Debug)]
pub struct MuseWeightLoader<'a> {
    src: Source<'a>,
    config: &'a MuseConfig,
    repack: &'a WeightRepack,
    d: Dims,
}

impl<'a> MuseWeightLoader<'a> {
    /// For rank `tp` onto `device`, with the 4-bit `repack` kernel loaded on
    /// the same device.
    pub fn new(
        ckpt: &'a Checkpoint,
        config: &'a MuseConfig,
        tp: TpRank,
        device: Device,
        repack: &'a WeightRepack,
    ) -> Result<Self> {
        check_quantization(ckpt.dir(), config.num_hidden_layers)?;
        require_repack_bits(repack, 4)?;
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
            src: Source::new(ckpt, tp, device)?,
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
        let host = read_rows(&self.src, &[(&name, start, len)], self.d.hidden)?;
        Ok(PackedEmbedding {
            weight: self.src.raw(&host.codes)?,
            weight_scale: self.src.raw(&host.scale)?,
            weight_scale_2: self.src.raw(&HostTensor {
                dtype: DType::F32,
                shape: vec![1],
                bytes: host.global.to_le_bytes().to_vec(),
            })?,
        })
    }

    /// `lm_head`: this rank's vocabulary rows.
    pub fn lm_head(&self) -> Result<Nvfp4Weight> {
        let (start, len) = self.vocab_rows()?;
        self.column(&[("lm_head", start, len)])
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

    /// A column-parallel layer of the given rows, `hidden` inputs.
    fn column(&self, parts: &[Rows<'_>]) -> Result<Nvfp4Weight> {
        let host = read_rows(&self.src, parts, self.d.hidden)?;
        to_humming(&self.src, parts[0].0, host, self.repack)
    }

    /// A row-parallel layer: `hidden` outputs of this rank's part of
    /// `inputs`.
    fn row(&self, name: &str, inputs: usize) -> Result<Nvfp4Weight> {
        let host = HostNvfp4 {
            codes: self.src.sharded(&format!("{name}.weight"), 1)?,
            scale: self.src.sharded(&format!("{name}.weight_scale"), 1)?,
            global: global_scale(&self.src, &[name])?,
        };
        let (_, k) = self.src.tp.shard(inputs)?;
        check_nvfp4(name, &host, self.d.hidden, k)?;
        to_humming(&self.src, name, host, self.repack)
    }

    /// Decoder layer `l`.
    pub fn layer(&self, l: usize) -> Result<MuseLayerWeights> {
        let (tp, d) = (self.src.tp, &self.d);
        let p = format!("{CKPT}layers.{l}.");
        let norm = |name: &str| {
            self.src
                .replicated(&format!("{p}{name}.weight"), &[d.hidden])
        };
        let attn = |name: &str| format!("{p}self_attn.{name}");
        let mlp = |name: &str| format!("{p}mlp.{name}");
        let (q0, qn) = tp.shard(d.queries)?;
        let (k0, kn) = tp.shard(d.keys)?;
        let (i0, iln) = tp.shard(d.intermediate)?;
        Ok(MuseLayerWeights {
            input_layernorm: norm("input_layernorm")?,
            post_attention_layernorm: norm("post_attention_layernorm")?,
            pre_feedforward_layernorm: norm("pre_feedforward_layernorm")?,
            post_feedforward_layernorm: norm("post_feedforward_layernorm")?,
            qkv_proj: self.column(&[
                (&attn("q_proj"), q0, qn),
                (&attn("k_proj"), k0, kn),
                (&attn("v_proj"), k0, kn),
            ])?,
            output_gate_proj: self.column(&[(&attn("gate_proj"), q0, qn)])?,
            o_proj: self.row(&attn("o_proj"), d.queries)?,
            gate_up_proj: self
                .column(&[(&mlp("gate_proj"), i0, iln), (&mlp("up_proj"), i0, iln)])?,
            down_proj: self.row(&mlp("down_proj"), d.intermediate)?,
        })
    }
}

impl MuseWeights {
    /// Loads the text model of `config` from `ckpt` for rank `tp` onto
    /// `device`, with the 4-bit `repack` kernel loaded on the same device.
    pub fn load(
        ckpt: &Checkpoint,
        config: &MuseConfig,
        tp: TpRank,
        device: Device,
        repack: &WeightRepack,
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
    pub fn named_tensors(&self, config: &MuseConfig) -> Vec<(String, &Tensor)> {
        fn packed<'a>(out: &mut Vec<(String, &'a Tensor)>, p: &str, w: &'a Nvfp4Weight) {
            out.extend([
                (format!("{p}.weight"), &w.weight),
                (format!("{p}.weight_scale"), &w.scale),
                (format!("{p}.weight_scale_2"), &w.scale_2),
            ]);
        }
        let embed = &self.embed_tokens;
        let e = "model.embed_tokens.";
        let mut out: Vec<(String, &Tensor)> = vec![
            (format!("{e}weight"), &embed.weight),
            (format!("{e}weight_scale"), &embed.weight_scale),
            (format!("{e}weight_scale_2"), &embed.weight_scale_2),
            ("model.norm.weight".to_owned(), &self.norm),
        ];
        packed(&mut out, "lm_head", &self.lm_head);
        // The layers share one rotary module: the first with RoPE names it.
        if let Some(l) = config.use_rope.iter().position(|&rope| rope) {
            let name = format!("model.layers.{l}.self_attn.rotary_emb.cos_sin_cache");
            out.push((name, &self.rotary_cos_sin));
        }
        for (l, w) in self.layers.iter().enumerate() {
            let p = format!("model.layers.{l}.");
            packed(&mut out, &format!("{p}self_attn.qkv_proj"), &w.qkv_proj);
            packed(
                &mut out,
                &format!("{p}self_attn.output_gate_proj"),
                &w.output_gate_proj,
            );
            packed(&mut out, &format!("{p}self_attn.o_proj"), &w.o_proj);
            packed(&mut out, &format!("{p}mlp.gate_up_proj"), &w.gate_up_proj);
            packed(&mut out, &format!("{p}mlp.down_proj"), &w.down_proj);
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

    #[test]
    fn the_global_scale_changes_as_in_the_reference() {
        // Layer 0 of the checkpoint: the attention's scale survives the two
        // divisions; some others do not.
        assert_eq!(twice_inverted(7.520_403e-5), 7.520_403e-5);
        let changed = (1..10_000)
            .map(|i| 1.0e-5 + i as f32 * 1.0e-9)
            .filter(|&s| twice_inverted(s) != s)
            .count();
        assert!(changed > 0);
    }
}
