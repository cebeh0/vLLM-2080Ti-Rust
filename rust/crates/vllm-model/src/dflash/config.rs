// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The configuration of a DFlash2 draft checkpoint (`config.json`), as far
//! as `DFlash2Qwen3ForCausalLM` and its speculator read it. The port runs
//! the drafts the routes ship ([`DraftKind`]): layers with a sliding window
//! that share embedding and head with the target. What would take another
//! path of the reference is refused instead of ignored.

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::{Map, Value};
use vllm_sys::{Error, Result};

use crate::nvfp4::GROUP as NVFP4_GROUP;
use crate::quant::check_fractional;
use crate::weights::TpRank;

/// `conv_kernel_size` the grouped convolution's kernel is compiled for.
const CONV_TAPS: i64 = 2;

/// The layers of the draft the reference leaves in BF16 when the others are
/// NVFP4 (`exclude_modules`).
const NOT_QUANTIZED: [&str; 5] = [
    "candidate_selector*",
    "*attention_conv*",
    "*mlp_conv*",
    "*embed_tokens*",
    "*lm_head*",
];

/// How a draft trained in BF16 runs on FP16 tensor cores, which decides the
/// path through its layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftKind {
    /// Qwen4's: BF16 weights, everything scaled down (`use_sm75_transport`),
    /// and attention that is causal within a pass.
    Sm75Transport,
    /// Muse Glimmer's: quantized weights, of which only the residual stream is
    /// wider than FP16 (`use_wide_residual`), and attention over all tokens
    /// of a pass.
    WideResidual,
}

/// How a draft's checkpoint stores the matrices of its projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DraftFormat {
    Bf16,
    Nvfp4,
    /// Fractional INT4, with activations in INT8.
    W4a8,
}

/// The fields of a DFlash2 draft's `config.json` the port uses.
#[derive(Debug, Clone, PartialEq)]
pub struct DraftConfig {
    pub kind: DraftKind,
    pub format: DraftFormat,
    pub hidden_size: i64,
    pub vocab_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub head_dim: i64,
    pub intermediate_size: i64,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub max_position_embeddings: i64,
    /// `sliding_window`: the tokens a layer attends to, its own included.
    pub sliding_window: i64,
    /// `dflash_config.block_size`: the anchor and the drafts of one pass.
    pub block_size: i64,
    /// Target layers, counted from 0, behind which the hidden states the
    /// draft reads are taken.
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: i64,
    pub conv_kernel_size: i64,
    pub conv_group_size: i64,
    pub selector_rank: i64,
    pub selector_top_k: i64,
}

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("DFlash2 draft config: {}", msg.into()))
}

/// The value of `key`, `None` when missing or null.
fn get<'a>(map: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    map.get(key).filter(|v| !v.is_null())
}

fn positive(map: &Map<String, Value>, key: &str) -> Result<i64> {
    let v = get(map, key).ok_or_else(|| err(format!("{key} is missing")))?;
    v.as_i64()
        .filter(|&n| n > 0)
        .ok_or_else(|| err(format!("{key} = {v}")))
}

fn number(map: &Map<String, Value>, key: &str) -> Result<f64> {
    let v = get(map, key).ok_or_else(|| err(format!("{key} is missing")))?;
    v.as_f64()
        .filter(|n| *n > 0.0)
        .ok_or_else(|| err(format!("{key} = {v}")))
}

/// Fails unless `key` is missing, null or one of the values with which the
/// reference takes the path the port implements.
fn require(map: &Map<String, Value>, key: &str, allowed: &[Value]) -> Result<()> {
    match get(map, key) {
        None => Ok(()),
        Some(v) if allowed.contains(v) => Ok(()),
        Some(v) => Err(err(format!("{key} = {v} is not supported"))),
    }
}

/// The format of a quantized draft: fractional INT4, or NVFP4 with FP16
/// activations in every layer but [`NOT_QUANTIZED`].
fn quantized_format(q: &Value) -> Result<DraftFormat> {
    if q["quant_method"] == "fractional_q4" {
        return check_fractional(q).map(|()| DraftFormat::W4a8);
    }
    if q["quant_method"] != "modelopt"
        || q["quant_algo"] != "W4A16_NVFP4"
        || q["group_size"] != NVFP4_GROUP
        || !q["kv_cache_quant_algo"].is_null()
    {
        return Err(err(format!(
            "quantization {} {} in groups of {} with {} KV, the port implements modelopt \
             W4A16_NVFP4 in groups of {NVFP4_GROUP}",
            q["quant_method"], q["quant_algo"], q["group_size"], q["kv_cache_quant_algo"]
        )));
    }
    let excluded: BTreeSet<&str> = (q["exclude_modules"].as_array().into_iter().flatten())
        .filter_map(Value::as_str)
        .collect();
    if excluded != BTreeSet::from(NOT_QUANTIZED) {
        return Err(err(format!("exclude_modules = {}", q["exclude_modules"])));
    }
    Ok(DraftFormat::Nvfp4)
}

impl DraftConfig {
    /// Reads `config.json` in the checkpoint directory `dir`.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let json =
            serde_json::from_str(&text).map_err(|e| err(format!("{}: {e}", path.display())))?;
        Self::from_json(&json)
    }

    pub fn from_json(json: &Value) -> Result<Self> {
        let map = json.as_object().ok_or_else(|| err("not an object"))?;
        let dflash = get(map, "dflash_config")
            .and_then(Value::as_object)
            .ok_or_else(|| err("dflash_config is missing"))?;

        // `should_enable_dflash2_sm75`: trained in BF16, run in FP16 on
        // Turing. The generic FP16 path is another one.
        let dtype = get(map, "torch_dtype").or_else(|| get(map, "dtype"));
        if dtype != Some(&Value::from("bfloat16")) {
            return Err(err(format!(
                "a {} checkpoint has no SM75 transport",
                dtype.unwrap_or(&Value::Null)
            )));
        }
        require(map, "hidden_act", &["silu".into()])?;
        require(map, "attention_bias", &[false.into()])?;
        require(map, "attention_sink_bias", &[false.into()])?;
        require(map, "has_embed_tokens", &[false.into()])?;
        let format =
            (get(map, "quantization_config")).map_or(Ok(DraftFormat::Bf16), quantized_format)?;
        let kind = match format {
            DraftFormat::Bf16 => DraftKind::Sm75Transport,
            DraftFormat::Nvfp4 | DraftFormat::W4a8 => DraftKind::WideResidual,
        };
        let causal = kind == DraftKind::Sm75Transport;
        if get(map, "is_causal") != Some(&causal.into()) {
            let is = if causal { "not " } else { "" };
            return Err(err(format!(
                "the draft's attention is {is}causal, which no {kind:?} draft was recorded with"
            )));
        }
        require(dflash, "attention_sink_bias", &[false.into()])?;
        require(dflash, "attention_value_scale", &[])?;
        require(dflash, "input_embedding_scale", &[1.0.into(), 1.into()])?;
        require(dflash, "output_multiplier", &[1.0.into(), 1.into()])?;
        require(dflash, "final_logit_softcapping", &[0.0.into(), 0.into()])?;
        for key in ["rope_parameters", "rope_scaling"] {
            if let Some(rope) = get(map, key) {
                let rope = rope
                    .as_object()
                    .ok_or_else(|| err(format!("{key} is not an object")))?;
                require(rope, "rope_type", &["default".into()])?;
                require(rope, "partial_rotary_factor", &[1.0.into(), 1.into()])?;
                require(rope, "use_fope", &[false.into()])?;
            }
        }

        let num_hidden_layers = usize::try_from(positive(map, "num_hidden_layers")?)
            .map_err(|_| err("num_hidden_layers"))?;
        let layer_types = get(map, "layer_types")
            .and_then(Value::as_array)
            .ok_or_else(|| err("layer_types is missing"))?;
        if layer_types.len() != num_hidden_layers
            || layer_types.iter().any(|t| t != "sliding_attention")
        {
            return Err(err(format!(
                "{num_hidden_layers} layers of the types {layer_types:?}: only layers with a \
                 sliding window are supported"
            )));
        }
        let target_layer_ids = get(dflash, "target_layer_ids")
            .and_then(Value::as_array)
            .ok_or_else(|| err("target_layer_ids is missing"))?
            .iter()
            .map(|v| {
                v.as_u64()
                    .and_then(|l| usize::try_from(l).ok())
                    .ok_or_else(|| err(format!("target layer {v}")))
            })
            .collect::<Result<Vec<_>>>()?;
        if target_layer_ids.is_empty() {
            return Err(err("no target layers"));
        }
        let rope_theta = match get(map, "rope_parameters").and_then(Value::as_object) {
            Some(rope) => number(rope, "rope_theta")?,
            None => number(map, "rope_theta")?,
        };
        let config = Self {
            kind,
            format,
            hidden_size: positive(map, "hidden_size")?,
            vocab_size: positive(map, "vocab_size")?,
            num_hidden_layers,
            num_attention_heads: positive(map, "num_attention_heads")?,
            num_key_value_heads: positive(map, "num_key_value_heads")?,
            head_dim: positive(map, "head_dim")?,
            intermediate_size: positive(map, "intermediate_size")?,
            rms_norm_eps: number(map, "rms_norm_eps")?,
            rope_theta,
            max_position_embeddings: positive(map, "max_position_embeddings")?,
            sliding_window: positive(map, "sliding_window")?,
            block_size: positive(dflash, "block_size")?,
            target_layer_ids,
            mask_token_id: positive(dflash, "mask_token_id")?,
            conv_kernel_size: positive(dflash, "conv_kernel_size")?,
            conv_group_size: positive(dflash, "conv_group_size")?,
            selector_rank: positive(dflash, "selector_rank")?,
            selector_top_k: positive(dflash, "selector_top_k")?,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<()> {
        if self.conv_kernel_size != CONV_TAPS || self.hidden_size % self.conv_group_size != 0 {
            return Err(err(format!(
                "a convolution of {} taps in groups of {} over {} channels",
                self.conv_kernel_size, self.conv_group_size, self.hidden_size
            )));
        }
        if self.num_attention_heads % self.num_key_value_heads != 0 {
            return Err(err(format!(
                "{} heads over {} K/V heads",
                self.num_attention_heads, self.num_key_value_heads
            )));
        }
        if self.mask_token_id >= self.vocab_size || self.selector_top_k > self.vocab_size {
            return Err(err(format!(
                "mask token {} and top {} of {} tokens",
                self.mask_token_id, self.selector_top_k, self.vocab_size
            )));
        }
        Ok(())
    }

    /// The K/V heads of rank `tp` (`QKVParallelLinear`); the port does not
    /// share a head between ranks.
    pub fn kv_heads_per_rank(&self, tp: TpRank) -> Result<i64> {
        let heads = self.num_key_value_heads;
        match i64::try_from(tp.world) {
            Ok(world) if world > 0 && heads % world == 0 && heads >= world => Ok(heads / world),
            _ => Err(Error::new(format!(
                "{heads} K/V heads of the draft over {} ranks",
                tp.world
            ))),
        }
    }

    /// `conv_group_size` groups of one convolution.
    pub fn conv_groups(&self) -> i64 {
        self.hidden_size / self.conv_group_size
    }

    /// The hidden states the target must hand over, counted as the target
    /// numbers them: state `l + 1` is the one behind layer `l`.
    pub fn aux_hidden_state_ids(&self) -> Vec<usize> {
        self.target_layer_ids.iter().map(|l| l + 1).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The published draft of the route's model (fields the port reads).
    fn published() -> Value {
        json!({
            "hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5,
            "max_position_embeddings": 1048576, "intermediate_size": 6144,
            "hidden_act": "silu", "rms_norm_eps": 1e-06, "num_attention_heads": 16,
            "attention_bias": false, "is_causal": true, "num_key_value_heads": 2,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "sliding_window": 2048, "rope_theta": 10000000, "head_dim": 128,
            "rope_parameters": {"rope_theta": 10000000, "partial_rotary_factor": 1.0,
                                "rope_type": "default", "use_fope": false},
            "attention_sink_bias": false, "has_embed_tokens": false,
            "dflash_config": {
                "block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35],
                "mask_token_id": 248077, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16, "output_multiplier": 1.0,
                "final_logit_softcapping": null, "attention_sink_bias": false,
                "attention_value_scale": null
            },
            "torch_dtype": "bfloat16", "dtype": "bfloat16"
        })
    }

    /// Muse Glimmer's draft, for whose fields the same holds.
    fn quantized() -> Value {
        json!({
            "architectures": ["DFlash2DraftModel"], "model_type": "qwen3",
            "hidden_size": 6656, "vocab_size": 202048, "num_hidden_layers": 5,
            "max_position_embeddings": 1048576, "intermediate_size": 19968,
            "hidden_act": "silu", "rms_norm_eps": 1e-05, "num_attention_heads": 32,
            "attention_bias": false, "is_causal": false, "num_key_value_heads": 8,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "sliding_attention", "sliding_attention"],
            "sliding_window": 2048, "head_dim": 128,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "dflash_config": {
                "block_size": 16, "target_layer_ids": [1, 13, 25, 37, 49],
                "mask_token_id": 201818, "conv_kernel_size": 2, "conv_group_size": 16,
                "selector_rank": 256, "selector_top_k": 16
            },
            "dtype": "bfloat16",
            "quantization_config": {
                "quant_method": "modelopt", "quant_algo": "W4A16_NVFP4", "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": ["candidate_selector*", "*attention_conv*", "*mlp_conv*",
                                    "*embed_tokens*", "*lm_head*"]
            }
        })
    }

    #[test]
    fn reads_the_quantized_draft() {
        let c = DraftConfig::from_json(&quantized()).unwrap();
        assert_eq!(c.kind, DraftKind::WideResidual);
        assert_eq!((c.conv_groups(), c.rope_theta), (416, 5e5));
        assert_eq!(c.kv_heads_per_rank(TpRank::new(1, 2).unwrap()).unwrap(), 4);
    }

    #[test]
    fn reads_the_published_draft() {
        let c = DraftConfig::from_json(&published()).unwrap();
        assert_eq!(c.kind, DraftKind::Sm75Transport);
        assert_eq!(c.num_hidden_layers, 5);
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!(c.conv_groups(), 128);
        assert_eq!(c.aux_hidden_state_ids(), [20, 24, 28, 32, 36]);
    }

    #[test]
    fn refuses_what_takes_another_path_in_the_reference() {
        let cases: [(&[&str], Value, &str); 9] = [
            (&["torch_dtype"], "float16".into(), "no SM75 transport"),
            (&["is_causal"], false.into(), "is not causal"),
            (&["has_embed_tokens"], true.into(), "has_embed_tokens"),
            (
                &["layer_types"],
                json!(["full_attention"]),
                "sliding window",
            ),
            (
                &["dflash_config", "attention_value_scale"],
                2.0.into(),
                "attention_value_scale",
            ),
            (
                &["dflash_config", "output_multiplier"],
                0.5.into(),
                "output_multiplier",
            ),
            (
                &["dflash_config", "final_logit_softcapping"],
                30.0.into(),
                "softcapping",
            ),
            (&["dflash_config", "conv_kernel_size"], 3.into(), "3 taps"),
            (
                &["rope_parameters", "rope_type"],
                "yarn".into(),
                "rope_type",
            ),
        ];
        let quantized_cases: [(&[&str], Value, &str); 4] = [
            (&["is_causal"], true.into(), "is causal"),
            (
                &["quantization_config", "quant_algo"],
                "NVFP4".into(),
                "quantization",
            ),
            (
                &["quantization_config", "group_size"],
                32.into(),
                "groups of 32",
            ),
            (
                &["quantization_config", "exclude_modules"],
                json!(["*fc*"]),
                "exclude_modules",
            ),
        ];
        let cases = (cases.into_iter().map(|case| (published(), case)))
            .chain(quantized_cases.into_iter().map(|case| (quantized(), case)));
        for (mut json, (path, value, expected)) in cases {
            let mut slot = &mut json;
            for key in path {
                slot = &mut slot[*key];
            }
            *slot = value;
            let e = DraftConfig::from_json(&json).unwrap_err();
            assert!(e.message().contains(expected), "{path:?}: {e}");
        }
    }
}
