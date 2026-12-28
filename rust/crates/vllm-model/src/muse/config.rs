// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text configuration of a Muse Glimmer 1.5 checkpoint, as transformers'
//! `MuseGlimmerTextConfig` (`models/muse_glimmer/configuration_muse_glimmer.py`
//! of the reference image) reads it from `config.json`: the same defaults for
//! missing keys and the same derived fields. What the port's forward does not
//! implement is refused here and not computed differently.

use std::path::Path;

use serde_json::Value;
use vllm_sys::{Error, Result};

use crate::config::{read_json, Fields};

/// Kind of a decoder layer (`layer_types`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MuseLayerType {
    /// Attention over the last `sliding_window` tokens.
    Sliding,
    /// Attention over the whole context.
    Full,
}

/// `MuseGlimmerTextConfig` with the fields the port uses.
#[derive(Debug, Clone, PartialEq)]
pub struct MuseConfig {
    pub vocab_size: i64,
    pub hidden_size: i64,
    pub intermediate_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub head_dim: i64,
    pub max_position_embeddings: i64,
    /// Epsilon of the norms in front of attention and MLP, of the queries and
    /// keys, of the embeddings and of the last norm.
    pub rms_norm_eps: f64,
    /// Epsilon of the norms behind attention and MLP.
    pub post_norm_eps: f64,
    pub sliding_window: i64,
    pub layer_types: Vec<MuseLayerType>,
    /// `rope_parameters.rope_theta`: the base of every layer with RoPE.
    pub rope_theta: f64,
    /// `bool(layer_rope_theta[layer])`: whether the layer has RoPE.
    pub use_rope: Vec<bool>,
    /// What the normalized queries are multiplied by.
    pub qk_scale_factor: f64,
    /// What the logits are multiplied by before they are capped.
    pub output_multiplier: f64,
    /// `cap * tanh(logits / cap)`.
    pub final_logit_softcapping: f64,
    pub eos_token_id: Vec<i64>,
}

const CLASS: &str = "Muse Glimmer text config";

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("{CLASS}: {}", msg.into()))
}

impl MuseConfig {
    /// `model_type` of a Muse Glimmer checkpoint.
    pub const MODEL_TYPE: &'static str = "muse_glimmer";

    /// Reads `text_config` of the checkpoint's `config.json`.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let json = read_json(CLASS, &dir.join("config.json"))?;
        let text_config = json
            .get("text_config")
            .ok_or_else(|| err(format!("{} has no text_config", dir.display())))?;
        Self::from_json(text_config)
    }

    /// Reads a `text_config` object with the defaults of
    /// `MuseGlimmerTextConfig`.
    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields::new(CLASS, json)?;
        let layers = usize::try_from(f.int("num_hidden_layers", 52)?)
            .map_err(|_| err("num_hidden_layers is negative"))?;
        // The full attention layers, counted backward from the last one.
        let every_fourth = |i: usize| (layers - 1 - i) % 4 == 0;
        let layer_types = match f.get("layer_types") {
            None => (0..layers)
                .map(|i| match every_fourth(i) {
                    true => MuseLayerType::Full,
                    false => MuseLayerType::Sliding,
                })
                .collect(),
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(MuseLayerType::Sliding),
                    Some("full_attention") => Ok(MuseLayerType::Full),
                    _ => Err(err(format!("unsupported layer type {v}"))),
                })
                .collect::<Result<Vec<_>>>()?,
            Some(v) => return Err(err(format!("layer_types is not a list: {v}"))),
        };
        let rope = f
            .object("rope_parameters")?
            .ok_or_else(|| err("no rope_parameters"))?;
        let rope_type = rope.opt_str("rope_type")?;
        if rope_type.as_deref().is_some_and(|t| t != "default") {
            return Err(err(format!("rope_type {rope_type:?}")));
        }
        let rope_theta = rope.float("rope_theta", 0.0)?;
        if rope_theta <= 0.0 {
            return Err(err(format!("rope_theta {rope_theta}")));
        }
        let use_rope = match f.float_list("layer_rope_theta")? {
            None => (0..layers).map(|i| !every_fourth(i)).collect(),
            // The model builds every layer's RoPE from rope_parameters and
            // takes from this list only which layers have one.
            Some(thetas) => {
                let other = thetas.iter().find(|&&t| t != 0.0 && t != rope_theta);
                if let Some(other) = other {
                    return Err(err(format!(
                        "a layer with rope_theta {other}, the model has {rope_theta}"
                    )));
                }
                thetas.into_iter().map(|t| t != 0.0).collect::<Vec<_>>()
            }
        };
        let config = Self {
            vocab_size: f.int("vocab_size", 202_048)?,
            hidden_size: f.int("hidden_size", 6656)?,
            intermediate_size: f.int("intermediate_size", 19_968)?,
            num_hidden_layers: layers,
            num_attention_heads: f.int("num_attention_heads", 32)?,
            num_key_value_heads: f.int("num_key_value_heads", 2)?,
            head_dim: f.int("head_dim", 128)?,
            max_position_embeddings: f.int("max_position_embeddings", 131_072)?,
            rms_norm_eps: f.float("rms_norm_eps", 1e-5)?,
            post_norm_eps: f.float("post_norm_eps", 1e-8)?,
            sliding_window: f.int("sliding_window", 2048)?,
            layer_types,
            rope_theta,
            use_rope,
            qk_scale_factor: f.float("qk_scale_factor", 3.87)?,
            output_multiplier: f.float("output_multiplier", 0.196_116_135_138_184_04)?,
            final_logit_softcapping: f.float("final_logit_softcapping", 20.0)?,
            eos_token_id: f.int_or_list("eos_token_id")?.unwrap_or(vec![200_001]),
        };
        let activation = f.opt_str("hidden_activation")?;
        if activation.as_deref().is_some_and(|a| a != "silu") {
            return Err(err(format!("hidden_activation {activation:?}")));
        }
        for key in ["attention_bias", "tie_word_embeddings"] {
            if f.boolean(key, false)? {
                return Err(err(format!("{key} is set")));
            }
        }
        config.validate()?;
        Ok(config)
    }

    /// `check_target` of the fork's `vllm_sm75_muse`: its embedding and norm
    /// kernels have these sizes built in.
    fn validate(&self) -> Result<()> {
        for (what, len) in [
            ("layer types", self.layer_types.len()),
            ("RoPE bases", self.use_rope.len()),
        ] {
            if len != self.num_hidden_layers {
                let layers = self.num_hidden_layers;
                return Err(err(format!("{len} {what} for {layers} layers")));
            }
        }
        let sizes = [
            self.hidden_size,
            self.intermediate_size,
            self.num_attention_heads,
            self.num_key_value_heads,
            self.head_dim,
            self.vocab_size,
        ];
        if sizes != Self::SIZES {
            return Err(err(format!(
                "sizes {sizes:?}, the kernels are made for {:?}",
                Self::SIZES
            )));
        }
        if self.sliding_window <= 0 {
            return Err(err(format!("sliding_window {}", self.sliding_window)));
        }
        Ok(())
    }

    /// Hidden size, MLP size, heads, KV heads, head size and vocabulary of
    /// Muse Glimmer 1.5 30B.
    const SIZES: [i64; 6] = [6656, 19_968, 32, 2, 128, 202_048];
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn checkpoint() -> Value {
        json!({
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                            "full_attention"],
            "layer_rope_theta": [500_000.0, 500_000.0, 500_000.0, 0],
            "num_hidden_layers": 4,
            "max_position_embeddings": 1_048_576,
            "rope_parameters": {"rope_theta": 500_000.0, "rope_type": "default"},
            "hidden_activation": "silu",
        })
    }

    #[test]
    fn a_checkpoint_is_read() {
        let c = MuseConfig::from_json(&checkpoint()).unwrap();
        assert_eq!(c.max_position_embeddings, 1_048_576);
        assert_eq!(c.use_rope, [true, true, true, false]);
        assert_eq!(c.layer_types[2], MuseLayerType::Sliding);
        assert_eq!(c.layer_types[3], MuseLayerType::Full);
        assert_eq!((c.rms_norm_eps, c.post_norm_eps), (1e-5, 1e-8));
        assert_eq!(c.eos_token_id, [200_001]);
    }

    #[test]
    fn missing_layer_lists_count_backward_from_the_last_layer() {
        let mut json = checkpoint();
        json["num_hidden_layers"] = json!(6);
        json.as_object_mut().unwrap().remove("layer_types");
        json.as_object_mut().unwrap().remove("layer_rope_theta");
        let c = MuseConfig::from_json(&json).unwrap();
        let full = |i: usize| c.layer_types[i] == MuseLayerType::Full;
        assert_eq!((0..6).filter(|&i| full(i)).collect::<Vec<_>>(), [1, 5]);
        assert!((0..6).all(|i| c.use_rope[i] != full(i)));
    }

    #[test]
    fn what_the_forward_does_not_compute_is_refused() {
        for (key, value) in [
            ("hidden_size", json!(4096)),
            ("hidden_activation", json!("gelu")),
            ("attention_bias", json!(true)),
            ("tie_word_embeddings", json!(true)),
            (
                "layer_rope_theta",
                json!([500_000.0, 10_000.0, 500_000.0, 0]),
            ),
            ("layer_rope_theta", json!([500_000.0, 0])),
            ("layer_types", json!(["full_attention"])),
            (
                "rope_parameters",
                json!({"rope_theta": 1e4, "rope_type": "yarn"}),
            ),
            ("rope_parameters", Value::Null),
        ] {
            let mut json = checkpoint();
            json[key] = value.clone();
            assert!(MuseConfig::from_json(&json).is_err(), "{key} {value}");
        }
    }
}
