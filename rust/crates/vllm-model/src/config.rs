// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The text configuration of a Qwen4-Exp checkpoint, as transformers'
//! `Qwen4ExpTextConfig` (`models/qwen4_exp/configuration_qwen4_exp.py` of the
//! reference image) reads it from `config.json`: the same defaults for
//! missing keys, the same derived fields and the same architecture checks.

use std::path::Path;

use serde_json::Value;
use vllm_sys::{Error, Result};

/// Kind of a decoder layer (`layer_types`). The checkpoint's
/// `"full_attention"` entries are indexed (QSA) layers, as in
/// `Qwen4ExpTextConfig.__post_init__`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    LinearAttention,
    IndexedAttention,
}

/// `rope_parameters` of the text config.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeParameters {
    pub rope_type: String,
    pub rope_theta: f64,
    pub partial_rotary_factor: f64,
    pub mrope_section: Vec<i64>,
    pub mrope_interleaved: bool,
}

/// `Qwen4ExpTextConfig` with the fields the port uses.
#[derive(Debug, Clone, PartialEq)]
pub struct TextConfig {
    pub vocab_size: i64,
    pub hidden_size: i64,
    pub num_hidden_layers: usize,
    pub num_attention_heads: i64,
    pub num_key_value_heads: i64,
    pub hidden_act: String,
    pub max_position_embeddings: i64,
    pub rms_norm_eps: f64,
    pub tie_word_embeddings: bool,
    pub rope_parameters: Option<RopeParameters>,
    pub attention_bias: bool,
    pub head_dim: i64,
    pub linear_conv_kernel_dim: i64,
    pub linear_key_head_dim: i64,
    pub linear_value_head_dim: i64,
    pub linear_num_key_heads: i64,
    pub linear_num_value_heads: i64,
    pub moe_intermediate_size: i64,
    pub shared_expert_intermediate_size: i64,
    pub num_experts_per_tok: i64,
    pub num_experts: i64,
    pub norm_topk_prob: bool,
    pub layer_types: Vec<LayerType>,
    pub eos_token_id: Vec<i64>,
    pub hc_count: i64,
    pub hc_lowrank: i64,
    /// One-indexed decoder layer ids with a PLE module, sorted and unique.
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: i64,
    pub ple_conv_kernel_size: i64,
    pub ngram_size: i64,
    pub heads_per_ngram: i64,
    pub ngram_vocab_size_base: i64,
    pub make_ngram_vocab_size_divisible_by: i64,
    pub seed: i64,
    pub split_ngram_parts: i64,
    pub indexer_n_heads: Option<i64>,
    pub indexer_kv_heads: Option<i64>,
    pub indexer_head_dim: Option<i64>,
    pub indexer_budget: Option<i64>,
    pub indexer_compress_ratio: Option<i64>,
    pub output_gate_type: Option<String>,
    pub mamba_ssm_dtype: Option<String>,
    /// `number_of_conv_states`: 3 with PLE layers, else 1.
    pub number_of_conv_states: i64,
}

const CLASS: &str = "Qwen4-Exp text config";

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("{CLASS}: {}", msg.into()))
}

/// Reads a JSON file; errors name `class`, what it is read for.
pub(crate) fn read_json(class: &str, path: &Path) -> Result<Value> {
    let err = |e: String| Error::new(format!("{class}: {}: {e}", path.display()));
    let text = std::fs::read_to_string(path).map_err(|e| err(e.to_string()))?;
    serde_json::from_str(&text).map_err(|e| err(e.to_string()))
}

/// Reads optional keys of one JSON object with typed defaults. Errors name
/// `class`, the configuration the object belongs to.
pub(crate) struct Fields<'a> {
    class: &'a str,
    object: &'a serde_json::Map<String, Value>,
}

impl<'a> Fields<'a> {
    pub(crate) fn new(class: &'a str, json: &'a Value) -> Result<Self> {
        let object = json
            .as_object()
            .ok_or_else(|| Error::new(format!("{class}: not an object")))?;
        Ok(Self { class, object })
    }

    fn err(&self, msg: impl Into<String>) -> Error {
        Error::new(format!("{}: {}", self.class, msg.into()))
    }

    pub(crate) fn get(&self, key: &str) -> Option<&'a Value> {
        self.object.get(key).filter(|v| !v.is_null())
    }

    pub(crate) fn object(&self, key: &str) -> Result<Option<Self>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Object(object)) => Ok(Some(Self {
                class: self.class,
                object,
            })),
            Some(v) => Err(self.err(format!("{key} is not an object: {v}"))),
        }
    }

    pub(crate) fn int(&self, key: &str, default: i64) -> Result<i64> {
        self.opt_int(key).map(|v| v.unwrap_or(default))
    }

    fn opt_int(&self, key: &str) -> Result<Option<i64>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_i64()
                .map(Some)
                .ok_or_else(|| self.err(format!("{key} is not an integer: {v}"))),
        }
    }

    pub(crate) fn float(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_f64()
                .ok_or_else(|| self.err(format!("{key} is not a number: {v}"))),
        }
    }

    pub(crate) fn boolean(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => v
                .as_bool()
                .ok_or_else(|| self.err(format!("{key} is not a bool: {v}"))),
        }
    }

    pub(crate) fn opt_str(&self, key: &str) -> Result<Option<String>> {
        match self.get(key) {
            None => Ok(None),
            Some(v) => v
                .as_str()
                .map(|s| Some(s.to_owned()))
                .ok_or_else(|| self.err(format!("{key} is not a string: {v}"))),
        }
    }

    fn int_list(&self, key: &str) -> Result<Option<Vec<i64>>> {
        self.list(key, "integer", Value::as_i64)
    }

    pub(crate) fn float_list(&self, key: &str) -> Result<Option<Vec<f64>>> {
        self.list(key, "number", Value::as_f64)
    }

    /// One integer or a list of them, as `eos_token_id` may be.
    pub(crate) fn int_or_list(&self, key: &str) -> Result<Option<Vec<i64>>> {
        match self.get(key) {
            Some(Value::Array(_)) => self.int_list(key),
            _ => Ok(self.opt_int(key)?.map(|id| vec![id])),
        }
    }

    fn list<T>(
        &self,
        key: &str,
        kind: &str,
        item: impl Fn(&Value) -> Option<T>,
    ) -> Result<Option<Vec<T>>> {
        match self.get(key) {
            None => Ok(None),
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| {
                    item(v).ok_or_else(|| self.err(format!("{key} has a non-{kind} entry {v}")))
                })
                .collect::<Result<Vec<_>>>()
                .map(Some),
            Some(v) => Err(self.err(format!("{key} is not a list: {v}"))),
        }
    }
}

impl TextConfig {
    /// Reads `text_config` of the checkpoint's `config.json`.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let json = read_json(CLASS, &path)?;
        let text_config = json
            .get("text_config")
            .ok_or_else(|| err(format!("{} has no text_config", path.display())))?;
        Self::from_json(text_config)
    }

    /// Reads a `text_config` object with the defaults of `Qwen4ExpTextConfig`.
    pub fn from_json(json: &Value) -> Result<Self> {
        let f = Fields::new(CLASS, json)?;
        let hidden_size = f.int("hidden_size", 2048)?;
        let num_hidden_layers = usize::try_from(f.int("num_hidden_layers", 40)?)
            .map_err(|_| err("num_hidden_layers is negative"))?;
        let ple_layer_ids = {
            let mut ids = f
                .int_list("ple_layer_ids")?
                .unwrap_or_default()
                .into_iter()
                .map(|id| usize::try_from(id).map_err(|_| err("negative ple_layer_ids entry")))
                .collect::<Result<Vec<_>>>()?;
            ids.sort_unstable();
            ids.dedup();
            ids
        };
        let layer_types = match f.get("layer_types") {
            None => {
                let interval = f.int("full_attention_interval", 4)?;
                if interval <= 0 {
                    return Err(err("full_attention_interval must be positive"));
                }
                (0..num_hidden_layers)
                    .map(|i| {
                        if (i as i64 + 1) % interval != 0 {
                            LayerType::LinearAttention
                        } else {
                            LayerType::IndexedAttention
                        }
                    })
                    .collect()
            }
            Some(Value::Array(items)) => items
                .iter()
                .map(|v| match v.as_str() {
                    Some("linear_attention") => Ok(LayerType::LinearAttention),
                    Some("full_attention" | "indexed_attention") => Ok(LayerType::IndexedAttention),
                    _ => Err(err(format!("unsupported layer type {v}"))),
                })
                .collect::<Result<Vec<_>>>()?,
            Some(v) => return Err(err(format!("layer_types is not a list: {v}"))),
        };
        let eos_token_id = f.int_or_list("eos_token_id")?.unwrap_or_default();
        let rope_parameters = (f.object("rope_parameters")?)
            .map(|r| {
                Ok::<_, Error>(RopeParameters {
                    rope_type: r.opt_str("rope_type")?.unwrap_or_else(|| "default".into()),
                    rope_theta: r.float("rope_theta", 10_000.0)?,
                    partial_rotary_factor: r.float("partial_rotary_factor", 1.0)?,
                    mrope_section: r.int_list("mrope_section")?.unwrap_or_default(),
                    mrope_interleaved: r.boolean("mrope_interleaved", false)?,
                })
            })
            .transpose()?;
        let config = Self {
            vocab_size: f.int("vocab_size", 248_320)?,
            hidden_size,
            num_hidden_layers,
            num_attention_heads: f.int("num_attention_heads", 16)?,
            num_key_value_heads: f.int("num_key_value_heads", 2)?,
            hidden_act: f.opt_str("hidden_act")?.unwrap_or_else(|| "silu".into()),
            max_position_embeddings: f.int("max_position_embeddings", 32_768)?,
            rms_norm_eps: f.float("rms_norm_eps", 1e-6)?,
            tie_word_embeddings: f.boolean("tie_word_embeddings", false)?,
            rope_parameters,
            attention_bias: f.boolean("attention_bias", false)?,
            head_dim: f.int("head_dim", 256)?,
            linear_conv_kernel_dim: f.int("linear_conv_kernel_dim", 4)?,
            linear_key_head_dim: f.int("linear_key_head_dim", 128)?,
            linear_value_head_dim: f.int("linear_value_head_dim", 128)?,
            linear_num_key_heads: f.int("linear_num_key_heads", 16)?,
            linear_num_value_heads: f.int("linear_num_value_heads", 32)?,
            moe_intermediate_size: f.int("moe_intermediate_size", 512)?,
            shared_expert_intermediate_size: f.int("shared_expert_intermediate_size", 512)?,
            num_experts_per_tok: f.int("num_experts_per_tok", 10)?,
            num_experts: f.int("num_experts", 512)?,
            norm_topk_prob: f.boolean("norm_topk_prob", true)?,
            layer_types,
            eos_token_id,
            hc_count: f.int("hc_count", 4)?,
            hc_lowrank: f.int("hc_lowrank", 320)?,
            number_of_conv_states: if ple_layer_ids.is_empty() { 1 } else { 3 },
            ple_layer_ids,
            ple_embed_dim: f.opt_int("ple_embed_dim")?.unwrap_or(hidden_size),
            ple_conv_kernel_size: f.int("ple_conv_kernel_size", 4)?,
            ngram_size: f.int("ngram_size", 3)?,
            heads_per_ngram: f.int("heads_per_ngram", 8)?,
            ngram_vocab_size_base: f.int("ngram_vocab_size_base", 20_000_000)?,
            make_ngram_vocab_size_divisible_by: f.int("make_ngram_vocab_size_divisible_by", 128)?,
            seed: f.int("seed", 1234)?,
            split_ngram_parts: f.int("split_ngram_parts", 512)?,
            indexer_n_heads: f.opt_int("indexer_n_heads")?,
            indexer_kv_heads: f.opt_int("indexer_kv_heads")?,
            indexer_head_dim: f.opt_int("indexer_head_dim")?,
            indexer_budget: f.opt_int("indexer_budget")?,
            indexer_compress_ratio: f.opt_int("indexer_compress_ratio")?,
            output_gate_type: f.opt_str("output_gate_type")?,
            mamba_ssm_dtype: f.opt_str("mamba_ssm_dtype")?,
        };
        if config.layer_types.len() != config.num_hidden_layers {
            return Err(err(format!(
                "{} layer types for {} layers",
                config.layer_types.len(),
                config.num_hidden_layers
            )));
        }
        config.validate()?;
        Ok(config)
    }

    /// `validate_architecture` of `Qwen4ExpTextConfig`.
    fn validate(&self) -> Result<()> {
        let gate = self.output_gate_activation();
        if gate != "sigmoid" && gate != "silu" {
            return Err(err(format!("unsupported output gate activation {gate}")));
        }
        if self.hc_count <= 1 {
            return Err(err(format!("hc_count must be > 1, got {}", self.hc_count)));
        }
        if self.num_experts <= 0 {
            return Err(err("num_experts must be > 0"));
        }
        if !(0 < self.num_experts_per_tok && self.num_experts_per_tok <= self.num_experts) {
            return Err(err("num_experts_per_tok must be in [1, num_experts]"));
        }
        if self.moe_intermediate_size <= 0 || self.shared_expert_intermediate_size <= 0 {
            return Err(err(
                "moe_intermediate_size and shared_expert_intermediate_size must be > 0",
            ));
        }
        let qsa = [
            self.indexer_n_heads,
            self.indexer_kv_heads,
            self.indexer_head_dim,
            self.indexer_budget,
            self.indexer_compress_ratio,
        ];
        if qsa.iter().any(Option::is_some) {
            if qsa.iter().any(Option::is_none) {
                return Err(err("QSA config is missing required fields"));
            }
            let [n_heads, kv_heads, head_dim, budget, ratio] = qsa.map(Option::unwrap_or_default);
            if [n_heads, kv_heads, head_dim, budget, ratio]
                .iter()
                .any(|&v| v <= 0)
            {
                return Err(err("QSA config values must be positive"));
            }
            if kv_heads != 1 {
                return Err(err("Qwen4-Exp QSA requires indexer_kv_heads=1"));
            }
            if budget % ratio != 0 {
                return Err(err(
                    "indexer_budget must be divisible by indexer_compress_ratio",
                ));
            }
            if self.rotary_dim() > head_dim {
                return Err(err("attention RoPE dimensions must fit the QSA index head"));
            }
        }
        if !self.ple_layer_ids.is_empty() {
            let ngram_heads = self.ngram_heads();
            if ngram_heads <= 0 || self.ple_embed_dim <= 0 || self.ple_embed_dim % ngram_heads != 0
            {
                return Err(err(
                    "ple_embed_dim must be a positive multiple of the n-gram head count",
                ));
            }
            for &id in &self.ple_layer_ids {
                if id < 1 || id > self.num_hidden_layers {
                    return Err(err(format!("ple layer id {id} out of range")));
                }
                if self.layer_types[id - 1] != LayerType::LinearAttention {
                    return Err(err(format!("PLE on non-linear-attention layer {id}")));
                }
            }
            if self.eos_token_id.is_empty() {
                return Err(err("eos_token_id must be set when PLE layers are enabled"));
            }
        }
        Ok(())
    }

    /// `output_gate_type or hidden_act`.
    pub fn output_gate_activation(&self) -> &str {
        self.output_gate_type.as_deref().unwrap_or(&self.hidden_act)
    }

    /// `int(head_dim * partial_rotary_factor)`.
    pub fn rotary_dim(&self) -> i64 {
        let factor = self
            .rope_parameters
            .as_ref()
            .map_or(1.0, |r| r.partial_rotary_factor);
        (self.head_dim as f64 * factor) as i64
    }

    /// `(ngram_size - 1) * heads_per_ngram`.
    pub fn ngram_heads(&self) -> i64 {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Whether QSA is enabled on the indexed layers (`indexer_n_heads` set).
    pub fn uses_qsa(&self) -> bool {
        self.indexer_n_heads.is_some()
    }

    /// The PLE module of a zero-indexed decoder layer, if any: layer `i`
    /// holds the module of one-indexed id `i + 1` (`Qwen4ExpDecoderLayer`),
    /// as its index among the sorted ids (the dense PLE layer id).
    pub fn ple_dense_layer_id(&self, layer: usize) -> Option<usize> {
        self.ple_layer_ids.iter().position(|&id| id == layer + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_and_derived_fields_follow_transformers() {
        let json = serde_json::json!({
            "hidden_size": 2048,
            "num_hidden_layers": 8,
            "full_attention_interval": 4,
            "ple_layer_ids": [2, 2],
            "eos_token_id": 248044,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": 2048,
            "indexer_compress_ratio": 4,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 0.25,
                                "mrope_section": [11, 11, 10], "mrope_interleaved": true}
        });
        let c = TextConfig::from_json(&json).unwrap();
        assert_eq!(c.hc_lowrank, 320);
        assert_eq!(c.num_experts, 512);
        assert_eq!(c.ple_layer_ids, vec![2]);
        assert_eq!(c.ple_embed_dim, 2048);
        assert_eq!(c.number_of_conv_states, 3);
        assert_eq!(c.seed, 1234);
        assert_eq!(c.rotary_dim(), 64);
        assert_eq!(c.eos_token_id, vec![248044]);
        assert_eq!(c.layer_types[3], LayerType::IndexedAttention);
        assert_eq!(c.layer_types[2], LayerType::LinearAttention);
        assert_eq!(c.ple_dense_layer_id(1), Some(0));
        assert_eq!(c.ple_dense_layer_id(2), None);
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let qsa_without_budget = serde_json::json!({"indexer_n_heads": 4});
        assert!(TextConfig::from_json(&qsa_without_budget).is_err());
        let ple_on_attention = serde_json::json!({
            "num_hidden_layers": 4, "ple_layer_ids": [4], "eos_token_id": 1
        });
        assert!(TextConfig::from_json(&ple_on_attention).is_err());
    }
}
