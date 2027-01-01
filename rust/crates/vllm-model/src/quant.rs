// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weight quantization of a checkpoint, from `quantization_config` in
//! its `config.json`, for the checkpoints of the routes:
//!
//! - `modelopt` (`MIXED_PRECISION`, the NVFP4 checkpoint): the routed
//!   experts NVFP4, every other linear layer BF16.
//! - `compressed-tensors` with one `pack-quantized` group over `Linear`
//!   (the AutoRound INT4 checkpoint): symmetric INT4 weights with FP16
//!   group scales over 128 input channels and FP16 activations
//!   (`CompressedTensorsWNA16`, on SM75 `HummingLinearKernel` and the
//!   Humming WNA16 MoE backend), except the layers of `ignore`, which stay
//!   BF16 (`UnquantizedLinearMethod`). Groups that target only the MTP
//!   module do not concern the text model.
//! - `fractional_q4` (Muse Glimmer's INT4 checkpoints): every linear layer
//!   and the embedding as 4-bit codes with an FP16 scale and offset over 256
//!   input channels, activations in INT8 (`crate::w4a8`).

use std::collections::BTreeSet;
use std::path::Path;

use serde_json::Value;
use vllm_sys::{Error, Result};

/// The group size of the INT4 checkpoint's weights.
pub const INT4_GROUP_SIZE: usize = 128;

/// The group size of fractional INT4 weights.
pub const FRACTIONAL_GROUP_SIZE: usize = 256;

/// The format of the routed experts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertFormat {
    /// NVFP4 (`ModelOptNvFp4FusedMoE`).
    Nvfp4,
    /// INT4 W4A16 (`CompressedTensorsWNA16MoEMethod`).
    Int4,
}

/// How the checkpoint stores the text model's weights.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightQuant {
    /// `quant_method: modelopt`: NVFP4 routed experts.
    ModelOptNvfp4,
    /// `quant_method: compressed-tensors`: INT4 W4A16 linear layers, with
    /// the checkpoint names of the layers left in BF16.
    CompressedInt4 { ignore: BTreeSet<String> },
    /// `quant_method: fractional_q4`: fractional INT4 throughout.
    FractionalInt4,
}

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("quantization_config: {}", msg.into()))
}

/// The `weights` of a `pack-quantized` INT4 group, checked against what the
/// port implements.
fn check_int4_group(name: &str, group: &Value) -> Result<()> {
    let w = &group["weights"];
    let expect = |key: &str, want: Value| -> Result<()> {
        if w[key] != want {
            return Err(err(format!(
                "{name}.weights.{key} = {}, the port implements {want}",
                w[key]
            )));
        }
        Ok(())
    };
    expect("num_bits", Value::from(4))?;
    expect("type", Value::from("int"))?;
    expect("symmetric", Value::from(true))?;
    expect("strategy", Value::from("group"))?;
    expect("dynamic", Value::from(false))?;
    if group["format"] != "pack-quantized" {
        return Err(err(format!("{name}.format = {}", group["format"])));
    }
    if !group["input_activations"].is_null() {
        return Err(err(format!(
            "{name} quantizes activations, the port implements W4A16 only"
        )));
    }
    Ok(())
}

/// A JSON list of strings.
fn string_set(value: &Value, what: &str) -> Result<BTreeSet<String>> {
    value
        .as_array()
        .ok_or_else(|| err(format!("{what} is not a list")))?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| err(format!("{what} entry {v}")))
        })
        .collect()
}

/// Fails unless `q` is `fractional_q4` as the port implements it.
pub(crate) fn check_fractional(q: &Value) -> Result<()> {
    let expected = [
        ("quant_method", Value::from("fractional_q4")),
        ("format", Value::from("packed")),
        ("bits", Value::from(4)),
        ("group_size", Value::from(FRACTIONAL_GROUP_SIZE)),
    ];
    match expected.iter().find(|(key, want)| q[*key] != *want) {
        None => Ok(()),
        Some((key, want)) => Err(err(format!(
            "fractional_q4 {key} = {}, the port implements {want}",
            q[*key]
        ))),
    }
}

impl WeightQuant {
    /// Reads `quantization_config` of `<dir>/config.json`.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let text =
            std::fs::read_to_string(&path).map_err(|e| err(format!("{}: {e}", path.display())))?;
        let json: Value =
            serde_json::from_str(&text).map_err(|e| err(format!("{}: {e}", path.display())))?;
        Self::from_json(&json["quantization_config"])
    }

    /// Reads a `quantization_config` object.
    pub fn from_json(q: &Value) -> Result<Self> {
        match q["quant_method"].as_str() {
            Some("modelopt") => {
                if q["quant_algo"] != "MIXED_PRECISION" {
                    return Err(err(format!("modelopt quant_algo {}", q["quant_algo"])));
                }
                Ok(Self::ModelOptNvfp4)
            }
            Some("compressed-tensors") => {
                let groups = q["config_groups"]
                    .as_object()
                    .ok_or_else(|| err("no config_groups"))?;
                let mut linear = 0;
                for (name, group) in groups {
                    let targets = group["targets"]
                        .as_array()
                        .ok_or_else(|| err(format!("{name} has no targets")))?;
                    let targets: Vec<&str> = targets.iter().filter_map(Value::as_str).collect();
                    if targets == ["Linear"] {
                        check_int4_group(name, group)?;
                        if group["weights"]["group_size"] != INT4_GROUP_SIZE {
                            return Err(err(format!(
                                "{name}.weights.group_size = {}, the port implements {INT4_GROUP_SIZE}",
                                group["weights"]["group_size"]
                            )));
                        }
                        linear += 1;
                    } else if !targets.iter().all(|t| t.starts_with("re:^mtp\\.")) {
                        return Err(err(format!(
                            "{name} targets {targets:?}: only Linear and MTP groups are known"
                        )));
                    }
                }
                if linear != 1 {
                    return Err(err(format!("{linear} groups target Linear, expected one")));
                }
                if q["ignore"].is_null() {
                    return Err(err("no ignore list"));
                }
                let ignore = string_set(&q["ignore"], "ignore")?;
                Ok(Self::CompressedInt4 { ignore })
            }
            Some("fractional_q4") => check_fractional(q).map(|()| Self::FractionalInt4),
            Some(other) => Err(err(format!(
                "quant_method {other} is not part of the routes"
            ))),
            None => Err(err("no quant_method")),
        }
    }

    /// Whether the linear layer of checkpoint name `name` (without
    /// `.weight`) holds INT4 weights.
    pub fn is_int4_linear(&self, name: &str) -> bool {
        match self {
            Self::ModelOptNvfp4 | Self::FractionalInt4 => false,
            Self::CompressedInt4 { ignore } => !ignore.contains(name),
        }
    }

    /// The format of the routed experts.
    pub fn experts(&self) -> Result<ExpertFormat> {
        match self {
            Self::ModelOptNvfp4 => Ok(ExpertFormat::Nvfp4),
            Self::CompressedInt4 { .. } => Ok(ExpertFormat::Int4),
            Self::FractionalInt4 => Err(err("fractional_q4 has no format for experts")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn int4_config() -> Value {
        json!({
            "quant_method": "compressed-tensors",
            "format": "pack-quantized",
            "config_groups": {
                "group_0": {
                    "targets": ["Linear"],
                    "weights": {"num_bits": 4, "type": "int", "symmetric": true,
                                "group_size": 128, "strategy": "group", "dynamic": false},
                    "input_activations": null, "output_activations": null,
                    "format": "pack-quantized"
                },
                "group_1": {
                    "targets": ["re:^mtp\\..*\\.experts\\..*"],
                    "weights": {"num_bits": 4, "type": "int", "symmetric": true,
                                "group_size": 32, "strategy": "group", "dynamic": false},
                    "input_activations": null, "output_activations": null,
                    "format": "pack-quantized"
                }
            },
            "ignore": ["lm_head", "model.language_model.layers.0.mlp.gate"]
        })
    }

    #[test]
    fn int4_checkpoint_config_is_read() {
        let q = WeightQuant::from_json(&int4_config()).unwrap();
        assert_eq!(q.experts().unwrap(), ExpertFormat::Int4);
        assert!(!q.is_int4_linear("model.language_model.layers.0.mlp.gate"));
        assert!(q.is_int4_linear("model.language_model.layers.0.linear_attn.out_proj"));
    }

    #[test]
    fn unsupported_int4_variants_are_refused() {
        let mut c = int4_config();
        c["config_groups"]["group_0"]["weights"]["symmetric"] = json!(false);
        assert!(WeightQuant::from_json(&c).is_err());
        let mut c = int4_config();
        c["config_groups"]["group_0"]["weights"]["group_size"] = json!(64);
        assert!(WeightQuant::from_json(&c).is_err());
        let mut c = int4_config();
        c["config_groups"]["group_0"]["input_activations"] = json!({"num_bits": 8});
        assert!(WeightQuant::from_json(&c).is_err());
    }

    #[test]
    fn fractional_int4_is_read_in_its_one_form() {
        let config = json!({
            "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256,
            "vision_encoder": "int4_affine gs=32 + int8_symmetric gs=32"
        });
        let q = WeightQuant::from_json(&config).unwrap();
        assert_eq!(q, WeightQuant::FractionalInt4);
        assert!(q.experts().is_err());
        for (key, other) in [
            ("group_size", json!(128)),
            ("bits", json!(3)),
            ("format", json!("raw")),
        ] {
            let mut config = config.clone();
            config[key] = other;
            assert!(WeightQuant::from_json(&config).is_err(), "{key}");
        }
    }

    #[test]
    fn modelopt_mixed_precision_is_nvfp4() {
        let q = WeightQuant::from_json(&json!({
            "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"
        }))
        .unwrap();
        assert_eq!(q, WeightQuant::ModelOptNvfp4);
        assert_eq!(q.experts().unwrap(), ExpertFormat::Nvfp4);
        assert!(!q.is_int4_linear("model.language_model.layers.3.self_attn.q_proj"));
    }
}
