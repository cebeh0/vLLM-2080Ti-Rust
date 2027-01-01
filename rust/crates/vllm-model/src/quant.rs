// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weight quantization of a checkpoint, from `quantization_config` in
//! its `config.json`, for the checkpoints of the routes:
//!
//! - `modelopt` (`MIXED_PRECISION`): NVFP4. In Qwen4's checkpoint the routed
//!   experts, every other linear layer is BF16.
//! - `fractional_q4` (Muse Glimmer's INT4 checkpoints): every linear layer
//!   and the embedding as 4-bit codes with an FP16 scale and offset over 256
//!   input channels, activations in INT8 (`crate::w4a8`).

use std::path::Path;

use serde_json::Value;
use vllm_sys::{Error, Result};

/// The group size of fractional INT4 weights.
pub const FRACTIONAL_GROUP_SIZE: usize = 256;

/// How the checkpoint stores the text model's weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightQuant {
    /// `quant_method: modelopt`: NVFP4.
    ModelOptNvfp4,
    /// `quant_method: fractional_q4`: fractional INT4 throughout.
    FractionalInt4,
}

fn err(msg: impl Into<String>) -> Error {
    Error::new(format!("quantization_config: {}", msg.into()))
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
            Some("fractional_q4") => check_fractional(q).map(|()| Self::FractionalInt4),
            Some(other) => Err(err(format!(
                "quant_method {other} is not part of the routes"
            ))),
            None => Err(err("no quant_method")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn fractional_int4_is_read_in_its_one_form() {
        let config = json!({
            "quant_method": "fractional_q4", "format": "packed", "bits": 4, "group_size": 256,
            "vision_encoder": "int4_affine gs=32 + int8_symmetric gs=32"
        });
        let q = WeightQuant::from_json(&config).unwrap();
        assert_eq!(q, WeightQuant::FractionalInt4);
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
    }
}
