// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What `config.json` says about a checkpoint (`model_family_from_config`,
//! `guess_quantization`, `is_dflash2_draft`).

use std::path::Path;

use serde_json::Value;

/// The family of the port's model.
pub const FAMILY: &str = "qwen4_moe";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// [`FAMILY`], or what the checkpoint calls itself.
    pub family: String,
    /// `modelopt_mixed`, `compressed-tensors` and so on; empty: none known.
    pub quantization: String,
}

fn config(dir: &Path) -> Result<Value, String> {
    let file = dir.join("config.json");
    let text = std::fs::read_to_string(&file).map_err(|e| format!("{}: {e}", file.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))
}

fn architectures(config: &Value) -> impl Iterator<Item = &str> {
    let list = config["architectures"].as_array().into_iter().flatten();
    list.filter_map(Value::as_str)
}

impl Checkpoint {
    pub fn read(dir: &Path) -> Result<Self, String> {
        let config = config(dir)?;
        let names = [&config["model_type"], &config["text_config"]["model_type"]];
        let names = names.into_iter().filter_map(Value::as_str);
        let names: Vec<&str> = names.chain(architectures(&config)).collect();
        let is_family = names.iter().any(|name| {
            let name = name.to_lowercase().replace('-', "_");
            name.contains(FAMILY) || name.contains("qwen4moe")
        });
        let family = match (is_family, names.first()) {
            (true, _) => FAMILY,
            (false, Some(name)) => name,
            (false, None) => "unknown",
        };
        let quant = match &config["quantization_config"] {
            Value::Null => &config["text_config"]["quantization_config"],
            quant => quant,
        };
        let is = |field: &str, value: &str| quant[field] == value;
        let quantization = match quant["quant_method"].as_str() {
            Some("modelopt") if is("quant_algo", "MIXED_PRECISION") => "modelopt_mixed",
            Some("compressed-tensors")
                if !is("provider", "auto-round") || !is("format", "pack-quantized") =>
            {
                ""
            }
            method => method.unwrap_or(""),
        };
        Ok(Self {
            family: family.to_owned(),
            quantization: quantization.to_owned(),
        })
    }
}

/// Whether the directory holds a DFlash2 draft model.
pub fn is_dflash2(dir: &Path) -> Result<bool, String> {
    let config = config(dir)?;
    let mut names = architectures(&config);
    Ok(names.any(|name| name == "DFlash2DraftModel"))
}
