// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What `config.json` says about a checkpoint (`model_family_from_config`,
//! `guess_quantization`, `is_dflash2_draft`).

use std::path::Path;

use serde_json::Value;

/// The models of the port.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Qwen4,
    Muse,
}

impl Family {
    pub const ALL: [Self; 2] = [Self::Qwen4, Self::Muse];

    /// `MODEL_FAMILY`.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4_moe",
            Self::Muse => "muse_glimmer",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::Qwen4 => "Qwen4-35B-A3B",
            Self::Muse => "Muse Glimmer 1.5 30B",
        }
    }

    /// The parser of the model, for reasoning and for tools.
    pub const fn parser(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4",
            Self::Muse => "muse_glimmer",
        }
    }

    /// `VLLM_KV_CACHE_LAYOUT`.
    pub const fn kv_page_layout(self) -> &'static str {
        match self {
            Self::Qwen4 => "BLNHC",
            Self::Muse => "BLHNC",
        }
    }

    /// The family with a name a config has for it.
    fn of(name: &str) -> Option<Self> {
        let compact = name.to_lowercase().replace(['-', '_', '.'], "");
        let is_in = |family: &Self| compact.contains(&family.name().replace('_', ""));
        Self::ALL.into_iter().find(is_in)
    }

    /// What the port runs, for messages.
    pub fn all() -> String {
        let all = Self::ALL.map(|family| format!("{} ({})", family.title(), family.name()));
        all.join(" and ")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Checkpoint {
    /// `None`: none of the port's.
    pub family: Option<Family>,
    /// What the checkpoint calls itself.
    pub model: String,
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
            family: names.iter().find_map(|name| Family::of(name)),
            model: names.first().map_or("unknown", |name| name).to_owned(),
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
