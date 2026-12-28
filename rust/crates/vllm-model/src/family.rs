// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The model families the port runs. A checkpoint names its family in
//! `config.json`; what differs between them hangs on [`ModelConfig`].

use std::path::Path;

use vllm_sys::{Error, Result};

use crate::config::{read_json, TextConfig};
use crate::muse::MuseConfig;

const CLASS: &str = "model config";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFamily {
    /// Qwen4-35B-A3B.
    Qwen4,
    /// Muse Glimmer 1.5 30B.
    Muse,
}

impl ModelFamily {
    const ALL: [Self; 2] = [Self::Qwen4, Self::Muse];

    /// `model_type` of its checkpoints.
    pub fn model_type(self) -> &'static str {
        match self {
            Self::Qwen4 => "qwen4_moe",
            Self::Muse => "muse_glimmer",
        }
    }

    /// The family of the checkpoint in `dir`.
    pub fn of_checkpoint(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let json = read_json(CLASS, &path)?;
        let model_type = json.get("model_type").and_then(|v| v.as_str());
        let found = Self::ALL
            .into_iter()
            .find(|family| Some(family.model_type()) == model_type);
        found.ok_or_else(|| {
            let known = Self::ALL.map(Self::model_type).join(", ");
            Error::new(format!(
                "{}: model_type {model_type:?}, the port runs {known}",
                path.display()
            ))
        })
    }
}

/// The configuration of a checkpoint's text model.
#[derive(Debug, Clone, PartialEq)]
pub enum ModelConfig {
    Qwen4(Box<TextConfig>),
    Muse(Box<MuseConfig>),
}

impl ModelConfig {
    /// Reads `config.json` of the checkpoint in `dir`.
    pub fn from_checkpoint(dir: &Path) -> Result<Self> {
        Ok(match ModelFamily::of_checkpoint(dir)? {
            ModelFamily::Qwen4 => Self::Qwen4(Box::new(TextConfig::from_checkpoint(dir)?)),
            ModelFamily::Muse => Self::Muse(Box::new(MuseConfig::from_checkpoint(dir)?)),
        })
    }

    pub fn family(&self) -> ModelFamily {
        match self {
            Self::Qwen4(_) => ModelFamily::Qwen4,
            Self::Muse(_) => ModelFamily::Muse,
        }
    }

    /// Qwen4's configuration; an error for another model.
    pub fn qwen4(&self) -> Result<&TextConfig> {
        match self {
            Self::Qwen4(config) => Ok(config),
            Self::Muse(_) => Err(Error::new("the checkpoint is not Qwen4's")),
        }
    }

    pub fn vocab_size(&self) -> i64 {
        match self {
            Self::Qwen4(config) => config.vocab_size,
            Self::Muse(config) => config.vocab_size,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_checkpoint_names_its_family() {
        let dir = std::env::temp_dir().join(format!("rustport-family-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let family = |config: &str| {
            std::fs::write(dir.join("config.json"), config).unwrap();
            ModelFamily::of_checkpoint(&dir)
        };
        for of in ModelFamily::ALL {
            let config = format!(r#"{{"model_type": "{}"}}"#, of.model_type());
            assert_eq!(family(&config).unwrap(), of);
        }
        let other = family(r#"{"model_type": "llama"}"#).unwrap_err();
        assert!(
            other.to_string().contains("qwen4_moe, muse_glimmer"),
            "{other}"
        );
        assert!(family("{}").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
