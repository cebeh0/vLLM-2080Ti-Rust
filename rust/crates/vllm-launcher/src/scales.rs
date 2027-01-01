// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The scales for the FP8 KV cache of Qwen4 that come with the reference since
//! v0.3.10: `qwen4_sm75_default_kv_scale_file` of `tools/docker_runtime.sh`.
//! They depend on the weights, so a list names the checkpoint for each file.

use std::path::{Path, PathBuf};

use serde_json::Value;
use sha2::{Digest, Sha256};

/// The directory with the files and their list, from the repository's root.
pub const DIRECTORY: &str = "docker/sm75/runtime/qwen4/kv_scales";

/// The file for the checkpoint in `model_dir`, if `home` has the list and the
/// list the checkpoint: by its config, or by its directory's name and format.
pub fn of_checkpoint(home: &Path, model_dir: &Path) -> Option<PathBuf> {
    let dir = home.join(DIRECTORY);
    let list: Value =
        serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).ok()?).ok()?;
    if list["schema"] != "qwen4_kv_scale_manifest_v1" {
        return None;
    }
    let config = std::fs::read(model_dir.join("config.json")).ok()?;
    let sum: String = (Sha256::digest(&config).iter())
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let config: Value = serde_json::from_slice(&config).ok()?;
    let quant = match &config["quantization_config"] {
        quant @ Value::Object(_) => quant,
        _ => &config["text_config"]["quantization_config"],
    };
    let groups = quant["config_groups"].as_object().into_iter().flatten();
    let formats = groups.map(|(_, group)| &group["format"]);
    let formats: Vec<&Value> = formats.chain([&quant["format"]]).collect();

    let fits = |entry: &&Value| {
        let wanted = entry["formats"].as_array().map_or(&[][..], Vec::as_slice);
        entry["config_sha256"] == sum.as_str()
            || (model_dir.file_name())
                .is_some_and(|name| entry["model_basename"] == *name.to_string_lossy())
                && entry["quant_method"] == quant["quant_method"]
                && (entry["quant_algo"].is_null() || entry["quant_algo"] == quant["quant_algo"])
                && (wanted.is_empty() || wanted.iter().any(|format| formats.contains(&format)))
    };
    let is_plain = |name: &&str| !name.is_empty() && !name.contains('/') && !name.starts_with('.');
    let mut entries = list["models"].as_array()?.iter();
    let named = |entry: &Value| {
        entry["file"]
            .as_str()
            .filter(is_plain)
            .map(|name| dir.join(name))
    };
    entries
        .find(|entry| named(entry).is_some() && fits(entry))
        .and_then(named)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn of_the_reference() {
        let home = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../..");
        let top = std::env::temp_dir().join(format!("rustport-scales-{}", std::process::id()));
        let of = |name: &str, config: &str| {
            let dir = top.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), config).unwrap();
            let file = of_checkpoint(&home, &dir)?;
            assert!(file.is_file(), "{}", file.display());
            Some(file.file_name()?.to_string_lossy().into_owned())
        };
        let mixed = r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION"}}"#;
        let radixark = "Qwen4-35B-A3B-NVFP4-RadixArk";
        let scales = Some("qwen4-35b-a3b-nvfp4-radixark.json".to_owned());
        assert_eq!(of(radixark, mixed), scales);
        let inside = format!(r#"{{"text_config": {mixed}}}"#);
        assert_eq!(of(radixark, &inside), scales);
        // Another name, another format, no config at all.
        assert_eq!(of("Qwen4-35B-A3B-UNCENSORED-NVFP4", mixed), None);
        assert_eq!(
            of(radixark, &mixed.replace("MIXED_PRECISION", "NVFP4")),
            None
        );
        assert_eq!(of(radixark, "{}"), None);
        assert_eq!(of(radixark, "{"), None);

        // One of several formats is enough.
        let packed = |format: &str| {
            format!(
                r#"{{"quantization_config": {{"quant_method": "compressed-tensors",
                    "config_groups": {{"a": {{"format": "dense"}}, "b": {{"format": "{format}"}}}}}}}}"#
            )
        };
        let autoround = "Qwen4-35B-A3B-W4A16-AutoRound";
        let scales = Some("qwen4-35b-a3b-w4a16-autoround.json".to_owned());
        assert_eq!(of(autoround, &packed("pack-quantized")), scales);
        assert_eq!(of(autoround, &packed("float-quantized")), None);
        assert_eq!(of_checkpoint(&top, &top.join(autoround)), None);
        std::fs::remove_dir_all(&top).unwrap();
    }
}
