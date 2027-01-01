// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Scales of the FP8 KV cache of Qwen4, since v0.3.9 of the fork
//! (`docker/sm75/runtime/qwen4/nvidia/qsa_kv_scale.py`). The checkpoints hold
//! none, so keys and values go into the cache as they are, where FP8 keeps few
//! digits of small numbers. A file measured for a checkpoint gives every QSA
//! layer a scale that lets its largest key and value just fit.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde_json::Value;
use vllm_sys::{Error, Result};

const SCHEMA: &str = "qwen4_fp8_kv_scales_v1";

/// The scales of a layer: the cache holds `key / k` and `value / v`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerScales {
    pub k: f64,
    pub v: f64,
}

/// `load_scale_file`: the scales of a file by the reference's name of the
/// layer's attention, `language_model.model.layers.3.self_attn.attn`.
#[derive(Debug, Clone, PartialEq)]
pub struct KvScales {
    layers: BTreeMap<String, LayerScales>,
}

impl KvScales {
    pub fn read(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .map_err(|e| Error::new(format!("KV scale file {}: {e}", path.display())))?;
        Self::parse(&text).map_err(|e| Error::new(format!("KV scale file {}: {e}", path.display())))
    }

    fn parse(text: &str) -> Result<Self> {
        let file: Value =
            serde_json::from_str(text).map_err(|e| Error::new(format!("not valid JSON: {e}")))?;
        let given = |name: &str| file.get(name).unwrap_or(&Value::Null);
        if given("schema") != SCHEMA {
            return Err(Error::new(format!(
                "schema {}, expected \"{SCHEMA}\"",
                given("schema")
            )));
        }
        let dtype = given("kv_cache_dtype");
        if dtype != "fp8" && dtype != "fp8_e4m3" {
            return Err(Error::new(format!("kv_cache_dtype {dtype}, expected fp8")));
        }
        let Some(entries) = given("layers").as_object().filter(|l| !l.is_empty()) else {
            return Err(Error::new("no layers"));
        };
        if given("expected_layers").as_u64() != Some(entries.len() as u64) {
            return Err(Error::new(format!(
                "expected_layers {}, but it has {}",
                given("expected_layers"),
                entries.len()
            )));
        }
        let scale = |layer: &str, entry: &Value, name: &str| {
            let value = entry.get(name).unwrap_or(&Value::Null);
            match value.as_f64() {
                // The cache's kernels take float32.
                Some(v) if (v as f32).is_finite() && v as f32 > 0.0 => Ok(v),
                _ => Err(Error::new(format!(
                    "{layer}: {name} {value}, expected a number above 0"
                ))),
            }
        };
        let layers = entries
            .iter()
            .map(|(layer, entry)| {
                let scales = LayerScales {
                    k: scale(layer, entry, "k_scale")?,
                    v: scale(layer, entry, "v_scale")?,
                };
                Ok((layer.clone(), scales))
            })
            .collect::<Result<_>>()?;
        Ok(Self { layers })
    }

    /// The number of layers the file names.
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// The scales of decoder layer `l` of the text model.
    pub fn layer(&self, l: usize) -> Result<LayerScales> {
        let name = format!("language_model.model.layers.{l}.self_attn.attn");
        self.layers.get(&name).copied().ok_or_else(|| {
            let has: Vec<&String> = self.layers.keys().collect();
            Error::new(format!("the KV scale file has no {name}, only {has:?}"))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(head: &str, layers: &str) -> String {
        format!("{{{head}, \"layers\": {{{layers}}}}}")
    }

    const HEAD: &str =
        r#""schema": "qwen4_fp8_kv_scales_v1", "kv_cache_dtype": "fp8", "expected_layers": 1"#;
    const LAYER: &str = r#""language_model.model.layers.3.self_attn.attn":
        {"k_amax": 7.8671875, "k_scale": 0.017911900111607145, "v_scale": 2}"#;

    #[test]
    fn a_file_gives_the_scales_of_its_layers() {
        let scales = KvScales::parse(&file(HEAD, LAYER)).unwrap();
        let expected = LayerScales {
            k: 0.017911900111607145,
            v: 2.0,
        };
        assert_eq!(scales.layer(3).unwrap(), expected);
        let message = scales.layer(7).unwrap_err().to_string();
        assert!(message.contains("no language_model.model.layers.7."));
    }

    #[test]
    fn damaged_files_are_refused_with_the_reason() {
        let whole = file(HEAD, LAYER);
        let cases = [
            ("{", "not valid JSON"),
            ("[]", "schema null"),
            (&whole.replace("scales_v1", "scales_v2"), "scales_v2"),
            (&whole.replace("\"fp8\"", "\"nvfp4\""), "kv_cache_dtype"),
            (&whole.replace("layers\": 1", "layers\": 2"), "but it has 1"),
            (
                &whole.replace("layers\": 1", "layers\": true"),
                "expected_layers true",
            ),
            (&file(HEAD, ""), "no layers"),
            (&whole.replace("v_scale\": 2", "v_scale\": 0"), "v_scale 0"),
            (
                &whole.replace("v_scale\": 2", "v_scale\": -1"),
                "v_scale -1",
            ),
            (
                &whole.replace("v_scale\": 2", "v_scale\": true"),
                "v_scale true",
            ),
            (
                &whole.replace("v_scale\": 2", "v_scale\": 1e-60"),
                "v_scale",
            ),
            (&whole.replace("v_scale\": 2", "v_scale\": 1e60"), "v_scale"),
            (&whole.replace("k_scale", "scale"), "k_scale null"),
        ];
        for (text, reason) in cases {
            let message = KvScales::parse(text).unwrap_err().to_string();
            assert!(message.contains(reason), "{text}: {message}");
        }
    }
}
