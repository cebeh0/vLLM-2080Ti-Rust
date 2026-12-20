// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The stop tokens of a request without stop strings: the tokenizer's eos
//! (`tokenizer_config.json` `eos_token`, its id from `added_tokens_decoder`),
//! which the input processor sets as the request's eos, and the other eos
//! ids of `generation_config.json`, which `update_from_generation_config`
//! adds as stop token ids. A request with `ignore_eos` stops at neither.

use std::path::Path;

use serde_json::Value as Json;
use vllm_sys::{Error, Result};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StopTokens {
    pub eos_token_id: i64,
    pub stop_token_ids: Vec<i64>,
}

fn read_json(path: &Path) -> Result<Json> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

impl StopTokens {
    /// The stop tokens of the checkpoint in `dir`.
    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        Self::from_configs(
            &read_json(&dir.join("tokenizer_config.json"))?,
            &read_json(&dir.join("generation_config.json"))?,
        )
    }

    fn from_configs(tokenizer: &Json, generation: &Json) -> Result<Self> {
        let eos = tokenizer["eos_token"]
            .as_str()
            .ok_or_else(|| Error::new("tokenizer_config.json without eos_token"))?;
        let decoder = tokenizer["added_tokens_decoder"]
            .as_object()
            .ok_or_else(|| Error::new("tokenizer_config.json without added_tokens_decoder"))?;
        let ids: Vec<i64> = decoder
            .iter()
            .filter(|(_, token)| token["content"] == eos)
            .map(|(id, _)| {
                id.parse()
                    .map_err(|_| Error::new(format!("added token id {id:?}")))
            })
            .collect::<Result<_>>()?;
        let [eos_token_id] = ids[..] else {
            return Err(Error::new(format!(
                "eos token {eos:?} has {} ids in added_tokens_decoder",
                ids.len()
            )));
        };
        let generation_eos = match &generation["eos_token_id"] {
            Json::Null => Vec::new(),
            Json::Number(n) => vec![n.as_i64()],
            Json::Array(list) => list.iter().map(Json::as_i64).collect(),
            other => return Err(Error::new(format!("generation eos_token_id {other}"))),
        };
        let mut stop_token_ids = Vec::new();
        for id in generation_eos {
            let id = id.ok_or_else(|| Error::new("generation eos_token_id is not an integer"))?;
            if id != eos_token_id && !stop_token_ids.contains(&id) {
                stop_token_ids.push(id);
            }
        }
        Ok(Self {
            eos_token_id,
            stop_token_ids,
        })
    }

    /// Whether `token` ends a request that does not ignore eos.
    pub fn stops(&self, token: i64) -> bool {
        token == self.eos_token_id || self.stop_token_ids.contains(&token)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_route_stops_at_im_end_and_endoftext() {
        let tokenizer: Json = serde_json::from_str(
            r#"{"eos_token": "<|im_end|>", "pad_token": "<|endoftext|>",
                "added_tokens_decoder": {
                    "248044": {"content": "<|endoftext|>"},
                    "248045": {"content": "<|im_start|>"},
                    "248046": {"content": "<|im_end|>"}}}"#,
        )
        .unwrap();
        let generation: Json =
            serde_json::from_str(r#"{"bos_token_id": 248044, "eos_token_id": [248046, 248044]}"#)
                .unwrap();
        let stop = StopTokens::from_configs(&tokenizer, &generation).unwrap();
        assert_eq!(
            stop,
            StopTokens {
                eos_token_id: 248_046,
                stop_token_ids: vec![248_044]
            }
        );
        assert!(stop.stops(248_046) && stop.stops(248_044) && !stop.stops(248_045));
        let single: Json = serde_json::from_str(r#"{"eos_token_id": 248046}"#).unwrap();
        let stop = StopTokens::from_configs(&tokenizer, &single).unwrap();
        assert!(stop.stop_token_ids.is_empty());
    }
}
