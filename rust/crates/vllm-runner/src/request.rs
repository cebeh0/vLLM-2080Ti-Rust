// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The sampling parameters the reference's API server makes of a
//! completions request body on the route: `get_max_tokens`, then
//! `to_sampling_params` with the defaults of `generation_config.json`
//! (`--generation-config auto`), then the input processor's
//! `update_from_generation_config` (eos and stop tokens) and
//! `update_from_tokenizer` (bad words), and the vocabulary checks
//! (`SamplingParams.verify`). What shapes the output only, such as stop
//! strings, is not a sampling parameter (`vllm_text::OutputParams`); a body
//! with it is refused.

use std::path::Path;

use serde_json::Value as Json;
use vllm_model::sampler::{SamplingDefaults, SamplingParams};
use vllm_sys::{Error, Result};
use vllm_text::{bad_words, Tokenizer};

use crate::stop::StopTokens;

/// The completions API's default `max_tokens` (a field default, not a
/// server default).
const COMPLETIONS_MAX_TOKENS: i64 = 16;

/// What the route needs to turn a request body into sampling parameters.
#[derive(Debug)]
pub struct RouteSampling {
    tokenizer: Tokenizer,
    defaults: SamplingDefaults,
    generation_config: Json,
    eos_token_id: i64,
    vocab_size: i64,
    max_model_len: i64,
}

fn read_json(path: &Path) -> Result<Json> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    serde_json::from_str(&text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

/// `get_max_tokens` without prompt truncation and without
/// `--max-tokens` override (the route sets neither); the platform limit of
/// CUDA is none.
fn server_max_tokens(
    max_model_len: i64,
    requested: Option<i64>,
    prompt_len: i64,
    default: Option<i64>,
) -> Result<i64> {
    if max_model_len < prompt_len {
        return Err(Error::new(format!(
            "Input length ({prompt_len}) exceeds model's maximum context length ({max_model_len})."
        )));
    }
    let model_max_tokens = max_model_len - prompt_len;
    Ok(requested
        .or(default)
        .map_or(model_max_tokens, |m| m.min(model_max_tokens)))
}

impl RouteSampling {
    /// The route's settings for the checkpoint in `model_dir`.
    pub fn from_model_dir(model_dir: &Path, vocab_size: i64, max_model_len: i64) -> Result<Self> {
        let generation_config = read_json(&model_dir.join("generation_config.json"))?;
        Ok(Self {
            tokenizer: Tokenizer::from_dir(model_dir).map_err(|e| Error::new(e.to_string()))?,
            defaults: SamplingDefaults::from_generation_config(&generation_config)?,
            eos_token_id: StopTokens::from_model_dir(model_dir)?.eos_token_id,
            generation_config,
            vocab_size,
            max_model_len,
        })
    }

    /// The parameters of a request body's sampling fields for a prompt of
    /// `prompt_len` tokens.
    pub fn params(&self, body: &Json, prompt_len: usize) -> Result<SamplingParams> {
        let prompt_len =
            i64::try_from(prompt_len).map_err(|_| Error::new("prompt of more than 2^63 tokens"))?;
        let requested = match &body["max_tokens"] {
            Json::Null if body.get("max_tokens").is_some() => None,
            Json::Null => Some(COMPLETIONS_MAX_TOKENS),
            v => Some(
                v.as_i64()
                    .ok_or_else(|| Error::new(format!("max_tokens = {v}")))?,
            ),
        };
        let max_tokens = server_max_tokens(
            self.max_model_len,
            requested,
            prompt_len,
            self.defaults.max_tokens,
        )?;
        let mut params = self.defaults.completion_params(body, max_tokens)?;
        params.update_from_generation_config(&self.generation_config, Some(self.eos_token_id))?;
        let words = bad_words::token_ids(&self.tokenizer, &params.bad_words)
            .map_err(|e| Error::new(e.to_string()))?;
        params.set_bad_words_token_ids(
            words
                .into_iter()
                .map(|w| w.into_iter().map(i64::from).collect())
                .collect(),
        );
        params.verify(self.vocab_size)?;
        Ok(params)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route() -> RouteSampling {
        let dir = std::env::var("RUSTPORT_MODEL_DIR").expect("RUSTPORT_MODEL_DIR");
        RouteSampling::from_model_dir(Path::new(&dir), 248_320, 1_048_576).unwrap()
    }

    /// Needs `RUSTPORT_MODEL_DIR` (`scripts/cargo-in-reference.sh` sets it).
    #[test]
    fn bodies_become_the_servers_sampling_params() {
        let body = |s: &str| serde_json::from_str::<Json>(s).unwrap();
        // The Phase-2 greedy body.
        let p = route()
            .params(
                &body(r#"{"max_tokens": 384, "ignore_eos": false, "temperature": 0.0, "logprobs": 20}"#),
                30,
            )
            .unwrap();
        assert!(p.is_greedy());
        assert_eq!(p.max_tokens, Some(384));
        assert_eq!(p.eos_token_id(), Some(248_046));
        assert!(p.all_stop_token_ids().contains(&248_044));
        // Defaults of the checkpoint and of the completions API.
        let p = route().params(&body(r#"{"seed": 3}"#), 30).unwrap();
        assert_eq!((p.temperature, p.top_k, p.top_p), (1.0, 20, 0.95));
        assert_eq!((p.max_tokens, p.seed), (Some(16), Some(3)));
        // max_tokens null: the rest of the model length.
        let p = route()
            .params(&body(r#"{"max_tokens": null}"#), 1_048_000)
            .unwrap();
        assert_eq!(p.max_tokens, Some(576));
        // Capped by the model length, refused out of vocabulary.
        let p = route()
            .params(&body(r#"{"max_tokens": 1000}"#), 1_048_000)
            .unwrap();
        assert_eq!(p.max_tokens, Some(576));
        assert!(route()
            .params(&body(r#"{"logit_bias": {"248320": 1}}"#), 3)
            .is_err());
        // Bad words with and without a space before them.
        let p = route()
            .params(&body(r#"{"bad_words": ["the", "hello"]}"#), 3)
            .unwrap();
        assert_eq!(p.bad_words_token_ids().len(), 4);
        assert!(route().params(&body(r#"{"bad_words": [" "]}"#), 3).is_err());
    }
}
