// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The sampling parameters the reference's API server makes of a request on
//! the route: `get_max_tokens`, then `to_sampling_params` with the defaults
//! of `generation_config.json` (`--generation-config auto`), then the input
//! processor's checks against the vocabulary (`SamplingParams.verify`),
//! `update_from_generation_config` (eos and stop tokens) and
//! `update_from_tokenizer` (bad words).
//!
//! The HTTP server takes these steps one by one ([`RouteSampling::max_tokens`],
//! [`RouteSampling::defaults`], [`RouteSampling::process`]);
//! [`RouteSampling::params`] takes them all for the tools that have a request
//! body but no server. What shapes the output only, such as stop strings, is
//! not a sampling parameter (`vllm_text::OutputParams`); a body with it is
//! refused there.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value as Json;
use vllm_model::sampler::{SamplingDefaults, SamplingParams};
use vllm_sys::{Error, Result};
use vllm_text::{bad_words, ClientError, Tokenizer};

use crate::stop::StopTokens;

/// The completions API's default `max_tokens` (a field default, not a
/// server default).
const COMPLETIONS_MAX_TOKENS: i64 = 16;

/// What the route needs to turn a request into sampling parameters.
#[derive(Debug, Clone)]
pub struct RouteSampling {
    tokenizer: Arc<Tokenizer>,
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

fn client(error: ClientError) -> Error {
    Error::new(error.to_string())
}

impl RouteSampling {
    /// The route's settings for the checkpoint in `model_dir`.
    pub fn from_model_dir(model_dir: &Path, vocab_size: i64, max_model_len: i64) -> Result<Self> {
        let generation_config = read_json(&model_dir.join("generation_config.json"))?;
        let tokenizer = Tokenizer::from_dir(model_dir).map_err(|e| Error::new(e.to_string()))?;
        Ok(Self {
            tokenizer: Arc::new(tokenizer),
            defaults: SamplingDefaults::from_generation_config(&generation_config)?,
            eos_token_id: StopTokens::from_model_dir(model_dir)?.eos_token_id,
            generation_config,
            vocab_size,
            max_model_len,
        })
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tokenizer
    }

    /// The server's defaults for what a request leaves unset.
    pub fn defaults(&self) -> &SamplingDefaults {
        &self.defaults
    }

    pub fn vocab_size(&self) -> i64 {
        self.vocab_size
    }

    pub fn max_model_len(&self) -> i64 {
        self.max_model_len
    }

    /// `get_max_tokens` without `--max-tokens` override (the route sets
    /// none; the platform limit of CUDA is none): the tokens to generate
    /// after a prompt of `prompt_len` tokens.
    pub fn max_tokens(
        &self,
        requested: Option<i64>,
        prompt_len: usize,
        truncate_prompt_tokens: Option<i64>,
    ) -> std::result::Result<i64, ClientError> {
        let mut prompt_len = i64::try_from(prompt_len).unwrap_or(i64::MAX);
        if let Some(limit) = truncate_prompt_tokens {
            let limit = if limit < 0 { self.max_model_len } else { limit };
            prompt_len = prompt_len.min(limit);
        }
        if self.max_model_len < prompt_len {
            return Err(ClientError::new(format!(
                "Input length ({prompt_len}) exceeds model's maximum context length ({}).",
                self.max_model_len
            )));
        }
        let rest = self.max_model_len - prompt_len;
        let wanted = requested.or(self.defaults.max_tokens);
        Ok(wanted.map_or(rest, |wanted| wanted.min(rest)))
    }

    /// What the input processor does with finalized parameters.
    pub fn process(
        &self,
        params: SamplingParams,
    ) -> std::result::Result<SamplingParams, ClientError> {
        params.verify(self.vocab_size)?;
        self.complete(params)
    }

    /// The end-of-text tokens and the tokens of the bad words.
    pub fn complete(
        &self,
        mut params: SamplingParams,
    ) -> std::result::Result<SamplingParams, ClientError> {
        params
            .update_from_generation_config(&self.generation_config, Some(self.eos_token_id))
            .map_err(|e| ClientError::new(e.message()))?;
        let words = bad_words::token_ids(&self.tokenizer, &params.bad_words)?;
        params.set_bad_words_token_ids(
            words
                .into_iter()
                .map(|word| word.into_iter().map(i64::from).collect())
                .collect(),
        );
        Ok(params)
    }

    /// The parameters of a completions request body's sampling fields for a
    /// prompt of `prompt_len` tokens.
    pub fn params(&self, body: &Json, prompt_len: usize) -> Result<SamplingParams> {
        let requested = match &body["max_tokens"] {
            Json::Null if body.get("max_tokens").is_some() => None,
            Json::Null => Some(COMPLETIONS_MAX_TOKENS),
            v => Some(
                v.as_i64()
                    .ok_or_else(|| Error::new(format!("max_tokens = {v}")))?,
            ),
        };
        let max_tokens = self
            .max_tokens(requested, prompt_len, None)
            .map_err(client)?;
        let params = self.defaults.completion_params(body, max_tokens)?;
        self.process(params).map_err(client)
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
