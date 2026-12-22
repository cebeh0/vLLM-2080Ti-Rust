// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `SamplingParams` (`vllm/sampling_params.py`) with the fields the sampler
//! and the engine read: their normalization (`__post_init__`), checks
//! (`_verify_args` and the vocabulary checks of `verify`), the eos update
//! (`update_from_generation_config`) and the bad-word tokenization
//! (`update_from_tokenizer`). Stop strings, detokenizer flags, structured
//! outputs and `n` belong to the API server.
//!
//! [`SamplingDefaults`] are the defaults the completions and chat APIs take
//! from `generation_config.json` with `--generation-config auto`
//! (`ModelConfig.get_diff_sampling_param`, `to_sampling_params`): user
//! value, else the checkpoint's, else the OpenAI default.

use std::collections::BTreeSet;

use serde_json::Value as Json;
use vllm_sys::{Error, Result};

/// `_SAMPLING_EPS`: below this temperature a request is greedy.
const SAMPLING_EPS: f64 = 1e-5;
/// `_MAX_TEMP`: smaller positive temperatures are raised to it.
const MAX_TEMP: f64 = 1e-2;
/// `MAX_LOGPROB_TOKEN_IDS`.
pub const MAX_LOGPROB_TOKEN_IDS: usize = 128;
/// `envs.VLLM_MAX_NUM_BAD_WORDS` (not set on the route).
pub const MAX_NUM_BAD_WORDS: usize = 128;
/// `envs.VLLM_MAX_BAD_WORDS_TOTAL_TOKENS` (not set on the route).
pub const MAX_BAD_WORDS_TOTAL_TOKENS: usize = 1024;
/// `ModelConfig.max_logprobs` (default, not set on the route).
pub const MAX_LOGPROBS: i64 = 20;

/// `RepetitionDetectionParams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepetitionDetection {
    pub max_pattern_size: i64,
    pub min_pattern_size: i64,
    pub min_count: i64,
}

impl RepetitionDetection {
    /// `RepetitionDetectionParams(...)` with its `__post_init__` checks.
    pub fn new(max_pattern_size: i64, min_pattern_size: i64, min_count: i64) -> Result<Self> {
        if max_pattern_size < 0 || min_pattern_size < 0 || min_pattern_size > max_pattern_size {
            return Err(Error::new(
                "max_pattern_size, min_pattern_size must be >=0, with min_pattern_size <= \
                 max_pattern_size. Set both to 0 to disable repetitive pattern detection.",
            ));
        }
        if max_pattern_size > 0 && min_count < 2 {
            return Err(Error::new(
                "min_count must be >= 2 to detect repetitive patterns in engine output. If you \
                 do not wish to detect repetitive patterns, set max_pattern_size to 0.",
            ));
        }
        Ok(Self {
            max_pattern_size,
            min_pattern_size,
            min_count,
        })
    }
}

/// The sampler and engine fields of `SamplingParams`. Build one with the
/// Python defaults (`Default`), set the request's fields and call
/// [`SamplingParams::finalize`], which runs `__post_init__`.
#[derive(Debug, Clone, PartialEq)]
pub struct SamplingParams {
    pub presence_penalty: f64,
    pub frequency_penalty: f64,
    pub repetition_penalty: f64,
    pub temperature: f64,
    pub top_p: f64,
    /// 0 (or -1) disables top-k.
    pub top_k: i64,
    pub min_p: f64,
    /// -1 means unset, as in Python.
    pub seed: Option<i64>,
    pub stop_token_ids: Vec<i64>,
    pub ignore_eos: bool,
    pub max_tokens: Option<i64>,
    pub min_tokens: i64,
    /// -1 means the whole vocabulary.
    pub logprobs: Option<i64>,
    pub prompt_logprobs: Option<i64>,
    pub logprob_token_ids: Option<Vec<i64>>,
    /// `logit_bias` in the request's key order; empty means none.
    pub logit_bias: Vec<(i64, f64)>,
    pub allowed_token_ids: Option<Vec<i64>>,
    pub bad_words: Vec<String>,
    /// `-1` means unlimited, as in Python.
    pub thinking_token_budget: Option<i64>,
    pub repetition_detection: Option<RepetitionDetection>,
    bad_words_token_ids: Vec<Vec<i64>>,
    eos_token_id: Option<i64>,
    all_stop_token_ids: BTreeSet<i64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            seed: None,
            stop_token_ids: Vec::new(),
            ignore_eos: false,
            max_tokens: Some(16),
            min_tokens: 0,
            logprobs: None,
            prompt_logprobs: None,
            logprob_token_ids: None,
            logit_bias: Vec::new(),
            allowed_token_ids: None,
            bad_words: Vec::new(),
            thinking_token_budget: None,
            repetition_detection: None,
            bad_words_token_ids: Vec::new(),
            eos_token_id: None,
            all_stop_token_ids: BTreeSet::new(),
        }
    }
}

fn dedup<T: PartialEq + Clone>(items: &[T]) -> Vec<T> {
    let mut out: Vec<T> = Vec::with_capacity(items.len());
    for item in items {
        if !out.contains(item) {
            out.push(item.clone());
        }
    }
    out
}

impl SamplingParams {
    /// `__post_init__`: normalizes the fields and checks them
    /// (`_verify_args`).
    pub fn finalize(mut self) -> Result<Self> {
        if 0.0 < self.temperature && self.temperature < MAX_TEMP {
            self.temperature = self.temperature.max(MAX_TEMP);
        }
        if self.seed == Some(-1) {
            self.seed = None;
        }
        self.thinking_token_budget =
            match self.thinking_token_budget {
                None | Some(-1) => None,
                Some(b) if b < 0 => return Err(Error::new(
                    "`thinking_token_budget` must be a non-negative integer or -1 for unlimited.",
                )),
                Some(b) => Some(b),
            };
        self.stop_token_ids = dedup(&self.stop_token_ids);
        self.bad_words = dedup(&self.bad_words);
        self.verify_args()?;
        if self.temperature < SAMPLING_EPS {
            // Zero temperature means greedy sampling.
            self.top_p = 1.0;
            self.top_k = 0;
            self.min_p = 0.0;
        }
        self.all_stop_token_ids
            .extend(self.stop_token_ids.iter().copied());
        Ok(self)
    }

    fn verify_args(&self) -> Result<()> {
        let fail = |m: String| Err(Error::new(m));
        if !(-2.0..=2.0).contains(&self.presence_penalty) {
            return fail(format!(
                "presence_penalty must be in [-2, 2], got {}.",
                self.presence_penalty
            ));
        }
        if !(-2.0..=2.0).contains(&self.frequency_penalty) {
            return fail(format!(
                "frequency_penalty must be in [-2, 2], got {}.",
                self.frequency_penalty
            ));
        }
        if !self.repetition_penalty.is_finite() {
            return fail(format!(
                "repetition_penalty must be a finite number, got {}.",
                self.repetition_penalty
            ));
        }
        if self.repetition_penalty <= 0.0 {
            return fail(format!(
                "repetition_penalty must be greater than zero, got {}.",
                self.repetition_penalty
            ));
        }
        if !self.temperature.is_finite() {
            return fail(format!(
                "temperature must be a finite number, got {}.",
                self.temperature
            ));
        }
        if self.temperature < 0.0 {
            return fail(format!(
                "temperature must be non-negative, got {}.",
                self.temperature
            ));
        }
        if self.temperature > 2.0 {
            return fail(format!(
                "temperature must be in [0, 2], got {}.",
                self.temperature
            ));
        }
        if !(0.0 < self.top_p && self.top_p <= 1.0) {
            return fail(format!("top_p must be in (0, 1], got {}.", self.top_p));
        }
        if self.top_k < -1 {
            return fail(format!(
                "top_k must be 0 (disable), or at least 1, got {}.",
                self.top_k
            ));
        }
        if !(0.0..=1.0).contains(&self.min_p) {
            return fail(format!("min_p must be in [0, 1], got {}.", self.min_p));
        }
        if let Some(max_tokens) = self.max_tokens {
            if max_tokens < 1 {
                return fail(format!("max_tokens must be at least 1, got {max_tokens}."));
            }
        }
        if self.min_tokens < 0 {
            return fail(format!(
                "min_tokens must be greater than or equal to 0, got {}.",
                self.min_tokens
            ));
        }
        if let Some(max_tokens) = self.max_tokens {
            if self.min_tokens > max_tokens {
                return fail(format!(
                    "min_tokens must be less than or equal to max_tokens={max_tokens}, got {}.",
                    self.min_tokens
                ));
            }
        }
        if let Some(n) = self.logprobs {
            if n != -1 && n < 0 {
                return fail(format!("logprobs must be non-negative or -1, got {n}."));
            }
        }
        if let Some(n) = self.prompt_logprobs {
            if n != -1 && n < 0 {
                return fail(format!(
                    "prompt_logprobs must be non-negative or -1, got {n}."
                ));
            }
        }
        if self.bad_words.iter().any(String::is_empty) {
            return fail(format!(
                "bad_words cannot contain an empty string. Got bad_words={:?}",
                self.bad_words
            ));
        }
        Ok(())
    }

    /// The vocabulary checks of `verify` (`_validate_logprobs`,
    /// `_validate_logit_bias`, `_validate_stop_token_ids`,
    /// `_validate_allowed_token_ids`) for a model with `vocab_size` entries
    /// (`ModelConfig.get_vocab_size()`).
    pub fn verify(&self, vocab_size: i64) -> Result<()> {
        let max_logprobs = MAX_LOGPROBS;
        let out_of_vocab = |ids: &mut dyn Iterator<Item = i64>| -> Vec<i64> {
            ids.filter(|&t| t < 0 || t >= vocab_size).collect()
        };
        if let Some(n) = self.logprobs.filter(|&n| n != 0) {
            let n = if n == -1 { vocab_size } else { n };
            if n > max_logprobs {
                return Err(Error::new(format!(
                    "Requested sample logprobs of {n}, which is greater than max allowed: \
                     {max_logprobs}"
                )));
            }
        }
        if let Some(ids) = &self.logprob_token_ids {
            let n = ids.len();
            if n > MAX_LOGPROB_TOKEN_IDS {
                return Err(Error::new(format!(
                    "Requested logprob_token_ids of length {n}, which is greater than max \
                     allowed: {MAX_LOGPROB_TOKEN_IDS}"
                )));
            }
            let invalid = out_of_vocab(&mut ids.iter().copied());
            if !invalid.is_empty() {
                return Err(Error::new(format!(
                    "token_id(s) {invalid:?} in logprob_token_ids contain out-of-vocab token \
                     ids. Vocabulary size: {vocab_size}"
                )));
            }
            if let Some(logprobs) = self.logprobs {
                if usize::try_from(logprobs).ok() != Some(n) {
                    return Err(Error::new(format!(
                        "When both logprobs and logprob_token_ids are set, logprobs must equal \
                         len(logprob_token_ids). Got logprobs={logprobs}, \
                         len(logprob_token_ids)={n}."
                    )));
                }
            }
        }
        if let Some(n) = self.prompt_logprobs.filter(|&n| n != 0) {
            let n = if n == -1 { vocab_size } else { n };
            if n > max_logprobs {
                return Err(Error::new(format!(
                    "Requested prompt logprobs of {n}, which is greater than max allowed: \
                     {max_logprobs}"
                )));
            }
        }
        let invalid = out_of_vocab(&mut self.logit_bias.iter().map(|&(t, _)| t));
        if !invalid.is_empty() {
            return Err(Error::new(format!(
                "token_id(s) {invalid:?} in logit_bias contain out-of-vocab token ids. \
                 Vocabulary size: {vocab_size}"
            )));
        }
        let invalid = out_of_vocab(&mut self.stop_token_ids.iter().copied());
        if !invalid.is_empty() {
            return Err(Error::new(format!(
                "token_id(s) {invalid:?} in stop_token_ids contain out-of-vocab token ids. \
                 Vocabulary size: {vocab_size}"
            )));
        }
        if let Some(allowed) = &self.allowed_token_ids {
            if allowed.is_empty() {
                return Err(Error::new("allowed_token_ids is not None and empty!"));
            }
            if !out_of_vocab(&mut allowed.iter().copied()).is_empty() {
                return Err(Error::new(
                    "allowed_token_ids contains out-of-vocab token id!",
                ));
            }
        }
        Ok(())
    }

    /// `update_from_generation_config(generation_config, eos_token_id)`:
    /// the request's eos (unless it ignores eos) and the other eos ids of
    /// `generation_config.json` as stop tokens.
    pub fn update_from_generation_config(
        &mut self,
        generation_config: &Json,
        eos_token_id: Option<i64>,
    ) -> Result<()> {
        if !self.ignore_eos {
            self.eos_token_id = eos_token_id;
        }
        if let Some(eos) = eos_token_id {
            self.all_stop_token_ids.insert(eos);
        }
        let mut eos_ids: Vec<i64> = match &generation_config["eos_token_id"] {
            Json::Null => return Ok(()),
            Json::Number(n) => vec![n
                .as_i64()
                .ok_or_else(|| Error::new("generation eos_token_id is not an integer"))?],
            Json::Array(list) => list
                .iter()
                .map(|v| {
                    v.as_i64()
                        .ok_or_else(|| Error::new("generation eos_token_id is not an integer"))
                })
                .collect::<Result<_>>()?,
            other => return Err(Error::new(format!("generation eos_token_id {other}"))),
        };
        // A Python set: the order of `stop_token_ids` is that of the set,
        // which the engine's stop check does not depend on.
        eos_ids.sort_unstable();
        eos_ids.dedup();
        if let Some(eos) = eos_token_id {
            eos_ids.retain(|&id| id != eos);
        }
        if !eos_ids.is_empty() {
            self.all_stop_token_ids.extend(eos_ids.iter().copied());
            if !self.ignore_eos {
                let mut ids: BTreeSet<i64> = eos_ids.into_iter().collect();
                ids.extend(self.stop_token_ids.iter().copied());
                self.stop_token_ids = ids.into_iter().collect();
            }
        }
        Ok(())
    }

    /// `update_from_tokenizer`: the token ids of each bad word, with and
    /// without a leading space. `encode` is `tokenizer.encode(text,
    /// add_special_tokens=False)`; `max_token_id` is the tokenizer's.
    pub fn update_from_tokenizer(
        &mut self,
        mut encode: impl FnMut(&str) -> Result<Vec<i64>>,
        max_token_id: i64,
    ) -> Result<()> {
        if self.bad_words.is_empty() {
            return Ok(());
        }
        let mut ids: Vec<Vec<i64>> = Vec::new();
        for bad_word in &self.bad_words {
            for add_prefix_space in [false, true] {
                let prefix = if add_prefix_space { " " } else { "" };
                let prompt = format!("{prefix}{}", bad_word.trim_start());
                let tokens = encode(&prompt)?;
                if tokens.is_empty() {
                    if !add_prefix_space {
                        return Err(Error::new(
                            "bad_words entries must tokenize to at least one token.",
                        ));
                    }
                    continue;
                }
                let new_word = match ids.last() {
                    Some(last) if add_prefix_space => {
                        tokens[0] != last[0] && tokens.len() == last.len()
                    }
                    _ => true,
                };
                if !add_prefix_space || new_word {
                    ids.push(tokens);
                    if ids.len() > MAX_NUM_BAD_WORDS {
                        return Err(Error::new(format!(
                            "Too many bad words after tokenization: {}. The max number is \
                             {MAX_NUM_BAD_WORDS}.",
                            ids.len()
                        )));
                    }
                }
            }
        }
        let invalid: Vec<i64> = ids
            .iter()
            .flatten()
            .copied()
            .filter(|&t| t < 0 || t > max_token_id)
            .collect();
        if !invalid.is_empty() {
            return Err(Error::new(format!(
                "The model vocabulary size is {}, but the following tokens were specified as \
                 bad: {invalid:?}. All token id values should be integers satisfying: 0 <= \
                 token_id <= {max_token_id}.",
                max_token_id + 1
            )));
        }
        self.bad_words_token_ids = ids;
        Ok(())
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature < SAMPLING_EPS
    }

    pub fn eos_token_id(&self) -> Option<i64> {
        self.eos_token_id
    }

    /// The stop tokens `min_tokens` masks: eos and every stop token id.
    pub fn all_stop_token_ids(&self) -> &BTreeSet<i64> {
        &self.all_stop_token_ids
    }

    pub fn bad_words_token_ids(&self) -> &[Vec<i64>] {
        &self.bad_words_token_ids
    }

    /// `num_logprobs`: `logprobs`, else the number of `logprob_token_ids`.
    pub fn num_logprobs(&self) -> Option<i64> {
        self.logprobs.or_else(|| {
            self.logprob_token_ids
                .as_ref()
                .filter(|ids| !ids.is_empty())
                .and_then(|ids| i64::try_from(ids.len()).ok())
        })
    }

    /// Every field as JSON, the derived ones included: rank 0 hands a
    /// request's parameters to the other ranks this way, and
    /// [`SamplingParams::from_json`] reads them back unchanged.
    pub fn to_json(&self) -> Result<Json> {
        let float = |name: &str, x: f64| -> Result<Json> {
            serde_json::Number::from_f64(x)
                .map(Json::Number)
                .ok_or_else(|| Error::new(format!("{name} = {x} is not finite")))
        };
        let ints = |ids: &[i64]| Json::from(ids.to_vec());
        let logit_bias = self
            .logit_bias
            .iter()
            .map(|&(id, bias)| Ok(Json::Array(vec![id.into(), float("logit_bias", bias)?])))
            .collect::<Result<Vec<_>>>()?;
        let mut out = serde_json::Map::new();
        for (name, value) in [
            (
                "presence_penalty",
                float("presence_penalty", self.presence_penalty)?,
            ),
            (
                "frequency_penalty",
                float("frequency_penalty", self.frequency_penalty)?,
            ),
            (
                "repetition_penalty",
                float("repetition_penalty", self.repetition_penalty)?,
            ),
            ("temperature", float("temperature", self.temperature)?),
            ("top_p", float("top_p", self.top_p)?),
            ("top_k", self.top_k.into()),
            ("min_p", float("min_p", self.min_p)?),
            ("seed", self.seed.into()),
            ("stop_token_ids", ints(&self.stop_token_ids)),
            ("ignore_eos", self.ignore_eos.into()),
            ("max_tokens", self.max_tokens.into()),
            ("min_tokens", self.min_tokens.into()),
            ("logprobs", self.logprobs.into()),
            ("prompt_logprobs", self.prompt_logprobs.into()),
            (
                "logprob_token_ids",
                self.logprob_token_ids.as_deref().map_or(Json::Null, ints),
            ),
            ("logit_bias", Json::Array(logit_bias)),
            (
                "allowed_token_ids",
                self.allowed_token_ids.as_deref().map_or(Json::Null, ints),
            ),
            ("bad_words", Json::from(self.bad_words.clone())),
            ("thinking_token_budget", self.thinking_token_budget.into()),
            (
                "repetition_detection",
                self.repetition_detection.map_or(Json::Null, |r| {
                    Json::from(vec![r.max_pattern_size, r.min_pattern_size, r.min_count])
                }),
            ),
            (
                "bad_words_token_ids",
                Json::Array(self.bad_words_token_ids.iter().map(|w| ints(w)).collect()),
            ),
            ("eos_token_id", self.eos_token_id.into()),
            (
                "all_stop_token_ids",
                Json::from(self.all_stop_token_ids.iter().copied().collect::<Vec<_>>()),
            ),
        ] {
            out.insert(name.to_owned(), value);
        }
        Ok(Json::Object(out))
    }

    /// The parameters [`SamplingParams::to_json`] wrote.
    pub fn from_json(json: &Json) -> Result<Self> {
        let field = |name: &str| -> Result<&Json> {
            json.get(name)
                .ok_or_else(|| Error::new(format!("sampling parameters without {name}")))
        };
        let bad = |name: &str, v: &Json| Error::new(format!("sampling parameter {name} = {v}"));
        let float = |name: &str| -> Result<f64> {
            let v = field(name)?;
            v.as_f64().ok_or_else(|| bad(name, v))
        };
        let int_of =
            |name: &str, v: &Json| -> Result<i64> { v.as_i64().ok_or_else(|| bad(name, v)) };
        let int = |name: &str| -> Result<i64> { int_of(name, field(name)?) };
        let opt_int = |name: &str| -> Result<Option<i64>> {
            match field(name)? {
                Json::Null => Ok(None),
                v => int_of(name, v).map(Some),
            }
        };
        let ints_of = |name: &str, v: &Json| -> Result<Vec<i64>> {
            v.as_array()
                .ok_or_else(|| bad(name, v))?
                .iter()
                .map(|x| int_of(name, x))
                .collect()
        };
        let ints = |name: &str| -> Result<Vec<i64>> { ints_of(name, field(name)?) };
        let opt_ints = |name: &str| -> Result<Option<Vec<i64>>> {
            match field(name)? {
                Json::Null => Ok(None),
                v => ints_of(name, v).map(Some),
            }
        };
        let list = |name: &str| -> Result<&Vec<Json>> {
            let v = field(name)?;
            v.as_array().ok_or_else(|| bad(name, v))
        };
        let logit_bias = list("logit_bias")?
            .iter()
            .map(|pair| match pair.as_array().map(Vec::as_slice) {
                Some([id, b]) => match (id.as_i64(), b.as_f64()) {
                    (Some(id), Some(b)) => Ok((id, b)),
                    _ => Err(bad("logit_bias", pair)),
                },
                _ => Err(bad("logit_bias", pair)),
            })
            .collect::<Result<Vec<_>>>()?;
        let bad_words = list("bad_words")?
            .iter()
            .map(|w| {
                w.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| bad("bad_words", w))
            })
            .collect::<Result<Vec<_>>>()?;
        let repetition_detection = match field("repetition_detection")? {
            Json::Null => None,
            v => match ints_of("repetition_detection", v)?[..] {
                [max_pattern_size, min_pattern_size, min_count] => Some(RepetitionDetection {
                    max_pattern_size,
                    min_pattern_size,
                    min_count,
                }),
                _ => return Err(bad("repetition_detection", v)),
            },
        };
        let bad_words_token_ids = list("bad_words_token_ids")?
            .iter()
            .map(|w| ints_of("bad_words_token_ids", w))
            .collect::<Result<Vec<_>>>()?;
        let ignore_eos = field("ignore_eos")?;
        Ok(Self {
            presence_penalty: float("presence_penalty")?,
            frequency_penalty: float("frequency_penalty")?,
            repetition_penalty: float("repetition_penalty")?,
            temperature: float("temperature")?,
            top_p: float("top_p")?,
            top_k: int("top_k")?,
            min_p: float("min_p")?,
            seed: opt_int("seed")?,
            stop_token_ids: ints("stop_token_ids")?,
            ignore_eos: ignore_eos
                .as_bool()
                .ok_or_else(|| bad("ignore_eos", ignore_eos))?,
            max_tokens: opt_int("max_tokens")?,
            min_tokens: int("min_tokens")?,
            logprobs: opt_int("logprobs")?,
            prompt_logprobs: opt_int("prompt_logprobs")?,
            logprob_token_ids: opt_ints("logprob_token_ids")?,
            logit_bias,
            allowed_token_ids: opt_ints("allowed_token_ids")?,
            bad_words,
            thinking_token_budget: opt_int("thinking_token_budget")?,
            repetition_detection,
            bad_words_token_ids,
            eos_token_id: opt_int("eos_token_id")?,
            all_stop_token_ids: ints("all_stop_token_ids")?.into_iter().collect(),
        })
    }
}

/// The sampling fields a request may leave unset; `None` takes the
/// default.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RequestedSampling {
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    pub top_k: Option<i64>,
    pub min_p: Option<f64>,
}

/// The non-default sampling parameters of `generation_config.json`
/// (`get_diff_sampling_param` with `--generation-config auto`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SamplingDefaults {
    pub repetition_penalty: Option<f64>,
    pub presence_penalty: Option<f64>,
    pub frequency_penalty: Option<f64>,
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub min_p: Option<f64>,
    /// `max_new_tokens`, which the server uses as `max_tokens`.
    pub max_tokens: Option<i64>,
}

impl SamplingDefaults {
    pub fn from_generation_config(config: &Json) -> Result<Self> {
        let float = |name: &str| -> Result<Option<f64>> {
            match &config[name] {
                Json::Null => Ok(None),
                v => v
                    .as_f64()
                    .map(Some)
                    .ok_or_else(|| Error::new(format!("generation_config {name} = {v}"))),
            }
        };
        let int = |name: &str| -> Result<Option<i64>> {
            match &config[name] {
                Json::Null => Ok(None),
                v => v
                    .as_i64()
                    .map(Some)
                    .ok_or_else(|| Error::new(format!("generation_config {name} = {v}"))),
            }
        };
        Ok(Self {
            repetition_penalty: float("repetition_penalty")?,
            presence_penalty: float("presence_penalty")?,
            frequency_penalty: float("frequency_penalty")?,
            temperature: float("temperature")?,
            top_k: int("top_k")?,
            top_p: float("top_p")?,
            min_p: float("min_p")?,
            max_tokens: int("max_new_tokens")?,
        })
    }

    /// `to_sampling_params`' priority for the seven defaulted fields: the
    /// request's value, else the server default, else the OpenAI default.
    /// The other fields keep their `SamplingParams` defaults.
    pub fn params(&self, requested: &RequestedSampling) -> SamplingParams {
        SamplingParams {
            repetition_penalty: requested
                .repetition_penalty
                .or(self.repetition_penalty)
                .unwrap_or(1.0),
            presence_penalty: requested
                .presence_penalty
                .or(self.presence_penalty)
                .unwrap_or(0.0),
            frequency_penalty: requested
                .frequency_penalty
                .or(self.frequency_penalty)
                .unwrap_or(0.0),
            temperature: requested.temperature.or(self.temperature).unwrap_or(1.0),
            top_p: requested.top_p.or(self.top_p).unwrap_or(1.0),
            top_k: requested.top_k.or(self.top_k).unwrap_or(0),
            min_p: requested.min_p.or(self.min_p).unwrap_or(0.0),
            ..SamplingParams::default()
        }
    }

    /// `CompletionRequest.to_sampling_params` and
    /// `SamplingParams.from_optional` for the sampling fields of a
    /// completions request body, then `__post_init__`
    /// ([`SamplingParams::finalize`]). `max_tokens` is what the server's
    /// `get_max_tokens` made of the request's. A field outside this list
    /// is an error, so no request field is dropped unnoticed; bad words
    /// still need [`SamplingParams::update_from_tokenizer`].
    pub fn completion_params(&self, request: &Json, max_tokens: i64) -> Result<SamplingParams> {
        let fields = request
            .as_object()
            .ok_or_else(|| Error::new(format!("sampling fields {request} are not an object")))?;
        let mut requested = RequestedSampling::default();
        let mut rest = SamplingParams::default();
        let bad = |key: &str, value: &Json| Error::new(format!("sampling field {key} = {value}"));
        for (key, value) in fields {
            let float = || -> Result<Option<f64>> {
                match value {
                    Json::Null => Ok(None),
                    v => v.as_f64().map(Some).ok_or_else(|| bad(key, v)),
                }
            };
            let int = || -> Result<Option<i64>> {
                match value {
                    Json::Null => Ok(None),
                    v => v.as_i64().map(Some).ok_or_else(|| bad(key, v)),
                }
            };
            let ids = || -> Result<Option<Vec<i64>>> {
                match value {
                    Json::Null => Ok(None),
                    Json::Array(list) => list
                        .iter()
                        .map(|t| t.as_i64().ok_or_else(|| bad(key, value)))
                        .collect::<Result<Vec<_>>>()
                        .map(Some),
                    v => Err(bad(key, v)),
                }
            };
            match key.as_str() {
                "temperature" => requested.temperature = float()?,
                "top_p" => requested.top_p = float()?,
                "top_k" => requested.top_k = int()?,
                "min_p" => requested.min_p = float()?,
                "repetition_penalty" => requested.repetition_penalty = float()?,
                "presence_penalty" => requested.presence_penalty = float()?,
                "frequency_penalty" => requested.frequency_penalty = float()?,
                "seed" => rest.seed = int()?,
                "stop_token_ids" => rest.stop_token_ids = ids()?.unwrap_or_default(),
                "logprobs" => rest.logprobs = int()?,
                "prompt_logprobs" => rest.prompt_logprobs = int()?,
                "logprob_token_ids" => rest.logprob_token_ids = ids()?,
                "allowed_token_ids" => rest.allowed_token_ids = ids()?,
                "thinking_token_budget" => rest.thinking_token_budget = int()?,
                "min_tokens" => rest.min_tokens = int()?.unwrap_or(0),
                "ignore_eos" => rest.ignore_eos = value.as_bool().ok_or_else(|| bad(key, value))?,
                // The caller passes the server's value.
                "max_tokens" => {}
                "logit_bias" => {
                    // from_optional: int keys, biases clamped to [-100, 100],
                    // dict semantics (a repeated id keeps its first place).
                    let Json::Object(map) = value else {
                        if value.is_null() {
                            continue;
                        }
                        return Err(bad(key, value));
                    };
                    let mut bias: Vec<(i64, f64)> = Vec::with_capacity(map.len());
                    for (token, b) in map {
                        let token: i64 = token.trim().parse().map_err(|_| {
                            Error::new(format!(
                                "logit_bias contains key(s) that cannot be converted to \
                                 integer token IDs: [{token:?}]"
                            ))
                        })?;
                        let b = b
                            .as_f64()
                            .ok_or_else(|| bad(key, value))?
                            .clamp(-100.0, 100.0);
                        match bias.iter_mut().find(|(t, _)| *t == token) {
                            Some(entry) => entry.1 = b,
                            None => bias.push((token, b)),
                        }
                    }
                    rest.logit_bias = bias;
                }
                "bad_words" => {
                    rest.bad_words = match value {
                        Json::Null => Vec::new(),
                        Json::Array(list) => list
                            .iter()
                            .map(|w| w.as_str().map(str::to_owned).ok_or_else(|| bad(key, value)))
                            .collect::<Result<_>>()?,
                        v => return Err(bad(key, v)),
                    }
                }
                other => {
                    return Err(Error::new(format!(
                        "sampling field {other:?} is not supported here"
                    )))
                }
            }
        }
        SamplingParams {
            seed: rest.seed,
            stop_token_ids: rest.stop_token_ids,
            logprobs: if rest.logprob_token_ids.is_some() {
                None
            } else {
                rest.logprobs
            },
            prompt_logprobs: rest.prompt_logprobs,
            logprob_token_ids: rest.logprob_token_ids,
            ignore_eos: rest.ignore_eos,
            max_tokens: Some(max_tokens),
            min_tokens: rest.min_tokens,
            logit_bias: rest.logit_bias,
            allowed_token_ids: rest.allowed_token_ids,
            bad_words: rest.bad_words,
            thinking_token_budget: rest.thinking_token_budget,
            ..self.params(&requested)
        }
        .finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn route_generation_config() -> Json {
        serde_json::from_str(
            r#"{"bos_token_id": 248044, "do_sample": true, "eos_token_id": [248046, 248044],
                "pad_token_id": 248044, "temperature": 1.0, "top_k": 20, "top_p": 0.95}"#,
        )
        .unwrap()
    }

    #[test]
    fn unset_fields_take_the_checkpoint_defaults() {
        let defaults =
            SamplingDefaults::from_generation_config(&route_generation_config()).unwrap();
        assert_eq!(defaults.top_k, Some(20));
        assert_eq!(defaults.top_p, Some(0.95));
        assert_eq!(defaults.max_tokens, None);
        let p = defaults.params(&RequestedSampling::default());
        assert_eq!(
            (p.temperature, p.top_k, p.top_p, p.min_p),
            (1.0, 20, 0.95, 0.0)
        );
        // Top-p alone needs top_k=0 on this route.
        let p = defaults.params(&RequestedSampling {
            top_p: Some(0.9),
            top_k: Some(0),
            ..RequestedSampling::default()
        });
        assert_eq!((p.top_k, p.top_p), (0, 0.9));
        assert_eq!(p.repetition_penalty, 1.0);
    }

    #[test]
    fn completion_requests_map_like_to_sampling_params() {
        let defaults =
            SamplingDefaults::from_generation_config(&route_generation_config()).unwrap();
        let body = |s: &str| serde_json::from_str::<Json>(s).unwrap();
        // The greedy body of the Phase-2 parity client: the filters of the
        // checkpoint are dropped again by __post_init__.
        let p = defaults
            .completion_params(
                &body(r#"{"temperature": 0.0, "logprobs": 20, "ignore_eos": true}"#),
                256,
            )
            .unwrap();
        assert!(p.is_greedy());
        assert_eq!((p.top_k, p.top_p), (0, 1.0));
        assert_eq!(
            (p.logprobs, p.max_tokens, p.ignore_eos),
            (Some(20), Some(256), true)
        );
        // Seed, biases clamped and keyed by int, the checkpoint's top-k.
        let p = defaults
            .completion_params(
                &body(
                    r#"{"seed": 7, "top_p": 0.9, "logit_bias": {"5": 250, "9": -1.5, "05": 2},
                        "min_tokens": 3, "thinking_token_budget": 64,
                        "stop_token_ids": [11, 11]}"#,
                ),
                16,
            )
            .unwrap();
        assert_eq!((p.seed, p.top_k, p.top_p), (Some(7), 20, 0.9));
        assert_eq!(p.logit_bias, vec![(5, 2.0), (9, -1.5)]);
        assert_eq!((p.min_tokens, p.thinking_token_budget), (3, Some(64)));
        assert_eq!(p.stop_token_ids, vec![11]);
        // logprob_token_ids replace logprobs.
        let p = defaults
            .completion_params(&body(r#"{"logprobs": 5, "logprob_token_ids": [1, 2]}"#), 4)
            .unwrap();
        assert_eq!((p.logprobs, p.logprob_token_ids), (None, Some(vec![1, 2])));
        // Unknown fields and bad values are errors.
        assert!(defaults
            .completion_params(&body(r#"{"stop": ["x"]}"#), 4)
            .is_err());
        assert!(defaults
            .completion_params(&body(r#"{"logit_bias": {"x": 1}}"#), 4)
            .is_err());
        assert!(defaults
            .completion_params(&body(r#"{"top_k": 0.5}"#), 4)
            .is_err());
    }

    #[test]
    fn every_field_survives_the_json_round_trip() {
        let p = SamplingParams {
            presence_penalty: 0.1,
            frequency_penalty: -0.3,
            repetition_penalty: 1.05,
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.01,
            seed: Some(-17),
            stop_token_ids: vec![9, 3],
            max_tokens: None,
            min_tokens: 2,
            logprobs: Some(5),
            prompt_logprobs: Some(0),
            logprob_token_ids: Some(vec![4, 1]),
            logit_bias: vec![(7, -1.5), (2, 0.1 + 0.2)],
            allowed_token_ids: Some(vec![1, 2, 3]),
            bad_words: vec!["ü".to_owned(), "a b".to_owned()],
            thinking_token_budget: Some(64),
            repetition_detection: Some(RepetitionDetection::new(4, 2, 3).unwrap()),
            ..SamplingParams::default()
        };
        let mut p = p.finalize().unwrap();
        p.update_from_generation_config(&route_generation_config(), Some(248_046))
            .unwrap();
        p.bad_words_token_ids = vec![vec![11, 12], vec![13]];
        let json = p.to_json().unwrap();
        assert_eq!(SamplingParams::from_json(&json).unwrap(), p);
        let text = serde_json::to_string(&json).unwrap();
        let reread: Json = serde_json::from_str(&text).unwrap();
        assert_eq!(SamplingParams::from_json(&reread).unwrap(), p);
        let default = SamplingParams::default();
        assert_eq!(
            SamplingParams::from_json(&default.to_json().unwrap()).unwrap(),
            default
        );
        let mut missing = json.clone();
        missing.as_object_mut().unwrap().remove("top_k");
        assert!(SamplingParams::from_json(&missing).is_err());
        let infinite = SamplingParams {
            logit_bias: vec![(1, f64::INFINITY)],
            ..SamplingParams::default()
        };
        assert!(infinite.to_json().is_err());
    }

    #[test]
    fn post_init_normalizes_like_python() {
        let p = SamplingParams {
            temperature: 0.001,
            seed: Some(-1),
            stop_token_ids: vec![5, 3, 5],
            thinking_token_budget: Some(-1),
            ..SamplingParams::default()
        }
        .finalize()
        .unwrap();
        assert_eq!(p.temperature, MAX_TEMP);
        assert_eq!(p.seed, None);
        assert_eq!(p.stop_token_ids, vec![5, 3]);
        assert_eq!(p.thinking_token_budget, None);
        assert_eq!(
            p.all_stop_token_ids().iter().copied().collect::<Vec<_>>(),
            vec![3, 5]
        );
        // Greedy resets the filters.
        let p = SamplingParams {
            temperature: 0.0,
            top_k: 20,
            top_p: 0.5,
            min_p: 0.1,
            ..SamplingParams::default()
        }
        .finalize()
        .unwrap();
        assert!(p.is_greedy());
        assert_eq!((p.top_k, p.top_p, p.min_p), (0, 1.0, 0.0));
        for bad in [
            SamplingParams {
                top_p: 0.0,
                ..SamplingParams::default()
            },
            SamplingParams {
                temperature: 2.5,
                ..SamplingParams::default()
            },
            SamplingParams {
                top_k: -2,
                ..SamplingParams::default()
            },
            SamplingParams {
                min_tokens: 20,
                ..SamplingParams::default()
            },
            SamplingParams {
                thinking_token_budget: Some(-2),
                ..SamplingParams::default()
            },
            SamplingParams {
                repetition_penalty: 0.0,
                ..SamplingParams::default()
            },
        ] {
            assert!(bad.finalize().is_err());
        }
    }

    #[test]
    fn generation_config_adds_the_other_eos_as_stop_token() {
        let mut p = SamplingParams::default().finalize().unwrap();
        p.update_from_generation_config(&route_generation_config(), Some(248_046))
            .unwrap();
        assert_eq!(p.eos_token_id(), Some(248_046));
        assert_eq!(p.stop_token_ids, vec![248_044]);
        assert_eq!(
            p.all_stop_token_ids().iter().copied().collect::<Vec<_>>(),
            vec![248_044, 248_046]
        );
        let mut p = SamplingParams {
            ignore_eos: true,
            ..SamplingParams::default()
        }
        .finalize()
        .unwrap();
        p.update_from_generation_config(&route_generation_config(), Some(248_046))
            .unwrap();
        assert_eq!(p.eos_token_id(), None);
        assert!(p.stop_token_ids.is_empty());
        assert_eq!(p.all_stop_token_ids().len(), 2);
    }

    #[test]
    fn verify_rejects_out_of_vocab_ids() {
        let vocab = 100;
        let ok = SamplingParams {
            logprobs: Some(2),
            logprob_token_ids: Some(vec![1, 2]),
            logit_bias: vec![(3, 1.5)],
            allowed_token_ids: Some(vec![0, 99]),
            ..SamplingParams::default()
        };
        ok.verify(vocab).unwrap();
        for bad in [
            SamplingParams {
                logprobs: Some(21),
                ..SamplingParams::default()
            },
            SamplingParams {
                logprobs: Some(3),
                logprob_token_ids: Some(vec![1, 2]),
                ..SamplingParams::default()
            },
            SamplingParams {
                logit_bias: vec![(100, 1.0)],
                ..SamplingParams::default()
            },
            SamplingParams {
                stop_token_ids: vec![-1],
                ..SamplingParams::default()
            },
            SamplingParams {
                allowed_token_ids: Some(vec![]),
                ..SamplingParams::default()
            },
        ] {
            assert!(bad.verify(vocab).is_err());
        }
        assert_eq!(
            SamplingParams {
                logprob_token_ids: Some(vec![4, 5, 6]),
                ..SamplingParams::default()
            }
            .num_logprobs(),
            Some(3)
        );
    }

    #[test]
    fn bad_words_take_the_prefixed_form_only_if_it_is_a_new_word() {
        // " the" is one new token: both forms are kept.
        let mut p = SamplingParams {
            bad_words: vec!["the".to_owned(), "hello world".to_owned()],
            ..SamplingParams::default()
        }
        .finalize()
        .unwrap();
        let encode = |text: &str| -> Result<Vec<i64>> {
            Ok(match text {
                "the" => vec![1820],
                " the" => vec![279],
                "hello world" => vec![14990, 1879],
                // Same first token as without the space: dropped.
                " hello world" => vec![14990, 1879],
                other => panic!("{other:?}"),
            })
        };
        p.update_from_tokenizer(encode, 248_319).unwrap();
        assert_eq!(
            p.bad_words_token_ids(),
            &[vec![1820], vec![279], vec![14990, 1879]]
        );
        let mut p = SamplingParams {
            bad_words: vec!["x".to_owned()],
            ..SamplingParams::default()
        }
        .finalize()
        .unwrap();
        assert!(p
            .update_from_tokenizer(|_| Ok(vec![300_000]), 248_319)
            .is_err());
    }
}
