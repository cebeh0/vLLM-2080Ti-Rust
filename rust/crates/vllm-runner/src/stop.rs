// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The stop tokens of a request without stop strings: the tokenizer's eos
//! (`tokenizer_config.json` `eos_token`, its id from `added_tokens_decoder`),
//! which the input processor sets as the request's eos, and the other eos
//! ids of `generation_config.json`, which `update_from_generation_config`
//! adds as stop token ids. A request with `ignore_eos` stops at neither.
//!
//! [`check_stop`] is the engine's per-token stop check
//! (`v1/core/sched/utils.py`); stop strings need the detokenizer and are
//! checked outside the engine core.

use std::path::Path;

use serde_json::Value as Json;
use vllm_model::sampler::params::RepetitionDetection;
use vllm_model::sampler::SamplingParams;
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

/// Why `check_stop` finished a request (`RequestStatus` and
/// `stop_reason`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Finished {
    /// `FINISHED_STOPPED` at the request's eos (no stop reason).
    Eos,
    /// `FINISHED_STOPPED` at one of its stop token ids (the stop reason).
    StopToken(i64),
    /// `FINISHED_LENGTH_CAPPED`.
    Length,
    /// `FINISHED_REPETITION`, stop reason `"repetition_detected"`.
    Repetition,
}

/// `_has_repeating_pattern`: whether the last `pattern_len` tokens repeat
/// `min_count` times at the tail.
fn has_repeating_pattern(token_ids: &[i64], pattern_len: usize, min_count: usize) -> bool {
    let n = token_ids.len();
    (1..=pattern_len).all(|k| {
        let target = token_ids[n - k];
        (1..min_count).all(|m| token_ids[n - (pattern_len * m + k)] == target)
    })
}

/// `check_sequence_repetition`.
pub fn check_sequence_repetition(token_ids: &[i64], params: &RepetitionDetection) -> bool {
    let min_pattern_size = params.min_pattern_size.max(1);
    let (max_pattern_size, min_count) = (params.max_pattern_size, params.min_count);
    if max_pattern_size <= 0 || min_count < 2 || min_pattern_size > max_pattern_size {
        return false;
    }
    let (Ok(lo), Ok(hi), Ok(count)) = (
        usize::try_from(min_pattern_size),
        usize::try_from(max_pattern_size),
        usize::try_from(min_count),
    ) else {
        return false;
    };
    for pattern_len in lo..=hi {
        if pattern_len.saturating_mul(count) > token_ids.len() {
            return false;
        }
        if has_repeating_pattern(token_ids, pattern_len, count) {
            return true;
        }
    }
    false
}

/// `check_stop(request, max_model_len)` after a token was appended:
/// `output_token_ids` holds the request's outputs including that token,
/// `num_tokens` its prompt plus outputs, `max_tokens` the request's limit
/// (the input processor sets `max_model_len - prompt_len` when the request
/// left it unset). The checks run in the reference's order, with
/// `min_tokens` holding back only the repetition check.
pub fn check_stop(
    params: &SamplingParams,
    output_token_ids: &[i64],
    num_tokens: usize,
    max_tokens: i64,
    max_model_len: usize,
) -> Option<Finished> {
    let &last = output_token_ids.last()?;
    if Some(last) == params.eos_token_id() {
        return Some(Finished::Eos);
    }
    if params.stop_token_ids.contains(&last) {
        return Some(Finished::StopToken(last));
    }
    let num_output_tokens = i64::try_from(output_token_ids.len()).unwrap_or(i64::MAX);
    if num_tokens >= max_model_len || num_output_tokens >= max_tokens {
        return Some(Finished::Length);
    }
    if num_output_tokens < params.min_tokens {
        return None;
    }
    match &params.repetition_detection {
        Some(detection) if check_sequence_repetition(output_token_ids, detection) => {
            Some(Finished::Repetition)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(json: &str) -> SamplingParams {
        let mut p = SamplingParams::default();
        p.min_tokens = 2;
        p.repetition_detection = Some(RepetitionDetection::new(2, 1, 3).unwrap());
        let mut p = p.finalize().unwrap();
        p.update_from_generation_config(&serde_json::from_str(json).unwrap(), Some(248_046))
            .unwrap();
        p
    }

    #[test]
    fn stop_checks_run_in_the_reference_order() {
        let p = params(r#"{"eos_token_id": [248046, 248044]}"#);
        // eos and stop tokens stop before min_tokens.
        assert_eq!(check_stop(&p, &[248_046], 10, 16, 100), Some(Finished::Eos));
        assert_eq!(
            check_stop(&p, &[248_044], 10, 16, 100),
            Some(Finished::StopToken(248_044))
        );
        // So do the length limits.
        assert_eq!(check_stop(&p, &[5], 100, 16, 100), Some(Finished::Length));
        assert_eq!(check_stop(&p, &[5], 10, 1, 100), Some(Finished::Length));
        // min_tokens holds back the repetition check only.
        assert_eq!(check_stop(&p, &[7], 10, 16, 100), None);
        assert_eq!(
            check_stop(&p, &[7, 7, 7], 12, 16, 100),
            Some(Finished::Repetition)
        );
        assert_eq!(
            check_stop(&p, &[1, 2, 1, 2, 1, 2], 15, 16, 100),
            Some(Finished::Repetition)
        );
        assert_eq!(check_stop(&p, &[1, 2, 1, 2, 3], 15, 16, 100), None);
        assert_eq!(check_stop(&p, &[], 10, 16, 100), None);
    }

    #[test]
    fn ignore_eos_keeps_only_the_explicit_stop_tokens() {
        let mut p = SamplingParams::default();
        p.ignore_eos = true;
        p.stop_token_ids = vec![9];
        let mut p = p.finalize().unwrap();
        p.update_from_generation_config(
            &serde_json::from_str(r#"{"eos_token_id": [248046, 248044]}"#).unwrap(),
            Some(248_046),
        )
        .unwrap();
        assert_eq!(check_stop(&p, &[248_046], 10, 16, 100), None);
        assert_eq!(check_stop(&p, &[248_044], 10, 16, 100), None);
        assert_eq!(
            check_stop(&p, &[9], 10, 16, 100),
            Some(Finished::StopToken(9))
        );
    }

    #[test]
    fn repetition_patterns_follow_the_reference() {
        let rd = |max, min, count| RepetitionDetection::new(max, min, count).unwrap();
        // Pattern [3, 4] three times at the tail.
        assert!(check_sequence_repetition(
            &[9, 3, 4, 3, 4, 3, 4],
            &rd(3, 2, 3)
        ));
        // Two repetitions are not enough for min_count 3.
        assert!(!check_sequence_repetition(
            &[9, 9, 3, 4, 3, 4],
            &rd(3, 2, 3)
        ));
        // Pattern lengths are tried upwards until one would not fit.
        assert!(check_sequence_repetition(&[1, 2, 3, 1, 2, 3], &rd(4, 2, 2)));
        assert!(!check_sequence_repetition(
            &[1, 2, 3, 1, 2, 3],
            &rd(4, 4, 2)
        ));
    }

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
