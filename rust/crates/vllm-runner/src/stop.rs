// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The stop tokens of a request without stop strings: the tokenizer's eos,
//! which the input processor sets as the request's eos, and the other eos
//! ids of `generation_config.json`, which `update_from_generation_config`
//! adds as stop token ids. A request with `ignore_eos` stops at neither.
//!
//! [`stop_params`] gives the engine core's per-token stop check
//! ([`vllm_core::sched::check_stop`], `v1/core/sched/utils.py`) what it reads of a
//! request's sampling parameters; stop strings need the detokenizer and
//! are checked outside the engine core.

use vllm_core::{RepetitionDetection, StopParams};
use vllm_model::sampler::SamplingParams;
use vllm_sys::{Error, Result};

/// What the engine core's stop check ([`vllm_core::sched::check_stop`]) reads of
/// a request's finalized sampling parameters: the eos the input processor
/// set (none with `ignore_eos`), the stop token ids, `max_tokens` (the
/// input processor's `max_model_len - prompt_len` when the request left it
/// unset), `min_tokens` and the repetition detection.
pub fn stop_params(
    params: &SamplingParams,
    prompt_len: usize,
    max_model_len: usize,
) -> Result<StopParams> {
    let token = |id: i64| {
        u32::try_from(id).map_err(|_| Error::new(format!("stop token id {id} is not a token")))
    };
    let count = |name: &str, n: i64| {
        usize::try_from(n).map_err(|_| Error::new(format!("{name} = {n} is negative")))
    };
    let max_tokens = match params.max_tokens {
        Some(n) => count("max_tokens", n)?,
        None => max_model_len.checked_sub(prompt_len).ok_or_else(|| {
            Error::new(format!(
                "a prompt of {prompt_len} tokens is longer than max_model_len {max_model_len}"
            ))
        })?,
    };
    let repetition = match &params.repetition_detection {
        None => None,
        Some(r) => Some(RepetitionDetection {
            max_pattern_size: count("max_pattern_size", r.max_pattern_size)?,
            min_pattern_size: count("min_pattern_size", r.min_pattern_size)?,
            // Any number goes with a detection that is off; below 2 it is.
            min_count: usize::try_from(r.min_count).unwrap_or(0),
        }),
    };
    Ok(StopParams {
        max_tokens,
        eos_token_id: params.eos_token_id().map(token).transpose()?,
        stop_token_ids: params
            .stop_token_ids
            .iter()
            .map(|&id| token(id))
            .collect::<Result<_>>()?,
        min_tokens: count("min_tokens", params.min_tokens)?,
        repetition,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    use vllm_core::sched::check_stop;
    use vllm_core::{Request, RequestStatus, StopReason};
    use vllm_model::sampler::params::RepetitionDetection as Detection;

    fn params(json: &str) -> SamplingParams {
        let mut p = SamplingParams::default();
        p.min_tokens = 2;
        p.repetition_detection = Some(Detection::new(2, 1, 3).unwrap());
        let mut p = p.finalize().unwrap();
        p.update_from_generation_config(&serde_json::from_str(json).unwrap(), Some(248_046))
            .unwrap();
        p
    }

    /// The engine core's verdict after `outputs` on a prompt of
    /// `prompt_len` tokens, with `max_tokens` 16 and `max_model_len` 100.
    fn verdict(
        p: &SamplingParams,
        prompt_len: usize,
        outputs: &[u32],
    ) -> Option<(RequestStatus, Option<StopReason>)> {
        let mut p = p.clone();
        p.max_tokens = Some(16);
        let stop = stop_params(&p, prompt_len, 100).unwrap();
        let mut req = Request::new("r", vec![1; prompt_len], stop, None, None, None);
        req.append_output_token_ids(outputs);
        check_stop(&req, 100)
    }

    #[test]
    fn a_detection_that_is_off_takes_any_count() {
        let mut p = params("{}");
        p.repetition_detection = Some(Detection::new(0, 0, -1).unwrap());
        assert_eq!(verdict(&p, 9, &[7; 12]), None);
    }

    #[test]
    fn stop_checks_run_in_the_reference_order() {
        let p = params(r#"{"eos_token_id": [248046, 248044]}"#);
        let stopped = Some((RequestStatus::FinishedStopped, None));
        let length = Some((RequestStatus::FinishedLengthCapped, None));
        let repetition = Some((
            RequestStatus::FinishedRepetition,
            Some(StopReason::RepetitionDetected),
        ));
        // eos and stop tokens stop before min_tokens.
        assert_eq!(verdict(&p, 9, &[248_046]), stopped);
        assert_eq!(
            verdict(&p, 9, &[248_044]),
            Some((
                RequestStatus::FinishedStopped,
                Some(StopReason::Token(248_044))
            ))
        );
        // So do the length limits.
        assert_eq!(verdict(&p, 99, &[5]), length);
        assert_eq!(verdict(&p, 9, &[5; 16]), length);
        // min_tokens holds back the repetition check only.
        assert_eq!(verdict(&p, 9, &[7]), None);
        assert_eq!(verdict(&p, 9, &[7, 7, 7]), repetition);
        assert_eq!(verdict(&p, 9, &[1, 2, 1, 2, 1, 2]), repetition);
        assert_eq!(verdict(&p, 9, &[1, 2, 1, 2, 3]), None);
        assert_eq!(verdict(&p, 9, &[]), None);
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
        assert_eq!(verdict(&p, 9, &[248_046]), None);
        assert_eq!(verdict(&p, 9, &[248_044]), None);
        assert_eq!(
            verdict(&p, 9, &[9]),
            Some((RequestStatus::FinishedStopped, Some(StopReason::Token(9))))
        );
    }

    #[test]
    fn unset_max_tokens_fill_the_model_length() {
        let mut p = SamplingParams::default();
        p.max_tokens = None;
        assert_eq!(
            stop_params(&p, 100, 1_048_576).unwrap().max_tokens,
            1_048_476
        );
        assert_eq!(
            stop_params(&SamplingParams::default(), 100, 1_048_576)
                .unwrap()
                .max_tokens,
            16
        );
        assert!(stop_params(&p, 101, 100).is_err());
        let mut negative = SamplingParams::default();
        negative.stop_token_ids = vec![-3];
        assert!(stop_params(&negative, 1, 100).is_err());
    }
}
