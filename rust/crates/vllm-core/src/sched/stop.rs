// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The engine's per-token stop check (`check_stop`,
//! `v1/core/sched/utils.py`). Stop strings need the detokenizer and are
//! checked by the frontend.

use crate::request::{RepetitionDetection, Request, RequestStatus, StopReason};

/// `_has_repeating_pattern`: whether the last `pattern_len` tokens repeat
/// `min_count` times at the tail.
fn has_repeating_pattern(token_ids: &[u32], pattern_len: usize, min_count: usize) -> bool {
    let n = token_ids.len();
    (1..=pattern_len).all(|k| {
        let target = token_ids[n - k];
        (1..min_count).all(|m| token_ids[n - (pattern_len * m + k)] == target)
    })
}

/// `check_sequence_repetition`.
pub fn check_sequence_repetition(token_ids: &[u32], params: &RepetitionDetection) -> bool {
    let min_pattern_size = params.min_pattern_size.max(1);
    let (max_pattern_size, min_count) = (params.max_pattern_size, params.min_count);
    if max_pattern_size == 0 || min_count < 2 || min_pattern_size > max_pattern_size {
        return false;
    }
    for pattern_len in min_pattern_size..=max_pattern_size {
        if pattern_len.saturating_mul(min_count) > token_ids.len() {
            return false;
        }
        if has_repeating_pattern(token_ids, pattern_len, min_count) {
            return true;
        }
    }
    false
}

/// `check_stop(request, max_model_len)` after a token was appended: the
/// status and stop reason it sets, or `None` to go on. The checks run in
/// the reference's order: eos and stop tokens, the length limits, then
/// `min_tokens`, which holds back only the repetition check (the sampler
/// keeps eos and stop tokens out before `min_tokens`).
pub fn check_stop(
    req: &Request,
    max_model_len: usize,
) -> Option<(RequestStatus, Option<StopReason>)> {
    let &last = req.output_token_ids().last()?;
    let params = &req.stop;
    if Some(last) == params.eos_token_id {
        return Some((RequestStatus::FinishedStopped, None));
    }
    if params.stop_token_ids.contains(&last) {
        return Some((
            RequestStatus::FinishedStopped,
            Some(StopReason::Token(last)),
        ));
    }
    if req.num_tokens() >= max_model_len || req.num_output_tokens() >= params.max_tokens {
        return Some((RequestStatus::FinishedLengthCapped, None));
    }
    if req.num_output_tokens() < params.min_tokens {
        return None;
    }
    match &params.repetition {
        Some(detection) if check_sequence_repetition(req.output_token_ids(), detection) => Some((
            RequestStatus::FinishedRepetition,
            Some(StopReason::RepetitionDetected),
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::StopParams;

    const EOS: u32 = 2;
    const STOP: u32 = 7;

    fn request(outputs: &[u32], max_tokens: usize) -> Request {
        let stop = StopParams {
            max_tokens,
            eos_token_id: Some(EOS),
            stop_token_ids: vec![STOP],
            min_tokens: 3,
            repetition: Some(RepetitionDetection {
                max_pattern_size: 2,
                min_pattern_size: 1,
                min_count: 3,
            }),
        };
        let mut req = Request::new("r", vec![100, 101, 102], stop, None, None, None);
        req.append_output_token_ids(outputs);
        req
    }

    #[test]
    fn stop_checks_run_in_the_reference_order() {
        let stopped = Some((RequestStatus::FinishedStopped, None));
        let length = Some((RequestStatus::FinishedLengthCapped, None));
        // eos and stop tokens stop before min_tokens and the length.
        assert_eq!(check_stop(&request(&[EOS], 1), 100), stopped);
        assert_eq!(
            check_stop(&request(&[STOP], 1), 100),
            Some((
                RequestStatus::FinishedStopped,
                Some(StopReason::Token(STOP))
            ))
        );
        // The length limits: max_tokens and the model's length.
        assert_eq!(check_stop(&request(&[5], 1), 100), length);
        assert_eq!(check_stop(&request(&[5], 16), 4), length);
        // min_tokens holds back the repetition check only.
        assert_eq!(check_stop(&request(&[5, 5], 16), 100), None);
        assert_eq!(
            check_stop(&request(&[5, 5, 5], 16), 100),
            Some((
                RequestStatus::FinishedRepetition,
                Some(StopReason::RepetitionDetected)
            ))
        );
        assert_eq!(check_stop(&request(&[5, 6, 5], 16), 100), None);
    }

    #[test]
    fn repetition_needs_min_count_copies_of_a_pattern() {
        let params = |max, min, count| RepetitionDetection {
            max_pattern_size: max,
            min_pattern_size: min,
            min_count: count,
        };
        assert!(check_sequence_repetition(
            &[1, 2, 1, 2, 1, 2],
            &params(3, 1, 3)
        ));
        assert!(!check_sequence_repetition(
            &[1, 2, 1, 2, 1, 3],
            &params(3, 1, 3)
        ));
        // min_pattern_size 0 is 1.
        assert!(check_sequence_repetition(&[4, 4, 4], &params(2, 0, 3)));
        // Off: no pattern size, fewer than two copies, or min above max.
        assert!(!check_sequence_repetition(&[4, 4, 4], &params(0, 0, 3)));
        assert!(!check_sequence_repetition(&[4, 4, 4], &params(2, 1, 1)));
        assert!(!check_sequence_repetition(&[4, 4, 4], &params(1, 2, 3)));
        // A pattern longer than the tail allows ends the search.
        assert!(!check_sequence_repetition(&[1, 2, 1, 2], &params(2, 2, 3)));
    }
}
