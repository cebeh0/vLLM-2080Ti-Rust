// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The result format of the parity set (`rust/parity/reference.py`): one
//! JSON object per line with `id`, `kind`, `prompt_token_ids`, `max_tokens`,
//! `ignore_eos`, `output_token_ids`, `finish_reason`, `top_logprobs` (per
//! output position the `[token_id, logprob]` pairs in server order) and
//! `wall_s`. The port reads the requests from a reference result file and
//! writes its own results in the same format, so `compare.py` checks both
//! against each other.
//!
//! The sampling set (`rust/parity/sampling.py`) adds `sampling`, the
//! sampling fields of the request body, and `check`, how the port is
//! compared ([`Check`]). Without them a record is a greedy request of the
//! Phase-2 set: `reference.py` sent temperature 0 and 20 logprobs. The port
//! adds, when asked to record, per output position the token its sampler
//! drew (`own_token_ids`), its path (`fused`) and the sha256 of the logits
//! it drew from (`processed_sha256`).

use std::path::Path;

use serde_json::{json, Value as Json};
use vllm_sys::{Error, Result};

use crate::runner::StepRecord;

/// How the port's answer to a request is compared with the reference's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Check {
    /// The port samples on its own and must give the same tokens: greedy
    /// requests and requests with a seed.
    Exact,
    /// Requests without a seed: the port commits the reference's tokens
    /// (teacher forcing), so its logprobs and processed logits must match
    /// the reference's position by position.
    Forced,
    /// Requests without a seed in bulk: the port samples on its own; only
    /// the distribution of the tokens over the requests is compared.
    Distribution,
}

impl Check {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Forced => "forced",
            Self::Distribution => "distribution",
        }
    }

    fn parse(text: &str) -> Option<Self> {
        [Self::Exact, Self::Forced, Self::Distribution]
            .into_iter()
            .find(|c| c.as_str() == text)
    }
}

/// One prompt of the set: what the reference client sent.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityRequest {
    pub id: String,
    pub kind: String,
    pub prompt_token_ids: Vec<i64>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
    /// The sampling fields of the request body; `None` for the greedy
    /// Phase-2 set.
    pub sampling: Option<Json>,
    pub check: Check,
    /// The reference's output tokens (for [`Check::Forced`]).
    pub reference_output: Vec<i64>,
}

impl ParityRequest {
    /// The sampling fields the reference client sent: the recorded ones,
    /// or for a Phase-2 record those of `reference.py`.
    pub fn sampling_body(&self) -> Json {
        match &self.sampling {
            Some(body) => body.clone(),
            None => json!({
                "max_tokens": self.max_tokens,
                "ignore_eos": self.ignore_eos,
                "temperature": 0.0,
                "logprobs": 20,
            }),
        }
    }
}

/// Why generation stopped, as the completions API reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was sampled.
    Stop,
    /// `max_tokens` (or the model length) was reached.
    Length,
    /// `repetition_detection` found a repeated pattern.
    Repetition,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Repetition => "repetition",
        }
    }
}

/// The port's answer to one prompt.
#[derive(Debug, Clone, PartialEq)]
pub struct ParityResult {
    pub request: ParityRequest,
    pub output_token_ids: Vec<i64>,
    pub finish_reason: FinishReason,
    /// Per output position, the top logprobs `(token_id, logprob)`.
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
    pub wall_s: f64,
    /// Per output position when recorded, else empty.
    pub steps: Vec<StepRecord>,
}

fn field<'a>(record: &'a Json, key: &str, line: usize) -> Result<&'a Json> {
    record
        .get(key)
        .ok_or_else(|| Error::new(format!("line {line}: no {key}")))
}

fn parse_request(record: &Json, line: usize) -> Result<ParityRequest> {
    let text = |key: &str| -> Result<String> {
        field(record, key, line)?
            .as_str()
            .map(str::to_owned)
            .ok_or_else(|| Error::new(format!("line {line}: {key} is not a string")))
    };
    let prompt_token_ids = field(record, "prompt_token_ids", line)?
        .as_array()
        .ok_or_else(|| Error::new(format!("line {line}: prompt_token_ids is not a list")))?
        .iter()
        .map(|t| {
            t.as_i64()
                .ok_or_else(|| Error::new(format!("line {line}: token id {t} is not an integer")))
        })
        .collect::<Result<Vec<_>>>()?;
    let max_tokens = field(record, "max_tokens", line)?
        .as_u64()
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| Error::new(format!("line {line}: max_tokens is not a count")))?;
    let ignore_eos = field(record, "ignore_eos", line)?
        .as_bool()
        .ok_or_else(|| Error::new(format!("line {line}: ignore_eos is not a bool")))?;
    if prompt_token_ids.is_empty() || max_tokens == 0 {
        return Err(Error::new(format!(
            "line {line}: empty prompt or max_tokens 0"
        )));
    }
    let sampling = record.get("sampling").cloned();
    if let Some(body) = &sampling {
        let max_ok = body
            .get("max_tokens")
            .map_or(true, |m| m.as_u64() == Some(max_tokens as u64));
        let eos_ok = body
            .get("ignore_eos")
            .map_or(!ignore_eos, |e| e.as_bool() == Some(ignore_eos));
        if !body.is_object() || !max_ok || !eos_ok {
            return Err(Error::new(format!(
                "line {line}: sampling {body} disagrees with max_tokens {max_tokens} or \
                 ignore_eos {ignore_eos}"
            )));
        }
    }
    let check = match record.get("check") {
        None => Check::Exact,
        Some(c) => c
            .as_str()
            .and_then(Check::parse)
            .ok_or_else(|| Error::new(format!("line {line}: check {c}")))?,
    };
    let reference_output = match record.get("output_token_ids") {
        None => Vec::new(),
        Some(ids) => ids
            .as_array()
            .ok_or_else(|| Error::new(format!("line {line}: output_token_ids is not a list")))?
            .iter()
            .map(|t| {
                t.as_i64().ok_or_else(|| {
                    Error::new(format!("line {line}: output token {t} is not an integer"))
                })
            })
            .collect::<Result<Vec<_>>>()?,
    };
    if check == Check::Forced && reference_output.is_empty() {
        return Err(Error::new(format!(
            "line {line}: a forced request without output_token_ids"
        )));
    }
    Ok(ParityRequest {
        id: text("id")?,
        kind: text("kind")?,
        prompt_token_ids,
        max_tokens,
        ignore_eos,
        sampling,
        check,
        reference_output,
    })
}

/// The requests of a result file (the reference's or the port's), in file
/// order.
pub fn read_requests(path: &Path) -> Result<Vec<ParityRequest>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
    text.lines()
        .enumerate()
        .filter(|(_, l)| !l.trim().is_empty())
        .map(|(i, l)| {
            let record: Json = serde_json::from_str(l)
                .map_err(|e| Error::new(format!("{} line {}: {e}", path.display(), i + 1)))?;
            parse_request(&record, i + 1)
        })
        .collect()
}

impl ParityResult {
    /// The result as one line of the parity format, keys in the order
    /// `reference.py` writes them.
    pub fn to_json_line(&self) -> String {
        let r = &self.request;
        let top: Vec<Json> = self
            .top_logprobs
            .iter()
            .map(|pos| Json::Array(pos.iter().map(|&(t, lp)| json!([t, lp])).collect()))
            .collect();
        let mut line = json!({
            "id": r.id,
            "kind": r.kind,
            "prompt_token_ids": r.prompt_token_ids,
            "max_tokens": r.max_tokens,
            "ignore_eos": r.ignore_eos,
            "output_token_ids": self.output_token_ids,
            "finish_reason": self.finish_reason.as_str(),
            "top_logprobs": top,
            "wall_s": (self.wall_s * 1000.0).round() / 1000.0,
        });
        if let Some(body) = &r.sampling {
            line["sampling"] = body.clone();
            line["check"] = json!(r.check.as_str());
        }
        if !self.steps.is_empty() {
            let own: Vec<Option<i64>> = self.steps.iter().map(|s| s.own_token).collect();
            let fused: Vec<bool> = self.steps.iter().map(|s| s.fused).collect();
            let sha: Vec<&str> = self
                .steps
                .iter()
                .map(|s| s.processed_sha256.as_str())
                .collect();
            line["own_token_ids"] = json!(own);
            line["fused"] = json!(fused);
            line["processed_sha256"] = json!(sha);
        }
        line.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_round_trip_through_the_request_reader() {
        let request = ParityRequest {
            id: "short-sky-blue".to_owned(),
            kind: "short".to_owned(),
            prompt_token_ids: vec![248_045, 8678, 198],
            max_tokens: 4,
            ignore_eos: false,
            sampling: None,
            check: Check::Exact,
            reference_output: Vec::new(),
        };
        let result = ParityResult {
            request: request.clone(),
            output_token_ids: vec![760, 1156],
            finish_reason: FinishReason::Length,
            top_logprobs: vec![vec![(760, -0.012_5), (1156, -4.5)], vec![(1156, 0.0)]],
            wall_s: 1.234_56,
            steps: Vec::new(),
        };
        let line = result.to_json_line();
        assert!(line.starts_with(r#"{"id":"short-sky-blue","kind":"short","prompt_token_ids""#));
        assert!(line.contains(r#""finish_reason":"length","top_logprobs":[[[760,-0.0125],[1156,-4.5]],[[1156,0.0]]],"wall_s":1.235}"#));
        let record: Json = serde_json::from_str(&line).unwrap();
        let read = parse_request(&record, 1).unwrap();
        assert_eq!(read.reference_output, vec![760, 1156]);
        assert_eq!(
            read,
            ParityRequest {
                reference_output: vec![760, 1156],
                ..request.clone()
            }
        );
        assert_eq!(
            request.sampling_body(),
            json!({"max_tokens": 4, "ignore_eos": false, "temperature": 0.0, "logprobs": 20})
        );
        // A sampled, forced record keeps its fields and steps.
        let sampled = ParityRequest {
            sampling: Some(json!({"max_tokens": 4, "temperature": 0.7, "logprobs": 20})),
            check: Check::Forced,
            reference_output: vec![760, 1156],
            ..request
        };
        let result = ParityResult {
            request: sampled.clone(),
            steps: vec![
                StepRecord {
                    own_token: Some(9),
                    fused: true,
                    processed_sha256: "ab".to_owned(),
                },
                StepRecord {
                    own_token: Some(1156),
                    fused: true,
                    processed_sha256: "cd".to_owned(),
                },
            ],
            ..result
        };
        let line = result.to_json_line();
        assert!(line.contains(r#""check":"forced","own_token_ids":[9,1156],"fused":[true,true],"processed_sha256":["ab","cd"]}"#));
        let record: Json = serde_json::from_str(&line).unwrap();
        assert_eq!(parse_request(&record, 1).unwrap(), sampled);
    }

    #[test]
    fn malformed_requests_are_rejected() {
        let record: Json = serde_json::from_str(
            r#"{"id":"x","kind":"raw","prompt_token_ids":[],"max_tokens":4,"ignore_eos":true}"#,
        )
        .unwrap();
        assert!(parse_request(&record, 1).is_err());
        let record: Json = serde_json::from_str(
            r#"{"id":"x","kind":"raw","prompt_token_ids":[1],"max_tokens":-1,"ignore_eos":true}"#,
        )
        .unwrap();
        assert!(parse_request(&record, 1).is_err());
        // Sampling fields that contradict the record, a forced request
        // without reference tokens, an unknown check.
        for bad in [
            r#"{"id":"x","kind":"raw","prompt_token_ids":[1],"max_tokens":4,"ignore_eos":true,
               "sampling":{"max_tokens":5,"ignore_eos":true}}"#,
            r#"{"id":"x","kind":"raw","prompt_token_ids":[1],"max_tokens":4,"ignore_eos":true,
               "sampling":{"max_tokens":4}}"#,
            r#"{"id":"x","kind":"raw","prompt_token_ids":[1],"max_tokens":4,"ignore_eos":false,
               "sampling":{"max_tokens":4},"check":"forced"}"#,
            r#"{"id":"x","kind":"raw","prompt_token_ids":[1],"max_tokens":4,"ignore_eos":false,
               "sampling":{"max_tokens":4},"check":"fuzzy","output_token_ids":[3]}"#,
        ] {
            let record: Json = serde_json::from_str(bad).unwrap();
            assert!(parse_request(&record, 1).is_err(), "{bad}");
        }
    }
}
