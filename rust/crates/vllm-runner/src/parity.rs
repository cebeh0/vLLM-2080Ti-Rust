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

use std::path::Path;

use serde_json::{json, Value as Json};
use vllm_sys::{Error, Result};

/// One prompt of the set: what the reference client sent.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParityRequest {
    pub id: String,
    pub kind: String,
    pub prompt_token_ids: Vec<i64>,
    pub max_tokens: usize,
    pub ignore_eos: bool,
}

/// Why generation stopped, as the completions API reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was sampled.
    Stop,
    /// `max_tokens` (or the model length) was reached.
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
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
    Ok(ParityRequest {
        id: text("id")?,
        kind: text("kind")?,
        prompt_token_ids,
        max_tokens,
        ignore_eos,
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
        json!({
            "id": r.id,
            "kind": r.kind,
            "prompt_token_ids": r.prompt_token_ids,
            "max_tokens": r.max_tokens,
            "ignore_eos": r.ignore_eos,
            "output_token_ids": self.output_token_ids,
            "finish_reason": self.finish_reason.as_str(),
            "top_logprobs": top,
            "wall_s": (self.wall_s * 1000.0).round() / 1000.0,
        })
        .to_string()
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
        };
        let result = ParityResult {
            request: request.clone(),
            output_token_ids: vec![760, 1156],
            finish_reason: FinishReason::Length,
            top_logprobs: vec![vec![(760, -0.012_5), (1156, -4.5)], vec![(1156, 0.0)]],
            wall_s: 1.234_56,
        };
        let line = result.to_json_line();
        assert!(line.starts_with(r#"{"id":"short-sky-blue","kind":"short","prompt_token_ids""#));
        assert!(line.contains(r#""finish_reason":"length","top_logprobs":[[[760,-0.0125],[1156,-4.5]],[[1156,0.0]]],"wall_s":1.235}"#));
        let record: Json = serde_json::from_str(&line).unwrap();
        assert_eq!(parse_request(&record, 1).unwrap(), request);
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
    }
}
