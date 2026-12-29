// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The probabilities that a route gives the tokens of recorded texts (Phase 9,
//! building block 2): the sharpest of the three tests that take the place of
//! the bitwise comparison for new GPU kernels.
//!
//! A text is a prompt and what follows it. The engine reads it in one of two
//! [`Shape`]s, and either way every token behind the prompt gets the logprob
//! that the model gave it:
//! - in the steps of a decode, with the text's own tokens as forced output
//!   and, on a route with a draft model, as drafts
//!   ([`Runner::draft_forced_outputs`]): every step then reads as many tokens
//!   as a step can;
//! - as one prompt with prompt logprobs, in the chunks of a prefill.
//!
//! `rust/parity/quality.py` compares two such runs.
//!
//! [`Runner::draft_forced_outputs`]: crate::runner::Runner::draft_forced_outputs

use std::path::Path;

use serde_json::{json, Value as Json};
use vllm_sys::{Error, Result};

use crate::engine::{EngineRequest, RequestOutput};
use crate::request::RouteSampling;

/// How the engine reads the scored tokens of a text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// As output, in the steps of a decode.
    Steps,
    /// As part of the prompt.
    Prompt,
}

impl Shape {
    pub fn named(name: &str) -> Result<Self> {
        match name {
            "steps" => Ok(Self::Steps),
            "prompt" => Ok(Self::Prompt),
            other => Err(Error::new(format!("shape {other:?}, not steps or prompt"))),
        }
    }
}

/// A text to score.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScoreText {
    pub id: String,
    pub kind: String,
    pub prompt_token_ids: Vec<i64>,
    /// The tokens that are scored.
    pub output_token_ids: Vec<i64>,
}

/// What the model gave the scored tokens of a text.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Score {
    /// Per scored token its logprob.
    pub logprobs: Vec<f64>,
    /// Per scored token the likeliest one of its place, with its logprob.
    pub top: Vec<(i64, f64)>,
}

fn token_ids(record: &Json, key: &str) -> Result<Vec<i64>> {
    record[key]
        .as_array()
        .and_then(|ids| ids.iter().map(Json::as_i64).collect::<Option<Vec<_>>>())
        .filter(|ids| !ids.is_empty())
        .ok_or_else(|| Error::new(format!("{key} is not a list of token ids")))
}

impl ScoreText {
    /// The texts of a file with one JSON object per line.
    pub fn read_all(path: &Path) -> Result<Vec<Self>> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let lines = text.lines().enumerate();
        lines
            .map(|(i, line)| {
                serde_json::from_str(line)
                    .map_err(|e| Error::new(e.to_string()))
                    .and_then(|record| Self::from_json(&record))
                    .map_err(|e| Error::new(format!("{} line {}: {e}", path.display(), i + 1)))
            })
            .collect()
    }

    fn from_json(record: &Json) -> Result<Self> {
        let text = |key: &str| {
            let value = record[key].as_str();
            value
                .map(str::to_owned)
                .ok_or_else(|| Error::new(format!("no {key}")))
        };
        Ok(Self {
            id: text("id")?,
            kind: text("kind")?,
            prompt_token_ids: token_ids(record, "prompt_token_ids")?,
            output_token_ids: token_ids(record, "output_token_ids")?,
        })
    }

    /// The request that scores the text. It neither reads what an earlier
    /// text left in the prefix cache nor stops at an end token.
    pub fn request(
        &self,
        shape: Shape,
        sampling: &RouteSampling,
        max_model_len: usize,
    ) -> Result<EngineRequest> {
        let mut prompt = self.prompt_token_ids.clone();
        let mut body = json!({"temperature": 0, "ignore_eos": true});
        match shape {
            Shape::Steps => {
                body["logprobs"] = 1.into();
                body["max_tokens"] = self.output_token_ids.len().into();
            }
            Shape::Prompt => {
                prompt.extend(&self.output_token_ids);
                body["prompt_logprobs"] = 1.into();
                body["max_tokens"] = 1.into();
            }
        }
        let params = sampling.params(&body, prompt.len())?;
        let salt = Some(self.id.clone());
        let mut request = EngineRequest::new(&self.id, prompt, params, max_model_len, salt)?;
        if shape == Shape::Steps {
            request.forced_output = Some(self.output_token_ids.clone());
        }
        Ok(request)
    }

    /// The score in the outputs of the text's request.
    pub fn score(&self, shape: Shape, outputs: &[RequestOutput]) -> Result<Score> {
        let mut score = Score::default();
        let mut tokens = Vec::with_capacity(self.output_token_ids.len());
        let mut push = |row: &[(i64, f64)]| {
            // The token itself, then the likeliest, which is not repeated.
            let (Some(&(token, logprob)), Some(&top)) = (row.first(), row.last()) else {
                return Err(Error::new(format!(
                    "{}: a token without a logprob",
                    self.id
                )));
            };
            tokens.push(token);
            score.logprobs.push(logprob);
            score.top.push(top);
            Ok(())
        };
        match shape {
            Shape::Steps => {
                for row in outputs.iter().flat_map(|o| &o.logprobs) {
                    push(row)?;
                }
            }
            Shape::Prompt => {
                let found = outputs.iter().find_map(|o| o.prompt_logprobs.as_ref());
                let found = found
                    .ok_or_else(|| Error::new(format!("{}: no logprobs of the prompt", self.id)))?;
                // The rows begin with the prompt's second token.
                let ids = found.token_ids.chunks(found.width.max(1));
                let rows = ids.zip(found.logprobs.chunks(found.width.max(1)));
                for (ids, logprobs) in rows.skip(self.prompt_token_ids.len() - 1) {
                    let row = ids.iter().zip(logprobs).take(2);
                    let row: Vec<_> = row.map(|(&t, &lp)| (t, f64::from(lp))).collect();
                    push(&row)?;
                }
            }
        }
        if tokens != self.output_token_ids {
            return Err(Error::new(format!(
                "{}: the engine read {} other tokens than the text's {}",
                self.id,
                tokens.len(),
                self.output_token_ids.len()
            )));
        }
        Ok(score)
    }

    /// The score as one line of the tool's output.
    pub fn to_json_line(&self, score: &Score) -> String {
        let (top, top_logprobs): (Vec<i64>, Vec<f64>) = score.top.iter().copied().unzip();
        json!({
            "id": self.id,
            "kind": self.kind,
            "prompt_tokens": self.prompt_token_ids.len(),
            "token_ids": self.output_token_ids,
            "logprobs": score.logprobs,
            "top": top,
            "top_logprobs": top_logprobs,
        })
        .to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runner::PromptLogprobs;

    fn text() -> ScoreText {
        let line = r#"{"id": "a", "kind": "code", "prompt_token_ids": [5, 6, 7],
            "output_token_ids": [8, 9]}"#;
        ScoreText::from_json(&serde_json::from_str(line).unwrap()).unwrap()
    }

    #[test]
    fn a_text_has_a_prompt_and_tokens_to_score() {
        assert_eq!(text().prompt_token_ids, [5, 6, 7]);
        assert_eq!(text().output_token_ids, [8, 9]);
        let empty =
            json!({"id": "a", "kind": "b", "prompt_token_ids": [], "output_token_ids": [1]});
        assert!(ScoreText::from_json(&empty).is_err());
        assert!(Shape::named("steps").is_ok() && Shape::named("step").is_err());
    }

    #[test]
    fn both_shapes_give_the_same_places() {
        // 8 is the likeliest of its place, 9 is not.
        let steps = [
            RequestOutput {
                logprobs: vec![vec![(8, -0.25)]],
                ..RequestOutput::default()
            },
            RequestOutput {
                logprobs: vec![vec![(9, -3.0), (4, -0.5)]],
                ..RequestOutput::default()
            },
        ];
        let prompt = [RequestOutput {
            prompt_logprobs: Some(PromptLogprobs {
                width: 2,
                token_ids: vec![6, 1, 7, 7, 8, 8, 9, 4],
                logprobs: vec![-9.0, -1.0, -0.1, -0.1, -0.25, -0.25, -3.0, -0.5],
                ranks: vec![3, 1, 1, 2],
            }),
            ..RequestOutput::default()
        }];
        let expected = Score {
            logprobs: vec![-0.25, -3.0],
            top: vec![(8, -0.25), (4, -0.5)],
        };
        assert_eq!(text().score(Shape::Steps, &steps).unwrap(), expected);
        assert_eq!(text().score(Shape::Prompt, &prompt).unwrap(), expected);
        // A token is missing, or the outputs are of the other shape.
        assert!(text().score(Shape::Steps, &steps[..1]).is_err());
        assert!(text().score(Shape::Prompt, &steps).is_err());
        let line: Json = serde_json::from_str(&text().to_json_line(&expected)).unwrap();
        assert_eq!(line["logprobs"], json!([-0.25, -3.0]));
        assert_eq!(line["top"], json!([8, 4]));
    }
}
