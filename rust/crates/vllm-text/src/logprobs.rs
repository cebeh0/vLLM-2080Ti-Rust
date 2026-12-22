// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Logprobs of a request with the text of their tokens (`LogprobsProcessor`,
//! `v1/engine/logprobs.py`).

use std::sync::Arc;

use crate::detokenizer::REPLACEMENT;
use crate::output::OutputParams;
use crate::tokenizer::Tokenizer;

/// Tokens a character can be spread over.
const MAX_CONTEXT: usize = 4;

/// One candidate at a position (`Logprob`).
#[derive(Debug, Clone, PartialEq)]
pub struct Logprob {
    pub token_id: u32,
    pub logprob: f64,
    /// Rank in the vocabulary, from 1. Only prompt logprobs have it: no
    /// route shows the rank of a sampled token.
    pub rank: Option<i64>,
    /// The token's text; empty while the character it belongs to is
    /// incomplete.
    pub text: String,
}

/// The candidates at one position: the sampled (or prompt) token, then the
/// most likely ones.
pub type Position = Vec<Logprob>;

/// Prompt logprobs as the runner returns them, `width` columns per position:
/// the prompt token, then the most likely ones.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PromptLogprobRows {
    pub width: usize,
    pub token_ids: Vec<u32>,
    pub logprobs: Vec<f32>,
    /// The prompt token's rank per position.
    pub ranks: Vec<i64>,
}

#[derive(Debug)]
pub(crate) struct LogprobsProcessor {
    tokenizer: Arc<Tokenizer>,
    /// Those not handed out yet; `None` when the request wants none.
    sampled: Option<Vec<Position>>,
    prompt: Option<Vec<Option<Position>>>,
    num_prompt_logprobs: i64,
    /// The last sampled tokens, for characters spread over several.
    context: Vec<u32>,
}

impl LogprobsProcessor {
    pub fn new(tokenizer: Arc<Tokenizer>, params: &OutputParams) -> Self {
        Self {
            tokenizer,
            sampled: params.logprobs.then(Vec::new),
            // Nothing predicts the first prompt token.
            prompt: params.prompt_logprobs.map(|_| vec![None]),
            num_prompt_logprobs: params.prompt_logprobs.unwrap_or(0),
            context: Vec::new(),
        }
    }

    /// Takes the candidates of each new token, the sampled one first and none
    /// twice.
    pub fn add_sampled(&mut self, rows: &[Vec<(u32, f64)>]) {
        let Some(sampled) = &mut self.sampled else {
            return;
        };
        for row in rows {
            sampled.push(
                row.iter()
                    .map(|&(token_id, logprob)| Logprob {
                        token_id,
                        logprob,
                        rank: None,
                        text: token_text(&self.tokenizer, token_id, &self.context),
                    })
                    .collect(),
            );
            if let Some(&(token, _)) = row.first() {
                remember(&mut self.context, token);
            }
        }
    }

    pub fn add_prompt(&mut self, rows: &PromptLogprobRows) {
        let Some(prompt) = &mut self.prompt else {
            return;
        };
        let columns = usize::try_from(self.num_prompt_logprobs).map_or(rows.width, |n| n + 1);
        let mut context = Vec::new();
        for ((ids, logprobs), &rank) in rows
            .token_ids
            .chunks(rows.width.max(1))
            .zip(rows.logprobs.chunks(rows.width.max(1)))
            .zip(&rows.ranks)
        {
            let mut position = Position::new();
            let ranks = std::iter::once(rank).chain(1..);
            for ((&token_id, &logprob), rank) in ids.iter().zip(logprobs).zip(ranks).take(columns) {
                let entry = Logprob {
                    token_id,
                    logprob: f64::from(logprob),
                    rank: Some(rank),
                    text: token_text(&self.tokenizer, token_id, &context),
                };
                // The prompt token is mostly one of the likely ones, too.
                match position.iter_mut().find(|p| p.token_id == token_id) {
                    Some(place) => *place = entry,
                    None => position.push(entry),
                }
            }
            if let Some(&token) = ids.first() {
                remember(&mut context, token);
            }
            prompt.push(Some(position));
        }
    }

    /// The sampled positions since the last call.
    pub fn take_sampled(&mut self) -> Option<Vec<Position>> {
        self.sampled.as_mut().map(std::mem::take)
    }

    /// The prompt's positions, the first time; an empty list after that.
    pub fn take_prompt(&mut self) -> Option<Vec<Option<Position>>> {
        self.prompt.as_mut().map(std::mem::take)
    }
}

fn remember(context: &mut Vec<u32>, token: u32) {
    if context.len() == MAX_CONTEXT {
        context.remove(0);
    }
    context.push(token);
}

/// The text of one token (`convert_ids_list_to_tokens`), corrected with the
/// tokens before it where it ends inside a character (`_verify_tokens`,
/// `_correct_decoded_token`).
fn token_text(tokenizer: &Tokenizer, token: u32, context: &[u32]) -> String {
    let decode = |ids: &[u32]| tokenizer.decode(ids).unwrap_or_default();
    let text = decode(&[token]);
    if !text.ends_with(REPLACEMENT) {
        return text;
    }
    // The shortest context that completes the character. The reference takes
    // off what its tokens showed themselves, but that is nothing: the first
    // of them begins the character, so each ends inside it.
    (0..context.len())
        .rev()
        .map(|start| decode(&[&context[start..], &[token]].concat()))
        .find(|text| !text.ends_with(REPLACEMENT))
        .unwrap_or_default()
}
