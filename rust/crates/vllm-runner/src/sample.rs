// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Greedy selection of one request's token and the top logprobs the
//! completions API serves for it: the GPU sampler at temperature 0
//! (`gumbel_sample`, first maximum) and `compute_topk_scores` in the
//! raw-logprobs mode, then the engine's logprob dict
//! (`v1/engine/logprobs.py`) and the serving layer's cut
//! (`entrypoints/openai/completion/serving.py`).

use vllm_model::sampler::{compute_topk_scores, gumbel_sample};
use vllm_model::Runtime;
use vllm_sys::{Device, Error, Result, Tensor};

/// The floor the serving layer clamps logprobs to (`max(lp, -9999.0)`).
const LOGPROB_FLOOR: f64 = -9999.0;

/// The sampler state of one greedy request in slot 0.
#[derive(Debug)]
pub struct GreedySampler {
    idx_mapping: Tensor,
    temperature: Tensor,
    seeds: Tensor,
    num_logprobs: i64,
}

/// One sampled token and its served top logprobs.
#[derive(Debug, Clone, PartialEq)]
pub struct Sampled {
    pub token: i64,
    /// The sampled token first, then the top-k tokens without it.
    pub top_logprobs: Vec<(i64, f64)>,
}

impl GreedySampler {
    /// Temperature 0 and seed 0 (unused at temperature 0), `num_logprobs`
    /// top logprobs per token.
    pub fn new(device: Device, num_logprobs: i64) -> Result<Self> {
        if num_logprobs < 0 {
            return Err(Error::new(format!("{num_logprobs} logprobs")));
        }
        Ok(Self {
            idx_mapping: Tensor::from_slice(&[0i64], &[1], device)?,
            temperature: Tensor::from_slice(&[0f32], &[1], device)?,
            seeds: Tensor::from_slice(&[0i64], &[1], device)?,
            num_logprobs,
        })
    }

    /// The token of the logits row `[1, vocab]` at position `pos` (the
    /// position of the step's last token) and its served top logprobs.
    pub fn sample(&self, rt: &Runtime, logits: &Tensor, pos: i64) -> Result<Sampled> {
        let pos = Tensor::from_slice(&[pos], &[1], rt.device())?;
        let sampled = gumbel_sample(
            rt,
            logits,
            &self.idx_mapping,
            &self.temperature,
            &self.seeds,
            &pos,
        )?;
        let scores = compute_topk_scores(rt, logits, self.num_logprobs, &sampled, None)?;
        let ids = scores.token_ids.to_vec::<i64>()?;
        let logprobs = scores.logprobs.to_vec::<f32>()?;
        let token = *ids
            .first()
            .ok_or_else(|| Error::new("the sampler returned no token"))?;
        Ok(Sampled {
            token,
            top_logprobs: served_entries(&ids, &logprobs, self.num_logprobs),
        })
    }
}

/// `dict(zip(ids, logprobs))` in insertion order (a repeated token keeps
/// its first place and takes the later value), cut to the first
/// `num_logprobs + 1` entries and clamped to the floor, as the server
/// sends them.
fn served_entries(ids: &[i64], logprobs: &[f32], num_logprobs: i64) -> Vec<(i64, f64)> {
    let mut entries: Vec<(i64, f64)> = Vec::with_capacity(ids.len());
    for (&id, &lp) in ids.iter().zip(logprobs) {
        let lp = f64::from(lp);
        match entries.iter_mut().find(|(t, _)| *t == id) {
            Some(entry) => entry.1 = lp,
            None => entries.push((id, lp)),
        }
    }
    entries.truncate(usize::try_from(num_logprobs + 1).unwrap_or(0));
    for entry in &mut entries {
        entry.1 = entry.1.max(LOGPROB_FLOOR);
    }
    entries
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sampled_token_leads_and_is_not_repeated() {
        // Greedy: the sampled token is the first of the top-k.
        let ids = [220, 220, 19, 7];
        let lps = [-0.25f32, -0.25, -1.5, -20_000.0];
        assert_eq!(
            served_entries(&ids, &lps, 3),
            vec![(220, -0.25), (19, -1.5), (7, LOGPROB_FLOOR)]
        );
        // A sampled token outside the top-k keeps its place and all top-k
        // entries follow, up to num_logprobs + 1.
        let ids = [5, 1, 2, 3];
        let lps = [-9.0f32, -0.5, -1.0, -2.0];
        assert_eq!(
            served_entries(&ids, &lps, 2),
            vec![(5, -9.0), (1, -0.5), (2, -1.0)]
        );
        // f32 values widen exactly.
        let ids = [220];
        let lps = [-0.001_791_064_4_f32];
        assert_eq!(
            served_entries(&ids, &lps, 0)[0].1,
            f64::from(-0.001_791_064_4_f32)
        );
    }
}
