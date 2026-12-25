// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What a step sampled, on its way to the host (`AsyncOutput`,
//! `v1/worker/gpu/async_utils.py`).
//!
//! The copy starts as soon as the sampler has launched its kernels, and the
//! rank goes on with the step's own kernels: the request state on the GPU
//! moves on, the draft model proposes the next drafts. Only then does the
//! host wait for the copy, whose event is before all of them. The reference
//! copies on a stream of its own to free the GPU's main stream for the next
//! step; the copies are a few numbers per request here, so they stay on the
//! main stream.

use vllm_model::ops;
use vllm_model::sampler::Logprobs;
use vllm_model::Runtime;
use vllm_sys::{Device, Error, Event, EventOptions, Result, Stream, Tensor};

use crate::sample::served_entries;

/// A step's output tokens and logprobs in pinned memory, to be read once
/// the GPU has written them.
#[derive(Debug)]
pub(crate) struct HostCopy {
    copied: Event,
    /// int64 `[requests, tokens per request]`.
    sampled: Tensor,
    /// int32 `[requests]`.
    num_sampled: Tensor,
    /// The token ids and logprobs of [`Logprobs`].
    logprobs: Option<(Tensor, Tensor)>,
}

impl HostCopy {
    /// Launches the copies of `sampled` (int64 `[requests, tokens per
    /// request]`), `num_sampled` (int32 `[requests]`) and `logprobs`.
    pub(crate) fn start(
        rt: &Runtime,
        sampled: &Tensor,
        num_sampled: &Tensor,
        logprobs: Option<&Logprobs>,
    ) -> Result<Self> {
        let sampled = ops::to_host(sampled)?;
        let num_sampled = ops::to_host(num_sampled)?;
        let logprobs = logprobs
            .map(|l| Ok((ops::to_host(&l.token_ids)?, ops::to_host(&l.logprobs)?)))
            .transpose()?;
        let Device::Cuda(device) = rt.device() else {
            return Err(Error::new("a step off the GPU"));
        };
        let copied = Stream::current(device)?.record_event(EventOptions {
            blocking: true,
            ..EventOptions::default()
        })?;
        Ok(Self {
            copied,
            sampled,
            num_sampled,
            logprobs,
        })
    }

    /// Waits for the copies.
    pub(crate) fn wait(self) -> Result<HostTokens> {
        self.copied.synchronize()?;
        let per_request = self.sampled.sizes()?.get(1).copied().unwrap_or(0);
        Ok(HostTokens {
            sampled: self.sampled.to_vec()?,
            per_request: usize::try_from(per_request)
                .map_err(|_| Error::new("negative tokens per request"))?,
            num_sampled: self
                .num_sampled
                .to_vec::<i32>()?
                .into_iter()
                .map(|n| usize::try_from(n).map_err(|_| Error::new("negative sampled tokens")))
                .collect::<Result<_>>()?,
            logprobs: self
                .logprobs
                .map(|(ids, logprobs)| ServedRows::new(&ids, &logprobs))
                .transpose()?,
        })
    }
}

/// A step's output tokens and logprobs on the host.
#[derive(Debug)]
pub(crate) struct HostTokens {
    sampled: Vec<i64>,
    per_request: usize,
    num_sampled: Vec<usize>,
    pub(crate) logprobs: Option<ServedRows>,
}

impl HostTokens {
    /// The first `n` tokens in the row of request `i` of the batch.
    fn row(&self, i: usize, n: usize) -> Result<&[i64]> {
        let start = i * self.per_request;
        (n <= self.per_request)
            .then(|| self.sampled.get(start..start + n))
            .flatten()
            .ok_or_else(|| {
                Error::new(format!(
                    "{n} tokens of request {i} from {} rows of {}",
                    self.num_sampled.len(),
                    self.per_request
                ))
            })
    }

    /// The output tokens of request `i` of the batch: none for a chunk that
    /// does not end its prompt.
    pub(crate) fn tokens(&self, i: usize) -> Result<&[i64]> {
        self.row(i, self.num_sampled.get(i).copied().unwrap_or(0))
    }

    /// The tokens the sampler drew for request `i`: its output tokens, or
    /// the one token of a chunk that does not end its prompt.
    pub(crate) fn drawn(&self, i: usize) -> Result<&[i64]> {
        self.row(i, self.num_sampled.get(i).copied().unwrap_or(0).max(1))
    }
}

/// The logprob columns of every row of a step.
#[derive(Debug)]
pub(crate) struct ServedRows {
    token_ids: Vec<i64>,
    logprobs: Vec<f32>,
    columns: usize,
}

impl ServedRows {
    /// `token_ids` (int64) and `logprobs` (float32) are `[rows, columns]`.
    fn new(token_ids: &Tensor, logprobs: &Tensor) -> Result<Self> {
        let columns = *token_ids
            .sizes()?
            .last()
            .ok_or_else(|| Error::new("logprobs without columns"))?;
        Ok(Self {
            token_ids: token_ids.to_vec::<i64>()?,
            logprobs: logprobs.to_vec::<f32>()?,
            columns: usize::try_from(columns).map_err(|_| Error::new("negative columns"))?,
        })
    }

    /// The served top logprobs of row `row`.
    pub(crate) fn row(&self, row: usize, num_logprobs: i64) -> Result<Vec<(i64, f64)>> {
        let range = row * self.columns..(row + 1) * self.columns;
        match (self.token_ids.get(range.clone()), self.logprobs.get(range)) {
            (Some(ids), Some(logprobs)) => Ok(served_entries(ids, logprobs, num_logprobs)),
            _ => Err(Error::new(format!("no logprobs for row {row}"))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_has_the_tokens_its_count_says() {
        let host = HostTokens {
            sampled: vec![5, 6, 7, 8, 9, 9],
            per_request: 3,
            num_sampled: vec![2, 0],
            logprobs: None,
        };
        assert_eq!(host.tokens(0).unwrap(), [5, 6]);
        assert_eq!(host.drawn(0).unwrap(), [5, 6]);
        // A chunk of a prompt: the sampler drew a token no one gets.
        assert_eq!(host.tokens(1).unwrap(), [0i64; 0]);
        assert_eq!(host.drawn(1).unwrap(), [8]);
        assert!(host.drawn(2).is_err());
        assert!(host.row(0, 4).is_err());
    }
}
