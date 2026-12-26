// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What speculative decoding adds to a step for the layers with recurrent
//! states (GDN and PLE), as the reference's model state passes it to their
//! metadata builders (`MambaHybridModelState.prepare_attn`:
//! `num_accepted_tokens`, `num_decode_draft_tokens_cpu` and the aligned
//! state indices).
//!
//! A request that decodes computes its last token and up to `num_spec`
//! drafts in one step. The step must not decide which drafts hold, so it
//! keeps the state after each of its tokens: the SSM state after token t in
//! the request's state slot t, the conv histories one row further per
//! token. The next step starts from the state after the accepted tokens:
//! slot `accepted - 1`, row `accepted - 1`.

use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::ops;

/// The drafts' part of a step: one entry per request of the batch, in batch
/// order.
#[derive(Debug, Clone, Copy)]
pub struct DraftStep<'a> {
    /// The requests' state slots in this layer's KV-cache group, int32
    /// `[requests, 1 + num_spec]` on the device: in mode `align` a view of
    /// the aligned state indices, else the block table. Offset and strides
    /// are part of the kernels' specialization.
    pub state_slots: &'a Tensor,
    /// int32 `[requests + 1 or more]` on the device: where the tokens of each
    /// request of the step start.
    pub query_start_loc: &'a Tensor,
    /// `num_accepted_tokens`: int32 `[requests]` on the device, the tokens
    /// each request's last step kept (1 without one).
    pub num_accepted: &'a Tensor,
    /// `num_decode_draft_tokens >= 0`: the requests that compute their
    /// state per token. Every request that decodes does, also without
    /// drafts, since its state lies where its last step left it.
    pub verifies: &'a [bool],
}

/// Requests of a batch, by position.
pub(crate) fn rows_of(verifies: &[bool], which: bool) -> Vec<usize> {
    (0..verifies.len())
        .filter(|&r| verifies[r] == which)
        .collect()
}

/// The positions in the batch's tokens of the requests `rows`, in `rows`'
/// order, for the batch's query lengths.
pub(crate) fn tokens_of(rows: &[usize], query_lens: &[i64]) -> Vec<i64> {
    rows.iter()
        .flat_map(|&r| {
            let start: i64 = query_lens[..r].iter().sum();
            start..start + query_lens[r]
        })
        .collect()
}

/// `cumsum` of the query lengths from 0, as the metadata builders keep it.
pub(crate) fn query_starts(query_lens: impl IntoIterator<Item = i64>) -> Result<Vec<i32>> {
    let mut starts = vec![0i32];
    let mut next = 0i64;
    for len in query_lens {
        next += len;
        starts.push(
            i32::try_from(next).map_err(|_| Error::new(format!("{next} tokens in one step")))?,
        );
    }
    Ok(starts)
}

impl DraftStep<'_> {
    /// Checks the step's tensors against its number of requests.
    pub(crate) fn check(&self, what: &str, requests: usize) -> Result<()> {
        let n = requests as i64;
        let slots = self.state_slots.sizes()?;
        let starts = self.query_start_loc.sizes()?;
        if starts.len() != 1 || starts[0] <= n || self.query_start_loc.dtype()? != DType::I32 {
            return Err(Error::new(format!(
                "{what} step with drafts of {requests} requests: query starts {starts:?} {:?}",
                self.query_start_loc.dtype()?
            )));
        }
        if slots.len() != 2
            || slots[0] != n
            || slots[1] < 1
            || self.state_slots.dtype()? != DType::I32
            || self.num_accepted.sizes()? != [n]
            || self.num_accepted.dtype()? != DType::I32
            || self.verifies.len() != requests
        {
            return Err(Error::new(format!(
                "{what} step with drafts of {requests} requests: state slots {slots:?} {:?}, \
                 accepted tokens {:?} {:?}, {} marks",
                self.state_slots.dtype()?,
                self.num_accepted.sizes()?,
                self.num_accepted.dtype()?,
                self.verifies.len()
            )));
        }
        Ok(())
    }

    /// `query_start_loc[:requests + 1]` of a step whose requests all verify.
    pub(crate) fn all_starts(&self) -> Result<Tensor> {
        ops::narrow(self.query_start_loc, 0, 0, self.verifies.len() as i64 + 1)
    }

    /// `state_slots[:, 0]`: the slot of each request's state without drafts.
    pub(crate) fn first_slots(&self) -> Result<Tensor> {
        ops::select(self.state_slots, 1, 0)
    }
}

/// `x[rows]` for host-known rows.
pub(crate) fn gather_rows(x: &Tensor, rows: &[usize], device: Device) -> Result<Tensor> {
    let rows: Vec<i64> = rows.iter().map(|&r| r as i64).collect();
    let rows = Tensor::from_slice_async(&rows, &[rows.len() as i64], device)?;
    ops::index(x, &[Some(&rows)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_and_tokens_keep_the_batch_order() {
        // Two requests of eight tokens around a prompt of 28.
        let verifies = [true, false, true];
        let lens = [8, 28, 8];
        assert_eq!(rows_of(&verifies, true), [0, 2]);
        assert_eq!(rows_of(&verifies, false), [1]);
        let verified = tokens_of(&[0, 2], &lens);
        assert_eq!(verified.len(), 16);
        assert_eq!(&verified[6..10], &[6, 7, 36, 37]);
        assert_eq!(tokens_of(&[1], &lens), (8..36).collect::<Vec<i64>>());
        assert_eq!(query_starts([8, 28, 8]).unwrap(), [0, 8, 36, 44]);
    }
}
