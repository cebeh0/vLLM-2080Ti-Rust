// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A step's tokens, positions and logits rows, built on the GPU from the
//! request state there (`v1/worker/gpu/input_batch.py` and `prepare_inputs`
//! of the model runner).
//!
//! The host plans which requests run with how many tokens and drafts. Which
//! tokens these are, and where they stand in their requests, comes from the
//! request state ([`RequestTokens`]): the step before may have accepted any
//! number of its drafts, and the drafts of this one were never on the host.

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};
use crate::sampler::buffers::len_i64;
use crate::sampler::requests::RequestTokens;
use crate::sampler::StepRows;
use crate::step_buffer::StepBuffer;

const PREPARE_PREFILL: &str = "vllm.v1.worker.gpu.input_batch._prepare_prefill_inputs_kernel";
const PREPARE_POSITIONS: &str = "vllm.v1.worker.gpu.input_batch._prepare_pos_seq_lens_kernel";
const COMBINE_TOKENS: &str =
    "vllm.v1.worker.gpu.input_batch._combine_sampled_and_draft_tokens_kernel";
const EXPAND_IDX_MAPPING: &str = "vllm.v1.worker.gpu.input_batch._expand_idx_mapping_kernel";
const SAMPLED_AND_REJECTED: &str =
    "vllm.v1.worker.gpu.input_batch._get_num_sampled_and_rejected_kernel";
const POST_UPDATE: &str = "vllm.v1.worker.gpu.input_batch._post_update_kernel";

/// `BLOCK_SIZE` of the token and position kernels.
const TOKEN_BLOCK: i64 = 1024;
/// `num_new_sampled_tokens`: the token a step computes besides drafts.
const NEW_SAMPLED: i64 = 1;

/// A request of a step as the host plans it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchEntry {
    pub slot: usize,
    /// Its tokens in the step, drafts included.
    pub num_tokens: i64,
    /// The last of them, if they are drafts.
    pub num_drafts: i64,
}

/// `InputBuffers`: the inputs of every step, in the same place each time.
#[derive(Debug)]
pub struct InputBuffers {
    max_num_tokens: i64,
    max_num_reqs: usize,
    num_spec_tokens: i64,
    /// int32 `[max_num_tokens]`.
    input_ids: Tensor,
    /// int64 `[max_num_tokens]`.
    positions: Tensor,
    /// int32 `[max_num_reqs + 1]`.
    query_start_loc: Tensor,
    /// int32 `[max_num_reqs]`.
    seq_lens: Tensor,
    idx_mapping: StepBuffer,
    cu_num_logits: StepBuffer,
}

/// `InputBatch`: a step's requests, in batch order. The tensors but
/// `logits_indices` are views of the [`InputBuffers`], which the next step
/// overwrites.
#[derive(Debug)]
pub struct InputBatch {
    /// The requests' slots (`idx_mapping_np`).
    pub slots: Vec<usize>,
    /// int64 `[requests]`: the slots.
    pub idx_mapping: Tensor,
    /// int32 `[tokens]`.
    pub input_ids: Tensor,
    /// int64 `[tokens]`: the tokens' places in their requests.
    pub positions: Tensor,
    /// int32 `[max_num_reqs + 1]`: where each request's tokens start; the
    /// entries behind the last request hold the step's tokens.
    pub query_start_loc: Tensor,
    /// int32 `[requests]`: the tokens of each request after the step, drafts
    /// included.
    pub seq_lens: Tensor,
    /// int64 `[rows]`: the token of each logits row. A request has a row for
    /// each of its drafts and one for the token before them.
    pub logits_indices: Tensor,
    /// `cu_num_logits`: where each request's rows start, and their end.
    pub cu_num_logits: Vec<i32>,
    /// int32 `[requests + 1]`: `cu_num_logits` on the device.
    pub cu_num_logits_gpu: Tensor,
    /// The drafts of all requests.
    pub num_drafts: i64,
}

/// Running totals of `lens`, from 0.
fn starts(lens: impl Iterator<Item = i64>) -> Result<Vec<i32>> {
    let mut total = 0i64;
    let mut out = vec![0];
    for len in lens {
        total += len;
        out.push(
            i32::try_from(total).map_err(|_| Error::new(format!("{total} tokens in a step")))?,
        );
    }
    Ok(out)
}

impl InputBuffers {
    pub fn new(
        max_num_reqs: usize,
        max_num_tokens: i64,
        num_spec_tokens: usize,
        device: Device,
    ) -> Result<Self> {
        let reqs = len_i64(max_num_reqs)?;
        if reqs == 0 || max_num_tokens <= 0 {
            return Err(Error::new(format!(
                "input buffers for {max_num_tokens} tokens of {max_num_reqs} requests"
            )));
        }
        let zeros = |len, dtype| ops::full(&[len], 0.0, dtype, device);
        Ok(Self {
            max_num_tokens,
            max_num_reqs,
            num_spec_tokens: len_i64(num_spec_tokens)?,
            input_ids: zeros(max_num_tokens, DType::I32)?,
            positions: zeros(max_num_tokens, DType::I64)?,
            query_start_loc: zeros(reqs + 1, DType::I32)?,
            seq_lens: zeros(reqs, DType::I32)?,
            idx_mapping: StepBuffer::new(reqs, DType::I64, device)?,
            cu_num_logits: StepBuffer::new(reqs + 1, DType::I32, device)?,
        })
    }

    /// Checks what the kernels index with; returns the step's tokens.
    fn check(&self, entries: &[BatchEntry]) -> Result<i64> {
        let total: i64 = entries.iter().map(|e| e.num_tokens).sum();
        let fits = |e: &BatchEntry| {
            e.slot < self.max_num_reqs
                && (0..=self.num_spec_tokens).contains(&e.num_drafts)
                && e.num_tokens >= e.num_drafts + NEW_SAMPLED
        };
        if entries.is_empty()
            || entries.len() > self.max_num_reqs
            || total > self.max_num_tokens
            || !entries.iter().all(fits)
        {
            return Err(Error::new(format!(
                "a step of {entries:?} in buffers for {} tokens of {} requests with {} drafts",
                self.max_num_tokens, self.max_num_reqs, self.num_spec_tokens
            )));
        }
        Ok(total)
    }

    /// `prepare_inputs`: the tokens of `entries`, each request's next ones
    /// after its computed tokens: from its prompt, its last sampled token
    /// and its drafts in `requests`. `has_prefill` says whether any request
    /// is inside its prompt.
    pub fn prepare(
        &self,
        rt: &Runtime,
        requests: &RequestTokens,
        entries: &[BatchEntry],
        has_prefill: bool,
    ) -> Result<InputBatch> {
        let num_tokens = self.check(entries)?;
        let device = rt.device();
        let num_reqs = len_i64(entries.len())?;
        let slots: Vec<usize> = entries.iter().map(|e| e.slot).collect();
        let idx = slots
            .iter()
            .map(|&s| len_i64(s))
            .collect::<Result<Vec<_>>>()?;
        let idx_mapping = self.idx_mapping.put(&idx, &[num_reqs])?;
        let cu_num_logits = starts(entries.iter().map(|e| e.num_drafts + NEW_SAMPLED))?;
        let cu_num_logits_gpu = (self.cu_num_logits).put(&cu_num_logits, &[num_reqs + 1])?;
        let num_rows = i64::from(cu_num_logits[entries.len()]);
        let mut query_starts = starts(entries.iter().map(|e| e.num_tokens))?;
        query_starts.resize(self.max_num_reqs + 1, query_starts[entries.len()]);
        self.query_start_loc.write(&query_starts)?;

        let idx_mapping_arg = TritonArg::Tensor(&idx_mapping);
        let query_start_loc = TritonArg::Tensor(&self.query_start_loc);
        let input_ids = TritonArg::Tensor(&self.input_ids);
        let num_computed_tokens = TritonArg::Tensor(&requests.num_computed_tokens);
        let prefill_len = TritonArg::Tensor(requests.prefill_len.gpu());
        if has_prefill {
            let next = &requests.next_prefill_tokens;
            let num_lookahead = next.sizes()?[0];
            let all_token_ids = requests.all_token_ids.gpu();
            rt.triton(
                PREPARE_PREFILL,
                [grid_dim(num_reqs)?, 1, 1],
                &[
                    input_ids,
                    TritonArg::Tensor(next),
                    TritonArg::Int(next.strides()?[0]),
                    TritonArg::Int(num_lookahead),
                    idx_mapping_arg,
                    query_start_loc,
                    TritonArg::Tensor(all_token_ids),
                    TritonArg::Int(all_token_ids.strides()?[0]),
                    prefill_len,
                    num_computed_tokens,
                    TritonArg::Int(TOKEN_BLOCK),
                    TritonArg::Int(next_power_of_2(num_lookahead)),
                ],
            )?;
        }
        // One more program clears the lengths behind the batch.
        rt.triton(
            PREPARE_POSITIONS,
            [grid_dim(num_reqs + 1)?, 1, 1],
            &[
                TritonArg::Tensor(&self.positions),
                TritonArg::Tensor(&self.seq_lens),
                idx_mapping_arg,
                query_start_loc,
                num_computed_tokens,
                TritonArg::Int(self.seq_lens.sizes()?[0]),
                TritonArg::Int(TOKEN_BLOCK),
            ],
        )?;
        let first = |t: &Tensor, len| ops::narrow(t, 0, 0, len);
        let seq_lens = first(&self.seq_lens, num_reqs)?;
        let logits_indices = Tensor::empty(&[num_rows], DType::I64, device)?;
        let drafts = &requests.draft_tokens;
        rt.triton(
            COMBINE_TOKENS,
            [grid_dim(num_reqs)?, 1, 1],
            &[
                input_ids,
                idx_mapping_arg,
                TritonArg::Tensor(&requests.last_sampled_tokens),
                query_start_loc,
                TritonArg::Tensor(&seq_lens),
                prefill_len,
                TritonArg::Tensor(drafts),
                TritonArg::Int(drafts.strides()?[0]),
                TritonArg::Tensor(&cu_num_logits_gpu),
                TritonArg::Tensor(&logits_indices),
                TritonArg::Int(next_power_of_2(drafts.sizes()?[1] + NEW_SAMPLED)),
                TritonArg::Int(NEW_SAMPLED),
            ],
        )?;
        Ok(InputBatch {
            slots,
            input_ids: first(&self.input_ids, num_tokens)?,
            positions: first(&self.positions, num_tokens)?,
            query_start_loc: self.query_start_loc.shallow_clone()?,
            seq_lens,
            idx_mapping,
            logits_indices,
            cu_num_logits,
            cu_num_logits_gpu,
            num_drafts: entries.iter().map(|e| e.num_drafts).sum(),
        })
    }
}

impl InputBatch {
    /// The logits rows of a step without drafts, one per request.
    pub fn rows(&self, device: Device) -> Result<StepRows> {
        if self.num_drafts != 0 {
            return Err(Error::new(
                "one logits row per request in a step with drafts",
            ));
        }
        let rows = len_i64(self.slots.len())?;
        let of_rows = |t: &Tensor| ops::index(t, &[Some(&self.logits_indices)]);
        Ok(StepRows {
            slots: self.slots.clone(),
            idx_mapping: self.idx_mapping.shallow_clone()?,
            expanded_idx_mapping: self.idx_mapping.shallow_clone()?,
            expanded_local_pos: ops::full(&[rows], 0.0, DType::I32, device)?,
            pos: of_rows(&self.positions)?,
            input_ids: of_rows(&self.input_ids)?,
        })
    }

    /// The tokens a step without drafts sampled for each request, int32
    /// `[requests]`, and those it rejected: one token, none for a chunk that
    /// does not end its prompt, and nothing rejected.
    pub fn one_sampled(&self, rt: &Runtime, requests: &RequestTokens) -> Result<(Tensor, Tensor)> {
        let rows = len_i64(self.slots.len())?;
        let num_sampled = ops::full(&[rows], 1.0, DType::I32, rt.device())?;
        let num_rejected = num_sampled_and_rejected(
            rt,
            &num_sampled,
            &self.seq_lens,
            &self.cu_num_logits_gpu,
            &self.idx_mapping,
            requests.prefill_len.gpu(),
        )?;
        Ok((num_sampled, num_rejected))
    }
}

/// `expand_idx_mapping`: each logits row's slot and its place among its
/// request's rows.
pub(crate) fn expand_idx_mapping(
    rt: &Runtime,
    idx_mapping: &Tensor,
    rows: i64,
    cu_num_logits: &Tensor,
    max_rows_per_request: i64,
) -> Result<(Tensor, Tensor)> {
    let expanded = Tensor::empty(&[rows], DType::I64, rt.device())?;
    let local_pos = Tensor::empty(&[rows], DType::I32, rt.device())?;
    rt.triton(
        EXPAND_IDX_MAPPING,
        [grid_dim(idx_mapping.sizes()?[0])?, 1, 1],
        &[
            TritonArg::Tensor(idx_mapping),
            TritonArg::Tensor(&expanded),
            TritonArg::Tensor(&local_pos),
            TritonArg::Tensor(cu_num_logits),
            TritonArg::Int(next_power_of_2(max_rows_per_request)),
        ],
    )?;
    Ok((expanded, local_pos))
}

/// `get_num_sampled_and_rejected`: nothing for a chunk that does not end
/// its prompt (in place), else `num_sampled` and the rest of the request's
/// rows.
pub(crate) fn num_sampled_and_rejected(
    rt: &Runtime,
    num_sampled: &Tensor,
    seq_lens: &Tensor,
    cu_num_logits: &Tensor,
    idx_mapping: &Tensor,
    prefill_len: &Tensor,
) -> Result<Tensor> {
    let num_rejected = Tensor::empty(&num_sampled.sizes()?, DType::I32, rt.device())?;
    rt.triton(
        SAMPLED_AND_REJECTED,
        [grid_dim(idx_mapping.sizes()?[0])?, 1, 1],
        &[
            TritonArg::Tensor(num_sampled),
            TritonArg::Tensor(&num_rejected),
            TritonArg::Tensor(seq_lens),
            TritonArg::Tensor(cu_num_logits),
            TritonArg::Tensor(idx_mapping),
            TritonArg::Tensor(prefill_len),
        ],
    )?;
    Ok(num_rejected)
}

/// What a step sampled, with the batch it ran.
#[derive(Debug, Clone, Copy)]
pub struct StepResult<'a> {
    /// int64 `[requests]`: the slots.
    pub idx_mapping: &'a Tensor,
    /// int32 `[requests + 1 or more]`.
    pub query_start_loc: &'a Tensor,
    /// int64 `[requests, tokens per request]`: the output tokens, at the
    /// start of each row.
    pub sampled: &'a Tensor,
    /// int32 `[requests]`: how many they are.
    pub num_sampled: &'a Tensor,
    /// int32 `[requests]`: the drafts to take back.
    pub num_rejected: &'a Tensor,
}

/// `post_update`: the requests go on with the step's output tokens. They
/// join the token ids and the counts in `output_bin_counts` (int32 `[slots,
/// vocab]`), and the computed tokens advance by the step's short of the
/// rejected drafts.
pub(crate) fn post_update(
    rt: &Runtime,
    requests: &RequestTokens,
    output_bin_counts: &Tensor,
    step: &StepResult<'_>,
) -> Result<()> {
    let num_reqs = step.idx_mapping.sizes()?[0];
    let all_token_ids = requests.all_token_ids.gpu();
    rt.triton_with(
        POST_UPDATE,
        [grid_dim(num_reqs)?, 1, 1],
        &[
            TritonArg::Tensor(step.idx_mapping),
            TritonArg::Tensor(&requests.num_computed_tokens),
            TritonArg::Tensor(&requests.last_sampled_tokens),
            TritonArg::Tensor(output_bin_counts),
            TritonArg::Int(output_bin_counts.strides()?[0]),
            TritonArg::Tensor(step.sampled),
            TritonArg::Int(step.sampled.strides()?[0]),
            TritonArg::Tensor(step.num_sampled),
            TritonArg::Tensor(step.num_rejected),
            TritonArg::Tensor(step.query_start_loc),
            TritonArg::Tensor(all_token_ids),
            TritonArg::Int(all_token_ids.strides()?[0]),
            TritonArg::Tensor(&requests.total_len),
            // The next drafts come after this, from the draft model.
            TritonArg::None,
            TritonArg::Tensor(&requests.draft_tokens),
            TritonArg::Int(0),
        ],
        TritonOptions {
            num_warps: 1,
            ..TritonOptions::default()
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_are_running_totals() {
        assert_eq!(starts([8, 1, 3].into_iter()).unwrap(), [0, 8, 9, 12]);
        assert!(starts([i64::from(i32::MAX), 1].into_iter()).is_err());
    }
}
