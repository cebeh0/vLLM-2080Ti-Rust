// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `PenaltiesState` (`v1/worker/gpu/sample/penalties.py`): repetition,
//! frequency and presence penalties over a prompt bit mask and per-token
//! output counts.

use vllm_sys::triton::TritonArg;
use vllm_sys::{Arg, DType, Device, Result, Tensor};

use super::buffers::{int64_tensor, len_i64, SlotValues};
use super::params::SamplingParams;
use super::requests::RequestTokens;
use super::StepRows;
use crate::ops;
use crate::runtime::{cdiv, grid_dim, Runtime};

const PENALTIES: &str = "vllm.v1.worker.gpu.sample.penalties._penalties_kernel";
const BINCOUNT: &str = "vllm.v1.worker.gpu.sample.penalties._bincount_kernel";
/// `PENALTIES_BLOCK_SIZE`.
const PENALTIES_BLOCK: i64 = 8192;
/// `bincount`'s block.
const BINCOUNT_BLOCK: i64 = 1024;

/// `index_fill_(0, index, value)` of an integer tensor.
pub(crate) fn index_fill_(x: &Tensor, index: &Tensor, value: i64) -> Result<()> {
    ops::call_void(
        "aten::index_fill_",
        "int_Scalar",
        &[
            Arg::Tensor(x),
            Arg::Int(0),
            Arg::Tensor(index),
            Arg::Int(value),
        ],
    )
}

/// `use_penalty(sampling_params)`.
pub fn use_penalty(params: &SamplingParams) -> bool {
    params.repetition_penalty != 1.0
        || params.frequency_penalty != 0.0
        || params.presence_penalty != 0.0
}

#[derive(Debug)]
pub struct PenaltiesState {
    repetition_penalty: SlotValues<f32>,
    frequency_penalty: SlotValues<f32>,
    presence_penalty: SlotValues<f32>,
    use_penalty: Vec<bool>,
    /// int32 `[slots, cdiv(vocab, 32)]`: one bit per prompt token.
    prompt_bin_mask: Tensor,
    /// int32 `[slots, vocab]`: how often each token was sampled.
    output_bin_counts: Tensor,
    new_penalties_reqs: Vec<usize>,
    device: Device,
}

impl PenaltiesState {
    pub fn new(slots: usize, vocab_size: i64, device: Device) -> Result<Self> {
        let rows = len_i64(slots)?;
        Ok(Self {
            // 0 is an invalid repetition penalty.
            repetition_penalty: SlotValues::new(slots, 1.0, device)?,
            frequency_penalty: SlotValues::new(slots, 0.0, device)?,
            presence_penalty: SlotValues::new(slots, 0.0, device)?,
            use_penalty: vec![false; slots],
            prompt_bin_mask: ops::full(&[rows, cdiv(vocab_size, 32)], 0.0, DType::I32, device)?,
            output_bin_counts: ops::full(&[rows, vocab_size], 0.0, DType::I32, device)?,
            new_penalties_reqs: Vec::new(),
            device,
        })
    }

    pub fn add_request(&mut self, slot: usize, params: &SamplingParams) -> bool {
        #[allow(clippy::cast_possible_truncation)]
        {
            self.repetition_penalty.host[slot] = params.repetition_penalty as f32;
            self.frequency_penalty.host[slot] = params.frequency_penalty as f32;
            self.presence_penalty.host[slot] = params.presence_penalty as f32;
        }
        let do_penalty = use_penalty(params);
        self.use_penalty[slot] = do_penalty;
        if do_penalty {
            self.new_penalties_reqs.push(slot);
        }
        do_penalty
    }

    /// `apply_staged_writes`: counts the prefill of the new requests that
    /// use penalties (`requests` must have applied its writes).
    pub fn apply_staged_writes(&mut self, rt: &Runtime, requests: &RequestTokens) -> Result<()> {
        if !self.new_penalties_reqs.is_empty() {
            let slots: Vec<i64> = self
                .new_penalties_reqs
                .iter()
                .map(|&s| len_i64(s))
                .collect::<Result<_>>()?;
            let idx_mapping = int64_tensor(&slots, self.device)?;
            let max_prefill_len = self
                .new_penalties_reqs
                .iter()
                .map(|&s| i64::from(requests.prefill_len(s)))
                .max()
                .unwrap_or(0);
            self.bincount(rt, &idx_mapping, requests, max_prefill_len)?;
            self.new_penalties_reqs.clear();
        }
        self.repetition_penalty.upload()?;
        self.frequency_penalty.upload()?;
        self.presence_penalty.upload()
    }

    /// `bincount`.
    fn bincount(
        &self,
        rt: &Runtime,
        idx_mapping: &Tensor,
        requests: &RequestTokens,
        max_prefill_len: i64,
    ) -> Result<()> {
        index_fill_(&self.prompt_bin_mask, idx_mapping, 0)?;
        index_fill_(&self.output_bin_counts, idx_mapping, 0)?;
        let num_tokens = idx_mapping.sizes()?[0];
        let all_token_ids = requests.all_token_ids.gpu();
        rt.triton(
            BINCOUNT,
            [
                grid_dim(num_tokens)?,
                grid_dim(cdiv(max_prefill_len, BINCOUNT_BLOCK))?,
                1,
            ],
            &[
                TritonArg::Tensor(idx_mapping),
                TritonArg::Tensor(all_token_ids),
                TritonArg::Int(all_token_ids.strides()?[0]),
                TritonArg::Tensor(requests.prompt_len.gpu()),
                TritonArg::Tensor(requests.prefill_len.gpu()),
                TritonArg::Tensor(&self.prompt_bin_mask),
                TritonArg::Int(self.prompt_bin_mask.strides()?[0]),
                TritonArg::Tensor(&self.output_bin_counts),
                TritonArg::Int(self.output_bin_counts.strides()?[0]),
                TritonArg::Int(BINCOUNT_BLOCK),
            ],
        )
    }

    /// `apply`: `logits` (float32) in place.
    pub fn apply(&self, rt: &Runtime, logits: &Tensor, rows: &StepRows) -> Result<()> {
        if !rows.slots.iter().any(|&s| self.use_penalty[s]) {
            // No request uses penalties. Skip the kernel launch.
            return Ok(());
        }
        let (num_rows, vocab_size) = super::gumbel::rows_and_vocab(logits)?;
        rt.triton(
            PENALTIES,
            [
                grid_dim(num_rows)?,
                grid_dim(cdiv(vocab_size, PENALTIES_BLOCK))?,
                1,
            ],
            &[
                TritonArg::Tensor(logits),
                TritonArg::Int(logits.strides()?[0]),
                TritonArg::Tensor(&rows.expanded_idx_mapping),
                TritonArg::Tensor(&rows.input_ids),
                TritonArg::Tensor(&rows.expanded_local_pos),
                TritonArg::Tensor(self.repetition_penalty.gpu()),
                TritonArg::Tensor(self.frequency_penalty.gpu()),
                TritonArg::Tensor(self.presence_penalty.gpu()),
                TritonArg::Tensor(&self.prompt_bin_mask),
                TritonArg::Int(self.prompt_bin_mask.strides()?[0]),
                TritonArg::Tensor(&self.output_bin_counts),
                TritonArg::Int(self.output_bin_counts.strides()?[0]),
                TritonArg::Int(vocab_size),
                TritonArg::Int(PENALTIES_BLOCK),
            ],
        )
    }

    /// The output-count part of `_post_update_kernel`:
    /// `output_bin_counts[slot, token] += 1`.
    pub fn commit(&self, slot: usize, token: i64) -> Result<()> {
        let row = ops::select(&self.output_bin_counts, 0, len_i64(slot)?)?;
        let cell = ops::narrow(&row, 0, token, 1)?;
        ops::call_void(
            "aten::add_",
            "Scalar",
            &[Arg::Tensor(&cell), Arg::Int(1), Arg::Int(1)],
        )
    }
}
