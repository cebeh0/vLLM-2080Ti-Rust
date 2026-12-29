// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The request state on the GPU (`RequestState` of `v1/worker/gpu/
//! states.py`): every slot's token ids, prompt length, prefill length and
//! total length, which the logits processors read, and its computed tokens,
//! last sampled token, drafts and next prompt token, from which the next
//! step's inputs are built ([`crate::input_batch`]). After a step
//! [`super::Sampler::post_update`] advances them there, so the inputs never
//! need to know on the host how many drafts were accepted.

use vllm_sys::{DType, Device, Error, Result, Tensor};

use super::buffers::{len_i64, SlotRows, SlotValues};
use crate::ops;

#[derive(Debug)]
pub struct RequestTokens {
    device: Device,
    max_model_len: i64,
    /// int32 `[slots, max_model_len]`.
    pub(crate) all_token_ids: SlotRows<i32>,
    /// Tokens of the user prompt.
    pub(crate) prompt_len: SlotValues<i32>,
    /// Tokens fed at the latest (re)fill: the prompt plus any output on
    /// resumption after preemption.
    pub(crate) prefill_len: SlotValues<i32>,
    /// int32 `[slots]`: prompt plus output.
    pub(crate) total_len: Tensor,
    /// int32 `[slots]`: the tokens whose states and K/V are computed.
    pub(crate) num_computed_tokens: Tensor,
    /// int64 `[slots, 1]`.
    pub(crate) last_sampled_tokens: Tensor,
    /// int64 `[slots, num_spec_tokens]`: the drafts the next step verifies.
    pub(crate) draft_tokens: Tensor,
    /// int32 `[1, slots]`: the prompt token behind the last step, for a
    /// request still inside its prompt.
    pub(crate) next_prefill_tokens: Tensor,
    /// Slot, total length and computed tokens of the new requests.
    staged_lens: Vec<(usize, i32, i32)>,
}

fn i32_of(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::new(format!("{n} does not fit int32")))
}

fn token_i32(t: i64) -> Result<i32> {
    i32::try_from(t).map_err(|_| Error::new(format!("token id {t} does not fit int32")))
}

impl RequestTokens {
    /// `num_spec_tokens`: the drafts of a request in a step, 0 without
    /// speculative decoding.
    pub fn new(
        slots: usize,
        max_model_len: usize,
        num_spec_tokens: usize,
        device: Device,
    ) -> Result<Self> {
        let rows = len_i64(slots)?;
        let drafts = len_i64(num_spec_tokens)?;
        let zeros = |sizes: &[i64], dtype| ops::full(sizes, 0.0, dtype, device);
        Ok(Self {
            device,
            max_model_len: len_i64(max_model_len)?,
            all_token_ids: SlotRows::new(slots, max_model_len, device)?,
            prompt_len: SlotValues::new(slots, 0, device)?,
            prefill_len: SlotValues::new(slots, 0, device)?,
            total_len: zeros(&[rows], DType::I32)?,
            num_computed_tokens: zeros(&[rows], DType::I32)?,
            last_sampled_tokens: zeros(&[rows, 1], DType::I64)?,
            draft_tokens: zeros(&[rows, drafts], DType::I64)?,
            next_prefill_tokens: zeros(&[1, rows], DType::I32)?,
            staged_lens: Vec::new(),
        })
    }

    /// `RequestState.add_request`: `all_token_ids` are the prompt plus any
    /// output already generated (prefill); the first `prompt_len` are the
    /// prompt, and the first `num_computed_tokens` are computed (a
    /// prefix-cache hit). The slot keeps the token ids of the requests
    /// before behind the new ones, and its drafts become 0.
    pub fn add_request(
        &mut self,
        slot: usize,
        prompt_len: usize,
        all_token_ids: &[i64],
        num_computed_tokens: usize,
    ) -> Result<()> {
        let prefill_len = all_token_ids.len();
        if prompt_len > prefill_len || num_computed_tokens > prefill_len {
            return Err(Error::new(format!(
                "a prompt of {prompt_len} tokens and {num_computed_tokens} computed ones of \
                 {prefill_len} to prefill"
            )));
        }
        if len_i64(prefill_len)? > self.max_model_len {
            return Err(Error::new(format!(
                "{prefill_len} tokens exceed max_model_len {}",
                self.max_model_len
            )));
        }
        let ids = all_token_ids
            .iter()
            .map(|&t| token_i32(t))
            .collect::<Result<Vec<_>>>()?;
        self.all_token_ids.stage(slot, 0, ids)?;
        self.prompt_len.host[slot] = i32_of(prompt_len)?;
        self.prefill_len.host[slot] = i32_of(prefill_len)?;
        self.staged_lens
            .push((slot, i32_of(prefill_len)?, i32_of(num_computed_tokens)?));
        ops::zero_(&ops::narrow(&self.draft_tokens, 0, len_i64(slot)?, 1)?)
    }

    /// `RequestState.apply_staged_writes`.
    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.prompt_len.upload()?;
        self.prefill_len.upload()?;
        for (slot, total, computed) in self.staged_lens.drain(..) {
            for (lens, value) in [
                (&self.total_len, total),
                (&self.num_computed_tokens, computed),
            ] {
                ops::narrow(lens, 0, len_i64(slot)?, 1)?.write(&[value])?;
            }
        }
        self.all_token_ids.apply()
    }

    /// `draft_tokens[idx_mapping] = drafts`: what the next step verifies for
    /// the requests of a batch, int64 `[requests, num_spec_tokens]`.
    pub fn set_draft_tokens(&self, idx_mapping: &Tensor, drafts: &Tensor) -> Result<()> {
        ops::index_copy_(&self.draft_tokens, 0, idx_mapping, drafts)
    }

    /// Puts `drafts` in place of those of `slot`; the slot's other places
    /// become 0.
    pub fn write_drafts(&self, slot: usize, drafts: &[i64]) -> Result<()> {
        let mut row = drafts.to_vec();
        row.resize(self.draft_tokens.sizes()?[1] as usize, 0);
        ops::narrow(&self.draft_tokens, 0, len_i64(slot)?, 1)?.write(&row)
    }

    pub fn prompt_len(&self, slot: usize) -> i32 {
        self.prompt_len.host[slot]
    }

    pub fn prefill_len(&self, slot: usize) -> i32 {
        self.prefill_len.host[slot]
    }

    /// int32 `[slots]`.
    pub fn num_computed_tokens(&self) -> &Tensor {
        &self.num_computed_tokens
    }

    /// int64 `[slots, 1]`.
    pub fn last_sampled_tokens(&self) -> &Tensor {
        &self.last_sampled_tokens
    }

    /// int64 `[slots, num_spec_tokens]`.
    pub fn draft_tokens(&self) -> &Tensor {
        &self.draft_tokens
    }

    /// int32 `[1, slots]`.
    pub fn next_prefill_tokens(&self) -> &Tensor {
        &self.next_prefill_tokens
    }

    pub fn device(&self) -> Device {
        self.device
    }
}
