// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The request state the logits processors read (`LogitsProcRequestState`
//! of `v1/worker/gpu/states.py`): every slot's committed token ids, prompt
//! length, prefill length and total length. The model runner of the
//! reference appends sampled tokens with `_post_update_kernel`; here
//! [`RequestTokens::commit`] does the same writes.

use vllm_sys::{Device, Result, Tensor};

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
    /// int32 `[slots]` on the device: prompt plus committed output.
    pub(crate) total_len: Tensor,
    /// The host copy of `total_len`.
    total_len_host: Vec<i32>,
    staged_total_len: Vec<(usize, i32)>,
}

fn i32_of(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| vllm_sys::Error::new(format!("{n} does not fit int32")))
}

fn token_i32(t: i64) -> Result<i32> {
    i32::try_from(t).map_err(|_| vllm_sys::Error::new(format!("token id {t} does not fit int32")))
}

impl RequestTokens {
    pub fn new(slots: usize, max_model_len: usize, device: Device) -> Result<Self> {
        Ok(Self {
            device,
            max_model_len: len_i64(max_model_len)?,
            all_token_ids: SlotRows::new(slots, max_model_len, device)?,
            prompt_len: SlotValues::new(slots, 0, device)?,
            prefill_len: SlotValues::new(slots, 0, device)?,
            total_len: ops::full(&[len_i64(slots)?], 0.0, vllm_sys::DType::I32, device)?,
            total_len_host: vec![0; slots],
            staged_total_len: Vec::new(),
        })
    }

    /// `RequestState.add_request`: `all_token_ids` are the prompt plus any
    /// output already generated (prefill); the first `prompt_len` are the
    /// prompt.
    pub fn add_request(
        &mut self,
        slot: usize,
        prompt_len: usize,
        all_token_ids: &[i64],
    ) -> Result<()> {
        if prompt_len > all_token_ids.len() {
            return Err(vllm_sys::Error::new(format!(
                "prefill_len {} < prompt_len {prompt_len}",
                all_token_ids.len()
            )));
        }
        if len_i64(all_token_ids.len())? > self.max_model_len {
            return Err(vllm_sys::Error::new(format!(
                "{} tokens exceed max_model_len {}",
                all_token_ids.len(),
                self.max_model_len
            )));
        }
        let prefill_len = i32_of(all_token_ids.len())?;
        self.prompt_len.host[slot] = i32_of(prompt_len)?;
        self.prefill_len.host[slot] = prefill_len;
        self.total_len_host[slot] = prefill_len;
        self.staged_total_len.push((slot, prefill_len));
        let ids = all_token_ids
            .iter()
            .map(|&t| token_i32(t))
            .collect::<Result<Vec<_>>>()?;
        self.all_token_ids.stage(slot, 0, ids)
    }

    /// `RequestState.apply_staged_writes`.
    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.prompt_len.upload()?;
        self.prefill_len.upload()?;
        for (slot, value) in self.staged_total_len.drain(..) {
            let dst = ops::narrow(&self.total_len, 0, len_i64(slot)?, 1)?;
            ops::copy_(
                &dst,
                &Tensor::from_slice(&[value], &[1], self.device)?,
                false,
            )?;
        }
        self.all_token_ids.apply()
    }

    /// The token-id part of `_post_update_kernel` for one sampled token:
    /// `all_token_ids[slot, total_len] = token`, `total_len += 1`.
    pub fn commit(&mut self, slot: usize, token: i64) -> Result<()> {
        let total = self.total_len_host[slot];
        if i64::from(total) >= self.max_model_len {
            return Err(vllm_sys::Error::new(format!(
                "slot {slot} is at max_model_len {}",
                self.max_model_len
            )));
        }
        let row = ops::select(self.all_token_ids.gpu(), 0, len_i64(slot)?)?;
        let dst = ops::narrow(&row, 0, i64::from(total), 1)?;
        ops::copy_(
            &dst,
            &Tensor::from_slice(&[token_i32(token)?], &[1], self.device)?,
            false,
        )?;
        self.total_len_host[slot] = total + 1;
        let dst = ops::narrow(&self.total_len, 0, len_i64(slot)?, 1)?;
        ops::copy_(
            &dst,
            &Tensor::from_slice(&[total + 1], &[1], self.device)?,
            false,
        )
    }

    /// The host copy of a slot's total length.
    pub fn total_len(&self, slot: usize) -> i32 {
        self.total_len_host[slot]
    }

    pub fn prompt_len(&self, slot: usize) -> i32 {
        self.prompt_len.host[slot]
    }

    pub fn prefill_len(&self, slot: usize) -> i32 {
        self.prefill_len.host[slot]
    }

    pub fn device(&self) -> Device {
        self.device
    }
}
