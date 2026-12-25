// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `LogitBiasState` (`v1/worker/gpu/sample/logit_bias.py`): allowed token
//! ids, logit bias and the min-tokens mask of the stop tokens, in one
//! kernel.

use vllm_sys::triton::TritonArg;
use vllm_sys::{Device, Error, Result, Tensor};

use super::buffers::{SlotRows, SlotValues};
use super::params::SamplingParams;
use super::requests::RequestTokens;
use super::StepRows;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};

const BIAS: &str = "vllm.v1.worker.gpu.sample.logit_bias._bias_kernel";
pub const MAX_NUM_ALLOWED_TOKEN_IDS: usize = 1024;
pub const MAX_NUM_LOGIT_BIAS_TOKENS: usize = 1024;
pub const MAX_NUM_STOP_TOKEN_IDS: usize = 128;
const LOGITS_BLOCK_SIZE: i64 = 8192;

#[derive(Debug)]
pub struct LogitBiasState {
    num_allowed_token_ids: SlotValues<i32>,
    allowed_token_ids: SlotRows<i32>,
    num_logit_bias: SlotValues<i32>,
    logit_bias_token_ids: SlotRows<i32>,
    logit_bias: SlotRows<f32>,
    min_lens: SlotValues<i32>,
    num_stop_token_ids: SlotValues<i32>,
    restore_when_all_masked: SlotValues<i32>,
    stop_token_ids: SlotRows<i32>,
    use_logit_bias: Vec<bool>,
}

fn ids_i32(ids: impl IntoIterator<Item = i64>) -> Result<Vec<i32>> {
    ids.into_iter()
        .map(|t| i32::try_from(t).map_err(|_| Error::new(format!("token id {t} out of range"))))
        .collect()
}

fn count_i32(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::new(format!("{n} does not fit int32")))
}

impl LogitBiasState {
    pub fn new(slots: usize, device: Device) -> Result<Self> {
        Ok(Self {
            num_allowed_token_ids: SlotValues::new(slots, 0, device)?,
            allowed_token_ids: SlotRows::new(slots, MAX_NUM_ALLOWED_TOKEN_IDS, device)?,
            num_logit_bias: SlotValues::new(slots, 0, device)?,
            logit_bias_token_ids: SlotRows::new(slots, MAX_NUM_LOGIT_BIAS_TOKENS, device)?,
            logit_bias: SlotRows::new(slots, MAX_NUM_LOGIT_BIAS_TOKENS, device)?,
            min_lens: SlotValues::new(slots, 0, device)?,
            num_stop_token_ids: SlotValues::new(slots, 0, device)?,
            restore_when_all_masked: SlotValues::new(slots, 0, device)?,
            stop_token_ids: SlotRows::new(slots, MAX_NUM_STOP_TOKEN_IDS, device)?,
            use_logit_bias: vec![false; slots],
        })
    }

    /// `add_request`: whether the request uses any of the three.
    pub fn add_request(
        &mut self,
        slot: usize,
        params: &SamplingParams,
        requests: &RequestTokens,
    ) -> Result<bool> {
        let prompt_len = requests.prompt_len(slot);
        let mut use_logit_bias = false;

        match params.allowed_token_ids.as_deref() {
            Some(allowed) if !allowed.is_empty() => {
                if allowed.len() > MAX_NUM_ALLOWED_TOKEN_IDS {
                    return Err(Error::new(format!(
                        "Too many allowed token IDs: {}. The max size is \
                         {MAX_NUM_ALLOWED_TOKEN_IDS}.",
                        allowed.len()
                    )));
                }
                self.num_allowed_token_ids.host[slot] = count_i32(allowed.len())?;
                self.allowed_token_ids
                    .stage(slot, 0, ids_i32(allowed.iter().copied())?)?;
                use_logit_bias = true;
            }
            _ => self.num_allowed_token_ids.host[slot] = 0,
        }

        if params.logit_bias.is_empty() {
            self.num_logit_bias.host[slot] = 0;
        } else {
            let n = params.logit_bias.len();
            if n > MAX_NUM_LOGIT_BIAS_TOKENS {
                return Err(Error::new(format!(
                    "Too many logit bias tokens: {n}. The max size is \
                     {MAX_NUM_LOGIT_BIAS_TOKENS}."
                )));
            }
            self.num_logit_bias.host[slot] = count_i32(n)?;
            self.logit_bias_token_ids.stage(
                slot,
                0,
                ids_i32(params.logit_bias.iter().map(|&(t, _)| t))?,
            )?;
            // Python floats into a float32 tensor.
            #[allow(clippy::cast_possible_truncation)]
            let bias: Vec<f32> = params.logit_bias.iter().map(|&(_, b)| b as f32).collect();
            self.logit_bias.stage(slot, 0, bias)?;
            use_logit_bias = true;
        }

        let min_tokens = params.min_tokens;
        self.min_lens.host[slot] = i32::try_from(i64::from(prompt_len) + min_tokens)
            .map_err(|_| Error::new("min_len does not fit int32"))?;
        let stop_token_ids = params.all_stop_token_ids();
        if min_tokens > 0 && !stop_token_ids.is_empty() {
            let n = stop_token_ids.len();
            if n > MAX_NUM_STOP_TOKEN_IDS {
                return Err(Error::new(format!(
                    "Too many stop tokens: {n}. The max size is {MAX_NUM_STOP_TOKEN_IDS}."
                )));
            }
            self.num_stop_token_ids.host[slot] = count_i32(n)?;
            self.stop_token_ids
                .stage(slot, 0, ids_i32(stop_token_ids.iter().copied())?)?;
            // Only structured outputs restore the stop tokens.
            self.restore_when_all_masked.host[slot] = 0;
            use_logit_bias = true;
        } else {
            self.num_stop_token_ids.host[slot] = 0;
            self.restore_when_all_masked.host[slot] = 0;
        }

        self.use_logit_bias[slot] = use_logit_bias;
        Ok(use_logit_bias)
    }

    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.num_allowed_token_ids.upload()?;
        self.allowed_token_ids.apply()?;
        self.num_logit_bias.upload()?;
        self.logit_bias_token_ids.apply()?;
        self.logit_bias.apply()?;
        self.min_lens.upload()?;
        self.num_stop_token_ids.upload()?;
        self.restore_when_all_masked.upload()?;
        self.stop_token_ids.apply()
    }

    /// `apply`: `logits` (float32) in place.
    pub fn apply(&self, rt: &Runtime, logits: &Tensor, rows: &StepRows) -> Result<()> {
        let slots = &rows.slots;
        if !slots.iter().any(|&s| self.use_logit_bias[s]) {
            // No request uses logit bias. Skip the kernel launch.
            return Ok(());
        }
        let enable_stop_token_restore = slots
            .iter()
            .any(|&s| self.restore_when_all_masked.host[s] != 0);
        let (num_rows, vocab_size) = super::gumbel::rows_and_vocab(logits)?;
        let block_size = next_power_of_2(
            [
                MAX_NUM_ALLOWED_TOKEN_IDS,
                MAX_NUM_LOGIT_BIAS_TOKENS,
                MAX_NUM_STOP_TOKEN_IDS,
            ]
            .into_iter()
            .max()
            .and_then(|m| i64::try_from(m).ok())
            .unwrap_or(1),
        );
        let allowed = self.allowed_token_ids.gpu();
        let bias_ids = self.logit_bias_token_ids.gpu();
        let bias = self.logit_bias.gpu();
        let stop = self.stop_token_ids.gpu();
        rt.triton(
            BIAS,
            [grid_dim(num_rows)?, 1, 1],
            &[
                TritonArg::Tensor(logits),
                TritonArg::Int(logits.strides()?[0]),
                TritonArg::Int(vocab_size),
                TritonArg::Tensor(&rows.expanded_idx_mapping),
                TritonArg::Tensor(self.num_allowed_token_ids.gpu()),
                TritonArg::Tensor(allowed),
                TritonArg::Int(allowed.strides()?[0]),
                TritonArg::Tensor(self.num_logit_bias.gpu()),
                TritonArg::Tensor(bias_ids),
                TritonArg::Int(bias_ids.strides()?[0]),
                TritonArg::Tensor(bias),
                TritonArg::Int(bias.strides()?[0]),
                TritonArg::Tensor(&rows.pos),
                TritonArg::Tensor(self.min_lens.gpu()),
                TritonArg::Tensor(self.num_stop_token_ids.gpu()),
                TritonArg::Tensor(self.restore_when_all_masked.gpu()),
                TritonArg::Tensor(stop),
                TritonArg::Int(stop.strides()?[0]),
                TritonArg::Int(block_size),
                TritonArg::Int(LOGITS_BLOCK_SIZE),
                TritonArg::Bool(enable_stop_token_restore),
            ],
        )
    }
}
