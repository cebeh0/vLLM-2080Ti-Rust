// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `BadWordsState` (`v1/worker/gpu/sample/bad_words.py`): sets the last
//! token of a bad word to -inf when the output ends with the word's prefix.

use vllm_sys::triton::TritonArg;
use vllm_sys::{Device, Error, Result, Tensor};

use super::buffers::{SlotRows, SlotValues};
use super::params::{SamplingParams, MAX_BAD_WORDS_TOTAL_TOKENS, MAX_NUM_BAD_WORDS};
use super::requests::RequestTokens;
use super::StepRows;
use crate::runtime::{grid_dim, Runtime};

const BAD_WORDS: &str = "vllm.v1.worker.gpu.sample.bad_words._bad_words_kernel";

#[derive(Debug)]
pub struct BadWordsState {
    /// Flattened bad-word tokens `[slots, MAX_BAD_WORDS_TOTAL_TOKENS]`.
    bad_word_token_ids: SlotRows<i32>,
    /// Offsets of the bad words `[slots, MAX_NUM_BAD_WORDS + 1]`.
    bad_word_offsets: SlotRows<i32>,
    num_bad_words: SlotValues<i32>,
}

fn i32_of(n: usize) -> Result<i32> {
    i32::try_from(n).map_err(|_| Error::new(format!("{n} does not fit int32")))
}

impl BadWordsState {
    pub fn new(slots: usize, device: Device) -> Result<Self> {
        Ok(Self {
            bad_word_token_ids: SlotRows::new(slots, MAX_BAD_WORDS_TOTAL_TOKENS, device)?,
            bad_word_offsets: SlotRows::new(slots, MAX_NUM_BAD_WORDS + 1, device)?,
            num_bad_words: SlotValues::new(slots, 0, device)?,
        })
    }

    pub fn add_request(&mut self, slot: usize, params: &SamplingParams) -> Result<bool> {
        let words = params.bad_words_token_ids();
        if words.is_empty() {
            self.num_bad_words.host[slot] = 0;
            return Ok(false);
        }
        if words.len() > MAX_NUM_BAD_WORDS {
            return Err(Error::new(format!(
                "Too many bad words: {}. The max number is {MAX_NUM_BAD_WORDS}.",
                words.len()
            )));
        }
        let mut flattened: Vec<i32> = Vec::new();
        let mut offsets: Vec<i32> = vec![0];
        for word in words {
            for &t in word {
                flattened.push(
                    i32::try_from(t)
                        .map_err(|_| Error::new(format!("token id {t} out of range")))?,
                );
            }
            offsets.push(i32_of(flattened.len())?);
        }
        if flattened.len() > MAX_BAD_WORDS_TOTAL_TOKENS {
            return Err(Error::new(format!(
                "Too many total bad word tokens: {}. The max is {MAX_BAD_WORDS_TOTAL_TOKENS}.",
                flattened.len()
            )));
        }
        self.bad_word_token_ids.stage(slot, 0, flattened)?;
        self.bad_word_offsets.stage(slot, 0, offsets)?;
        self.num_bad_words.host[slot] = i32_of(words.len())?;
        Ok(true)
    }

    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.num_bad_words.upload()?;
        self.bad_word_token_ids.apply()?;
        self.bad_word_offsets.apply()
    }

    /// `apply`: `logits` (float32) in place.
    pub fn apply(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        rows: &StepRows,
        requests: &RequestTokens,
    ) -> Result<()> {
        let max_num_bad_words = rows
            .slots
            .iter()
            .map(|&s| self.num_bad_words.host[s])
            .max()
            .unwrap_or(0);
        if max_num_bad_words == 0 {
            // No request uses bad words. Skip the kernel launch.
            return Ok(());
        }
        let num_rows = logits.sizes()?[0];
        let token_ids = self.bad_word_token_ids.gpu();
        let offsets = self.bad_word_offsets.gpu();
        let all_token_ids = requests.all_token_ids.gpu();
        rt.triton(
            BAD_WORDS,
            [
                grid_dim(num_rows)?,
                grid_dim(i64::from(max_num_bad_words))?,
                1,
            ],
            &[
                TritonArg::Tensor(logits),
                TritonArg::Int(logits.strides()?[0]),
                TritonArg::Tensor(&rows.expanded_idx_mapping),
                TritonArg::Tensor(token_ids),
                TritonArg::Int(token_ids.strides()?[0]),
                TritonArg::Tensor(offsets),
                TritonArg::Int(offsets.strides()?[0]),
                TritonArg::Tensor(self.num_bad_words.gpu()),
                TritonArg::Tensor(all_token_ids),
                TritonArg::Int(all_token_ids.strides()?[0]),
                TritonArg::Tensor(requests.prompt_len.gpu()),
                TritonArg::Tensor(&requests.total_len),
                TritonArg::Tensor(&rows.input_ids),
                TritonArg::Tensor(&rows.expanded_local_pos),
            ],
        )
    }
}
