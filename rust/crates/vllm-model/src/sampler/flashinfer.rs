// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! vLLM's FlashInfer sampler (`flashinfer_sample` of
//! `v1/sample/ops/topk_topp_sampler.py`) over FlashInfer 0.7.3's `sampling`
//! module: top-k and/or top-p rejection sampling with `deterministic=True`.
//!
//! FlashInfer draws its Philox seed and offset from torch's default CUDA
//! generator (`get_seed_and_offset`) and advances the offset by the
//! numbers it consumes, rounded up to 4. The port keeps that state in a
//! [`PhiloxGenerator`] of its own; the reference's generator also advances
//! for its warmup and any other random torch op on the device, so the two
//! offsets agree only when both start from the same state
//! (`docs/rust-port/FINDINGS-PHASE3.md`, decision 1).

use std::cell::RefCell;
use std::collections::HashMap;

use vllm_sys::flashinfer::{self, FlashInferModule};
use vllm_sys::tvm::{TvmArg, TvmFunction};
use vllm_sys::{Arg, DType, Device, Error, Result, Tensor};

use super::gumbel::rows_and_vocab;
use crate::ops;

/// `flashinfer.topk._ROW_STATES_NBYTES`.
pub(crate) const ROW_STATES_NBYTES: i64 = 1024 * 1024;

/// The state `(seed, offset)` of a torch CUDA generator, as FlashInfer
/// reads and advances it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhiloxGenerator {
    pub seed: i64,
    pub offset: i64,
}

impl PhiloxGenerator {
    /// `torch.manual_seed(seed)`: offset 0.
    pub fn new(seed: i64) -> Self {
        Self { seed, offset: 0 }
    }

    /// `get_seed_and_offset(increment)`: the current state, then the offset
    /// moves past `increment` numbers rounded up to a multiple of 4.
    pub fn reserve(&mut self, increment: i64) -> (i64, i64) {
        let current = (self.seed, self.offset);
        self.offset += (increment + 3) / 4 * 4;
        current
    }
}

thread_local! {
    /// The module's functions, loaded on first use (FlashInfer modules stay
    /// on the thread that loaded them).
    static SAMPLING: RefCell<HashMap<&'static str, TvmFunction>> = RefCell::new(HashMap::new());
}

fn call(name: &'static str, args: &[TvmArg<'_>]) -> Result<()> {
    SAMPLING.with(|cell| -> Result<()> {
        let mut functions = cell.borrow_mut();
        if !functions.contains_key(name) {
            let function = flashinfer::load(FlashInferModule::Sampling)?.function(name)?;
            functions.insert(name, function);
        }
        functions
            .get(name)
            .ok_or_else(|| Error::new(format!("{name} did not load")))?
            .call(args)
            .map(drop)
    })
}

/// The FlashInfer sampler's buffers and random state.
#[derive(Debug)]
pub struct FlashInferSampler {
    pub generator: PhiloxGenerator,
    /// `_get_row_states_buffer("top_k_mask_logits_row_states")`: zeroed
    /// once, left zeroed by every launch.
    row_states: Option<Tensor>,
}

/// `torch.softmax(x, dim=-1, dtype=dtype)`.
fn softmax(x: &Tensor, dtype: Option<DType>) -> Result<Tensor> {
    let dtype = dtype.map_or(Arg::None, Arg::ScalarType);
    ops::call_tensor(
        "aten::softmax",
        "int",
        &[Arg::Tensor(x), Arg::Int(-1), dtype],
    )
}

impl FlashInferSampler {
    pub fn new(generator: PhiloxGenerator) -> Self {
        Self {
            generator,
            row_states: None,
        }
    }

    /// `flashinfer_sample(logits, k, p)`: the int64 token of each float32
    /// logits row. `k` is int32 and `p` float32, one value per row; at
    /// least one of them is given.
    pub fn sample(
        &mut self,
        logits: &Tensor,
        k: Option<&Tensor>,
        p: Option<&Tensor>,
    ) -> Result<Tensor> {
        let device = logits.device()?;
        let samples = match (k, p) {
            (None, None) => return Err(Error::new("FlashInfer sampling without top-k or top-p")),
            (None, Some(p)) => {
                let probs = softmax(logits, Some(DType::F32))?;
                self.top_p_sampling_from_probs(&probs, p, device)?
            }
            (Some(k), None) => {
                let probs = softmax(logits, Some(DType::F32))?;
                self.top_k_sampling_from_probs(&probs, k, device)?
            }
            (Some(k), Some(p)) => {
                // top_k_top_p_sampling_from_logits, filter order
                // "top_k_first" without top_k_max: mask, softmax, top-p.
                let masked = self.top_k_mask_logits(logits, k, device)?;
                let probs = softmax(&masked, None)?;
                self.top_p_sampling_from_probs(&probs, p, device)?
            }
        };
        ops::to_dtype(&ops::view(&samples, &[-1])?, DType::I64)
    }

    fn top_k_mask_logits(&mut self, logits: &Tensor, k: &Tensor, device: Device) -> Result<Tensor> {
        if self.row_states.is_none() {
            self.row_states = Some(ops::full(&[ROW_STATES_NBYTES], 0.0, DType::U8, device)?);
        }
        let row_states = self
            .row_states
            .as_ref()
            .ok_or_else(|| Error::new("row states missing"))?;
        let k = ops::to_dtype(k, DType::I32)?;
        let mask_logits = ops::empty_like(logits)?;
        call(
            "top_k_mask_logits",
            &[
                TvmArg::Tensor(logits),
                TvmArg::Tensor(&mask_logits),
                TvmArg::Tensor(&k),
                TvmArg::Int(0),
                TvmArg::Tensor(row_states),
            ],
        )?;
        Ok(mask_logits)
    }

    fn outputs(rows: i64, device: Device) -> Result<(Tensor, Tensor)> {
        Ok((
            Tensor::empty(&[rows], DType::I32, device)?,
            Tensor::empty(&[rows], DType::Bool, device)?,
        ))
    }

    fn top_p_sampling_from_probs(
        &mut self,
        probs: &Tensor,
        p: &Tensor,
        device: Device,
    ) -> Result<Tensor> {
        let (rows, _) = rows_and_vocab(probs)?;
        let probs = ops::to_dtype(probs, DType::F32)?;
        let p = ops::to_dtype(p, DType::F32)?;
        let (samples, valid) = Self::outputs(rows, device)?;
        let (seed, offset) = self.generator.reserve(rows * 32);
        call(
            "top_p_sampling_from_probs",
            &[
                TvmArg::Tensor(&probs),
                TvmArg::Tensor(&samples),
                TvmArg::Tensor(&valid),
                TvmArg::None,
                TvmArg::Tensor(&p),
                TvmArg::Float(0.0),
                TvmArg::Bool(true),
                TvmArg::None,
                TvmArg::Int(seed),
                TvmArg::None,
                TvmArg::Int(offset),
            ],
        )?;
        Ok(samples)
    }

    fn top_k_sampling_from_probs(
        &mut self,
        probs: &Tensor,
        k: &Tensor,
        device: Device,
    ) -> Result<Tensor> {
        let (rows, _) = rows_and_vocab(probs)?;
        let probs = ops::to_dtype(probs, DType::F32)?;
        let k = ops::to_dtype(k, DType::I32)?;
        let (samples, valid) = Self::outputs(rows, device)?;
        let (seed, offset) = self.generator.reserve(rows * 32);
        call(
            "top_k_sampling_from_probs",
            &[
                TvmArg::Tensor(&probs),
                TvmArg::Tensor(&samples),
                TvmArg::Tensor(&valid),
                TvmArg::None,
                TvmArg::Tensor(&k),
                TvmArg::Int(0),
                TvmArg::Bool(true),
                TvmArg::None,
                TvmArg::Int(seed),
                TvmArg::None,
                TvmArg::Int(offset),
            ],
        )?;
        Ok(samples)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_offset_advances_by_multiples_of_four() {
        let mut g = PhiloxGenerator::new(0);
        assert_eq!(g.reserve(32), (0, 0));
        assert_eq!(g.reserve(1), (0, 32));
        assert_eq!(g.reserve(5), (0, 36));
        assert_eq!(g.offset, 44);
    }
}
