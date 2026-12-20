// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Temperature, min-p and Gumbel-max sampling
//! (`v1/worker/gpu/sample/gumbel.py`, `min_p.py`). The Gumbel noise is a
//! counter-based hash of the request seed, the position and the vocabulary
//! index, so a seeded request samples the same token wherever it runs.

use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};

const TEMPERATURE: &str = "vllm.v1.worker.gpu.sample.gumbel._temperature_kernel";
const MIN_P: &str = "vllm.v1.worker.gpu.sample.min_p._min_p_kernel";
const GUMBEL_SAMPLE: &str = "vllm.v1.worker.gpu.sample.gumbel._gumbel_sample_kernel";
const GUMBEL_COMBINE: &str = "vllm.v1.worker.gpu.sample.gumbel._gumbel_combine_kernel";
/// `apply_temperature`'s vocabulary block.
const TEMPERATURE_BLOCK: i64 = 8192;
/// `apply_min_p`'s vocabulary block.
const MIN_P_BLOCK: i64 = 1024;
/// `gumbel_sample`'s vocabulary block.
const SAMPLE_BLOCK: i64 = 1024;

pub(crate) fn rows_and_vocab(logits: &Tensor) -> Result<(i64, i64)> {
    match logits.sizes()?[..] {
        [rows, vocab] => Ok((rows, vocab)),
        _ => Err(Error::new("logits must be [rows, vocab]")),
    }
}

/// `apply_temperature(logits, expanded_idx_mapping, temperature)`: divides
/// each float32 row in place by its request's temperature (rows at 0 or 1
/// stay).
pub fn apply_temperature(
    rt: &Runtime,
    logits: &Tensor,
    expanded_idx_mapping: &Tensor,
    temperature: &Tensor,
) -> Result<()> {
    let (rows, vocab_size) = rows_and_vocab(logits)?;
    rt.triton(
        TEMPERATURE,
        [
            grid_dim(rows)?,
            grid_dim(cdiv(vocab_size, TEMPERATURE_BLOCK))?,
            1,
        ],
        &[
            TritonArg::Tensor(logits),
            TritonArg::Int(logits.strides()?[0]),
            TritonArg::Tensor(expanded_idx_mapping),
            TritonArg::Tensor(temperature),
            TritonArg::Int(vocab_size),
            TritonArg::Int(TEMPERATURE_BLOCK),
        ],
    )
}

/// `apply_min_p(logits, expanded_idx_mapping, min_p)`: sets the logits
/// below `max + log(min_p)` to -inf in place.
pub fn apply_min_p(
    rt: &Runtime,
    logits: &Tensor,
    expanded_idx_mapping: &Tensor,
    min_p: &Tensor,
) -> Result<()> {
    let (rows, vocab_size) = rows_and_vocab(logits)?;
    rt.triton(
        MIN_P,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(logits),
            TritonArg::Int(logits.strides()?[0]),
            TritonArg::Tensor(expanded_idx_mapping),
            TritonArg::Tensor(min_p),
            TritonArg::Int(vocab_size),
            TritonArg::Int(MIN_P_BLOCK),
        ],
    )
}

/// `gumbel_sample(logits, expanded_idx_mapping, temperature, seeds, pos,
/// apply_temperature=False, is_drafting=False)` without a logits cache or
/// bias: the int64 token of each logits row. `temperature` (float32) and
/// `seeds` (int64) are per request slot, `expanded_idx_mapping` maps each
/// row to its slot, `pos` (int64) is each row's position. A row whose
/// request has temperature 0 takes the first maximum.
pub fn gumbel_sample(
    rt: &Runtime,
    logits: &Tensor,
    expanded_idx_mapping: &Tensor,
    temperature: &Tensor,
    seeds: &Tensor,
    pos: &Tensor,
) -> Result<Tensor> {
    let (rows, vocab_size) = rows_and_vocab(logits)?;
    let device = rt.device();
    let num_blocks = cdiv(vocab_size, SAMPLE_BLOCK);
    let local_argmax = Tensor::empty(&[rows, num_blocks], DType::I64, device)?;
    let local_max = Tensor::empty(&[rows, num_blocks], DType::F32, device)?;
    // .contiguous() of the non-strided inputs.
    let expanded_idx_mapping = ops::contiguous(expanded_idx_mapping)?;
    let pos = ops::contiguous(pos)?;
    rt.triton(
        GUMBEL_SAMPLE,
        [grid_dim(rows)?, grid_dim(num_blocks)?, 1],
        &[
            TritonArg::Tensor(&local_argmax),
            TritonArg::Int(local_argmax.strides()?[0]),
            TritonArg::Tensor(&local_max),
            TritonArg::Int(local_max.strides()?[0]),
            // logits cache, its strides, column, source, source stride and
            // row mapping
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::Int(0),
            TritonArg::None,
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::None,
            TritonArg::Tensor(logits),
            TritonArg::Int(logits.strides()?[0]),
            // bias and its stride
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::Tensor(&expanded_idx_mapping),
            TritonArg::Tensor(seeds),
            TritonArg::Tensor(&pos),
            TritonArg::Tensor(temperature),
            TritonArg::Int(vocab_size),
            TritonArg::Int(SAMPLE_BLOCK),
            // IS_DRAFTING, APPLY_TEMPERATURE, USE_FP64, PER_TOKEN_COL, HAS_BIAS
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
        ],
    )?;
    let sampled = Tensor::empty(&[rows], DType::I64, device)?;
    rt.triton(
        GUMBEL_COMBINE,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(&local_argmax),
            TritonArg::Int(local_argmax.strides()?[0]),
            TritonArg::Tensor(&local_max),
            TritonArg::Int(local_max.strides()?[0]),
            TritonArg::Tensor(&sampled),
            TritonArg::Int(num_blocks),
            TritonArg::Int(next_power_of_2(num_blocks)),
        ],
    )?;
    Ok(sampled)
}
