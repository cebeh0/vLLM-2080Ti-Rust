// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Token selection and logprobs of the GPU model runner's `Sampler`
//! (`v1/worker/gpu/sample/{sampler,gumbel,logprob}.py`) on logits that need
//! no processing: `gumbel_sample` without temperature (a request at
//! temperature 0 takes the plain argmax, the first maximum), and
//! `compute_topk_scores` without per-request logprob token ids, with the
//! logprobs of the raw logits (`logprobs_mode` `raw_logprobs`). Logits
//! processing for sampled requests (temperature, top-k/top-p, penalties)
//! is not part of this module.

use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};

const GUMBEL_SAMPLE: &str = "vllm.v1.worker.gpu.sample.gumbel._gumbel_sample_kernel";
const GUMBEL_COMBINE: &str = "vllm.v1.worker.gpu.sample.gumbel._gumbel_combine_kernel";
const TOPK_LOG_SOFTMAX: &str = "vllm.v1.worker.gpu.sample.logprob._topk_log_softmax_kernel";
const RANKS: &str = "vllm.v1.worker.gpu.sample.logprob._ranks_kernel";
/// `gumbel_sample`'s vocabulary block.
const SAMPLE_BLOCK: i64 = 1024;
/// `compute_token_logprobs`'s vocabulary block and largest top-k block.
const LOGPROB_BLOCK: i64 = 1024;
const MAX_TOPK_BLOCK: i64 = 1024;
/// `_ranks_kernel`'s vocabulary block.
const RANKS_BLOCK: i64 = 8192;

/// `gumbel_sample(logits, expanded_idx_mapping, temperature, seeds, pos,
/// apply_temperature=False, is_drafting=False)` without a logits cache or
/// bias: the int64 token of each logits row. `temperature` (float32) and
/// `seeds` (int64) are per request state, `expanded_idx_mapping` maps each
/// row to its request state, `pos` (int64) is each row's position.
pub fn gumbel_sample(
    rt: &Runtime,
    logits: &Tensor,
    expanded_idx_mapping: &Tensor,
    temperature: &Tensor,
    seeds: &Tensor,
    pos: &Tensor,
) -> Result<Tensor> {
    let [rows, vocab_size] = logits.sizes()?[..] else {
        return Err(Error::new("logits must be [rows, vocab]"));
    };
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

/// `LogprobsTensors` of a step: per logits row the sampled token and the
/// top tokens, their logprobs, and the rank of the sampled token.
#[derive(Debug)]
pub struct Logprobs {
    /// int64 `[rows, 1 + num_logprobs]`: the sampled token, then the top
    /// tokens by logit.
    pub token_ids: Tensor,
    /// float32 `[rows, 1 + num_logprobs]`.
    pub logprobs: Tensor,
    /// int64 `[rows]`: how many logits are at least the sampled token's.
    pub ranks: Tensor,
}

/// `compute_topk_scores(logits, num_logprobs, sampled)` without
/// per-request logprob token ids, in the raw-logprobs mode.
pub fn compute_topk_scores(
    rt: &Runtime,
    logits: &Tensor,
    num_logprobs: i64,
    sampled: &Tensor,
) -> Result<Logprobs> {
    if num_logprobs < 0 {
        return Err(Error::new(format!("{num_logprobs} logprobs")));
    }
    let [rows, vocab_size] = logits.sizes()?[..] else {
        return Err(Error::new("logits must be [rows, vocab]"));
    };
    let first = ops::unsqueeze(sampled, -1)?;
    let token_ids = if num_logprobs > 0 {
        let (_, top) = ops::topk(logits, num_logprobs, -1)?;
        ops::cat(&[&first, &top], 1)?
    } else {
        first
    };
    // compute_token_logprobs
    let token_ids = ops::to_dtype(&token_ids, DType::I64)?;
    let columns = 1 + num_logprobs;
    let logprobs = Tensor::empty(&[rows, columns], DType::F32, rt.device())?;
    rt.triton(
        TOPK_LOG_SOFTMAX,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(&logprobs),
            TritonArg::Tensor(logits),
            TritonArg::Int(logits.strides()?[0]),
            TritonArg::Tensor(&token_ids),
            TritonArg::Int(token_ids.strides()?[0]),
            TritonArg::Int(columns),
            TritonArg::Int(vocab_size),
            TritonArg::Int(LOGPROB_BLOCK),
            TritonArg::Int(next_power_of_2(columns).min(MAX_TOPK_BLOCK)),
        ],
    )?;
    let ranks = Tensor::empty(&[rows], DType::I64, rt.device())?;
    rt.triton(
        RANKS,
        [grid_dim(rows)?, 1, 1],
        &[
            TritonArg::Tensor(&ranks),
            TritonArg::Tensor(logits),
            TritonArg::Int(logits.strides()?[0]),
            TritonArg::Tensor(sampled),
            TritonArg::Int(vocab_size),
            TritonArg::Int(RANKS_BLOCK),
        ],
    )?;
    Ok(Logprobs {
        token_ids,
        logprobs,
        ranks,
    })
}
