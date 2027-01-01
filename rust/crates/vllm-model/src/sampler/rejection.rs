// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Speculative decoding's sampler (`v1/worker/gpu/spec_decode/
//! rejection_sampler.py` and `rejection_sampler_utils.py`) as the route
//! configures it: one-hot drafts without draft logits, the `standard`
//! method (no block verification, no FLy, no synthetic rates), no adaptive
//! verification, no watermark, float32 noise.
//!
//! A request's logits rows are the token before its drafts and the drafts.
//! The rows go through the same stages as in [`Sampler::sample`], top-k and
//! top-p included, where a row counts the drafts up to itself as output. A
//! greedy request accepts a draft that is its row's argmax. A sampled one
//! accepts it with the probability its row gives it, decided by the noise
//! its seed gives for the position, and otherwise draws from the row
//! without the rejected token. The first rejected draft ends the request's
//! step; behind the last accepted one a further token is drawn.
//!
//! The runner takes this path for the whole batch as soon as one request
//! has drafts, so rows of prompts and of requests without drafts go through
//! it too.

use std::ops::Range;

use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::{DType, Error, Result, Tensor};

use super::buffers::len_i64;
use super::gumbel::rows_and_vocab;
use super::logprob::{compute_topk_scores, Logprobs, TokenIdColumns};
use super::topk_topp;
use super::{Sampler, StepRows};
use crate::input_batch::{expand_idx_mapping, num_sampled_and_rejected, InputBatch};
use crate::ops;
use crate::runtime::{cdiv, grid_dim, next_power_of_2, Runtime};

const GATHER_DRAFTS: &str =
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler._gather_draft_sampled_kernel";
const FLATTEN_SAMPLED: &str =
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler._flatten_sampled_kernel";
const LOGITS_STATS: &str =
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._compute_local_logits_stats_kernel";
const REJECTION: &str = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._rejection_kernel";
const RESAMPLE: &str = "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._resample_kernel";
const INSERT_RESAMPLED: &str =
    "vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils._insert_resampled_kernel";

/// `gather_draft_sampled`'s `BLOCK_SIZE`.
const GATHER_BLOCK: i64 = 1024;
/// `rejection_sample`'s `VOCAB_BLOCK_SIZE` and `RESAMPLE_BLOCK_SIZE`.
const VOCAB_BLOCK: i64 = 8192;
const RESAMPLE_BLOCK: i64 = 1024;
/// `SpeculativeConfig.fly_entropy_threshold`'s default. The kernel takes it
/// but reads it only with FLy.
const FLY_ENTROPY_THRESHOLD: f64 = 0.3;
/// `get_max_chunk_logits`: the bytes of processed logits the reference
/// verifies at a time.
const MAX_CHUNK_BYTES: i64 = 1 << 30;

/// `SamplerOutput` of a step with drafts.
#[derive(Debug)]
pub struct VerifiedOutput {
    /// int64 `[requests, 1 + num_spec_tokens]`: the output tokens, the
    /// accepted drafts and the token after them. What is behind a request's
    /// `num_sampled` is undefined.
    pub sampled: Tensor,
    /// int32 `[requests]`; 0 for a chunk that does not end its prompt.
    pub num_sampled: Tensor,
    /// The sampler's own `sampled` and `num_sampled` when a request's output
    /// was forced; the latter also counts the token of a chunk.
    pub drawn: Option<(Vec<i64>, Vec<i32>)>,
    /// int32 `[requests]`: the drafts to take back.
    pub num_rejected: Tensor,
    /// The logprobs of every row, for the requests' tokens as
    /// [`Logprobs::rows_of`] tells.
    pub logprobs: Option<Logprobs>,
    /// The logits the drafts were verified on: the raw logits when no
    /// request needs processing, else float32 after all stages.
    pub processed_logits: Tensor,
    /// The drafts as verified, int32 `[rows]`: per row its token, -1 where
    /// the step had only a placeholder.
    pub draft_sampled: Tensor,
    /// int64 `[rows]`: the rows' positions.
    pub pos: Tensor,
    /// `skip_masked_vocab_blocks`: whether a request can have masked logits.
    pub may_mask: bool,
}

/// Checks that `rows` logits rows, the requests' ones at `cu`
/// (`cu_num_logits`), are what a sampler for `num_spec` drafts verifies.
fn check_rows(num_reqs: usize, cu: &[i32], rows: i64, vocab: i64, num_spec: usize) -> Result<()> {
    if num_spec == 0 {
        return Err(Error::new("drafts for a sampler without them"));
    }
    let ends = cu.first() == Some(&0)
        && cu.len() == num_reqs + 1
        && cu.last().map(|&n| i64::from(n)) == Some(rows);
    let most = len_i64(num_spec)? + 1;
    let each = cu
        .windows(2)
        .all(|w| (1..=most).contains(&(i64::from(w[1]) - i64::from(w[0]))));
    if num_reqs == 0 || !ends || !each {
        return Err(Error::new(format!(
            "{rows} logits rows for {num_reqs} requests at {cu:?}, with at most {num_spec} drafts \
             each"
        )));
    }
    // _verify_in_chunks: the route's largest batch is far below one chunk.
    let limit = (MAX_CHUNK_BYTES / (vocab * 4)).max(1);
    if rows > limit {
        return Err(Error::new(format!(
            "{rows} logits rows; the reference verifies more than {limit} in chunks, which the \
             port does not"
        )));
    }
    Ok(())
}

/// A tensor and its row stride, as the kernels take them.
fn with_stride(t: &Tensor) -> Result<[TritonArg<'_>; 2]> {
    Ok([TritonArg::Tensor(t), TritonArg::Int(t.strides()?[0])])
}

/// The absent draft logits: pointer, strides and row mapping.
const NO_DRAFT_LOGITS: [TritonArg<'static>; 4] = [
    TritonArg::None,
    TritonArg::Int(0),
    TritonArg::Int(0),
    TritonArg::None,
];

fn one_warp() -> TritonOptions {
    TritonOptions {
        num_warps: 1,
        ..TritonOptions::default()
    }
}

/// `rejection_sample`'s inputs besides the logits and the rows.
struct Verification<'a> {
    /// int32 `[requests + 1]`.
    cu_num_logits: &'a Tensor,
    temperature: &'a Tensor,
    seeds: &'a Tensor,
    num_spec: i64,
    skip_masked_blocks: bool,
}

/// `rejection_sample` with one-hot drafts: `(sampled, num_sampled)`.
/// `rows.input_ids` are the drafts.
fn rejection_sample(
    rt: &Runtime,
    logits: &Tensor,
    rows: &StepRows,
    v: &Verification<'_>,
) -> Result<(Tensor, Tensor)> {
    let device = rt.device();
    let num_reqs = rows.idx_mapping.sizes()?[0];
    let (num_logits, vocab_size) = rows_and_vocab(logits)?;
    let empty = |sizes: &[i64], dtype| Tensor::empty(sizes, dtype, device);
    let draft_sampled = TritonArg::Tensor(&rows.input_ids);
    let expanded_idx_mapping = TritonArg::Tensor(&rows.expanded_idx_mapping);
    let cu_num_logits = TritonArg::Tensor(v.cu_num_logits);
    let temperature = TritonArg::Tensor(v.temperature);
    let seeds = TritonArg::Tensor(v.seeds);
    let pos = TritonArg::Tensor(&rows.pos);
    let logits = with_stride(logits)?;

    // Per block of the vocabulary the argmax (greedy requests), the maximum
    // and the softmax sum (the others). The draft's stay unwritten.
    let blocks = cdiv(vocab_size, VOCAB_BLOCK);
    let local_argmax = empty(&[num_logits, blocks], DType::I64)?;
    let local_max = empty(&[num_logits, blocks], DType::F32)?;
    let local_sumexp = empty(&[num_logits, blocks], DType::F32)?;
    let draft_max = empty(&[num_logits, blocks], DType::F32)?;
    let draft_sumexp = empty(&[num_logits, blocks], DType::F32)?;
    let local_argmax = with_stride(&local_argmax)?;
    let local_max = with_stride(&local_max)?;
    let local_sumexp = with_stride(&local_sumexp)?;
    let draft_max = with_stride(&draft_max)?;
    let draft_sumexp = with_stride(&draft_sumexp)?;
    let args = [
        &local_argmax[..],
        &local_max,
        &local_sumexp,
        &draft_max,
        &draft_sumexp,
        &logits,
        &NO_DRAFT_LOGITS,
        &[
            expanded_idx_mapping,
            TritonArg::Tensor(&rows.expanded_local_pos),
            temperature,
            TritonArg::Int(vocab_size),
            TritonArg::Int(num_logits),
            TritonArg::Int(VOCAB_BLOCK),
            // HAS_DRAFT_LOGITS
            TritonArg::Bool(false),
        ],
    ]
    .concat();
    rt.triton(
        LOGITS_STATS,
        [grid_dim(num_logits)?, grid_dim(blocks)?, 1],
        &args,
    )?;

    // Which drafts hold. The logsumexps, each as its maximum and the rest, are
    // for draft logits; without them the next kernel does not read them.
    let sampled = empty(&[num_reqs, v.num_spec + 1], DType::I64)?;
    let num_sampled = empty(&[num_reqs], DType::I32)?;
    let rejected_logsumexp = empty(&[num_reqs, 2], DType::F32)?;
    let draft_rejected_logsumexp = empty(&[num_reqs, 2], DType::F32)?;
    let args = [
        &with_stride(&sampled)?[..],
        &[
            TritonArg::Tensor(&num_sampled),
            TritonArg::Tensor(&rejected_logsumexp),
            TritonArg::Tensor(&draft_rejected_logsumexp),
        ],
        &logits,
        &local_argmax,
        &local_max,
        &local_sumexp,
        &[draft_sampled],
        &NO_DRAFT_LOGITS,
        &draft_max,
        &draft_sumexp,
        &[
            cu_num_logits,
            TritonArg::Tensor(&rows.idx_mapping),
            temperature,
            seeds,
            pos,
            // synthetic rates, cumulative log p, local residual mass and its
            // stride, FLy entropy
            TritonArg::None,
            TritonArg::None,
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::None,
            TritonArg::Float(FLY_ENTROPY_THRESHOLD),
            TritonArg::Int(blocks),
            TritonArg::Int(next_power_of_2(blocks)),
            // HAS_DRAFT_LOGITS, SYNTHETIC_MODE, USE_BLOCK_VERIFICATION,
            // FLY_WINDOW_SIZE
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Int(0),
        ],
    ]
    .concat();
    let one_per_request = [grid_dim(num_reqs)?, 1, 1];
    rt.triton_with(REJECTION, one_per_request, &args, one_warp())?;

    // The token after the accepted drafts, by Gumbel noise per block.
    let resample_blocks = cdiv(vocab_size, RESAMPLE_BLOCK);
    let resampled_argmax = empty(&[num_reqs, resample_blocks], DType::I64)?;
    let resampled_max = empty(&[num_reqs, resample_blocks], DType::F32)?;
    let resampled_argmax = with_stride(&resampled_argmax)?;
    let resampled_max = with_stride(&resampled_max)?;
    let args = [
        &resampled_argmax[..],
        &resampled_max,
        &logits,
        &[TritonArg::Tensor(&rejected_logsumexp)],
        &NO_DRAFT_LOGITS,
        &[
            TritonArg::Tensor(&draft_rejected_logsumexp),
            TritonArg::Tensor(&num_sampled),
            cu_num_logits,
            expanded_idx_mapping,
            draft_sampled,
            temperature,
            seeds,
            pos,
            // cumulative log p; the watermark's contexts, their stride, the
            // requests with one, the rows without, its key
            TritonArg::None,
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::None,
            TritonArg::None,
            TritonArg::Int(0),
            TritonArg::Int(0),
            TritonArg::Int(vocab_size),
            TritonArg::Int(RESAMPLE_BLOCK),
            // HAS_DRAFT_LOGITS, USE_FP64, USE_BLOCK_VERIFICATION,
            // CONTEXT_WIDTH, WATERMARK, DEDUPLICATE_CONTEXTS
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            TritonArg::Int(1),
            TritonArg::Bool(false),
            TritonArg::Bool(false),
            // SKIP_MASKED_BLOCKS
            TritonArg::Bool(v.skip_masked_blocks),
        ],
    ]
    .concat();
    rt.triton(
        RESAMPLE,
        [grid_dim(num_reqs)?, grid_dim(resample_blocks)?, 1],
        &args,
    )?;
    let args = [
        &with_stride(&sampled)?[..],
        &[TritonArg::Tensor(&num_sampled)],
        &resampled_argmax,
        &resampled_max,
        &[
            TritonArg::Int(resample_blocks),
            cu_num_logits,
            expanded_idx_mapping,
            temperature,
            TritonArg::Int(next_power_of_2(resample_blocks)),
        ],
    ]
    .concat();
    rt.triton_with(INSERT_RESAMPLED, one_per_request, &args, one_warp())?;
    Ok((sampled, num_sampled))
}

/// `_trace_replay_verified_kernel` for one request: writes the output its
/// forced tokens make of a step to `out` and returns their number. A draft
/// holds if it is the forced token of its place.
fn force_output(forced: &[i64], drafts: &[i32], out: &mut [i64]) -> i32 {
    let mut n = 0;
    for (i, (&token, out)) in forced.iter().zip(out).enumerate() {
        *out = token;
        n += 1;
        if drafts.get(i).map(|&draft| i64::from(draft)) != Some(token) {
            break;
        }
    }
    n
}

/// `apply_trace_tokens_to_verified`: puts the forced output of the requests
/// that have one in place of theirs in `sampled` and `num_sampled`. Returns
/// what the sampler drew, if any has.
fn force_verified(
    sampled: &Tensor,
    num_sampled: &Tensor,
    draft_sampled: &Tensor,
    cu: &[i32],
    forced: &[&[i64]],
) -> Result<Option<(Vec<i64>, Vec<i32>)>> {
    if forced.iter().all(|forced| forced.is_empty()) {
        return Ok(None);
    }
    let drawn = (sampled.to_vec::<i64>()?, num_sampled.to_vec::<i32>()?);
    let drafts = draft_sampled.to_vec::<i32>()?;
    let (mut tokens, mut counts) = drawn.clone();
    if forced.len() != counts.len() {
        return Err(Error::new(format!(
            "forced tokens for {} of {} requests",
            forced.len(),
            counts.len()
        )));
    }
    let width = tokens.len() / counts.len();
    let requests = tokens.chunks_mut(width).zip(&mut counts).zip(cu.windows(2));
    for (((out, count), rows), forced) in requests.zip(forced) {
        if !forced.is_empty() {
            // The first row is the token's before the drafts.
            *count = force_output(forced, &drafts[rows[0] as usize + 1..rows[1] as usize], out);
        }
    }
    let device = sampled.device()?;
    let write = |t: &Tensor, new: &Tensor| ops::copy_(t, new, false);
    write(
        sampled,
        &Tensor::from_slice(&tokens, &sampled.sizes()?, device)?,
    )?;
    write(
        num_sampled,
        &Tensor::from_slice(&counts, &num_sampled.sizes()?, device)?,
    )?;
    Ok(Some(drawn))
}

impl Logprobs {
    /// `slice_request`: the rows of the `num_tokens` tokens that request
    /// `request` of the batch got in the step.
    pub fn rows_of(&self, request: usize, num_tokens: usize) -> Result<Range<usize>> {
        let first = match &self.first_rows {
            None => Some(request),
            Some(first) => first.get(request).copied(),
        }
        .ok_or_else(|| Error::new(format!("no logprobs for request {request} of the batch")))?;
        Ok(first..first + num_tokens)
    }
}

impl Sampler {
    /// `RejectionSampler.__call__`: verifies the drafts of `batch` on the
    /// `logits` `[rows, vocab]` of the step. `forced` holds per request the
    /// rest of its forced output, if it has any; empty when no request does.
    pub fn verify(
        &mut self,
        rt: &Runtime,
        logits: &Tensor,
        batch: &InputBatch,
        forced: &[&[i64]],
    ) -> Result<VerifiedOutput> {
        let (num_logits, vocab_size) = rows_and_vocab(logits)?;
        let cu = &batch.cu_num_logits;
        check_rows(
            batch.slots.len(),
            cu,
            num_logits,
            vocab_size,
            self.num_spec_tokens,
        )?;
        let num_spec = len_i64(self.num_spec_tokens)?;
        let device = rt.device();
        let cu_num_logits = &batch.cu_num_logits_gpu;
        let (expanded_idx_mapping, expanded_local_pos) = expand_idx_mapping(
            rt,
            &batch.idx_mapping,
            num_logits,
            cu_num_logits,
            num_spec + 1,
        )?;

        // gather_draft_sampled: a draft within the prefill is a placeholder.
        let draft_sampled = Tensor::empty(&[num_logits], DType::I32, device)?;
        let pos = Tensor::empty(&[num_logits], DType::I64, device)?;
        rt.triton(
            GATHER_DRAFTS,
            [grid_dim(cdiv(num_logits, GATHER_BLOCK))?, 1, 1],
            &[
                TritonArg::Tensor(&draft_sampled),
                TritonArg::Tensor(&pos),
                TritonArg::Tensor(&batch.input_ids),
                TritonArg::Tensor(&batch.positions),
                TritonArg::Tensor(&batch.logits_indices),
                TritonArg::Tensor(&expanded_idx_mapping),
                TritonArg::Tensor(&expanded_local_pos),
                TritonArg::Tensor(self.requests.prefill_len.gpu()),
                TritonArg::Int(num_logits),
                TritonArg::Int(GATHER_BLOCK),
            ],
        )?;
        let rows = StepRows {
            slots: batch.slots.clone(),
            idx_mapping: batch.idx_mapping.shallow_clone()?,
            expanded_idx_mapping,
            expanded_local_pos,
            pos,
            input_ids: draft_sampled,
        };

        let processed = self.apply_sampling_params(rt, logits, &rows)?;
        let (top_k, top_p, has_topp_only_rows) =
            self.states
                .get_top_k_top_p(&rows.expanded_idx_mapping, &rows.slots, vocab_size)?;
        let processed = topk_topp::apply_top_k_top_p(
            rt,
            &mut self.topk_topp,
            &processed,
            top_k.as_ref(),
            top_p.as_ref(),
            has_topp_only_rows,
        )?;
        let may_mask = rows.slots.iter().any(|&s| self.may_mask_logits[s]);
        let (sampled, num_sampled) = rejection_sample(
            rt,
            &processed,
            &rows,
            &Verification {
                cu_num_logits,
                temperature: self.states.temperature.gpu(),
                seeds: self.states.seeds.gpu(),
                num_spec,
                skip_masked_blocks: may_mask,
            },
        )?;
        let drawn = force_verified(&sampled, &num_sampled, &rows.input_ids, cu, forced)?;
        let logprobs =
            self.verified_logprobs(rt, logits, &rows, &sampled, &num_sampled, cu, cu_num_logits)?;
        let num_rejected = num_sampled_and_rejected(
            rt,
            &num_sampled,
            &batch.seq_lens,
            cu_num_logits,
            &batch.idx_mapping,
            self.requests.prefill_len.gpu(),
        )?;
        Ok(VerifiedOutput {
            sampled,
            num_sampled,
            num_rejected,
            drawn,
            logprobs,
            processed_logits: processed,
            draft_sampled: rows.input_ids,
            pos: rows.pos,
            may_mask,
        })
    }

    /// `_get_logprobs_tensors`: scores of every row, for its token, or for
    /// token 0 behind the request's last.
    #[allow(clippy::too_many_arguments)]
    fn verified_logprobs(
        &self,
        rt: &Runtime,
        logits: &Tensor,
        rows: &StepRows,
        sampled: &Tensor,
        num_sampled: &Tensor,
        cu: &[i32],
        cu_num_logits: &Tensor,
    ) -> Result<Option<Logprobs>> {
        let Some((num_logprobs, max_per_req_token_ids)) = self.logprobs_dims(&rows.slots) else {
            return Ok(None);
        };
        let num_reqs = rows.slots.len();
        let num_logits = logits.sizes()?[0];
        let flat_sampled = ops::full(&[num_logits], 0.0, DType::I64, rt.device())?;
        rt.triton_with(
            FLATTEN_SAMPLED,
            [grid_dim(len_i64(num_reqs)?)?, 1, 1],
            &[
                TritonArg::Tensor(&flat_sampled),
                TritonArg::Tensor(sampled),
                TritonArg::Int(sampled.strides()?[0]),
                TritonArg::Tensor(num_sampled),
                TritonArg::Tensor(cu_num_logits),
            ],
            one_warp(),
        )?;
        let mut scores = compute_topk_scores(
            rt,
            logits,
            num_logprobs,
            &flat_sampled,
            Some(TokenIdColumns {
                state: &self.logprob_token_ids,
                expanded_idx_mapping: &rows.expanded_idx_mapping,
                max_per_req_token_ids,
            }),
        )?;
        let first_rows = cu[..num_reqs]
            .iter()
            .map(|&n| usize::try_from(n).map_err(|_| Error::new("negative row")))
            .collect::<Result<Vec<_>>>()?;
        scores.first_rows = Some(first_rows);
        Ok(Some(scores))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: i64 = 248_320;

    #[test]
    fn a_forced_output_accepts_the_drafts_it_holds() {
        let force = |forced: &[i64], drafts: &[i32]| {
            let mut out = vec![-1; 4];
            let n = force_output(forced, drafts, &mut out);
            (n, out)
        };
        // All drafts and the token after them, the first two, none.
        assert_eq!(force(&[5, 6, 7, 8, 9], &[5, 6, 7]), (4, vec![5, 6, 7, 8]));
        assert_eq!(force(&[5, 6, 7, 8], &[5, 6, 1]), (3, vec![5, 6, 7, -1]));
        assert_eq!(force(&[5, 6], &[1, 6]), (1, vec![5, -1, -1, -1]));
        // The output ends within the drafts, or there are none.
        assert_eq!(force(&[5, 6], &[5, 6, 7]), (2, vec![5, 6, -1, -1]));
        assert_eq!(force(&[5, 6], &[]), (1, vec![5, -1, -1, -1]));
    }

    #[test]
    fn a_batch_must_fit_the_sampler() {
        let check = |num_reqs, cu: &[i32], rows, num_spec| {
            check_rows(num_reqs, cu, rows, VOCAB, num_spec).map_err(|e| e.to_string())
        };
        // Drafts, none, and the end of a prompt.
        check(3, &[0, 8, 9, 12], 12, 7).unwrap();
        for (num_reqs, cu, rows, num_spec) in [
            (1, &[0, 8][..], 8, 0),
            (0, &[0], 0, 7),
            (2, &[0, 8], 8, 7),
            (2, &[0, 8, 9], 10, 7),
            (2, &[1, 8, 9], 9, 7),
            (2, &[0, 9, 10], 10, 7),
            (2, &[0, 0, 8], 8, 7),
            (2, &[0, 4, 3], 3, 7),
        ] {
            assert!(
                check(num_reqs, cu, rows, num_spec).is_err(),
                "{num_reqs} requests at {cu:?}, {rows} rows, {num_spec} drafts"
            );
        }
        // One chunk of the reference holds 1081 rows of this vocabulary.
        let cu: Vec<i32> = (0..=1082).collect();
        check(1081, &cu[..1082], 1081, 7).unwrap();
        assert!(check(1082, &cu, 1082, 7).unwrap_err().contains("chunks"));
    }
}
