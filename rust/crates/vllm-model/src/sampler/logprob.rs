// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Logprobs of sampled and prompt tokens (`v1/worker/gpu/sample/
//! logprob.py`, `prompt_logprob.py`) in the route's `raw_logprobs` mode:
//! log-softmax of the raw logits at the sampled token, the top tokens and
//! any per-request `logprob_token_ids`, plus the rank of the sampled token.

use vllm_sys::triton::TritonArg;
use vllm_sys::{Arg, DType, Device, Error, Result, Tensor};

use super::buffers::{SlotRows, SlotValues};
use super::gumbel::rows_and_vocab;
use super::params::{SamplingParams, MAX_LOGPROB_TOKEN_IDS};
use super::requests::RequestTokens;
use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};

const TOPK_LOG_SOFTMAX: &str = "vllm.v1.worker.gpu.sample.logprob._topk_log_softmax_kernel";
const RANKS: &str = "vllm.v1.worker.gpu.sample.logprob._ranks_kernel";
const FILL_TOKEN_IDS: &str = "vllm.v1.worker.gpu.sample.logprob._fill_logprob_token_ids_kernel";
const PROMPT_TOKEN_IDS: &str =
    "vllm.v1.worker.gpu.sample.prompt_logprob._prompt_logprobs_token_ids_kernel";
/// `compute_token_logprobs`'s vocabulary block and largest top-k block.
const LOGPROB_BLOCK: i64 = 1024;
const MAX_TOPK_BLOCK: i64 = 1024;
/// `_ranks_kernel`'s vocabulary block.
const RANKS_BLOCK: i64 = 8192;
/// `prompt_logprob.CHUNK_SIZE`.
const PROMPT_CHUNK: i64 = 1024;
/// The rows of a chunk whose full logits exist at a time. The reference
/// gathers a chunk's 1024 rows at once, which takes 1.19 GiB on two ranks; the
/// port's rows are the same bits in pieces. The whole vocabulary of so few
/// rows also stays below the reference's limit for one top-k
/// (`TOPK_MAX_ELEMENTS`, 64 Mi).
const PROMPT_GATHER_ROWS: i64 = 128;
/// `get_prompt_logprobs_token_ids`' block.
const PROMPT_TOKEN_IDS_BLOCK: i64 = 1024;

/// `LogprobsTensors` of a step: per logits row the sampled token and the
/// top tokens, their logprobs, and the rank of the sampled token.
#[derive(Debug)]
pub struct Logprobs {
    /// int64 `[rows, 1 + columns]`: the sampled token, then the top tokens
    /// by logit or the request's `logprob_token_ids`.
    pub token_ids: Tensor,
    /// float32 `[rows, 1 + columns]`; -inf at padding columns.
    pub logprobs: Tensor,
    /// int64 `[rows]`: how many logits are at least the sampled token's.
    pub ranks: Tensor,
    /// `cu_num_generated_tokens`: each request's first row, where a request
    /// can have several; else a request has the row of its place.
    pub first_rows: Option<Vec<usize>>,
}

/// `LogprobTokenIdsState`: per request, which token ids' logprobs to
/// return instead of the top tokens.
#[derive(Debug)]
pub struct LogprobTokenIdsState {
    num_token_ids: SlotValues<i32>,
    token_ids: SlotRows<i32>,
}

impl LogprobTokenIdsState {
    pub fn new(slots: usize, device: Device) -> Result<Self> {
        Ok(Self {
            num_token_ids: SlotValues::new(slots, 0, device)?,
            token_ids: SlotRows::new(slots, MAX_LOGPROB_TOKEN_IDS, device)?,
        })
    }

    pub fn add_request(&mut self, slot: usize, params: &SamplingParams) -> Result<()> {
        match params.logprob_token_ids.as_deref() {
            Some(ids) if !ids.is_empty() => {
                if ids.len() > MAX_LOGPROB_TOKEN_IDS {
                    return Err(Error::new(format!(
                        "Too many logprob_token_ids: {}. The max is {MAX_LOGPROB_TOKEN_IDS}.",
                        ids.len()
                    )));
                }
                self.num_token_ids.host[slot] = i32::try_from(ids.len())
                    .map_err(|_| Error::new("too many logprob token ids"))?;
                let v = ids
                    .iter()
                    .map(|&t| {
                        i32::try_from(t)
                            .map_err(|_| Error::new(format!("token id {t} out of range")))
                    })
                    .collect::<Result<Vec<i32>>>()?;
                self.token_ids.stage(slot, 0, v)
            }
            _ => {
                self.num_token_ids.host[slot] = 0;
                Ok(())
            }
        }
    }

    pub fn apply_staged_writes(&mut self) -> Result<()> {
        self.num_token_ids.upload()?;
        self.token_ids.apply()
    }

    pub fn max_num_token_ids(&self, slots: &[usize]) -> i32 {
        slots
            .iter()
            .map(|&s| self.num_token_ids.host[s])
            .max()
            .unwrap_or(0)
            .max(0)
    }
}

/// `compute_token_logprobs(logits, token_ids)`: float32 `[rows,
/// token_ids.shape[1]]`, the log-softmax of each row at its token ids.
pub fn compute_token_logprobs(rt: &Runtime, logits: &Tensor, token_ids: &Tensor) -> Result<Tensor> {
    let (rows, vocab_size) = rows_and_vocab(logits)?;
    let token_ids = ops::to_dtype(token_ids, DType::I64)?;
    let columns = token_ids.sizes()?[1];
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
    Ok(logprobs)
}

/// Per-request `logprob_token_ids` of a step: the state and each row's
/// slot.
#[derive(Debug, Clone, Copy)]
pub struct TokenIdColumns<'a> {
    pub state: &'a LogprobTokenIdsState,
    pub expanded_idx_mapping: &'a Tensor,
    pub max_per_req_token_ids: i32,
}

/// `compute_topk_scores(logits, num_logprobs, sampled, ...)` in the
/// raw-logprobs mode. With `columns` whose `max_per_req_token_ids` is
/// positive, rows of requests with `logprob_token_ids` return those ids
/// instead of the top tokens and pad to the widest row with -inf.
pub fn compute_topk_scores(
    rt: &Runtime,
    logits: &Tensor,
    num_logprobs: i64,
    sampled: &Tensor,
    columns: Option<TokenIdColumns<'_>>,
) -> Result<Logprobs> {
    if num_logprobs < 0 {
        return Err(Error::new(format!("{num_logprobs} logprobs")));
    }
    let (rows, vocab_size) = rows_and_vocab(logits)?;
    let (token_ids, logprobs) = match columns.filter(|c| c.max_per_req_token_ids > 0) {
        None => {
            // Fast path: no request asked for custom logprob_token_ids.
            let first = ops::unsqueeze(sampled, -1)?;
            let token_ids = if num_logprobs > 0 {
                let (_, top) = ops::topk(logits, num_logprobs, -1)?;
                ops::cat(&[&first, &top], 1)?
            } else {
                first
            };
            let logprobs = compute_token_logprobs(rt, logits, &token_ids)?;
            (token_ids, logprobs)
        }
        Some(columns) => {
            let state = columns.state;
            let topk_token_ids = if num_logprobs > 0 {
                let (_, top) = ops::topk(logits, num_logprobs, -1)?;
                ops::to_dtype(&top, DType::I32)?
            } else {
                // Only used as an int32 pointer; not read.
                state.token_ids.gpu().shallow_clone()?
            };
            let num_cols = num_logprobs.max(i64::from(columns.max_per_req_token_ids));
            let token_ids = ops::full(&[rows, 1 + num_cols], 0.0, DType::I64, rt.device())?;
            let valid_mask = ops::full(&[rows, 1 + num_cols], 0.0, DType::Bool, rt.device())?;
            rt.triton(
                FILL_TOKEN_IDS,
                [grid_dim(rows)?, 1, 1],
                &[
                    TritonArg::Tensor(&token_ids),
                    TritonArg::Int(token_ids.strides()?[0]),
                    TritonArg::Tensor(&valid_mask),
                    TritonArg::Int(valid_mask.strides()?[0]),
                    TritonArg::Tensor(sampled),
                    TritonArg::Tensor(&topk_token_ids),
                    TritonArg::Int(topk_token_ids.strides()?[0]),
                    TritonArg::Tensor(columns.expanded_idx_mapping),
                    TritonArg::Tensor(state.num_token_ids.gpu()),
                    TritonArg::Tensor(state.token_ids.gpu()),
                    TritonArg::Int(state.token_ids.gpu().strides()?[0]),
                    TritonArg::Int(num_logprobs),
                    TritonArg::Int(next_power_of_2(num_cols)),
                ],
            )?;
            let logprobs = compute_token_logprobs(rt, logits, &token_ids)?;
            let invalid = ops::call_tensor("aten::bitwise_not", "", &[Arg::Tensor(&valid_mask)])?;
            let logprobs = ops::call_tensor(
                "aten::masked_fill",
                "Scalar",
                &[
                    Arg::Tensor(&logprobs),
                    Arg::Tensor(&invalid),
                    Arg::Double(f64::NEG_INFINITY),
                ],
            )?;
            (token_ids, logprobs)
        }
    };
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
        first_rows: None,
    })
}

/// `get_prompt_logprobs_token_ids`: int64 `[num_tokens]`, for each
/// scheduled token the prompt token that follows it (`all_token_ids` at
/// `num_computed_tokens + 1 + i`). `query_start_loc` (int32) delimits the
/// requests, `idx_mapping` (int64) maps them to slots and
/// `num_computed_tokens` (int32) is per slot.
pub fn prompt_logprobs_token_ids(
    rt: &Runtime,
    num_tokens: i64,
    query_start_loc: &Tensor,
    idx_mapping: &Tensor,
    num_computed_tokens: &Tensor,
    requests: &RequestTokens,
) -> Result<Tensor> {
    let token_ids = Tensor::empty(&[num_tokens], DType::I64, rt.device())?;
    let num_reqs = idx_mapping.sizes()?[0];
    let all_token_ids = requests.all_token_ids.gpu();
    rt.triton(
        PROMPT_TOKEN_IDS,
        [grid_dim(num_reqs)?, 1, 1],
        &[
            TritonArg::Tensor(&token_ids),
            TritonArg::Tensor(query_start_loc),
            TritonArg::Tensor(idx_mapping),
            TritonArg::Tensor(num_computed_tokens),
            TritonArg::Tensor(all_token_ids),
            TritonArg::Int(all_token_ids.strides()?[0]),
            TritonArg::Int(PROMPT_TOKEN_IDS_BLOCK),
        ],
    )?;
    Ok(token_ids)
}

/// `compute_prompt_logprobs_with_chunking` in the raw-logprobs mode: the
/// token ids (int32), logprobs and ranks of `num_prompt_logprobs` (-1: the
/// whole vocabulary) for each row of `hidden_states`. `local_fn` computes
/// this rank's part of the logits 1024 rows at a time, like the reference:
/// the matrix product's bits may depend on the rows it is given. `gather_fn`
/// completes the logits of up to [`PROMPT_GATHER_ROWS`] of these rows; what
/// follows treats each row on its own, `torch.topk` also in the order of
/// equal logits.
pub fn compute_prompt_logprobs_with_chunking(
    rt: &Runtime,
    prompt_token_ids: &Tensor,
    hidden_states: &Tensor,
    local_fn: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
    gather_fn: &mut dyn FnMut(&Tensor) -> Result<Tensor>,
    num_prompt_logprobs: i64,
) -> Result<(Tensor, Tensor, Tensor)> {
    let num_tokens = prompt_token_ids.sizes()?[0];
    let prompt_token_ids = ops::to_dtype(prompt_token_ids, DType::I64)?;
    let mut out: Option<(Tensor, Tensor, Tensor)> = None;
    let mut start = 0;
    while start < num_tokens {
        let end = (start + PROMPT_CHUNK).min(num_tokens);
        let local = local_fn(&ops::slice(hidden_states, 0, Some(start), Some(end))?)?;
        let chunk_rows = end - start;
        let mut piece_start = 0;
        while piece_start < chunk_rows {
            let piece_end = (piece_start + PROMPT_GATHER_ROWS).min(chunk_rows);
            let logits = gather_fn(&ops::slice(&local, 0, Some(piece_start), Some(piece_end))?)?;
            let (num_logits, vocab_size) = rows_and_vocab(&logits)?;
            let requested = if num_prompt_logprobs == -1 {
                vocab_size
            } else {
                num_prompt_logprobs
            };
            let row_lo = start + piece_start;
            let sampled = ops::slice(
                &prompt_token_ids,
                0,
                Some(row_lo),
                Some(row_lo + num_logits),
            )?;
            let result = compute_topk_scores(rt, &logits, requested, &sampled, None)?;
            if num_logits == num_tokens {
                let token_ids = ops::to_dtype(&result.token_ids, DType::I32)?;
                return Ok((token_ids, result.logprobs, result.ranks));
            }
            if out.is_none() {
                let width = result.logprobs.sizes()?[1];
                out = Some((
                    Tensor::empty(&[num_tokens, width], DType::I32, rt.device())?,
                    Tensor::empty(&[num_tokens, width], DType::F32, rt.device())?,
                    Tensor::empty(&[num_tokens], DType::I64, rt.device())?,
                ));
            }
            let (token_ids, scores, ranks) = out
                .as_ref()
                .ok_or_else(|| Error::new("prompt logprob outputs missing"))?;
            let rows = |t: &Tensor| ops::slice(t, 0, Some(row_lo), Some(row_lo + num_logits));
            ops::copy_(&rows(token_ids)?, &result.token_ids, false)?;
            ops::copy_(&rows(scores)?, &result.logprobs, false)?;
            ops::copy_(&rows(ranks)?, &result.ranks, false)?;
            piece_start = piece_end;
        }
        start = end;
    }
    out.ok_or_else(|| Error::new("no prompt tokens"))
}
