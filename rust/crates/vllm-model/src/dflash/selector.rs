// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! DFlash2's choice of the drafts: the head's best tokens of each mask
//! position (`LogitsProcessor.get_top_k_tokens`), a score for every pair of
//! neighbouring candidates (`CandidateSelector`), and a walk through the
//! positions that takes the best successor of the token taken before
//! (`_selector_walk_kernel`).

use vllm_sys::dist::TpCommunicator;
use vllm_sys::flashinfer::{self, FlashInferModule};
use vllm_sys::triton::{TritonArg, TritonOptions};
use vllm_sys::tvm::{TvmArg, TvmFunction};
use vllm_sys::{DType, Error, Result, Tensor};

use super::config::{DraftConfig, DraftKind};
use super::inputs::{DraftInputs, DraftLimits};
use super::weights::SelectorWeights;
use super::TargetHead;
use crate::ops;
use crate::runtime::{grid_dim, next_power_of_2, Runtime};
use crate::sampler::flashinfer::ROW_STATES_NBYTES;

const SCORE_EDGES: &str = "vllm.model_executor.models.qwen3_dflash2._dflash2_score_edges_kernel";
const SELECTOR_WALK: &str =
    "vllm.v1.worker.gpu.spec_decode.dflash2.speculator._selector_walk_kernel";

/// What the scores of a draft are kept within in v0.3.8 of the reference
/// (`torch.nan_to_num`), whose walk must see no NaN.
const SCORE_LIMIT: f64 = 1e4;

/// `flashinfer.top_k(x, k, dim=-1, sorted=True, deterministic=True,
/// backend="auto")`, which takes the radix kernel for these inputs.
#[derive(Debug)]
struct RadixTopk {
    function: TvmFunction,
    /// `_get_row_states_buffer("radix_topk_row_states")`: zeroed once, left
    /// zeroed by every launch.
    row_states: Tensor,
}

impl RadixTopk {
    fn new(rt: &Runtime) -> Result<Self> {
        Ok(Self {
            function: flashinfer::load(FlashInferModule::Topk)?.function("radix_topk")?,
            row_states: ops::full(&[ROW_STATES_NBYTES], 0.0, DType::U8, rt.device())?,
        })
    }

    /// The `k` largest values of each row in descending order, and their
    /// int64 columns.
    fn top_k(&self, x: &Tensor, k: i64) -> Result<(Tensor, Tensor)> {
        let sizes = x.sizes()?;
        let [rows, columns] = sizes[..] else {
            return Err(Error::new(format!("top-k of {sizes:?}")));
        };
        if k > columns {
            return Err(Error::new(format!("top {k} of {columns} columns")));
        }
        let values = ops::new_empty(x, &[rows, k])?;
        let indices = ops::empty(&[rows, k], DType::I32, x.device()?)?;
        self.function.call(&[
            TvmArg::Tensor(x),
            TvmArg::Tensor(&indices),
            TvmArg::Tensor(&values),
            TvmArg::Tensor(&self.row_states),
            TvmArg::Int(k),
            TvmArg::Bool(true),  // sorted
            TvmArg::Bool(true),  // deterministic
            TvmArg::Int(0),      // no tie break
            TvmArg::Bool(false), // DSA graph safety
        ])?;
        Ok((values, ops::to_dtype(&indices, DType::I64)?))
    }
}

/// The candidate head of the draft with the buffers it writes.
#[derive(Debug)]
pub struct Selector<'w> {
    weights: &'w SelectorWeights,
    head: TargetHead<'w>,
    topk: RadixTopk,
    top_k: i64,
    rank: i64,
    /// Whether the reference that runs the draft bounds its scores.
    bounded: bool,
    limits: DraftLimits,
    /// int64 `[max requests, drafts]`.
    draft_tokens: Tensor,
    /// float32 `[max requests, drafts, candidates]`: the scores the walk
    /// chose from.
    scores: Tensor,
}

impl<'w> Selector<'w> {
    pub(super) fn new(
        rt: &Runtime,
        weights: &'w SelectorWeights,
        head: TargetHead<'w>,
        config: &DraftConfig,
        limits: DraftLimits,
    ) -> Result<Self> {
        let shard = &head.vocab;
        if shard.num_org_vocab_padding() != 0 || head.vocab_size > config.vocab_size {
            return Err(Error::new(format!(
                "DFlash2: a head of {shard:?} for {} draft tokens",
                config.vocab_size
            )));
        }
        let drafts = [limits.max_num_reqs, limits.num_drafts];
        Ok(Self {
            weights,
            head,
            topk: RadixTopk::new(rt)?,
            top_k: config.selector_top_k,
            rank: config.selector_rank,
            bounded: config.kind == DraftKind::WideResidual,
            limits,
            draft_tokens: ops::full(&drafts, 0.0, DType::I64, rt.device())?,
            scores: ops::empty(
                &[drafts[0], drafts[1], config.selector_top_k],
                DType::F32,
                rt.device(),
            )?,
        })
    }

    /// The drafts of the first `num_reqs` requests from the pass's last
    /// hidden states: int64 `[requests, drafts]`, a view of a buffer the
    /// next pass overwrites.
    pub(super) fn choose(
        &self,
        rt: &Runtime,
        comm: &TpCommunicator,
        inputs: &DraftInputs,
        last_hidden: &Tensor,
        num_reqs: i64,
    ) -> Result<Tensor> {
        let steps = self.limits.num_drafts;
        let rows = ops::slice(&inputs.sample_indices, 0, Some(0), Some(num_reqs * steps))?;
        let hidden = ops::view(
            &ops::index(last_hidden, &[Some(&rows)])?,
            &[num_reqs, steps, -1],
        )?;
        let (ids, unary) = self.candidates(comm, &ops::flatten(&hidden, 0, 1)?)?;
        rt.observe("draft.candidates", &[&ids, &unary])?;
        let shape = [num_reqs, steps, self.top_k];
        let (ids, unary) = (ops::view(&ids, &shape)?, ops::view(&unary, &shape)?);
        let anchors = ops::slice_step(
            &inputs.input_ids,
            0,
            0,
            num_reqs * self.limits.query_len(),
            self.limits.query_len(),
        )?;
        let mut scores = self.score_edges(rt, &ids, &unary, &hidden, &anchors)?;
        if self.bounded {
            scores = ops::nan_to_num(&scores, 0.0, SCORE_LIMIT, -SCORE_LIMIT)?;
        }
        self.walk(rt, inputs, &scores, &ids, num_reqs)
    }

    /// `get_top_k_tokens`: the best tokens of each row over the whole
    /// vocabulary (int64) and their logits (float32).
    fn candidates(&self, comm: &TpCommunicator, hidden: &Tensor) -> Result<(Tensor, Tensor)> {
        let logits = self.head.local_logits(hidden)?;
        let (values, ids) = self.topk.top_k(&logits, self.top_k)?;
        let ids = ops::add_int(&ids, self.head.vocab.org_vocab_start_index)?;
        let (values, ids) = if comm.world_size() > 1 {
            let values = comm.all_gather(&values, -1)?;
            let ids = comm.all_gather(&ids, -1)?;
            let (values, selected) = self.topk.top_k(&values, self.top_k)?;
            (values, ops::gather(&ids, -1, &selected)?)
        } else {
            (values, ids)
        };
        Ok((ids, ops::to_dtype(&values, DType::F32)?))
    }

    /// `CandidateSelector.forward` with whole codebooks: float32
    /// `[requests, drafts, predecessors, candidates]`.
    fn score_edges(
        &self,
        rt: &Runtime,
        ids: &Tensor,
        unary: &Tensor,
        hidden: &Tensor,
        anchors: &Tensor,
    ) -> Result<Tensor> {
        let sizes = ids.sizes()?;
        let (num_reqs, steps, top_k) = (sizes[0], sizes[1], sizes[2]);
        let projected = ops::linear(hidden, &self.weights.hidden_projection)?;
        rt.observe("draft.candidate_selector.hidden_projection", &[&projected])?;
        let out = ops::empty(&[num_reqs, steps, top_k, top_k], DType::F32, rt.device())?;
        let vocab = self.weights.predecessor_codebook.sizes()?[0];
        rt.triton(
            SCORE_EDGES,
            [grid_dim(num_reqs * steps)?, 1, 1],
            &[
                TritonArg::Tensor(&self.weights.predecessor_codebook),
                TritonArg::Tensor(&self.weights.successor_codebook),
                TritonArg::Tensor(&ops::contiguous(ids)?),
                TritonArg::Tensor(&ops::contiguous(unary)?),
                TritonArg::Tensor(&ops::contiguous(&projected)?),
                TritonArg::Tensor(anchors),
                TritonArg::Tensor(&out),
                TritonArg::Int(anchors.strides()?[0]),
                TritonArg::Int(vocab),
                TritonArg::Int(steps),
                TritonArg::Int(top_k),
                TritonArg::Int(self.rank),
                TritonArg::Bool(true), // add the candidates' logits
                TritonArg::Int(next_power_of_2(top_k).max(16)),
                TritonArg::Int(next_power_of_2(self.rank).max(16)),
            ],
        )?;
        rt.observe("draft.candidate_selector", &[&out])?;
        Ok(out)
    }

    /// `CandidateSampler.sample` for greedy drafts
    /// (`draft_sample_method=greedy`): the temperature does not enter.
    fn walk(
        &self,
        rt: &Runtime,
        inputs: &DraftInputs,
        scores: &Tensor,
        ids: &Tensor,
        num_reqs: i64,
    ) -> Result<Tensor> {
        rt.triton_with(
            SELECTOR_WALK,
            [grid_dim(num_reqs)?, 1, 1],
            &[
                TritonArg::Tensor(scores),
                TritonArg::Tensor(ids),
                TritonArg::Tensor(&inputs.sample_pos),
                TritonArg::Tensor(&inputs.sample_idx_mapping),
                TritonArg::Tensor(&inputs.temperature),
                TritonArg::Tensor(&inputs.seeds),
                TritonArg::Tensor(&self.draft_tokens),
                TritonArg::Tensor(&self.scores),
                TritonArg::Int(self.limits.num_drafts),
                TritonArg::Int(self.top_k),
                TritonArg::Int(next_power_of_2(self.top_k)),
                TritonArg::Bool(false), // sample with the temperature
                TritonArg::Bool(false), // float64 noise
            ],
            TritonOptions {
                num_warps: 1,
                ..TritonOptions::default()
            },
        )?;
        let first = |t| ops::slice(t, 0, Some(0), Some(num_reqs));
        let tokens = first(&self.draft_tokens)?;
        if rt.observing() {
            rt.observe("draft.walk", &[&tokens, &first(&self.scores)?])?;
        }
        Ok(tokens)
    }
}
