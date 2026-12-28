// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The inputs of a draft pass (`prepare_dflash_inputs`): from the target's
//! batch and the counts its verification left on the GPU, one kernel writes
//! each request's anchor token, its mask tokens, their positions and cache
//! slots, and those of the context tokens. The host never learns how many
//! drafts were accepted before the pass runs.

use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::ops;
use crate::runtime::{cdiv, grid_dim, Runtime};

const PREPARE_INPUTS: &str =
    "vllm.v1.worker.gpu.spec_decode.dflash.speculator._prepare_dflash_inputs_kernel";

/// `_NUM_PAD_PROGRAMS`: programs that fill the buffers behind the batch.
const NUM_PAD_PROGRAMS: i64 = 32;
/// Tokens of a request one program handles.
const TOKEN_BLOCK: i64 = 128;
/// `PAD_SLOT_ID`: a token whose K/V are not written.
pub(super) const PAD_SLOT_ID: i64 = -1;

/// What the buffers and the kernel are sized for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftLimits {
    /// `max_num_seqs` of the route.
    pub max_num_reqs: i64,
    /// Tokens of the largest step (`max_num_batched_tokens`).
    pub max_num_tokens: i64,
    pub max_model_len: i64,
    /// `num_speculative_tokens`: drafts per request and pass.
    pub num_drafts: i64,
}

impl DraftLimits {
    /// `num_query_per_req`: the anchor and one mask token per draft.
    pub fn query_len(&self) -> i64 {
        self.num_drafts + 1
    }

    pub(super) fn check(&self) -> Result<()> {
        let sizes = [
            self.max_num_reqs,
            self.max_num_tokens,
            self.max_model_len,
            self.num_drafts,
        ];
        if sizes.iter().any(|&n| n <= 0)
            || self.max_num_reqs * self.query_len() > self.max_num_tokens
        {
            return Err(Error::new(format!("DFlash2: invalid limits {self:?}")));
        }
        Ok(())
    }
}

/// A step of the target as the draft model follows it. The tensors lie on
/// the GPU, and so do the numbers only the GPU knows; what is a number here
/// the host has planned.
#[derive(Debug, Clone, Copy)]
pub struct TargetStep<'a> {
    /// `num_scheduled_tokens`: tokens of each request in the step, drafts
    /// included.
    pub num_tokens: &'a [i64],
    /// The target's hidden states of the step's tokens behind
    /// [`super::DraftConfig::target_layer_ids`], float16
    /// `[tokens or more, hidden]` each.
    pub aux_hidden_states: &'a [Tensor],
    /// int64 `[tokens or more]`: the positions in each request's text.
    pub positions: &'a Tensor,
    /// int32 `[requests + 1 or more]`.
    pub query_start_loc: &'a Tensor,
    /// int64 `[requests]`: each request's row in the arrays of
    /// `max_num_reqs` rows below.
    pub idx_mapping: &'a Tensor,
    /// int32 `[requests]`: tokens the step sampled (0 inside a prompt).
    pub num_sampled: &'a Tensor,
    /// int32 `[requests]`: drafts of the step that did not hold.
    pub num_rejected: &'a Tensor,
    /// int64 `[max_num_reqs, 1]`: each request's last sampled token.
    pub last_sampled: &'a Tensor,
    /// int32 `[1, max_num_reqs]`: the prompt token behind the step, for a
    /// request still inside its prompt.
    pub next_prefill_tokens: &'a Tensor,
    /// float32 `[max_num_reqs]`.
    pub temperature: &'a Tensor,
    /// int64 `[max_num_reqs]`.
    pub seeds: &'a Tensor,
    /// int32 `[requests, width]` of each of the draft's KV groups: its
    /// blocks, 0 for a block the window has left.
    pub block_tables: &'a [Tensor],
}

impl TargetStep<'_> {
    pub fn num_reqs(&self) -> Result<i64> {
        i64::try_from(self.num_tokens.len()).map_err(|_| Error::new("too many requests"))
    }

    pub fn total_tokens(&self) -> i64 {
        self.num_tokens.iter().sum()
    }

    /// Checks every tensor the kernel indexes.
    fn check(&self, limits: &DraftLimits, groups: usize) -> Result<()> {
        let n = self.num_reqs()?;
        let (max, tokens) = (limits.max_num_reqs, self.total_tokens());
        let bad = |what: &str| Err(Error::new(format!("DFlash2 step: {what}")));
        if n == 0 || n > max || tokens > limits.max_num_tokens {
            return bad(&format!("{n} requests with {tokens} tokens in {limits:?}"));
        }
        if self.num_tokens.iter().any(|&t| t <= 0) {
            return bad(&format!("tokens per request {:?}", self.num_tokens));
        }
        let at_least = |t: &Tensor, dtype, len| -> Result<bool> {
            let sizes = t.sizes()?;
            Ok(sizes.len() == 1 && sizes[0] >= len && t.dtype()? == dtype && t.is_contiguous()?)
        };
        if !at_least(self.positions, DType::I64, tokens)? {
            return bad("positions");
        }
        if !at_least(self.query_start_loc, DType::I32, n + 1)? {
            return bad("query starts");
        }
        if !at_least(self.idx_mapping, DType::I64, n)? {
            return bad("request rows");
        }
        for counts in [self.num_sampled, self.num_rejected] {
            if !at_least(counts, DType::I32, n)? {
                return bad("counts of sampled and rejected tokens");
            }
        }
        if self.last_sampled.dtype()? != DType::I64 || self.last_sampled.sizes()? != [max, 1] {
            return bad("last sampled tokens");
        }
        if self.next_prefill_tokens.dtype()? != DType::I32
            || self.next_prefill_tokens.numel()? != max
        {
            return bad("next prefill tokens");
        }
        if !at_least(self.temperature, DType::F32, max)? || !at_least(self.seeds, DType::I64, max)?
        {
            return bad("temperatures and seeds");
        }
        if self.block_tables.len() != groups {
            return bad(&format!(
                "{} block tables for {groups} KV groups",
                self.block_tables.len()
            ));
        }
        for block_table in self.block_tables {
            let table = block_table.sizes()?;
            if table.len() != 2 || table[0] < n || block_table.dtype()? != DType::I32 {
                return bad(&format!("block table {table:?}"));
            }
        }
        Ok(())
    }
}

/// The speculator's input buffers.
#[derive(Debug)]
pub struct DraftInputs {
    limits: DraftLimits,
    mask_token_id: i64,
    block_size: i64,
    /// int32 `[max tokens]`: anchor and mask tokens of each request.
    pub input_ids: Tensor,
    /// int64 `[max tokens]`.
    pub positions: Tensor,
    pub is_padding: Tensor,
    /// int32 `[max requests + 1]`.
    pub query_start_loc: Tensor,
    /// int32 `[max requests]`: tokens the attention may see, the pass's own
    /// included.
    pub seq_lens: Tensor,
    /// int64 `[max tokens]` of each of the draft's KV groups.
    pub query_slots: Vec<Tensor>,
    /// int64 `[max tokens]`: positions of the target step's tokens, 0 for
    /// rejected drafts.
    pub context_positions: Tensor,
    /// int64 `[max tokens]` of each group: their slots, -1 for rejected drafts
    /// and blocks the window has left.
    pub context_slots: Vec<Tensor>,
    /// int64 `[max requests * drafts]`: the mask tokens' rows.
    pub sample_indices: Tensor,
    pub sample_pos: Tensor,
    /// The request's row of each, -1 for none.
    pub sample_idx_mapping: Tensor,
    pub temperature: Tensor,
    pub seeds: Tensor,
}

impl DraftInputs {
    /// For a draft whose K/V lie in `groups` groups of blocks of
    /// `block_size` tokens.
    pub fn new(
        rt: &Runtime,
        limits: DraftLimits,
        mask_token_id: i64,
        block_size: i64,
        groups: usize,
    ) -> Result<Self> {
        limits.check()?;
        if groups == 0 {
            return Err(Error::new("DFlash2: a draft without KV groups"));
        }
        let (reqs, tokens) = (limits.max_num_reqs, limits.max_num_tokens);
        let samples = reqs * limits.num_drafts;
        let filled = |len, value, dtype| ops::full(&[len], value, dtype, rt.device());
        let slots = || -> Result<Vec<Tensor>> {
            (0..groups)
                .map(|_| filled(tokens, 0.0, DType::I64))
                .collect()
        };
        Ok(Self {
            limits,
            mask_token_id,
            block_size,
            input_ids: filled(tokens, 0.0, DType::I32)?,
            positions: filled(tokens, 0.0, DType::I64)?,
            is_padding: filled(tokens, 0.0, DType::Bool)?,
            query_start_loc: filled(reqs + 1, 0.0, DType::I32)?,
            seq_lens: filled(reqs, 0.0, DType::I32)?,
            query_slots: slots()?,
            context_positions: filled(tokens, 0.0, DType::I64)?,
            context_slots: slots()?,
            sample_indices: filled(samples, 0.0, DType::I64)?,
            sample_pos: filled(samples, 0.0, DType::I64)?,
            sample_idx_mapping: filled(samples, PAD_SLOT_ID as f64, DType::I64)?,
            temperature: filled(reqs, 0.0, DType::F32)?,
            seeds: filled(reqs, 0.0, DType::I64)?,
        })
    }

    /// `prepare_dflash_inputs` without decode context parallelism, once for
    /// each KV group: only the slots differ between them.
    pub fn prepare(&self, rt: &Runtime, step: &TargetStep<'_>) -> Result<()> {
        step.check(&self.limits, self.query_slots.len())?;
        for (group, block_table) in step.block_tables.iter().enumerate() {
            self.prepare_group(rt, step, group, block_table)?;
        }
        Ok(())
    }

    fn prepare_group(
        &self,
        rt: &Runtime,
        step: &TargetStep<'_>,
        group: usize,
        block_table: &Tensor,
    ) -> Result<()> {
        let (query_slots, context_slots) = (&self.query_slots[group], &self.context_slots[group]);
        let limits = &self.limits;
        let num_reqs = step.num_reqs()?;
        let longest = step.num_tokens.iter().copied().max().unwrap_or(0);
        let token_blocks = cdiv(longest + limits.query_len(), TOKEN_BLOCK);
        rt.triton(
            PREPARE_INPUTS,
            [
                grid_dim(num_reqs + NUM_PAD_PROGRAMS)?,
                grid_dim(token_blocks)?,
                1,
            ],
            &[
                TritonArg::Tensor(&self.input_ids),
                TritonArg::Tensor(&self.positions),
                TritonArg::Tensor(&self.is_padding),
                TritonArg::Tensor(&self.query_start_loc),
                TritonArg::Tensor(&self.seq_lens),
                TritonArg::Tensor(query_slots),
                TritonArg::Tensor(&self.context_positions),
                TritonArg::Tensor(context_slots),
                TritonArg::Tensor(&self.sample_indices),
                TritonArg::Tensor(&self.sample_pos),
                TritonArg::Tensor(&self.sample_idx_mapping),
                TritonArg::Tensor(&self.temperature),
                TritonArg::Tensor(&self.seeds),
                TritonArg::Tensor(step.positions),
                TritonArg::Tensor(step.query_start_loc),
                TritonArg::Tensor(step.idx_mapping),
                TritonArg::Tensor(step.last_sampled),
                TritonArg::Tensor(step.next_prefill_tokens),
                TritonArg::Tensor(step.num_sampled),
                TritonArg::Tensor(step.num_rejected),
                TritonArg::Tensor(step.temperature),
                TritonArg::Tensor(step.seeds),
                TritonArg::Tensor(block_table),
                TritonArg::Int(block_table.strides()?[0]),
                TritonArg::Int(self.mask_token_id),
                TritonArg::Int(self.block_size),
                TritonArg::Int(limits.query_len()),
                TritonArg::Int(limits.num_drafts),
                TritonArg::Int(limits.max_num_reqs),
                TritonArg::Int(limits.max_num_tokens),
                TritonArg::Int(limits.max_model_len),
                TritonArg::Int(0), // rank in the DCP group
                TritonArg::Int(num_reqs),
                TritonArg::Bool(false), // the anchor itself predicts nothing
                TritonArg::Int(PAD_SLOT_ID),
                TritonArg::Int(1), // DCP ranks and interleave
                TritonArg::Int(1),
                TritonArg::Int(TOKEN_BLOCK),
                TritonArg::Int(NUM_PAD_PROGRAMS),
            ],
        )?;
        if !rt.observing() {
            return Ok(());
        }
        // Behind the step's tokens the context's buffers keep older ones.
        let tokens = |t| ops::slice(t, 0, Some(0), Some(step.total_tokens()));
        rt.observe(
            "draft.inputs",
            &[
                &self.input_ids,
                &self.positions,
                &self.is_padding,
                &self.query_start_loc,
                &self.seq_lens,
                query_slots,
                &tokens(&self.context_positions)?,
                &tokens(context_slots)?,
                &self.sample_indices,
                &self.sample_pos,
                &self.sample_idx_mapping,
            ],
        )
    }
}
