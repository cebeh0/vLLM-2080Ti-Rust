// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The GDN and PLE states in mode `align` (prefix caching on), as the
//! reference's model runner v2 moves them (`MambaHybridModelState` of
//! `v1/worker/gpu/model_states/mamba_hybrid.py`, `MambaSpecDecodeGPUContext`
//! of `v1/worker/mamba_utils.py`).
//!
//! A request's state lives in the block of its last computed token: column
//! `(num_computed_tokens - 1) // block_size` of each state group's block
//! table. Before every forward, `preprocess_mamba_align_fused_kernel`
//! advances each scheduled request's column to that of its last token after
//! the step and keeps the old one as the source, and
//! `precopy_mamba_align_fused_kernel` copies the state of every GDN and PLE
//! layer from the source block to the destination when the column changed.
//! The forward then reads and writes the destination block; the source block
//! keeps the state at its boundary, which the block manager may cache.
//!
//! Both kernels read per-slot buffers on the device: the column of each slot
//! (`_mamba_state_idx_gpu`), the source column and token bias the
//! preprocess kernel leaves for the copy, the accepted tokens
//! ([`AcceptedTokens`]), the computed tokens of each slot and each state
//! group's per-slot block table (`BlockTables.block_tables[gid]`, of width
//! `cdiv(max_model_len, block_size)` and a column more per draft of a
//! step). The copy metadata lists every
//! state of every layer of the state groups as `_populate_metadata` does:
//! groups in order, each group's layers, then the layer's states (the GDN
//! conv and SSM states, the PLE conv state).
//!
//! With speculative decoding a request's step leaves a state per token
//! ([`vllm_model::drafts`]): the SSM states in the blocks from its column
//! on, the conv histories as one window with a row more per token. The next
//! step finds the state after the accepted tokens `accepted - 1` further
//! on, as does the copy to another column, after which the count is 1
//! again. When the accepted tokens reach or pass a block boundary,
//! `postprocess_mamba_fused_kernel` copies the state at that boundary to
//! the block that ends there, for the prefix cache: no later step would
//! leave it, since the next one starts behind it.
//!
//! Without speculative decoding the reference launches
//! `_fill_num_accepted_kernel` and the postprocess kernel after sampling as
//! well. Both then leave every buffer as it was: the accepted tokens stay
//! 1, and a request that ends a block already has its state there. The
//! port launches them only with drafts.

use vllm_model::model::MixerCache;
use vllm_model::{ops, Runtime};
use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::kv_cache::{GroupRole, KvCache};

const PREPROCESS: &str = "vllm.v1.worker.mamba_utils.preprocess_mamba_align_fused_kernel";
const PRECOPY: &str = "vllm.v1.worker.mamba_utils.precopy_mamba_align_fused_kernel";
const POSTPROCESS: &str = "vllm.v1.worker.mamba_utils.postprocess_mamba_fused_kernel";
const SCATTER_ACCEPTED: &str =
    "vllm.v1.worker.gpu.model_states.mamba_hybrid._scatter_num_accepted_kernel";
/// `block = 256` of `preprocess_state`.
const PREPROCESS_BLOCK: i64 = 256;
/// `COPY_BLOCK_SIZE=1024` of `run_fused_precopy`.
const COPY_BLOCK_SIZE: i64 = 1024;
/// `_TEMPORAL_TILES`: programs per temporal (SSM) state copy.
const TEMPORAL_TILES: i64 = 16;

/// The column of a state before its first token: `(0 - 1) // block_size`.
const FRESH: i32 = -1;

fn to_i32(v: i64, what: &str) -> Result<i32> {
    i32::try_from(v).map_err(|_| Error::new(format!("{what} {v} does not fit int32")))
}

fn to_i64(v: usize, what: &str) -> Result<i64> {
    i64::try_from(v).map_err(|_| Error::new(format!("{what} {v} does not fit int64")))
}

/// Python's `a // b` for a positive `b`.
fn floor_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b)
}

/// The int64 `[batch]` slots of a batch's requests on the device
/// (`idx_mapping`).
pub fn idx_mapping(slots: &[usize], device: Device) -> Result<Tensor> {
    let slots = slots
        .iter()
        .map(|&s| to_i64(s, "slot"))
        .collect::<Result<Vec<_>>>()?;
    Tensor::from_slice(&slots, &[to_i64(slots.len(), "requests")?], device)
}

fn write_slot(buffer: &Tensor, slot: usize, value: i32) -> Result<()> {
    let device = buffer.device()?;
    let at = to_i64(slot, "slot")?;
    ops::copy_(
        &ops::narrow(buffer, 0, at, 1)?,
        &Tensor::from_slice(&[value], &[1], device)?,
        false,
    )
}

/// `num_accepted_tokens_gpu`: per slot how many tokens the request's last
/// step kept, 1 before its first and always without speculative decoding.
/// The state after `n` kept tokens lies `n - 1` behind the first.
#[derive(Debug)]
pub struct AcceptedTokens {
    counts: Tensor,
}

impl AcceptedTokens {
    pub fn new(max_reqs: usize, device: Device) -> Result<Self> {
        Ok(Self {
            counts: ops::full(&[to_i64(max_reqs, "slots")?], 1.0, DType::I32, device)?,
        })
    }

    /// `add_request`: a new request has no accepted drafts.
    pub fn reset(&self, slot: usize) -> Result<()> {
        write_slot(&self.counts, slot, 1)
    }

    /// The counts of a batch, int32 `[batch]` in its order.
    pub fn of_batch(&self, idx_mapping: &Tensor) -> Result<Tensor> {
        ops::index(&self.counts, &[Some(idx_mapping)])
    }

    /// `_scatter_num_accepted_kernel`: keeps the tokens each request of the
    /// batch sampled (int32 `[batch]`), at least 1: a chunk that does not
    /// end its prompt samples none.
    pub fn store(&self, rt: &Runtime, idx_mapping: &Tensor, num_sampled: &Tensor) -> Result<()> {
        let rows = u32::try_from(idx_mapping.numel()?)
            .map_err(|_| Error::new("more requests than a kernel grid holds"))?;
        if num_sampled.dtype()? != DType::I32 || num_sampled.numel()? != i64::from(rows) {
            return Err(Error::new(format!(
                "accepted tokens {:?} {:?} of {rows} requests",
                num_sampled.dtype()?,
                num_sampled.sizes()?
            )));
        }
        rt.triton(
            SCATTER_ACCEPTED,
            [rows, 1, 1],
            &[
                TritonArg::Tensor(idx_mapping),
                TritonArg::Tensor(num_sampled),
                TritonArg::Tensor(&self.counts),
            ],
        )
    }

    /// Every slot's count, read back (for tests).
    pub fn to_vec(&self) -> Result<Vec<i32>> {
        self.counts.to_vec::<i32>()
    }
}

/// One state of one layer in the copy metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StateCopy {
    base_addr: u64,
    block_stride_bytes: i64,
    elem_size: i32,
    inner_size: i64,
    conv_width: i32,
    group_index: i32,
}

impl StateCopy {
    /// `get_conv_copy_spec` with the conv state not dim-first: the cache
    /// stores `[blocks, width, inner]`, the port's view is its transpose
    /// `[blocks, inner, width]` (unit stride along the channels).
    fn conv(view: &Tensor, group_index: i32) -> Result<Self> {
        let (sizes, strides) = (view.sizes()?, view.strides()?);
        if sizes.len() != 3 || strides[1] != 1 {
            return Err(Error::new(format!(
                "a conv state view {sizes:?} with strides {strides:?}, not [blocks, channels, \
                 width] with unit channel stride"
            )));
        }
        let elem = view.dtype()?.size_in_bytes() as i64;
        Ok(Self {
            base_addr: view.data_ptr()?,
            block_stride_bytes: strides[0] * elem,
            elem_size: to_i32(elem, "element size")?,
            // stride(1) of the stored [blocks, width, inner].
            inner_size: strides[2],
            // size(1) of the stored layout.
            conv_width: to_i32(sizes[2], "conv width")?,
            group_index,
        })
    }

    /// `get_temporal_copy_spec`: the whole state of a block.
    fn temporal(state: &Tensor, group_index: i32) -> Result<Self> {
        let (sizes, strides) = (state.sizes()?, state.strides()?);
        if sizes.len() < 2 {
            return Err(Error::new(format!("a temporal state of sizes {sizes:?}")));
        }
        let elem = state.dtype()?.size_in_bytes() as i64;
        Ok(Self {
            base_addr: state.data_ptr()?,
            block_stride_bytes: strides[0] * elem,
            elem_size: to_i32(elem, "element size")?,
            // state[0].numel()
            inner_size: sizes[1..].iter().product(),
            conv_width: 0,
            group_index,
        })
    }
}

/// The flattened copy metadata (`MambaSpecDecodeGPUContext`'s buffers).
#[derive(Debug)]
struct CopyMetadata {
    num_states: i64,
    block_table_ptrs: Tensor,
    base_addrs: Tensor,
    block_strides: Tensor,
    elem_sizes: Tensor,
    inner_sizes: Tensor,
    conv_widths: Tensor,
    group_indices: Tensor,
    /// Only for dim-first conv states: zeros.
    dim_row_count: Tensor,
    dim_row_stride: Tensor,
}

impl CopyMetadata {
    fn new(states: &[StateCopy], tables: &[Tensor], device: Device) -> Result<Self> {
        let n = to_i64(states.len(), "states")?;
        let table_ptrs = tables
            .iter()
            .map(|t| Ok(t.data_ptr()? as i64))
            .collect::<Result<Vec<i64>>>()?;
        let i64s = |f: &dyn Fn(&StateCopy) -> i64| -> Result<Tensor> {
            Tensor::from_slice(&states.iter().map(f).collect::<Vec<_>>(), &[n], device)
        };
        let i32s = |f: &dyn Fn(&StateCopy) -> i32| -> Result<Tensor> {
            Tensor::from_slice(&states.iter().map(f).collect::<Vec<_>>(), &[n], device)
        };
        Ok(Self {
            num_states: n,
            block_table_ptrs: Tensor::from_slice(
                &table_ptrs,
                &[to_i64(table_ptrs.len(), "tables")?],
                device,
            )?,
            // _reinterpret_u64_as_i64(state.data_ptr())
            base_addrs: i64s(&|s| s.base_addr as i64)?,
            block_strides: i64s(&|s| s.block_stride_bytes)?,
            elem_sizes: i32s(&|s| s.elem_size)?,
            inner_sizes: i64s(&|s| s.inner_size)?,
            conv_widths: i32s(&|s| s.conv_width)?,
            group_indices: i32s(&|s| s.group_index)?,
            dim_row_count: i32s(&|_| 0)?,
            dim_row_stride: i64s(&|_| 0)?,
        })
    }
}

/// The per-slot state of mode `align` and its copy kernels.
#[derive(Debug)]
pub struct AlignStates {
    block_size: i64,
    max_reqs: usize,
    /// The columns of a block table ([`KvLayout::table_width_of`]).
    ///
    /// [`KvLayout::table_width_of`]: crate::kv_cache::KvLayout::table_width_of
    width: usize,
    /// The KV-cache groups of the states (GDN and PLE), in group order.
    groups: Vec<usize>,
    /// Each state group's int32 `[max_reqs, width]` table by slot.
    tables: Vec<Tensor>,
    /// `_mamba_state_idx_gpu`: each slot's state column.
    state_idx: Tensor,
    /// `_mamba_src_col_gpu` and `_mamba_src_off_gpu`.
    src_col: Tensor,
    src_off: Tensor,
    /// `num_accepted_tokens_snapshot`, which the postprocess kernel reads
    /// while it resets counts.
    accepted_snapshot: Tensor,
    /// `req_states.num_computed_tokens.gpu`: each slot's computed tokens,
    /// written for the kernel about to run.
    num_computed: Tensor,
    copies: CopyMetadata,
}

impl AlignStates {
    /// The states of the GDN and PLE groups of `kv`, for `max_reqs` slots
    /// and requests of up to `max_model_len` tokens.
    pub fn new(kv: &KvCache, max_model_len: i64, max_reqs: usize, device: Device) -> Result<Self> {
        let layout = kv.layout();
        let block_size = layout.block_size;
        if layout.dcp_size != 1 {
            return Err(Error::new(format!(
                "mode align with decode context parallelism {}",
                layout.dcp_size
            )));
        }
        let roles = kv.group_roles();
        let groups: Vec<usize> = (0..roles.len())
            .filter(|&g| matches!(roles[g], GroupRole::Gdn | GroupRole::Ple))
            .collect();
        // The absolute group of each GDN group index of MixerCache::Gdn.
        let gdn_groups: Vec<usize> = (0..roles.len())
            .filter(|&g| roles[g] == GroupRole::Gdn)
            .collect();
        let ple_group = roles.iter().position(|&r| r == GroupRole::Ple);
        if block_size <= 0 || max_model_len <= 0 || max_reqs == 0 || groups.is_empty() {
            return Err(Error::new(format!(
                "align states of block size {block_size}, max_model_len {max_model_len}, \
                 {max_reqs} slots and groups {groups:?}"
            )));
        }
        if max_model_len != layout.max_model_len {
            return Err(Error::new(format!(
                "align states for max_model_len {max_model_len} on a layout for {}",
                layout.max_model_len
            )));
        }
        let width = layout.table_width_of(groups[0]);
        let reqs = to_i64(max_reqs, "slots")?;
        let tables = groups
            .iter()
            .map(|_| ops::full(&[reqs, to_i64(width, "width")?], 0.0, DType::I32, device))
            .collect::<Result<Vec<_>>>()?;
        let local = |g: usize| -> Result<i32> {
            let i = groups
                .iter()
                .position(|&s| s == g)
                .ok_or_else(|| Error::new(format!("group {g} is not a state group")))?;
            to_i32(to_i64(i, "group index")?, "group index")
        };
        // _populate_metadata: the groups in order, each group's layers, the
        // states of each layer.
        let mut states = Vec::new();
        for &g in &groups {
            for layer in kv.layer_caches() {
                if let MixerCache::Gdn { state, group } = &layer.mixer {
                    let abs = *gdn_groups
                        .get(*group)
                        .ok_or_else(|| Error::new(format!("no GDN group {group}")))?;
                    if abs == g {
                        states.push(StateCopy::conv(&state.conv, local(g)?)?);
                        states.push(StateCopy::temporal(&state.ssm, local(g)?)?);
                    }
                }
                if let (Some(ple), Some(pg)) = (&layer.ple, ple_group) {
                    if pg == g {
                        states.push(StateCopy::conv(&ple.conv, local(g)?)?);
                    }
                }
            }
        }
        if states.is_empty() {
            return Err(Error::new("mode align without GDN or PLE states"));
        }
        let copies = CopyMetadata::new(&states, &tables, device)?;
        Ok(Self {
            block_size,
            max_reqs,
            width,
            groups,
            state_idx: ops::full(&[reqs], 0.0, DType::I32, device)?,
            src_col: ops::full(&[reqs], f64::from(FRESH), DType::I32, device)?,
            src_off: ops::full(&[reqs], 0.0, DType::I32, device)?,
            accepted_snapshot: ops::full(&[reqs], 1.0, DType::I32, device)?,
            num_computed: ops::full(&[reqs], 0.0, DType::I32, device)?,
            tables,
            copies,
        })
    }

    /// The state groups, in group order.
    pub fn groups(&self) -> &[usize] {
        &self.groups
    }

    /// The column of the block that holds a request's state after
    /// `tokens` tokens (`-1` before the first).
    pub fn column(&self, tokens: i64) -> i64 {
        floor_div(tokens - 1, self.block_size)
    }

    /// `add_request`: the slot's column becomes that of the request's
    /// computed tokens (prefix-cache hits).
    pub fn add_request(&self, slot: usize, num_computed_tokens: i64) -> Result<()> {
        let column = to_i32(self.column(num_computed_tokens), "state column")?;
        write_slot(&self.state_idx, slot, column)
    }

    /// Puts each batch request's computed tokens in its slot of
    /// `num_computed`; no kernel reads the other slots.
    fn write_computed(&self, slots: &[usize], computed: &[i64], device: Device) -> Result<()> {
        if slots.len() != computed.len() {
            return Err(Error::new(format!(
                "computed tokens of {} requests for {} slots",
                computed.len(),
                slots.len()
            )));
        }
        let mut values = vec![0i32; self.max_reqs];
        for (&slot, &tokens) in slots.iter().zip(computed) {
            let entry = values
                .get_mut(slot)
                .ok_or_else(|| Error::new(format!("slot {slot} of {}", self.max_reqs)))?;
            *entry = to_i32(tokens, "computed tokens")?;
        }
        ops::copy_(
            &self.num_computed,
            &Tensor::from_slice(&values, &[to_i64(self.max_reqs, "slots")?], device)?,
            false,
        )
    }

    /// The grid of a state copy: requests, states, tiles.
    fn copy_grid(&self, num_reqs: i64) -> Result<[u32; 3]> {
        let grid = |v: i64, what: &str| {
            u32::try_from(v).map_err(|_| Error::new(format!("state copy grid of {v} {what}")))
        };
        Ok([
            grid(num_reqs, "requests")?,
            grid(self.copies.num_states, "states")?,
            grid(TEMPORAL_TILES, "tiles")?,
        ])
    }

    /// The copy metadata as the copy kernels take it, from the block table
    /// pointers to the dim-first rows.
    fn copy_args(&self) -> Result<[TritonArg<'_>; 10]> {
        let copies = &self.copies;
        Ok([
            TritonArg::Tensor(&copies.block_table_ptrs),
            TritonArg::Int(to_i64(self.width, "width")?),
            TritonArg::Tensor(&copies.base_addrs),
            TritonArg::Tensor(&copies.block_strides),
            TritonArg::Tensor(&copies.elem_sizes),
            TritonArg::Tensor(&copies.inner_sizes),
            TritonArg::Tensor(&copies.conv_widths),
            TritonArg::Tensor(&copies.group_indices),
            TritonArg::Tensor(&copies.dim_row_count),
            TritonArg::Tensor(&copies.dim_row_stride),
        ])
    }

    /// `BlockTables.append_block_ids` for the state groups: writes the
    /// slot's row of each state group's table from the request's blocks
    /// (`blocks[g]` for every KV-cache group g).
    pub fn write_tables(&self, slot: usize, blocks: &[Vec<i32>]) -> Result<()> {
        let at = to_i64(slot, "slot")?;
        for (table, &g) in self.tables.iter().zip(&self.groups) {
            let ids = blocks
                .get(g)
                .ok_or_else(|| Error::new(format!("a request without blocks of group {g}")))?;
            if ids.len() > self.width {
                return Err(Error::new(format!(
                    "{} blocks of group {g} in a table of {} columns",
                    ids.len(),
                    self.width
                )));
            }
            let row = to_i64(ids.len(), "blocks")?;
            if row == 0 {
                continue;
            }
            let device = table.device()?;
            ops::copy_(
                &ops::narrow(&ops::narrow(table, 0, at, 1)?, 1, 0, row)?,
                &Tensor::from_slice(ids, &[1, row], device)?,
                false,
            )?;
        }
        Ok(())
    }

    /// `preprocess_state`: advances the column of each request of the batch
    /// (`slots` in batch order, `computed` the tokens each computed before
    /// the step) and copies the states that change block; their accepted
    /// tokens become 1. `query_start_loc` is the batch's int32
    /// `[>= batch + 1]` offsets, `idx_mapping` that of `slots`.
    pub fn preprocess(
        &self,
        rt: &Runtime,
        accepted: &AcceptedTokens,
        slots: &[usize],
        computed: &[i64],
        idx_mapping: &Tensor,
        query_start_loc: &Tensor,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        self.write_computed(slots, computed, rt.device())?;
        let num_reqs = to_i64(slots.len(), "requests")?;
        let blocks = u32::try_from((num_reqs + PREPROCESS_BLOCK - 1) / PREPROCESS_BLOCK)
            .map_err(|_| Error::new("preprocess grid"))?;
        rt.triton(
            PREPROCESS,
            [blocks, 1, 1],
            &[
                TritonArg::Tensor(idx_mapping),
                TritonArg::Tensor(&self.state_idx),
                TritonArg::Tensor(&self.num_computed),
                TritonArg::Tensor(query_start_loc),
                TritonArg::Tensor(&accepted.counts),
                TritonArg::Tensor(&self.src_col),
                TritonArg::Tensor(&self.src_off),
                TritonArg::Int(num_reqs),
                TritonArg::Int(PREPROCESS_BLOCK),
                TritonArg::Int(self.block_size),
                TritonArg::Bool(true),
            ],
        )?;
        // run_fused_precopy
        let mut args = vec![
            TritonArg::Tensor(&self.state_idx),
            TritonArg::Tensor(&self.src_col),
            TritonArg::Tensor(&self.src_off),
        ];
        args.extend(self.copy_args()?);
        args.extend([
            TritonArg::Tensor(idx_mapping),
            TritonArg::Int(num_reqs),
            TritonArg::Int(COPY_BLOCK_SIZE),
            // CONV_STATE_DIM_FIRST: the routes store SD conv states.
            TritonArg::Bool(false),
            // HAS_IDX_MAPPING
            TritonArg::Bool(true),
            // ZERO_TEMPORAL_TOKEN_BIAS
            TritonArg::Bool(false),
            TritonArg::Int(TEMPORAL_TILES),
        ]);
        rt.triton(PRECOPY, self.copy_grid(num_reqs)?, &args)
    }

    /// `run_fused_postprocess_align`, after a step's accepted tokens are
    /// stored: a request of the batch whose accepted tokens reached or
    /// passed a block boundary gets the state at that boundary into the
    /// block that ends there. `computed` are the tokens each request has
    /// computed with the step.
    pub fn postprocess(
        &self,
        rt: &Runtime,
        accepted: &AcceptedTokens,
        slots: &[usize],
        computed: &[i64],
        idx_mapping: &Tensor,
    ) -> Result<()> {
        if slots.is_empty() {
            return Ok(());
        }
        self.write_computed(slots, computed, rt.device())?;
        let num_reqs = to_i64(slots.len(), "requests")?;
        // The kernel resets counts other programs still read.
        ops::copy_(&self.accepted_snapshot, &accepted.counts, false)?;
        let mut args = vec![
            TritonArg::Tensor(&self.accepted_snapshot),
            TritonArg::Tensor(&self.state_idx),
            // num_scheduled_tokens, unused with PRECOMPUTED_NEW_COMPUTED
            TritonArg::None,
            TritonArg::Tensor(&self.num_computed),
            // num_draft_tokens, unused as well
            TritonArg::None,
        ];
        args.extend(self.copy_args()?);
        args.extend([
            TritonArg::Tensor(&accepted.counts),
            TritonArg::Tensor(idx_mapping),
            TritonArg::Int(num_reqs),
            TritonArg::Int(self.block_size),
            TritonArg::Int(COPY_BLOCK_SIZE),
            // CONV_STATE_DIM_FIRST, HAS_IDX_MAPPING,
            // PRECOMPUTED_NEW_COMPUTED, SKIP_TEMPORAL_STATE_COPY
            TritonArg::Bool(false),
            TritonArg::Bool(true),
            TritonArg::Bool(true),
            TritonArg::Bool(false),
            TritonArg::Int(TEMPORAL_TILES),
        ]);
        rt.triton(POSTPROCESS, self.copy_grid(num_reqs)?, &args)
    }

    /// The state columns of the slots, read back (for tests).
    pub fn state_columns(&self) -> Result<Vec<i32>> {
        self.state_idx.to_vec::<i32>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_follow_python_floor_division() {
        assert_eq!(floor_div(-1, 2112), -1);
        assert_eq!(floor_div(2111, 2112), 0);
        assert_eq!(floor_div(2112, 2112), 1);
        assert_eq!(floor_div(4223, 2112), 1);
    }
}
