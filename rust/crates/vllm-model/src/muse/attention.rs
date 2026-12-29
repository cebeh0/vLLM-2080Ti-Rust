// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The attention of Muse Glimmer over paged FP8 KV: vLLM's FlashInfer backend
//! (`v1/attention/backends/flashinfer.py`) with the wrappers of FlashInfer
//! 0.7.3 (`BatchPrefillWithPagedKVCacheWrapper`,
//! `BatchDecodeWithPagedKVCacheWrapper` with backend `fa2`) that it drives on
//! SM75.
//!
//! Every KV group has a planner (`FlashInferMetadataBuilder`). Once per step
//! it divides the rows of the step into tiles on the host; the layers of the
//! group then launch the same plan. The requests at the front of a step that
//! have few tokens, all the same number, run as decodes (with drafts that
//! includes the verification of a draft), the others as prefills. Both go
//! through the same kernels; a plan for decodes knows the common number of
//! rows, and a CUDA graph can hold it.
//!
//! The reference copies the page numbers of a step from the block table with
//! a Triton kernel (`_copy_page_indices_kernel`), because the block table is
//! already on the GPU. Here the host writes the same numbers.

use std::collections::hash_map::{Entry, HashMap};
use std::ops::Range;
use std::rc::Rc;

use vllm_sys::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use vllm_sys::tvm::{TvmArg, TvmFunction, TvmValue};
use vllm_sys::{DType, Device, Error, Event, Result, Tensor};

use crate::ops;
use crate::pages::Pages;
use crate::qsa::{leading_decodes, main_slot, reshape_and_cache_flash};
use crate::runtime::{cdiv, Runtime};
use crate::step_buffer::{StepBuffer, StepSignature};

/// `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` of the route's launcher.
const FLOAT_WORKSPACE_BYTES: i64 = 64 << 20;
/// `FLASHINFER_PREFILL_WORKSPACE_BYTES_PER_ELEM`.
const FLOAT_WORKSPACE_BYTES_PER_ELEM: i64 = 16;
/// `_int_workspace_buffer` of FlashInfer's wrappers.
const INT_WORKSPACE_BYTES: i64 = 8 << 20;
/// `TensorLayout["HND"]`.
const LAYOUT_HND: i64 = 1;
/// The bases of rotary embeddings the kernels do not apply
/// (`pos_encoding_mode="NONE"`).
const NO_ROPE_THETA: f64 = 1e4;
/// The block id of a page that no token reads.
const NULL_BLOCK_ID: i32 = 0;

/// The sizes of the attention on one rank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionDims {
    /// Query heads, and key and value heads.
    pub heads: i64,
    pub kv_heads: i64,
    pub head_dim: i64,
    /// Tokens per block of the KV cache.
    pub page_size: i64,
}

impl AttentionDims {
    /// Bytes of a layer's fp8 keys and values in a block.
    pub fn page_bytes(&self) -> i64 {
        self.kv_heads * self.page_size * 2 * self.head_dim
    }
}

/// What a planner has to have room for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionLimits {
    pub max_num_reqs: i64,
    pub max_num_tokens: i64,
    /// Blocks of a request of `max_model_len` tokens.
    pub max_pages_per_req: i64,
    /// `num_speculative_tokens`.
    pub num_spec_tokens: i64,
}

/// One request's part of a step.
#[derive(Debug, Clone, Copy)]
pub struct AttentionRequest<'a> {
    pub query_len: i64,
    pub num_computed_tokens: i64,
    /// The request's blocks of the group, in order. Those behind the sliding
    /// window may be another request's by now.
    pub blocks: &'a [i32],
}

/// The memory all planners of a rank share for the partial results of split
/// requests (`_get_workspace_buffer`; `set_workspace_buffer` gives the first
/// planner's to the others).
#[derive(Debug, Clone)]
pub struct FloatWorkspace(Rc<Tensor>);

impl FloatWorkspace {
    pub fn new(rt: &Runtime, dims: &AttentionDims, max_num_tokens: i64) -> Result<Self> {
        let rows = max_num_tokens * dims.heads * dims.head_dim;
        let bytes = FLOAT_WORKSPACE_BYTES.max(rows * FLOAT_WORKSPACE_BYTES_PER_ELEM);
        Ok(Self(Rc::new(ops::zeros(&[bytes], DType::U8, rt.device())?)))
    }
}

/// Page-locked buffers from which plans are copied to the GPU. The host does
/// not wait for the copy, so a buffer is free again only when the GPU has
/// passed it.
#[derive(Debug, Default)]
struct HostWorkspaces {
    used: Vec<(Tensor, Event)>,
}

impl HostWorkspaces {
    fn take(&mut self) -> Result<Tensor> {
        for at in 0..self.used.len() {
            if self.used[at].1.query()? {
                return Ok(self.used.swap_remove(at).0);
            }
        }
        ops::empty_pinned(&[INT_WORKSPACE_BYTES], DType::U8)
    }

    /// Keeps `workspace` until the GPU has done what is launched so far.
    fn give_back(&mut self, workspace: Tensor, rt: &Runtime) -> Result<()> {
        self.used.push((workspace, rt.launched()?));
        Ok(())
    }
}

/// Where a wrapper keeps its plan on the GPU.
#[derive(Debug)]
struct Wrapper {
    int_workspace: Tensor,
    /// int32 `[requests + 1]`: the first query row of each request.
    qo_indptr: StepBuffer,
}

impl Wrapper {
    fn new(rt: &Runtime, max_num_reqs: i64) -> Result<Self> {
        Ok(Self {
            int_workspace: ops::empty(&[INT_WORKSPACE_BYTES], DType::U8, rt.device())?,
            qo_indptr: StepBuffer::new(max_num_reqs + 1, DType::I32, rt.device())?,
        })
    }
}

/// A plan for some of the requests of a step, with what its launches read.
#[derive(Debug)]
struct Planned {
    /// The query rows, among those of the step.
    first_row: i64,
    rows: i64,
    causal: bool,
    /// `PrefillPlanInfo::ToVector`.
    info: Vec<i64>,
    int_workspace: Tensor,
    qo_indptr: Tensor,
    kv_indptr: Tensor,
    kv_indices: Tensor,
    last_page_len: Tensor,
}

/// What the layers of a KV group need for a step (`FlashInferMetadata`).
#[derive(Debug)]
pub struct AttentionStep {
    num_tokens: i64,
    /// int64 `[tokens]`: where the keys and values of the step go.
    slot_mapping: Tensor,
    decode: Option<Planned>,
    prefill: Option<Planned>,
}

impl AttentionStep {
    pub fn num_tokens(&self) -> i64 {
        self.num_tokens
    }

    pub fn slot_mapping(&self) -> &Tensor {
        &self.slot_mapping
    }

    /// Whether the step has only decodes, the steps a CUDA graph can hold.
    pub fn is_decode(&self) -> bool {
        self.prefill.is_none()
    }

    /// What a CUDA graph of the group's layers keeps of this step.
    pub fn sign(&self, signature: &mut StepSignature) -> Result<()> {
        signature.number("attention tokens", self.num_tokens);
        signature.tensor("slot mapping", &self.slot_mapping)?;
        for planned in self.decode.iter().chain(&self.prefill) {
            signature.number("attention rows", planned.rows);
            for &number in &planned.info {
                signature.number("attention plan", number);
            }
            signature.tensor("attention plan", &planned.int_workspace)?;
            signature.tensor("query starts", &planned.qo_indptr)?;
            signature.tensor("page starts", &planned.kv_indptr)?;
            signature.tensor("last page lengths", &planned.last_page_len)?;
            // A step has as many pages as its requests need; the kernels get
            // only the address.
            let page_numbers = ops::narrow(&planned.kv_indices, 0, 0, 1)?;
            signature.tensor("page numbers", &page_numbers)?;
        }
        Ok(())
    }
}

/// The requests of a step as FlashInfer describes them, on the host.
#[derive(Debug, PartialEq, Eq)]
struct PagedRequests {
    /// The first query row of each request, and the end.
    qo_indptr: Vec<i32>,
    /// The first of each request's pages in `kv_indices`, and the end.
    kv_indptr: Vec<i32>,
    kv_indices: Vec<i32>,
    last_page_len: Vec<i32>,
    /// Tokens of each request with those of the step.
    kv_lens: Vec<i32>,
    slots: Vec<i64>,
}

impl PagedRequests {
    /// `_compute_flashinfer_kv_metadata` and `_compute_slot_mappings_kernel`.
    /// Blocks wholly behind the `window_left` tokens in front of a request's
    /// first token of the step become the null block (`gather_block_tables`);
    /// -1: the group has no window.
    fn new(requests: &[AttentionRequest<'_>], page_size: i64, window_left: i64) -> Result<Self> {
        let int = |v: i64| i32::try_from(v).map_err(|_| Error::new(format!("{v} is no int32")));
        let mut out = Self {
            qo_indptr: vec![0],
            kv_indptr: vec![0],
            kv_indices: Vec::new(),
            last_page_len: Vec::new(),
            kv_lens: Vec::new(),
            slots: Vec::new(),
        };
        let mut rows = 0;
        for r in requests {
            if r.query_len <= 0 || r.num_computed_tokens < 0 {
                return Err(Error::new(format!(
                    "a request of {} tokens behind {}",
                    r.query_len, r.num_computed_tokens
                )));
            }
            let len = r.num_computed_tokens + r.query_len;
            let pages = usize::try_from(cdiv(len, page_size))
                .ok()
                .and_then(|pages| r.blocks.get(..pages))
                .ok_or_else(|| Error::new(format!("{} blocks for {len} tokens", r.blocks.len())))?;
            for position in r.num_computed_tokens..len {
                let slot = main_slot(r.blocks, position, page_size, 1, 0, 1)?;
                out.slots.push(slot);
            }
            rows += r.query_len;
            out.qo_indptr.push(int(rows)?);
            let left = match window_left {
                -1 => 0,
                reach => (r.num_computed_tokens - reach).max(0) / page_size,
            };
            out.kv_indices
                .extend((0..).zip(pages).map(|(i, &page)| match i < left {
                    true => NULL_BLOCK_ID,
                    false => page,
                }));
            out.kv_indptr.push(int(out.kv_indices.len() as i64)?);
            out.last_page_len.push(int((len - 1) % page_size + 1)?);
            out.kv_lens.push(int(len)?);
        }
        Ok(out)
    }
}

/// `FlashInferMetadataBuilder` of one KV group, with the kernels of its
/// layers.
#[derive(Debug)]
pub struct AttentionPlanner {
    dims: AttentionDims,
    limits: AttentionLimits,
    /// Tokens before a token that its query sees, or -1 for all.
    window_left: i64,
    plan: TvmFunction,
    paged_run: TvmFunction,
    float_workspace: FloatWorkspace,
    host: HostWorkspaces,
    prefill: Option<Wrapper>,
    decode: Option<Wrapper>,
    /// The wrappers of the decode steps that CUDA graphs hold, by requests
    /// and tokens per request (`_decode_wrappers_cudagraph`).
    graph_decodes: HashMap<(i64, i64), Wrapper>,
    kv_indptr: StepBuffer,
    kv_indices: StepBuffer,
    last_page_len: StepBuffer,
    slot_mapping: StepBuffer,
}

impl AttentionPlanner {
    /// For a group of layers that see `sliding_window` tokens, or all.
    pub fn new(
        rt: &Runtime,
        dims: AttentionDims,
        limits: AttentionLimits,
        sliding_window: Option<i64>,
        float_workspace: &FloatWorkspace,
    ) -> Result<Self> {
        if dims.head_dim != 128 {
            return Err(Error::new(format!(
                "attention heads of {}, the modules are built for 128",
                dims.head_dim
            )));
        }
        let (module, window_left) = match sliding_window {
            Some(window) => (FlashInferModule::BatchPrefillFp8Window, window - 1),
            None => (FlashInferModule::BatchPrefillFp8, -1),
        };
        let module = flashinfer::load(module)?;
        let buffer = |len, dtype| StepBuffer::new(len, dtype, rt.device());
        let AttentionLimits {
            max_num_reqs,
            max_num_tokens,
            max_pages_per_req,
            ..
        } = limits;
        Ok(Self {
            dims,
            limits,
            window_left,
            plan: module.function("plan")?,
            paged_run: module.function("paged_run")?,
            float_workspace: float_workspace.clone(),
            host: HostWorkspaces::default(),
            prefill: None,
            decode: None,
            graph_decodes: HashMap::new(),
            kv_indptr: buffer(max_num_reqs + 1, DType::I32)?,
            kv_indices: buffer(max_num_reqs * max_pages_per_req, DType::I32)?,
            last_page_len: buffer(max_num_reqs, DType::I32)?,
            slot_mapping: buffer(max_num_tokens, DType::I64)?,
        })
    }

    /// `FlashInferMetadataBuilder.build`: the plans for `requests`, whose
    /// tensors are the planner's own until the next step. With `graph` a
    /// step of decodes is planned so that a CUDA graph can hold it
    /// (`enable_cuda_graph`): the plan of a later step with as many requests
    /// and tokens per request takes its place in the same memory.
    pub fn step(
        &mut self,
        rt: &Runtime,
        requests: &[AttentionRequest<'_>],
        graph: bool,
    ) -> Result<AttentionStep> {
        let query_lens: Vec<i64> = requests.iter().map(|r| r.query_len).collect();
        let num_tokens: i64 = query_lens.iter().sum();
        let num_reqs = requests.len() as i64;
        if requests.is_empty()
            || num_reqs > self.limits.max_num_reqs
            || num_tokens > self.limits.max_num_tokens
        {
            return Err(Error::new(format!(
                "a step of {num_reqs} requests and {num_tokens} tokens, room is for {} and {}",
                self.limits.max_num_reqs, self.limits.max_num_tokens
            )));
        }
        let paged = PagedRequests::new(requests, self.dims.page_size, self.window_left)?;
        self.kv_indptr.put(&paged.kv_indptr, &[num_reqs + 1])?;
        let pages = paged.kv_indices.len() as i64;
        self.kv_indices.put(&paged.kv_indices, &[pages])?;
        self.last_page_len.put(&paged.last_page_len, &[num_reqs])?;
        let slot_mapping = self.slot_mapping.put(&paged.slots, &[num_tokens])?;

        let decodes = leading_decodes(&query_lens, 1 + self.limits.num_spec_tokens);
        let prefill = match decodes < requests.len() {
            true => Some(self.plan(rt, &paged, decodes..requests.len(), PlanKind::Prefill)?),
            false => None,
        };
        let decode = match query_lens.first() {
            Some(&query_len) if decodes > 0 => {
                let kind = PlanKind::Decode {
                    query_len,
                    graph: graph && prefill.is_none(),
                };
                Some(self.plan(rt, &paged, 0..decodes, kind)?)
            }
            _ => None,
        };
        Ok(AttentionStep {
            num_tokens,
            slot_mapping,
            decode,
            prefill,
        })
    }

    /// The wrapper's `plan` for the requests in `range`.
    fn plan(
        &mut self,
        rt: &Runtime,
        paged: &PagedRequests,
        range: Range<usize>,
        kind: PlanKind,
    ) -> Result<Planned> {
        let num_reqs = range.len() as i64;
        let max_num_reqs = self.limits.max_num_reqs;
        let wrapper = match kind {
            PlanKind::Prefill => get_or_new(&mut self.prefill, rt, max_num_reqs)?,
            PlanKind::Decode { graph: false, .. } => {
                get_or_new(&mut self.decode, rt, max_num_reqs)?
            }
            PlanKind::Decode { query_len, .. } => {
                match self.graph_decodes.entry((num_reqs, query_len)) {
                    Entry::Occupied(entry) => entry.into_mut(),
                    Entry::Vacant(entry) => entry.insert(Wrapper::new(rt, max_num_reqs)?),
                }
            }
        };
        // A query of one token has no later one to hide.
        let (causal, uniform, graph) = match kind {
            PlanKind::Prefill => (true, 0, false),
            PlanKind::Decode { query_len, graph } => (query_len > 1, query_len, graph),
        };
        let first_row = paged.qo_indptr[range.start];
        let qo_indptr: Vec<i32> = paged.qo_indptr[range.start..=range.end]
            .iter()
            .map(|row| row - first_row)
            .collect();
        let rows = i64::from(paged.qo_indptr[range.end] - first_row);
        let host = |data: &[i32]| Tensor::from_slice(data, &[data.len() as i64], Device::Cpu);
        let workspace = self.host.take()?;
        let AttentionDims {
            heads,
            kv_heads,
            head_dim,
            page_size,
        } = self.dims;
        let info = self.plan.call_ints(&[
            TvmArg::Tensor(&self.float_workspace.0),
            TvmArg::Tensor(&wrapper.int_workspace),
            TvmArg::Tensor(&workspace),
            TvmArg::Tensor(&host(&qo_indptr)?),
            TvmArg::Tensor(&host(&paged.kv_indptr[range.start..=range.end])?),
            TvmArg::Tensor(&host(&paged.kv_lens[range.clone()])?),
            TvmArg::Int(rows),
            TvmArg::Int(num_reqs),
            TvmArg::Int(heads),
            TvmArg::Int(kv_heads),
            TvmArg::Int(page_size),
            TvmArg::Bool(graph),
            TvmArg::Int(head_dim),
            TvmArg::Int(head_dim),
            TvmArg::Bool(causal),
            TvmArg::Int(self.window_left),
            // fixed_split_size, disable_split_kv, num_colocated_ctas
            TvmArg::Int(-1),
            TvmArg::Bool(false),
            TvmArg::Int(0),
            TvmArg::Int(uniform),
            TvmArg::Bool(uniform > 0),
        ])?;
        // `plan` launched the copy of the workspace to the GPU.
        self.host.give_back(workspace, rt)?;
        let from = range.start as i64;
        Ok(Planned {
            first_row: i64::from(first_row),
            rows,
            causal,
            info,
            int_workspace: wrapper.int_workspace.shallow_clone()?,
            qo_indptr: wrapper.qo_indptr.put(&qo_indptr, &[num_reqs + 1])?,
            kv_indptr: ops::narrow(
                &self.kv_indptr.front(&[from + num_reqs + 1])?,
                0,
                from,
                num_reqs + 1,
            )?,
            kv_indices: self.kv_indices.front(&[paged.kv_indices.len() as i64])?,
            last_page_len: ops::narrow(
                &self.last_page_len.front(&[from + num_reqs])?,
                0,
                from,
                num_reqs,
            )?,
        })
    }

    /// The wrappers' `run` over the rows of `step`: the attention of `query`
    /// (float16 `[tokens, heads, head_dim]`) over `keys` and `values`, a
    /// layer's float8_e4m3fn pages `[blocks, kv_heads, page_size, head_dim]`.
    /// Returns float16 like `query`.
    pub fn attend(
        &self,
        step: &AttentionStep,
        query: &Tensor,
        [keys, values]: [&Tensor; 2],
    ) -> Result<Tensor> {
        let AttentionDims {
            heads, head_dim, ..
        } = self.dims;
        let sizes = query.sizes()?;
        if sizes != [step.num_tokens, heads, head_dim] {
            return Err(Error::new(format!(
                "queries {sizes:?} for a step of {} tokens with {heads} heads of {head_dim}",
                step.num_tokens
            )));
        }
        let out = ops::empty_like(query)?;
        for planned in step.prefill.iter().chain(&step.decode) {
            let rows = |t: &Tensor| ops::narrow(t, 0, planned.first_row, planned.rows);
            let returned = self.paged_run.call(&[
                TvmArg::Tensor(&self.float_workspace.0),
                TvmArg::Tensor(&planned.int_workspace),
                TvmArg::IntArray(&planned.info),
                TvmArg::Tensor(&rows(query)?),
                TvmArg::Tensor(keys),
                TvmArg::Tensor(values),
                TvmArg::Tensor(&planned.qo_indptr),
                TvmArg::Tensor(&planned.kv_indptr),
                TvmArg::Tensor(&planned.kv_indices),
                TvmArg::Tensor(&planned.last_page_len),
                TvmArg::Tensor(&rows(&out)?),
                // No log-sum-exp.
                TvmArg::None,
                // `MaskMode`: causal or none.
                TvmArg::Int(i64::from(planned.causal)),
                TvmArg::Int(LAYOUT_HND),
                TvmArg::Int(self.window_left),
                TvmArg::Bool(SM75_ENABLE_PDL),
                // Custom mask (2), ALiBi slopes, scales and offsets of other
                // attention variants.
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                // No cap on the scores.
                TvmArg::Float(0.0),
                TvmArg::Float((head_dim as f64).powf(-0.5)),
                TvmArg::Float(1.0),
                TvmArg::Float(1.0 / NO_ROPE_THETA),
                TvmArg::Int(0),
            ])?;
            if returned != TvmValue::None {
                return Err(Error::new(format!("paged_run returned {returned:?}")));
            }
        }
        Ok(out)
    }
}

/// What a plan is for.
#[derive(Debug, Clone, Copy)]
enum PlanKind {
    Prefill,
    /// Every request has `query_len` tokens.
    Decode {
        query_len: i64,
        graph: bool,
    },
}

fn get_or_new<'a>(
    slot: &'a mut Option<Wrapper>,
    rt: &Runtime,
    max_num_reqs: i64,
) -> Result<&'a mut Wrapper> {
    if slot.is_none() {
        *slot = Some(Wrapper::new(rt, max_num_reqs)?);
    }
    slot.as_mut()
        .ok_or_else(|| Error::new("no attention wrapper"))
}

/// The keys and values of a layer in the pages of its group, uint8 `[blocks,
/// kv_heads, page_size, 2 * head_dim]` (`KVCacheLayout.BLHNC` without the
/// layers): views for writing them, uint8 `[blocks, page_size, kv_heads,
/// head_dim]`, and for the kernels, float8_e4m3fn `[blocks, kv_heads,
/// page_size, head_dim]`.
#[derive(Debug)]
pub struct AttentionPages {
    stored: [Tensor; 2],
    read: [Tensor; 2],
}

impl AttentionPages {
    /// The layer whose keys and values begin at byte `offset` of each page.
    pub fn in_pages(pages: &Pages<'_>, offset: i64, dims: &AttentionDims) -> Result<Self> {
        let start = pages.region("K/V", offset, dims.page_bytes(), 1)?;
        let row = 2 * dims.head_dim;
        let head = dims.page_size * row;
        let sizes = [pages.blocks(), dims.kv_heads, dims.page_size, row];
        let strides = [pages.page_bytes(), head, row, 1];
        let bytes = pages.elements(DType::U8)?;
        Self::new(&ops::as_strided(&bytes, &sizes, &strides, start)?, dims)
    }

    pub fn new(pages: &Tensor, dims: &AttentionDims) -> Result<Self> {
        let sizes = pages.sizes()?;
        let AttentionDims {
            kv_heads,
            head_dim,
            page_size,
            ..
        } = *dims;
        if pages.dtype()? != DType::U8 || sizes[1..] != [kv_heads, page_size, 2 * head_dim] {
            return Err(Error::new(format!(
                "KV pages {:?} {sizes:?} for {dims:?}",
                pages.dtype()?
            )));
        }
        let half = |t: &Tensor, n: i64| ops::narrow(t, -1, n * head_dim, head_dim);
        let stored = ops::transpose(pages, 1, 2)?;
        let read = ops::view_dtype(pages, DType::F8E4M3)?;
        Ok(Self {
            stored: [half(&stored, 0)?, half(&stored, 1)?],
            read: [half(&read, 0)?, half(&read, 1)?],
        })
    }

    /// `FlashInferImpl.do_kv_cache_update`: writes the keys and values of a
    /// step, float16 `[tokens, kv_heads, head_dim]`, to their slots. `scale`
    /// is the layer's `_k_scale` and `_v_scale`, 1 without calibration.
    pub fn store(
        &self,
        step: &AttentionStep,
        key: &Tensor,
        value: &Tensor,
        scale: &Tensor,
    ) -> Result<()> {
        let [keys, values] = &self.stored;
        reshape_and_cache_flash(key, value, keys, values, &step.slot_mapping, scale, scale)
    }

    /// The views for writing keys and values.
    pub fn stored(&self) -> [&Tensor; 2] {
        let [keys, values] = &self.stored;
        [keys, values]
    }

    pub fn read(&self) -> [&Tensor; 2] {
        let [keys, values] = &self.read;
        [keys, values]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(query_len: i64, num_computed_tokens: i64, blocks: &[i32]) -> AttentionRequest<'_> {
        AttentionRequest {
            query_len,
            num_computed_tokens,
            blocks,
        }
    }

    #[test]
    fn requests_are_described_by_their_pages() {
        let requests = [request(8, 28, &[5, 9, 2]), request(16, 16, &[7, 3, 1])];
        let paged = PagedRequests::new(&requests, 16, -1).unwrap();
        assert_eq!(paged.qo_indptr, [0, 8, 24]);
        // 36 tokens on three pages, 32 on two; the table may be longer.
        assert_eq!(paged.kv_indptr, [0, 3, 5]);
        assert_eq!(paged.kv_indices, [5, 9, 2, 7, 3]);
        assert_eq!(paged.last_page_len, [4, 16]);
        assert_eq!(paged.kv_lens, [36, 32]);
        assert_eq!(paged.slots[..5], [156, 157, 158, 159, 32]);
        assert_eq!(paged.slots[8..], (48..64).collect::<Vec<i64>>());
    }

    #[test]
    fn blocks_behind_the_window_become_the_null_block() {
        let blocks: Vec<i32> = (1..=6).collect();
        let indices = |computed, window_left| {
            let r = request(4, computed, &blocks);
            PagedRequests::new(&[r], 16, window_left)
                .unwrap()
                .kv_indices
        };
        // Token 80 sees 17 to 79 through a window of 64, token 79 also 16.
        assert_eq!(indices(80, 63), [0, 2, 3, 4, 5, 6]);
        assert_eq!(indices(79, 63), [0, 2, 3, 4, 5, 6]);
        assert_eq!(indices(78, 63), [1, 2, 3, 4, 5, 6]);
        assert_eq!(indices(80, -1), [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn requests_need_tokens_and_blocks() {
        for (r, message) in [
            (request(0, 4, &[1]), "a request of 0 tokens behind 4"),
            (request(1, 16, &[1]), "1 blocks for 17 tokens"),
        ] {
            let e = PagedRequests::new(&[r], 16, -1).unwrap_err();
            assert_eq!(e.to_string(), message);
        }
    }
}
