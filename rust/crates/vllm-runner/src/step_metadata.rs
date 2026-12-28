// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The attention metadata of a step (`prepare_attn` of the reference's model
//! runner v2 and of its Mamba states, and the metadata builders they call):
//! from each request's blocks the state slots of the GDN and PLE groups, the
//! block tables of the QSA layers and the draft model, and what the layers
//! read besides.
//!
//! All of it lies in buffers that live as long as the runner. In a step whose
//! requests all verify drafts the layers read nothing else, so a CUDA graph of
//! such a step finds the next one's values in the same place. Other steps need
//! tensors of their own on top (the tokens and rows of their parts), as in the
//! reference.

use vllm_model::drafts::DraftStep;
use vllm_model::gdn::{GdnMetadata, GdnRequest};
use vllm_model::ops;
use vllm_model::ple::{PleMetadata, PleRequest};
use vllm_model::qsa::{QsaBuffers, QsaDrafts, QsaMetadata, QsaRequest};
use vllm_model::step_buffer::StepBuffer;
use vllm_sys::{DType, Device, Error, Result, Tensor};

use crate::align::state_column;
use crate::kv_cache::{GroupRole, KvLayout};

/// `PAD_SLOT_ID`: the aligned state index of a row without a request.
const PAD_SLOT_ID: i32 = -1;

/// The block id of a block-table column without a block.
const NULL_BLOCK_ID: i32 = 0;

/// A request of the step.
#[derive(Debug, Clone, Copy)]
pub struct StepRequest<'a> {
    /// Its tokens in the step, drafts included.
    pub query_len: i64,
    pub num_computed_tokens: i64,
    /// The scheduler's count of them, at least as high.
    pub planned_computed_tokens: i64,
    /// Whether the request is still in its prompt (`is_prefilling`).
    pub is_prefilling: bool,
    /// Each group's blocks, in table order.
    pub blocks: &'a [Vec<i32>],
}

impl StepRequest<'_> {
    /// Whether the step verifies drafts of the request
    /// (`num_decode_draft_tokens >= 0`).
    fn verifies(&self, num_spec: i64) -> bool {
        num_spec > 0 && self.query_len <= 1 + num_spec && !self.is_prefilling
    }

    /// The `slots` blocks of state group `g`, from the one that holds the
    /// request's state after the step on: in mode `align` from the column of
    /// its last token (`block_table[g][(seq_len - 1) // block_size]`), else
    /// from the first. The null block past the request's blocks. The first
    /// `used` must be the request's own.
    fn state_slots(
        &self,
        layout: &KvLayout,
        g: usize,
        slots: usize,
        used: usize,
    ) -> Result<Vec<i32>> {
        let seq_len = self.num_computed_tokens + self.query_len;
        let first = match layout.prefix_caching {
            true => state_column(seq_len, layout.block_size),
            false => 0,
        };
        let first = usize::try_from(first).map_err(|_| Error::new("negative state column"))?;
        let blocks = self.group(g)?;
        let row: Vec<i32> = (first..first + slots)
            .map(|column| blocks.get(column).copied().unwrap_or(NULL_BLOCK_ID))
            .collect();
        if used > slots || row[..used].contains(&NULL_BLOCK_ID) {
            return Err(Error::new(format!(
                "{used} states of a request of {seq_len} tokens in blocks {row:?} of group {g}"
            )));
        }
        Ok(row)
    }

    /// Its blocks in group `g`.
    pub(crate) fn group(&self, g: usize) -> Result<&[i32]> {
        self.blocks
            .get(g)
            .map(Vec::as_slice)
            .ok_or_else(|| Error::new(format!("a request without blocks in group {g}")))
    }
}

/// The metadata of a step's forward.
#[derive(Debug)]
pub struct StepMetadata {
    /// Of each GDN group.
    pub gdn: Vec<GdnMetadata>,
    pub ple: Option<PleMetadata>,
    pub qsa: Option<QsaMetadata>,
}

/// Where the state slots of the GDN and PLE groups lie.
#[derive(Debug)]
enum StateSlots {
    /// Mode `align`: `mamba_aligned_state_indices`, int32 `[state groups,
    /// max_num_reqs, 1 + num_spec]`. The layers read views of it.
    Aligned(StepBuffer),
    /// int32 `[max_num_reqs, 1 + num_spec]` of each state group.
    PerGroup(Vec<StepBuffer>),
}

/// The buffers of the metadata of steps of one KV layout.
#[derive(Debug)]
pub struct MetadataBuffers {
    /// Whether the mode runs full CUDA graphs ([`MetadataBuffers::new`]).
    full_graphs: bool,
    max_num_reqs: usize,
    device: Device,
    /// The GDN and PLE groups, in group order.
    state_groups: Vec<usize>,
    /// `1 + num_spec`: the states a request's step may leave.
    states_per_request: usize,
    state_slots: StateSlots,
    /// int32 `[max_num_reqs]`: the PLE's slots without those between them.
    ple_slots: StepBuffer,
    num_accepted: StepBuffer,
    qsa: Option<QsaBuffers>,
}

impl MetadataBuffers {
    /// The buffers of a runner on `layout` for steps of up to `max_num_reqs`
    /// requests and `max_num_tokens` tokens. `full_graphs`: the mode captures
    /// full CUDA graphs (`cudagraph_mode.has_full_cudagraphs()`), with which
    /// the reference's PLE builder keeps the state slots of a verifying step
    /// in a dense buffer; the stride is part of the kernels' specialization.
    pub fn new(
        layout: &KvLayout,
        max_num_reqs: usize,
        max_num_tokens: i64,
        full_graphs: bool,
        device: Device,
    ) -> Result<Self> {
        let qwen4 = layout.qwen4()?;
        let state_groups: Vec<usize> = (0..layout.groups.len())
            .filter(|&g| matches!(layout.groups[g], GroupRole::Gdn | GroupRole::Ple))
            .collect();
        let states_per_request = 1 + layout.speculative_blocks();
        let int32 = |len: usize| StepBuffer::new(len as i64, DType::I32, device);
        let of_group = max_num_reqs * states_per_request;
        let state_slots = match layout.prefix_caching {
            true => StateSlots::Aligned(int32(state_groups.len() * of_group)?),
            false => StateSlots::PerGroup(
                (state_groups.iter())
                    .map(|_| int32(of_group))
                    .collect::<Result<_>>()?,
            ),
        };
        let has = |role| layout.groups.contains(&role);
        let qsa = has(GroupRole::QsaMain)
            .then(|| {
                QsaBuffers::new(
                    max_num_reqs as i64,
                    max_num_tokens,
                    qwen4.table_width,
                    &qwen4.qsa_compressed_pages(layout.page_bytes)?,
                    device,
                )
            })
            .transpose()?;
        Ok(Self {
            full_graphs,
            max_num_reqs,
            device,
            state_groups,
            states_per_request,
            state_slots,
            ple_slots: int32(max_num_reqs)?,
            num_accepted: int32(max_num_reqs)?,
            qsa,
        })
    }

    /// The state slots of each state group as the last step of `num_reqs`
    /// requests left them, int32 `[num_reqs, 1 + num_spec]` (for tests).
    pub fn state_slots(&self, num_reqs: usize) -> Result<Vec<Tensor>> {
        let slots = self.states_per_request as i64;
        match &self.state_slots {
            StateSlots::PerGroup(buffers) => (buffers.iter())
                .map(|buffer| buffer.front(&[num_reqs as i64, slots]))
                .collect(),
            StateSlots::Aligned(buffer) => {
                let groups = self.state_groups.len() as i64;
                Self::of_groups(
                    &buffer.front(&[groups, self.max_num_reqs as i64, slots])?,
                    num_reqs,
                )
            }
        }
    }

    /// The rows of the first `num_reqs` requests of each state group in
    /// `aligned`, the slots of them all.
    fn of_groups(aligned: &Tensor, num_reqs: usize) -> Result<Vec<Tensor>> {
        (0..aligned.sizes()?[0])
            .map(|k| ops::narrow(&ops::select(aligned, 0, k)?, 0, 0, num_reqs as i64))
            .collect()
    }

    /// The metadata of a step of `requests`, in batch order.
    /// `query_start_loc`: int32 `[requests + 1 or more]` on the device, where
    /// the tokens of each request start; `num_accepted`: with speculative
    /// decoding int32 `[requests]`, the tokens the step before accepted of
    /// each ([`crate::align::AcceptedTokens::of_batch`]).
    pub fn build(
        &self,
        layout: &KvLayout,
        requests: &[StepRequest<'_>],
        query_start_loc: &Tensor,
        num_accepted: Option<&Tensor>,
    ) -> Result<StepMetadata> {
        if requests.is_empty() || requests.len() > self.max_num_reqs {
            return Err(Error::new(format!(
                "{} requests in a step of at most {}",
                requests.len(),
                self.max_num_reqs
            )));
        }
        let num_spec = self.states_per_request as i64 - 1;
        if num_accepted.is_some() != (num_spec > 0) {
            return Err(Error::new(format!(
                "accepted tokens in a step with up to {num_spec} drafts: {}",
                num_accepted.is_some()
            )));
        }
        let num_accepted = num_accepted
            .map(|counts| self.num_accepted.put_tensor(counts))
            .transpose()?;
        let verifies: Vec<bool> = requests.iter().map(|r| r.verifies(num_spec)).collect();
        let state_slots = self.write_state_slots(layout, requests, &verifies)?;
        let of_group = |g: usize| -> Result<&StateRows> {
            (self.state_groups.iter())
                .position(|&s| s == g)
                .and_then(|k| state_slots.get(k))
                .ok_or_else(|| Error::new(format!("group {g} is not a state group")))
        };
        let mut meta = StepMetadata {
            gdn: Vec::new(),
            ple: None,
            qsa: None,
        };
        for (g, role) in layout.groups.iter().enumerate() {
            match role {
                GroupRole::Gdn => {
                    let gdn_requests: Vec<GdnRequest> = requests
                        .iter()
                        .map(|r| GdnRequest {
                            query_len: r.query_len,
                            num_computed_tokens: r.num_computed_tokens,
                            is_prefilling: r.is_prefilling,
                        })
                        .collect();
                    let slots = &of_group(g)?.tensor;
                    meta.gdn.push(match &num_accepted {
                        None => {
                            let first = ops::select(slots, 1, 0)?;
                            GdnMetadata::new(&gdn_requests, first, self.device)?
                        }
                        Some(num_accepted) => {
                            let step = DraftStep {
                                state_slots: slots,
                                query_start_loc,
                                num_accepted,
                                verifies: &verifies,
                            };
                            GdnMetadata::with_drafts(&gdn_requests, &step, self.device)?
                        }
                    });
                }
                GroupRole::Ple => {
                    let ple_requests: Vec<PleRequest> = requests
                        .iter()
                        .map(|r| PleRequest {
                            query_len: r.query_len,
                            num_computed_tokens: r.num_computed_tokens,
                        })
                        .collect();
                    let rows = of_group(g)?;
                    // Without drafts the reference's builder makes the slots
                    // a tensor of their own, with full graphs those of a
                    // verifying step too; else they are the first column of
                    // the state slots.
                    let dense = || {
                        let n = requests.len() as i64;
                        self.ple_slots.put(&rows.first, &[n, 1])
                    };
                    meta.ple = Some(match &num_accepted {
                        None => {
                            let slots = ops::select(&dense()?, 1, 0)?;
                            PleMetadata::new(&ple_requests, &slots, self.device)?
                        }
                        Some(num_accepted) => {
                            let slots = match self.full_graphs && verifies.iter().all(|&v| v) {
                                true => dense()?,
                                false => rows.tensor.shallow_clone()?,
                            };
                            let step = DraftStep {
                                state_slots: &slots,
                                query_start_loc,
                                num_accepted,
                                verifies: &verifies,
                            };
                            PleMetadata::with_drafts(&ple_requests, &step, self.device)?
                        }
                    });
                }
                // The ring goes with the main group. The draft model's K/V the
                // target does not read, the others another model has.
                GroupRole::QsaRing | GroupRole::Draft | GroupRole::Window | GroupRole::Full => {}
                GroupRole::QsaMain => {
                    meta.qsa = Some(self.qsa_metadata(layout, g, requests, num_spec)?);
                }
            }
        }
        Ok(meta)
    }

    /// The state slots of each state group, in the order of `state_groups`.
    fn write_state_slots(
        &self,
        layout: &KvLayout,
        requests: &[StepRequest<'_>],
        verifies: &[bool],
    ) -> Result<Vec<StateRows>> {
        let slots = self.states_per_request;
        let rows = self
            .state_groups
            .iter()
            .map(|&g| {
                let mut rows = Vec::with_capacity(requests.len() * slots);
                for (request, &verifies) in requests.iter().zip(verifies) {
                    let used = if verifies {
                        request.query_len as usize
                    } else {
                        1
                    };
                    rows.extend(request.state_slots(layout, g, slots, used)?);
                }
                Ok(rows)
            })
            .collect::<Result<Vec<Vec<i32>>>>()?;
        let sizes = [requests.len() as i64, slots as i64];
        let tensors = match &self.state_slots {
            StateSlots::PerGroup(buffers) => (buffers.iter().zip(&rows))
                .map(|(buffer, rows)| buffer.put(rows, &sizes))
                .collect::<Result<Vec<_>>>()?,
            StateSlots::Aligned(buffer) => {
                // A row per slot of the runner, the last ones without a
                // request.
                let group = self.max_num_reqs * slots;
                let mut values = vec![PAD_SLOT_ID; rows.len() * group];
                for (to, rows) in values.chunks_mut(group).zip(&rows) {
                    to[..rows.len()].copy_from_slice(rows);
                }
                let all = [rows.len() as i64, self.max_num_reqs as i64, slots as i64];
                Self::of_groups(&buffer.put(&values, &all)?, requests.len())?
            }
        };
        Ok((tensors.into_iter().zip(rows))
            .map(|(tensor, rows)| StateRows {
                tensor,
                first: rows.into_iter().step_by(slots).collect(),
            })
            .collect())
    }

    /// The metadata of the QSA layers, whose main group is `g`.
    fn qsa_metadata(
        &self,
        layout: &KvLayout,
        g: usize,
        requests: &[StepRequest<'_>],
        num_spec: i64,
    ) -> Result<QsaMetadata> {
        let (Some(ring), Some(buffers)) = (
            layout.groups.iter().position(|r| *r == GroupRole::QsaRing),
            &self.qsa,
        ) else {
            return Err(Error::new("QSA layers without a raw-key ring"));
        };
        let qsa_requests = requests
            .iter()
            .map(|r| {
                Ok(QsaRequest {
                    query_len: r.query_len,
                    num_computed_tokens: r.num_computed_tokens,
                    blocks: r.group(g)?,
                    // The request's only block of the ring.
                    ring_block: *r.group(ring)?.first().ok_or_else(|| {
                        Error::new(format!("a request without a block in group {ring}"))
                    })?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let qwen4 = layout.qwen4()?;
        let (qsa_layout, dims) = (qwen4.qsa_layout()?, qwen4.qsa_dims());
        let pages = qwen4.qsa_compressed_pages(layout.page_bytes)?;
        if num_spec == 0 {
            return QsaMetadata::new(&qsa_requests, qsa_layout, dims, &pages, buffers);
        }
        let max_seq_len = (requests.iter())
            .map(|r| r.planned_computed_tokens + r.query_len)
            .max()
            .unwrap_or(0);
        let drafts = QsaDrafts {
            num_spec_tokens: num_spec,
            max_seq_len,
        };
        QsaMetadata::with_drafts(&qsa_requests, qsa_layout, dims, &pages, drafts, buffers)
    }
}

/// The state slots of a state group in a step.
#[derive(Debug)]
struct StateRows {
    /// int32 `[requests, 1 + num_spec]`.
    tensor: Tensor,
    /// The first of each request.
    first: Vec<i32>,
}

/// The number of requests of a step that a full CUDA graph can run: all its
/// requests verify the same, full number of drafts.
pub fn full_graph_requests<'a, 'b: 'a>(
    requests: impl Iterator<Item = &'a StepRequest<'b>>,
    num_spec: i64,
) -> Option<usize> {
    let mut n = 0;
    for r in requests {
        if !r.verifies(num_spec) || r.query_len != 1 + num_spec {
            return None;
        }
        n += 1;
    }
    (n > 0).then_some(n)
}

/// The block tables of the draft model's layers, one for each of its KV
/// groups.
#[derive(Debug)]
pub struct DraftTables {
    groups: Vec<GroupTable>,
}

/// The block table of one KV group, int32 `[max_num_reqs, width]`.
#[derive(Debug)]
struct GroupTable {
    group: usize,
    width: usize,
    buffer: StepBuffer,
}

impl DraftTables {
    /// For the steps of up to `max_num_reqs` requests on `layout`; None
    /// without a draft model.
    pub fn new(layout: &KvLayout, max_num_reqs: usize, device: Device) -> Result<Option<Self>> {
        let groups = (layout.draft_groups())
            .map(|group| {
                let width = layout.table_width_of(group);
                let buffer = StepBuffer::new((max_num_reqs * width) as i64, DType::I32, device)?;
                Ok(GroupTable {
                    group,
                    width,
                    buffer,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((!groups.is_empty()).then_some(Self { groups }))
    }

    /// The tables of a step: int32 `[requests, width]` for each group, from
    /// each request's blocks of every group.
    pub fn put(&self, requests: &[&[Vec<i32>]]) -> Result<Vec<Tensor>> {
        self.groups.iter().map(|g| g.put(requests)).collect()
    }
}

impl GroupTable {
    fn put(&self, requests: &[&[Vec<i32>]]) -> Result<Tensor> {
        let Self {
            group,
            width,
            buffer,
        } = self;
        let mut table = Vec::with_capacity(requests.len() * width);
        for blocks in requests {
            let blocks = (blocks.get(*group))
                .ok_or_else(|| Error::new(format!("a request without blocks in group {group}")))?;
            if blocks.len() > *width {
                return Err(Error::new(format!(
                    "{} draft blocks of a request in a table of {width}",
                    blocks.len()
                )));
            }
            table.extend_from_slice(blocks);
            table.extend((blocks.len()..*width).map(|_| NULL_BLOCK_ID));
        }
        buffer.put(&table, &[requests.len() as i64, *width as i64])
    }
}
