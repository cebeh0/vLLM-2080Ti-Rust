// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The KV cache of one rank, laid out as the reference's planner lays it
//! out for the routes. What every model family has in common is here; the
//! layouts of the families are in [`qwen4`] and [`muse`].
//!
//! - Groups: layers whose K/V or states grow alike share a block table. How
//!   the layers of a model are spread over groups is the planner's
//!   (`_get_packed_kv_cache_groups`, `_get_kv_cache_groups_uniform_page_size`).
//! - Placement in a block: `_place_cache_groups`. A group's layers lie from
//!   byte 0 of its blocks, layers of equal spec back to back, in first-seen
//!   order.
//! - Pools ([`KvPlan`]): either all groups share the blocks of one buffer,
//!   as wide as the widest group, or (compact QSA plan) every group has a
//!   pool of its own page size.
//! - Zeroing: `KVBlockZeroer`, if the cache holds Mamba states or K/V of two
//!   precisions (`needs_kv_cache_zeroing`): whoever had a block before may
//!   have left bytes of another kind. New blocks of the paged attention
//!   groups are then zeroed by `_zero_kv_blocks_kernel` before the step that
//!   first uses them: with one shared pool every attention layer's part of
//!   the block, with pools per group the group's own layers. The zeroing of
//!   the null block at warmup does not run in the routes' eager mode.

use vllm_model::dflash::{DraftCache, DraftConfig};
use vllm_model::model::LayerCache;
use vllm_model::muse::MuseLayerCache;
use vllm_model::ops;
use vllm_model::pages::Pages;
use vllm_model::qsa::KvCacheDtype;
use vllm_model::runtime::{cdiv, grid_dim, next_power_of_2};
use vllm_model::{ModelConfig, Runtime, TpRank};
use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::blocks::{BlockPools, GroupKind};
use crate::runner::ZeroBlocks;

mod muse;
mod qwen4;

pub use muse::MuseKv;
pub use qwen4::{LayerPlacement, MixerPlacement, Qwen4Kv};

/// `CacheConfig.block_size` before the hybrid alignment (`DEFAULT_BLOCK_SIZE`).
const DEFAULT_BLOCK_SIZE: i64 = 64;
/// The largest chunk one program of `_zero_kv_blocks_kernel` clears.
const ZERO_CHUNK: i64 = 1024;
const ZERO_KERNEL: &str = "vllm.v1.worker.utils._zero_kv_blocks_kernel";
/// Bytes of the draft's KV per value (`kv_cache_dtype=float16` of the
/// launcher's speculative config).
const DRAFT_KV_VALUE_BYTES: i64 = 2;

/// What shapes the KV cache besides the model: the settings of a route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvSettings {
    pub max_model_len: i64,
    pub kv_dtype: KvCacheDtype,
    /// `decode_context_parallel_size` (1: none).
    pub dcp_size: usize,
    /// Prefix caching, for a model with Mamba states with
    /// `mamba_cache_mode=align`; else mode `none`.
    pub prefix_caching: bool,
    pub max_num_seqs: usize,
    /// `VllmConfig.max_in_flight_tokens`: tokens scheduled but not settled,
    /// one step's budget per concurrent step. A sliding window holds their
    /// K/V beside its own.
    pub max_in_flight_tokens: i64,
    /// Speculative decoding with a DFlash2 draft.
    pub spec: Option<SpecKv>,
}

/// What speculative decoding with a DFlash2 draft adds to the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecKv {
    /// `num_speculative_tokens`.
    pub num_tokens: i64,
    pub draft: DraftKv,
}

/// The attention KV of the draft model's layers on one rank: float16 keys
/// and values of the last `sliding_window` tokens.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftKv {
    pub num_layers: usize,
    /// KV heads of this rank.
    pub num_kv_heads: i64,
    pub head_dim: i64,
    pub sliding_window: i64,
}

impl DraftKv {
    /// What the draft model of `config` keeps on rank `tp`.
    pub fn new(config: &DraftConfig, tp: TpRank) -> Result<Self> {
        Ok(Self {
            num_layers: config.num_hidden_layers,
            num_kv_heads: config.kv_heads_per_rank(tp)?,
            head_dim: config.head_dim,
            sliding_window: config.sliding_window,
        })
    }

    /// Bytes of one token's keys and values in a layer.
    pub fn row_bytes(&self) -> i64 {
        2 * self.num_kv_heads * self.head_dim * DRAFT_KV_VALUE_BYTES
    }
}

impl SpecKv {
    fn check(&self) -> Result<()> {
        let draft = &self.draft;
        let sizes = [
            self.num_tokens,
            draft.num_kv_heads,
            draft.head_dim,
            draft.sliding_window,
        ];
        if draft.num_layers == 0 || sizes.iter().any(|&n| n <= 0) {
            return Err(Error::new(format!("invalid speculative KV {self:?}")));
        }
        Ok(())
    }
}

/// How the groups' blocks are laid out in the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvPlan {
    /// One pool of `num_blocks` blocks, each as wide as the widest group;
    /// every group's layers lie in the same blocks. `num_blocks` is the
    /// reference's: it measures the count from the memory left after
    /// profiling.
    Shared { num_blocks: usize },
    /// `_get_compact_qsa_configs` (`VLLM_QWEN_AUDIT_COMPACT_KV=1`, which
    /// `docker_runtime.sh` sets with NVFP4 KV): one pool per group of the
    /// group's own page size, with room for `max_num_seqs` requests of
    /// `max_model_len` (`1 + cdiv(max_memory_usage, page)`), back to back
    /// with the QSA history group last. The NVFP4 route gives the history
    /// no memory beyond that, so no count depends on free memory. The
    /// pools need no padding: no layer of the model sets a block-stride
    /// alignment.
    Compact {
        /// With prefix caching: one block more in the pool of every group
        /// with states or a sliding window, so that the state at the end of
        /// a prompt stays cached while the answer moves on. Left out if the
        /// memory does not suffice ([`KvLayout::compact_plan`]).
        spare_states: bool,
    },
}

/// Where a group's pool lies in the buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupPool {
    /// Byte offset of block 0.
    pub base: i64,
    pub page_bytes: i64,
    pub blocks: usize,
}

/// What a KV-cache group holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupRole {
    /// GDN conv and SSM states of some linear-attention layers.
    Gdn,
    /// The PLE short-conv state.
    Ple,
    /// The QSA raw-key rings.
    QsaRing,
    /// The QSA compressed keys and main K/V.
    QsaMain,
    /// The K/V of target layers with a sliding window.
    Window,
    /// The K/V of target layers over the whole context.
    Full,
    /// The K/V of the draft model's layers.
    Draft,
}

/// Where a layer's K/V lies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPlacement {
    pub group: usize,
    /// Its byte offset in the group's block.
    pub offset: i64,
}

/// The layout of the KV cache, from the config and the route's settings.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLayout {
    pub max_model_len: i64,
    pub prefix_caching: bool,
    pub max_num_seqs: usize,
    pub max_in_flight_tokens: i64,
    pub spec: Option<SpecKv>,
    /// Tokens per block of the attention groups on this rank.
    pub block_size: i64,
    /// `decode_context_parallel_size` and this rank's place in its DCP
    /// group (`tp_rank % dcp_size`).
    pub dcp_size: i64,
    pub dcp_rank: i64,
    /// Bytes of the widest group's block: the block of the shared pool.
    pub page_bytes: i64,
    /// Bytes of each group's layers in a block: the page of its own pool.
    pub group_bytes: Vec<i64>,
    pub groups: Vec<GroupRole>,
    /// The K/V of each draft layer.
    pub draft_layers: Vec<KvPlacement>,
    /// What the target model's layers keep.
    pub target: TargetKv,
}

/// The target model's part of a [`KvLayout`], by its family.
#[derive(Debug, Clone, PartialEq)]
pub enum TargetKv {
    Qwen4(Box<Qwen4Kv>),
    Muse(MuseKv),
}

/// A part of a block that holds the K/V of an attention layer.
struct AttentionPart {
    group: usize,
    offset: i64,
    bytes: i64,
}

impl KvLayout {
    /// The layout of TP rank `tp` for a route's `settings`.
    pub fn new(config: &ModelConfig, tp: TpRank, settings: &KvSettings) -> Result<Self> {
        if let Some(spec) = &settings.spec {
            spec.check()?;
        }
        let sizes = [settings.max_model_len, settings.max_in_flight_tokens];
        if sizes.iter().any(|&n| n <= 0) || settings.max_num_seqs == 0 {
            return Err(Error::new(format!("invalid KV settings {settings:?}")));
        }
        match config {
            ModelConfig::Qwen4(config) => qwen4::layout(config, tp, settings),
            ModelConfig::Muse(config) => muse::layout(config, tp, settings),
        }
    }

    /// What Qwen4's layers keep; an error for another model.
    pub fn qwen4(&self) -> Result<&Qwen4Kv> {
        match &self.target {
            TargetKv::Qwen4(kv) => Ok(kv),
            TargetKv::Muse(_) => Err(Error::new("the KV layout is not Qwen4's")),
        }
    }

    /// What Muse Glimmer's layers keep; an error for another model.
    pub fn muse(&self) -> Result<&MuseKv> {
        match &self.target {
            TargetKv::Muse(kv) => Ok(kv),
            TargetKv::Qwen4(_) => Err(Error::new("the KV layout is not Muse Glimmer's")),
        }
    }

    /// Whether the cache has Mamba states in mode `align`.
    pub fn has_aligned_states(&self) -> bool {
        self.prefix_caching && matches!(self.target, TargetKv::Qwen4(_))
    }

    /// The group of each role, the first if several.
    fn group_of(&self, role: GroupRole) -> Result<usize> {
        self.groups
            .iter()
            .position(|&r| r == role)
            .ok_or_else(|| Error::new(format!("no {role:?} group")))
    }

    /// `num_speculative_blocks`: the state blocks a request holds besides
    /// those of its computed tokens, one per draft of a step.
    pub fn speculative_blocks(&self) -> usize {
        self.spec
            .map_or(0, |s| usize::try_from(s.num_tokens).unwrap_or(0))
    }

    /// `num_lookahead_tokens`: the places the draft model writes behind the
    /// tokens of a step, one per draft and one more.
    pub fn num_lookahead_tokens(&self) -> i64 {
        self.spec.map_or(0, |s| s.num_tokens + 1)
    }

    /// How group `g` grows in the steps of the runner's own block pools
    /// ([`crate::blocks`]): the main group by blocks of
    /// `block_size * dcp_size` tokens (`resolve_dcp_kv_block_size`).
    pub fn group_kind(&self, g: usize) -> GroupKind {
        match self.groups[g] {
            GroupRole::Gdn | GroupRole::Ple => GroupKind::State {
                blocks: 1 + self.speculative_blocks(),
            },
            GroupRole::QsaRing => GroupKind::State { blocks: 1 },
            GroupRole::QsaMain | GroupRole::Window | GroupRole::Full | GroupRole::Draft => {
                GroupKind::Paged {
                    block_size: self.block_size * self.dcp_size,
                }
            }
        }
    }

    /// `SlidingWindowSpec.max_admission_blocks_per_request`: the most blocks
    /// a request of `max_model_len` tokens holds in a group with a sliding
    /// `window`. The window and the tokens in flight need not start at a
    /// block's first token.
    fn window_blocks(&self, window: i64) -> i64 {
        let tokens = (window - 1 + self.max_in_flight_tokens).min(self.max_model_len);
        cdiv(tokens, self.block_size) + 1
    }

    /// The most blocks of group `g` the scheduler gives one request
    /// (`max_memory_usage_bytes` over the page): the pools are sized for
    /// them, and a request of `max_model_len` tokens needs them to run.
    pub fn max_blocks_per_request(&self, g: usize) -> usize {
        let blocks = match self.groups[g] {
            // In mode align also the block the state is copied from.
            GroupRole::Gdn | GroupRole::Ple => {
                return 1 + usize::from(self.prefix_caching) + self.speculative_blocks()
            }
            GroupRole::QsaRing => 1,
            GroupRole::QsaMain | GroupRole::Full => {
                cdiv(self.max_model_len, self.block_size * self.dcp_size)
            }
            GroupRole::Window | GroupRole::Draft => self
                .window_of(g)
                .map_or(0, |window| self.window_blocks(window)),
        };
        usize::try_from(blocks).expect("block counts are positive")
    }

    /// The sliding window of group `g`, if it has one.
    pub fn window_of(&self, g: usize) -> Option<i64> {
        match (self.groups[g], &self.target) {
            (GroupRole::Window, TargetKv::Muse(kv)) => Some(kv.sliding_window),
            (GroupRole::Draft, _) => self.spec.map(|spec| spec.draft.sliding_window),
            _ => None,
        }
    }

    /// The groups of the draft model's layers.
    pub fn draft_groups(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.groups.len()).filter(|&g| self.groups[g] == GroupRole::Draft)
    }

    /// The row length of group `g`'s block table on the worker
    /// (`max_num_blocks_per_req`). A state in mode align lies in the column
    /// of its token's block, null blocks before it; the blocks of a sliding
    /// window stay in their columns when the window has passed them.
    pub fn table_width_of(&self, g: usize) -> usize {
        let per_len = cdiv(self.max_model_len, self.block_size * self.dcp_size);
        let per_len = usize::try_from(per_len).expect("block counts are positive");
        match self.groups[g] {
            GroupRole::Gdn | GroupRole::Ple if self.prefix_caching => {
                per_len + self.speculative_blocks()
            }
            GroupRole::Gdn | GroupRole::Ple | GroupRole::QsaRing => self.max_blocks_per_request(g),
            GroupRole::QsaMain | GroupRole::Window | GroupRole::Full | GroupRole::Draft => per_len,
        }
    }

    /// Where each group's pool lies in the buffer.
    pub fn pools(&self, plan: KvPlan) -> Result<Vec<GroupPool>> {
        self.pools_for(plan, true)
    }

    /// [`KvLayout::pools`]; a shared pool must hold a request of
    /// `max_model_len` only with `whole_requests`.
    fn pools_for(&self, plan: KvPlan, whole_requests: bool) -> Result<Vec<GroupPool>> {
        let n = self.groups.len();
        match plan {
            KvPlan::Shared { num_blocks } => {
                let needed = self.blocks_per_request() + 1;
                if whole_requests && num_blocks < needed {
                    return Err(Error::new(format!(
                        "{num_blocks} blocks cannot hold a request of max_model_len {} \
                         ({needed} needed)",
                        self.max_model_len
                    )));
                }
                let pool = GroupPool {
                    base: 0,
                    page_bytes: self.page_bytes,
                    blocks: num_blocks,
                };
                Ok(vec![pool; n])
            }
            KvPlan::Compact { spare_states } => {
                if self.dcp_size > 1 {
                    // The compact plan serves the NVFP4-KV routes only, which
                    // run without DCP.
                    return Err(Error::new("the compact QSA plan with DCP"));
                }
                let history = self.group_of(GroupRole::QsaMain)?;
                let mut pools = vec![None; n];
                let mut offset = 0;
                for g in (0..n).filter(|&g| g != history).chain([history]) {
                    let is_state = matches!(
                        self.groups[g],
                        GroupRole::Gdn | GroupRole::Ple | GroupRole::Window | GroupRole::Draft
                    );
                    let blocks = 1
                        + self.max_num_seqs * self.max_blocks_per_request(g)
                        + usize::from(spare_states && is_state);
                    let page_bytes = self.group_bytes[g];
                    pools[g] = Some(GroupPool {
                        base: offset,
                        page_bytes,
                        blocks,
                    });
                    offset += blocks as i64 * page_bytes;
                }
                Ok(pools.into_iter().flatten().collect())
            }
        }
    }

    /// The bytes of the buffer that holds `pools`.
    pub fn pool_bytes(pools: &[GroupPool]) -> Result<i64> {
        let mut total = 0;
        for p in pools {
            let blocks =
                i64::try_from(p.blocks).map_err(|_| Error::new(format!("{} blocks", p.blocks)))?;
            total = total.max(p.base + blocks * p.page_bytes);
        }
        Ok(total)
    }

    /// The compact plan for the `budget` bytes the KV cache may take
    /// (`_get_compact_qsa_configs`): with prefix caching with spare states if
    /// they fit. An error if the requests do not.
    pub fn compact_plan(&self, budget: i64) -> Result<KvPlan> {
        let mut required = 0;
        for spare_states in [true, false] {
            if spare_states && !self.prefix_caching {
                continue;
            }
            let plan = KvPlan::Compact { spare_states };
            required = Self::pool_bytes(&self.pools(plan)?)?;
            if required <= budget {
                return Ok(plan);
            }
        }
        Err(Error::new(format!(
            "compact QSA KV requires {required} bytes for {} full sequences, budget \
             {budget} bytes",
            self.max_num_seqs
        )))
    }

    /// The blocks a request of `max_model_len` tokens needs, over all
    /// groups: a shared pool needs one more for the null block.
    pub fn blocks_per_request(&self) -> usize {
        (0..self.groups.len())
            .map(|g| self.max_blocks_per_request(g))
            .sum()
    }

    /// The tokens the pools of `plan` hold in requests of `max_model_len`
    /// (`get_kv_cache_capacity`, the reference's "GPU KV cache size"). A
    /// shared pool counts its null block, pools per group do not.
    pub fn capacity_tokens(&self, plan: KvPlan) -> Result<i64> {
        let requests = match plan {
            KvPlan::Shared { num_blocks } => num_blocks as f64 / self.blocks_per_request() as f64,
            KvPlan::Compact { .. } => (self.pools(plan)?.iter().enumerate())
                .map(|(g, pool)| (pool.blocks - 1) as f64 / self.max_blocks_per_request(g) as f64)
                .fold(f64::INFINITY, f64::min),
        };
        Ok((requests * self.max_model_len as f64) as i64)
    }

    /// The launcher's check after a start (`validate_configured_kv_concurrency`):
    /// with more than one request at a time, all of them must fit at
    /// `max_model_len`.
    pub fn check_concurrency(&self, plan: KvPlan) -> Result<()> {
        if self.max_num_seqs <= 1 {
            return Ok(());
        }
        let total = self.capacity_tokens(plan)?;
        let required = i64::try_from(self.max_num_seqs)
            .ok()
            .and_then(|n| n.checked_mul(self.max_model_len))
            .ok_or_else(|| Error::new("max_num_seqs too large"))?;
        if total < required {
            return Err(Error::new(format!(
                "the KV cache holds {total} tokens in requests of full length, {} x {} = \
                 {required} are needed: fewer or shorter requests, or more memory for the KV cache",
                self.max_num_seqs, self.max_model_len
            )));
        }
        Ok(())
    }

    /// The blocks the runner's own pools give a request for its first
    /// `tokens` tokens, over all groups.
    pub fn run_blocks(&self, tokens: i64) -> usize {
        (0..self.groups.len())
            .map(|g| self.group_kind(g).blocks_for(tokens))
            .sum()
    }

    /// `needs_kv_cache_zeroing`: the cache has Mamba states or K/V of two
    /// precisions.
    pub fn zeroes_new_blocks(&self) -> bool {
        match &self.target {
            TargetKv::Qwen4(_) => true,
            // The target's K/V are fp8, the draft's float16.
            TargetKv::Muse(_) => self.spec.is_some(),
        }
    }

    /// The attention layers' parts of a block (`KVBlockZeroer`), the draft's
    /// last.
    fn attention_parts(&self) -> Result<Vec<AttentionPart>> {
        let mut parts = match &self.target {
            TargetKv::Qwen4(kv) => kv.attention_parts(self)?,
            TargetKv::Muse(kv) => kv.attention_parts(),
        };
        if let Some(spec) = &self.spec {
            let bytes = self.block_size * spec.draft.row_bytes();
            parts.extend(self.draft_layers.iter().map(|layer| AttentionPart {
                group: layer.group,
                offset: layer.offset,
                bytes,
            }));
        }
        Ok(parts)
    }

    /// Segments (byte offset in a block, int32 elements) of `parts`; parts
    /// at the same offset share a segment of the widest.
    fn segments(parts: impl Iterator<Item = (i64, i64)>) -> Vec<(i64, i64)> {
        let mut segments: Vec<(i64, i64)> = Vec::new();
        for (offset, bytes) in parts {
            match segments.iter_mut().find(|(o, _)| *o == offset) {
                Some(seg) => seg.1 = seg.1.max(bytes / 4),
                None => segments.push((offset, bytes / 4)),
            }
        }
        segments
    }

    /// The zeroing segments of one shared pool: every group's attention
    /// layers in the same blocks.
    pub fn zero_segments(&self) -> Result<Vec<(i64, i64)>> {
        let parts = self.attention_parts()?;
        Ok(Self::segments(parts.iter().map(|p| (p.offset, p.bytes))))
    }

    /// The zeroing segments of each group's own pool (`_by_group`).
    pub fn group_zero_segments(&self) -> Result<Vec<Vec<(i64, i64)>>> {
        let parts = self.attention_parts()?;
        Ok((0..self.groups.len())
            .map(|g| {
                Self::segments(
                    parts
                        .iter()
                        .filter(|p| p.group == g)
                        .map(|p| (p.offset, p.bytes)),
                )
            })
            .collect())
    }
}

/// `KVBlockZeroer`'s tables.
#[derive(Debug)]
struct BlockZeroer {
    addresses: Tensor,
    block_strides: Tensor,
    page_sizes: Tensor,
    num_segments: u32,
    num_chunks: u32,
    chunk: i64,
}

impl BlockZeroer {
    /// The tables of `segments` (offset in a block, int32 elements) in the
    /// blocks of `page_bytes` from device address `base`; `None` without
    /// segments.
    fn new(
        rt: &Runtime,
        base: u64,
        page_bytes: i64,
        segments: &[(i64, i64)],
    ) -> Result<Option<Self>> {
        if segments.is_empty() {
            return Ok(None);
        }
        let addresses: Vec<i64> = segments
            .iter()
            .map(|&(offset, _)| {
                i64::try_from(base + offset as u64).map_err(|_| Error::new("device address"))
            })
            .collect::<Result<_>>()?;
        let max_page = segments.iter().map(|s| s.1).max().unwrap_or(1);
        let chunk = next_power_of_2(max_page).min(ZERO_CHUNK);
        let device = rt.device();
        let k = segments.len() as i64;
        Ok(Some(Self {
            addresses: ops::view_dtype(&Tensor::from_slice(&addresses, &[k], device)?, DType::U64)?,
            block_strides: Tensor::from_slice(&vec![page_bytes / 4; segments.len()], &[k], device)?,
            page_sizes: Tensor::from_slice(
                &segments.iter().map(|s| s.1).collect::<Vec<_>>(),
                &[k],
                device,
            )?,
            num_segments: grid_dim(k)?,
            num_chunks: grid_dim(cdiv(max_page, chunk))?,
            chunk,
        }))
    }

    /// `_zero_kv_blocks_kernel` over `blocks`.
    fn zero(&self, rt: &Runtime, blocks: &[i32]) -> Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let ids: Vec<i64> = blocks.iter().map(|&b| i64::from(b)).collect();
        let ids = Tensor::from_slice_async(&ids, &[ids.len() as i64], rt.device())?;
        rt.triton(
            ZERO_KERNEL,
            [
                grid_dim(blocks.len() as i64)?,
                self.num_segments,
                self.num_chunks,
            ],
            &[
                TritonArg::Tensor(&self.addresses),
                TritonArg::Tensor(&self.block_strides),
                TritonArg::Tensor(&self.page_sizes),
                TritonArg::Tensor(&ids),
                TritonArg::Int(self.chunk),
            ],
        )
    }
}

/// The zeroers of a plan.
#[derive(Debug)]
enum Zeroers {
    /// One over every attention layer of the shared blocks.
    Shared(Option<BlockZeroer>),
    /// One per group's pool, `None` for a group without attention layers.
    PerGroup(Vec<Option<BlockZeroer>>),
}

/// Every target layer's views of the buffer, by the model's family.
#[derive(Debug)]
enum TargetCaches {
    Qwen4(Vec<LayerCache>),
    Muse(Vec<MuseLayerCache>),
}

/// The KV-cache buffer of one rank and every layer's views of it.
#[derive(Debug)]
pub struct KvCache {
    layout: KvLayout,
    plan: KvPlan,
    pools: Vec<GroupPool>,
    buffer: Tensor,
    bytes: i64,
    caches: TargetCaches,
    zeroers: Zeroers,
}

impl KvCache {
    /// Allocates the zeroed buffer of `plan` (`torch.zeros`) and binds the
    /// layers' views.
    pub fn new(rt: &Runtime, layout: KvLayout, plan: KvPlan) -> Result<Self> {
        Self::allocate(rt, layout, plan, true)
    }

    /// A shared pool of `num_blocks` blocks for the memory profile's run
    /// ([`crate::runner::Runner::profile_run`]), which need not hold a
    /// request of `max_model_len`.
    pub fn for_profile_run(rt: &Runtime, layout: KvLayout, num_blocks: usize) -> Result<Self> {
        Self::allocate(rt, layout, KvPlan::Shared { num_blocks }, false)
    }

    fn allocate(
        rt: &Runtime,
        layout: KvLayout,
        plan: KvPlan,
        whole_requests: bool,
    ) -> Result<Self> {
        let pools = layout.pools_for(plan, whole_requests)?;
        let blocks_of = |p: &GroupPool| {
            i64::try_from(p.blocks).map_err(|_| Error::new(format!("{} blocks", p.blocks)))
        };
        let total = KvLayout::pool_bytes(&pools)?;
        let buffer = Tensor::empty(&[total], DType::U8, rt.device())?;
        ops::zero_(&buffer)?;
        let pages = pools
            .iter()
            .map(|p| Pages::new(&buffer, p.base, p.page_bytes, blocks_of(p)?))
            .collect::<Result<Vec<_>>>()?;
        let caches = match &layout.target {
            TargetKv::Qwen4(kv) => TargetCaches::Qwen4(kv.caches(&layout, &pages)?),
            TargetKv::Muse(kv) => TargetCaches::Muse(kv.caches(&pages)?),
        };
        let base = buffer.data_ptr()?;
        let zeroers = match plan {
            _ if !layout.zeroes_new_blocks() => Zeroers::Shared(None),
            KvPlan::Shared { .. } => Zeroers::Shared(BlockZeroer::new(
                rt,
                base,
                layout.page_bytes,
                &layout.zero_segments()?,
            )?),
            KvPlan::Compact { .. } => Zeroers::PerGroup(
                pools
                    .iter()
                    .zip(layout.group_zero_segments()?)
                    .map(|(p, segments)| {
                        BlockZeroer::new(rt, base + p.base as u64, p.page_bytes, &segments)
                    })
                    .collect::<Result<_>>()?,
            ),
        };
        // No KVBlockZeroer.warmup: it zeroes the null block from
        // warmup_kernels, which the routes' eager mode skips (no JIT warmup),
        // and the buffer is zeroed already. The ring's zeroer is thus never
        // launched: its blocks are not zeroed per step either.
        Ok(Self {
            layout,
            plan,
            pools,
            buffer,
            bytes: total,
            caches,
            zeroers,
        })
    }

    pub fn layout(&self) -> &KvLayout {
        &self.layout
    }

    /// The bytes of the buffer.
    pub fn bytes(&self) -> i64 {
        self.bytes
    }

    pub fn plan(&self) -> KvPlan {
        self.plan
    }

    /// Where each group's pool lies in the buffer.
    pub fn pools(&self) -> &[GroupPool] {
        &self.pools
    }

    /// Empty block pools for the plan.
    pub fn block_pools(&self) -> Result<BlockPools> {
        match self.plan {
            KvPlan::Shared { num_blocks } => BlockPools::shared(self.pools.len(), num_blocks),
            KvPlan::Compact { .. } => {
                BlockPools::per_group(&self.pools.iter().map(|p| p.blocks).collect::<Vec<_>>())
            }
        }
    }

    pub fn buffer(&self) -> &Tensor {
        &self.buffer
    }

    /// The states and K/V of Qwen4's layers; an error for another model.
    pub fn qwen4_caches(&self) -> Result<&[LayerCache]> {
        match &self.caches {
            TargetCaches::Qwen4(caches) => Ok(caches),
            TargetCaches::Muse(_) => Err(Error::new("the KV cache is not Qwen4's")),
        }
    }

    /// The K/V of Muse Glimmer's layers; an error for another model.
    pub fn muse_caches(&self) -> Result<&[MuseLayerCache]> {
        match &self.caches {
            TargetCaches::Muse(caches) => Ok(caches),
            TargetCaches::Qwen4(_) => Err(Error::new("the KV cache is not Muse Glimmer's")),
        }
    }

    /// The K/V of the draft model's layers, in order; none without a draft
    /// model.
    pub fn draft_caches(&self) -> Result<Vec<DraftCache>> {
        let Some(spec) = &self.layout.spec else {
            return Ok(Vec::new());
        };
        let (heads, head_dim) = (spec.draft.num_kv_heads, spec.draft.head_dim);
        (self.layout.draft_layers.iter())
            .map(|layer| {
                let pool = &self.pools[layer.group];
                let blocks = i64::try_from(pool.blocks)
                    .map_err(|_| Error::new(format!("{} blocks", pool.blocks)))?;
                let pages = Pages::new(&self.buffer, pool.base, pool.page_bytes, blocks)?;
                let group = (self.layout.draft_groups())
                    .position(|g| g == layer.group)
                    .ok_or_else(|| Error::new("a draft layer in a group of the target"))?;
                DraftCache::in_pages(
                    &pages,
                    group,
                    layer.offset,
                    self.layout.block_size,
                    heads,
                    head_dim,
                )
            })
            .collect()
    }

    pub fn group_roles(&self) -> &[GroupRole] {
        &self.layout.groups
    }

    pub fn group_kinds(&self) -> Vec<GroupKind> {
        (0..self.layout.groups.len())
            .map(|g| self.layout.group_kind(g))
            .collect()
    }

    /// `zero_block_ids` of the scheduler's `new_block_ids_to_zero`: clears
    /// the attention pages of the listed blocks of the shared pool or of
    /// each group's.
    pub fn zero_listed_blocks(&self, rt: &Runtime, blocks: &ZeroBlocks) -> Result<()> {
        match (blocks, &self.zeroers) {
            (ZeroBlocks::Shared(ids), Zeroers::Shared(zeroer)) => {
                if let Some(pool) = self.pools.first() {
                    check_zero_ids(ids, pool)?;
                }
                match zeroer {
                    Some(z) => z.zero(rt, ids),
                    None => Ok(()),
                }
            }
            (ZeroBlocks::PerGroup(groups), Zeroers::PerGroup(_)) => {
                for (ids, pool) in groups.iter().zip(&self.pools) {
                    check_zero_ids(ids, pool)?;
                }
                self.zero_blocks(rt, groups)
            }
            (blocks, _) => Err(Error::new(format!(
                "blocks to zero {blocks:?} for the plan {:?}",
                self.plan
            ))),
        }
    }

    /// `zero_block_ids`: clears the attention pages of each group's new
    /// `blocks` (one list per group; with a shared pool all lists together).
    pub fn zero_blocks(&self, rt: &Runtime, blocks: &[Vec<i32>]) -> Result<()> {
        if blocks.len() != self.pools.len() {
            return Err(Error::new(format!(
                "new blocks of {} groups for {}",
                blocks.len(),
                self.pools.len()
            )));
        }
        match &self.zeroers {
            Zeroers::Shared(z) => match z {
                Some(z) => z.zero(rt, &blocks.concat()),
                None => Ok(()),
            },
            Zeroers::PerGroup(zs) => {
                for (z, ids) in zs.iter().zip(blocks) {
                    if let Some(z) = z {
                        z.zero(rt, ids)?;
                    }
                }
                Ok(())
            }
        }
    }
}

/// Fails unless every id names a block of `pool`: the ids address the
/// buffer.
fn check_zero_ids(ids: &[i32], pool: &GroupPool) -> Result<()> {
    match ids
        .iter()
        .find(|&&id| usize::try_from(id).map_or(true, |id| id >= pool.blocks))
    {
        Some(bad) => Err(Error::new(format!(
            "block {bad} to zero is outside the pool of {}",
            pool.blocks
        ))),
        None => Ok(()),
    }
}
