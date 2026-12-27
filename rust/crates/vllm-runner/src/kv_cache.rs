// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The KV cache of one rank, laid out as the reference's planner lays it
//! out for the routes: fp8 or NVFP4 attention KV (stored as uint8), with
//! or without a DFlash2 draft model.
//!
//! - Block size: the smallest attention block whose page holds the largest
//!   Mamba state (`Platform._align_hybrid_block_size`); the Mamba pages
//!   are padded to the attention page. The platform sizes that page with
//!   the launcher's `--kv-cache-dtype fp8` also on the NVFP4-KV routes,
//!   where only the QSA layer switches its main cache to nvfp4.
//! - Speculative tokens ([`SpecKv`]): the conv states and the raw-key ring
//!   keep the seven drafts a step may take back, so the Mamba page and
//!   with it the block grow (2 112 to 2 304 tokens, the ring 4 to 12
//!   rows).
//! - Groups: `_get_packed_kv_cache_groups`. The layer specs are bucketed by
//!   type (GDN states, the PLE state, the QSA raw-key rings, the QSA
//!   compressed and main caches, the draft's sliding-window KV). The
//!   buckets are split into groups of equal repeats of their layer pattern,
//!   and the state buckets are capped at the states a block holds.
//! - Placement in a block: `_place_cache_groups`. A group's layers lie from
//!   byte 0 of its blocks, layers of equal spec back to back, in first-seen
//!   order.
//! - Pools ([`KvPlan`]): either all groups share the blocks of one buffer,
//!   as wide as the widest group, or (compact QSA plan) every group has a
//!   pool of its own page size.
//! - Decode context parallelism (TP4 with DCP2): the GDN, PLE and ring
//!   states are the same on both ranks of a DCP pair, the QSA main K/V is
//!   split between them. The block size B stays the rank's page; the main
//!   group's blocks span `B * dcp_size` tokens for the scheduler and the
//!   block table (`resolve_dcp_kv_block_size`, `max_num_blocks_per_req`),
//!   and a page holds the compressed keys of all of them. The reference's
//!   planner for a faked TP4/DCP2 rank gave this layout
//!   (`kernels-aot/golden/kv_dcp.py`, FINDINGS-PHASE4 §6).
//! - Zeroing: `KVBlockZeroer`. New blocks of the paged attention group are
//!   zeroed by `_zero_kv_blocks_kernel` before the step that first uses
//!   them: with one shared pool every attention layer's part of the block,
//!   with pools per group the group's own layers. The zeroing of the null
//!   block at warmup does not run in the routes' eager mode.

use std::collections::BTreeMap;

use vllm_model::dflash::{DraftCache, DraftConfig};
use vllm_model::gdn::{GdnDims, GdnState};
use vllm_model::model::{LayerCache, MixerCache};
use vllm_model::ops;
use vllm_model::pages::Pages;
use vllm_model::ple::{PleDims, PleState};
use vllm_model::qsa::{CompressedPages, KvCacheDtype, QsaCache, QsaCacheLayout, QsaDims};
use vllm_model::runtime::{cdiv, grid_dim, next_power_of_2};
use vllm_model::{LayerType, Runtime, TextConfig, TpRank};
use vllm_sys::triton::TritonArg;
use vllm_sys::{DType, Error, Result, Tensor};

use crate::blocks::{BlockPools, GroupKind};
use crate::runner::ZeroBlocks;

/// `CacheConfig.block_size` before the hybrid alignment (`DEFAULT_BLOCK_SIZE`).
const DEFAULT_BLOCK_SIZE: i64 = 64;
/// The smallest kernel block of the QSA attention backend (`MultipleOf(16)`)
/// and of the indexer backend (any size).
const QSA_KERNEL_BLOCK: i64 = 16;
const INDEXER_KERNEL_BLOCK: i64 = 1;
/// The token alignment of block-table rows (`get_block_table_width`).
const TABLE_TOKEN_ALIGNMENT: i64 = 128;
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
    /// Prefix caching with `mamba_cache_mode=align`; else mode `none`.
    pub mamba_align: bool,
    pub max_num_seqs: usize,
    /// Speculative decoding with a DFlash2 draft.
    pub spec: Option<SpecKv>,
}

/// What speculative decoding with a DFlash2 draft adds to the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecKv {
    /// `num_speculative_tokens`.
    pub num_tokens: i64,
    /// `VllmConfig.max_in_flight_tokens`: tokens scheduled but not settled,
    /// one step's budget per concurrent step.
    pub max_in_flight_tokens: i64,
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
            self.max_in_flight_tokens,
            draft.num_kv_heads,
            draft.head_dim,
            draft.sliding_window,
        ];
        if draft.num_layers == 0 || sizes.iter().any(|&n| n <= 0) {
            return Err(Error::new(format!("invalid speculative KV {self:?}")));
        }
        Ok(())
    }

    /// `SlidingWindowSpec.max_admission_blocks_per_request`: the most
    /// blocks of `block_size` tokens the draft group holds for a request of
    /// up to `max_len` tokens. The window and the tokens in flight need not
    /// start at a block's first token.
    fn window_blocks(&self, block_size: i64, max_len: i64) -> i64 {
        let tokens = (self.draft.sliding_window - 1 + self.max_in_flight_tokens).min(max_len);
        cdiv(tokens, block_size) + 1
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
    Compact,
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
    /// The K/V of the draft model's layers.
    Draft,
}

/// One layer's KV-cache spec, in registration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Spec {
    Gdn,
    Ple,
    Ring,
    Compressed,
    Main,
    /// A layer of the draft model, counted among those.
    Draft,
}

impl Spec {
    /// The uniform-type bucket: the compressed keys join the main KV
    /// (MLA under the full-attention base spec, same token span).
    fn bucket(self) -> GroupRole {
        match self {
            Self::Gdn => GroupRole::Gdn,
            Self::Ple => GroupRole::Ple,
            Self::Ring => GroupRole::QsaRing,
            Self::Compressed | Self::Main => GroupRole::QsaMain,
            Self::Draft => GroupRole::Draft,
        }
    }

    fn is_state(self) -> bool {
        matches!(self, Self::Gdn | Self::Ple | Self::Ring)
    }
}

/// Where a layer's mixer state lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MixerPlacement {
    /// In GDN group `group` (counted among the GDN groups) at `offset`.
    Gdn {
        group: usize,
        offset: i64,
    },
    Qsa(QsaCacheLayout),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerPlacement {
    pub mixer: MixerPlacement,
    /// The PLE state's offset in the PLE group's block, for the PLE layer.
    pub ple_offset: Option<i64>,
}

/// The layout of the KV cache, from the config and the KV dtype.
#[derive(Debug, Clone, PartialEq)]
pub struct KvLayout {
    pub kv_dtype: KvCacheDtype,
    pub max_model_len: i64,
    /// Whether the states run in mode `align` ([`KvSettings`]).
    pub mamba_align: bool,
    pub max_num_seqs: usize,
    pub spec: Option<SpecKv>,
    /// Tokens per block of the attention groups on this rank: the page of
    /// the main K/V.
    pub block_size: i64,
    /// `decode_context_parallel_size` and this rank's place in its DCP
    /// group (`tp_rank % dcp_size`).
    pub dcp_size: i64,
    pub dcp_rank: i64,
    /// Bytes of the widest group's block: the block of the shared pool.
    pub page_bytes: i64,
    /// Bytes of each group's layers in a block: the page of its own pool.
    pub group_bytes: Vec<i64>,
    /// The padded page of a Mamba layer (an fp8 attention page).
    pub layer_page_bytes: i64,
    /// The page of a QSA main layer.
    pub main_page_bytes: i64,
    /// Rows of the raw-key ring.
    pub ring_size: i64,
    /// Columns of the main group's block table: one per
    /// `block_size * dcp_size` tokens.
    pub table_width: i64,
    pub groups: Vec<GroupRole>,
    pub layers: Vec<LayerPlacement>,
    /// The offset of each draft layer's K/V in the draft group's block.
    pub draft_offsets: Vec<i64>,
    gdn: GdnDims,
    ple: PleDims,
    qsa: QsaDims,
}

/// `_approximate_gcd`: the chunk size in `[lower_bound, max(values)]` with
/// the least upward padding, the larger one on ties.
fn approximate_gcd(values: &[i64], lower_bound: i64) -> Result<i64> {
    let max = values
        .iter()
        .copied()
        .max()
        .ok_or_else(|| Error::new("no values"))?;
    if values.iter().any(|&x| x <= 0) {
        return Err(Error::new(format!("values must be positive: {values:?}")));
    }
    let min = lower_bound.max(1);
    if min > max {
        return Ok(min);
    }
    let mut best = (min, i64::MAX);
    for d in min..=max {
        let pad: i64 = values.iter().map(|&x| (d - x % d) % d).sum();
        if pad < best.1 || (pad == best.1 && d > best.0) {
            best = (d, pad);
        }
    }
    Ok(best.0)
}

fn gcd(a: i64, b: i64) -> i64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: i64, b: i64) -> i64 {
    a / gcd(a, b) * b
}

/// A layer in a group: its spec, page bytes and index.
type Member = (Spec, i64, usize);

/// A bucket of layers of one uniform type.
struct Bucket {
    role: GroupRole,
    /// (spec, page bytes, layers) per page size, in first-seen order.
    by_page: Vec<(Spec, i64, Vec<usize>)>,
    num_layers: usize,
}

impl Bucket {
    fn balanced(&self) -> bool {
        self.by_page
            .windows(2)
            .all(|w| w[0].2.len() == w[1].2.len())
    }

    fn max_layers_per_page_size(&self) -> i64 {
        self.by_page
            .iter()
            .map(|(_, _, l)| l.len() as i64)
            .max()
            .unwrap_or(0)
    }

    fn is_state(&self) -> bool {
        self.by_page[0].0.is_state()
    }

    /// Page bytes of the widest of `n` groups.
    fn widest_group_bytes(&self, n: i64) -> i64 {
        self.by_page
            .iter()
            .map(|(_, page, layers)| cdiv(layers.len() as i64, n) * page)
            .sum()
    }
}

/// `decode_context_parallel_size` for TP rank `tp` of the model, with the
/// checks of `ParallelConfig` (TP divisible by DCP) and `ModelConfig` (DCP
/// for GQA: TP above the KV heads, DCP at most TP over the KV heads, the
/// query heads of a KV head divisible by DCP).
fn check_dcp(config: &TextConfig, tp: TpRank, dcp_size: usize) -> Result<()> {
    let world = tp.world;
    if dcp_size == 0 || world % dcp_size != 0 {
        return Err(Error::new(format!(
            "tp_size={world} must be divisible by dcp_size={dcp_size}"
        )));
    }
    if dcp_size == 1 {
        return Ok(());
    }
    let heads_of = |n: i64| usize::try_from(n).map_err(|_| Error::new(format!("{n} heads")));
    let kv_heads = heads_of(config.num_key_value_heads)?;
    let heads = heads_of(config.num_attention_heads)?;
    if kv_heads == 0 || world <= kv_heads {
        return Err(Error::new(format!(
            "DCP for GQA needs TP {world} above the {kv_heads} KV heads"
        )));
    }
    if dcp_size > world / kv_heads {
        return Err(Error::new(format!(
            "DCP {dcp_size} exceeds {} for TP {world} and {kv_heads} KV heads",
            world / kv_heads
        )));
    }
    if (heads / kv_heads) % dcp_size != 0 {
        return Err(Error::new(format!(
            "{} query heads per KV head are not divisible by DCP {dcp_size}",
            heads / kv_heads
        )));
    }
    Ok(())
}

impl KvLayout {
    /// The layout of TP rank `tp` for a route's `settings`.
    pub fn new(config: &TextConfig, tp: TpRank, settings: &KvSettings) -> Result<Self> {
        let KvSettings {
            max_model_len,
            kv_dtype,
            dcp_size,
            mamba_align,
            max_num_seqs,
            spec,
        } = *settings;
        if let Some(spec) = &spec {
            spec.check()?;
        }
        let num_spec = spec.map_or(0, |s| s.num_tokens);
        let gdn = GdnDims::new(config, tp)?.with_spec_tokens(num_spec);
        let ple = PleDims::new(config)?.with_spec_tokens(num_spec);
        let qsa = QsaDims::new(config, tp)?;
        if max_model_len <= 0 || max_num_seqs == 0 {
            return Err(Error::new(format!("invalid KV settings {settings:?}")));
        }
        check_dcp(config, tp, dcp_size)?;
        if dcp_size > 1 && spec.is_some() {
            // SlidingWindowSpec.max_memory_usage_bytes: "DCP not support
            // sliding window."
            return Err(Error::new(
                "a sliding-window draft with decode context parallelism",
            ));
        }
        if dcp_size > 1 && kv_dtype != KvCacheDtype::Fp8 {
            // Qwen4ExpQSAImpl: NVFP4 KV requires DCP1.
            return Err(Error::new(
                "decode context parallelism needs the fp8 KV cache",
            ));
        }
        let dcp_rank = i64::try_from(tp.rank % dcp_size).map_err(|_| Error::new("DCP rank"))?;
        let dcp_size = i64::try_from(dcp_size).map_err(|_| Error::new("DCP size"))?;
        // Registration order: a layer's PLE state, then its mixer; a QSA
        // layer registers its ring, its compressed keys, then its KV. The
        // draft model is loaded after the target.
        let mut specs = Vec::new();
        for (layer, layer_type) in config.layer_types.iter().enumerate() {
            if config.ple_dense_layer_id(layer).is_some() {
                specs.push((Spec::Ple, layer));
            }
            match layer_type {
                LayerType::LinearAttention => specs.push((Spec::Gdn, layer)),
                LayerType::IndexedAttention => {
                    specs.extend([Spec::Ring, Spec::Compressed, Spec::Main].map(|s| (s, layer)))
                }
            }
        }
        if !specs.iter().any(|(s, _)| *s == Spec::Main) {
            return Err(Error::new("the route's layout needs QSA layers"));
        }
        let draft = spec.map(|s| s.draft);
        specs.extend((0..draft.map_or(0, |d| d.num_layers)).map(|l| (Spec::Draft, l)));

        // _align_hybrid_block_size with the platform's fp8 attention spec.
        let attn_page_1tok = qsa.kv_row_bytes(KvCacheDtype::Fp8);
        let mamba_page = (gdn.conv_state_bytes() + gdn.ssm_state_bytes()).max(ple.state_bytes());
        let kernel_alignment = QSA_KERNEL_BLOCK.max(DEFAULT_BLOCK_SIZE);
        let backend_alignment = lcm(QSA_KERNEL_BLOCK, INDEXER_KERNEL_BLOCK);
        let mut block_size = kernel_alignment * cdiv(mamba_page, kernel_alignment * attn_page_1tok);
        block_size = backend_alignment * cdiv(block_size, backend_alignment);
        let ratio = qsa.compress_ratio;
        let ring_size = ratio * cdiv(ratio + num_spec, ratio);
        if block_size % ring_size != 0 {
            let alignment = lcm(lcm(backend_alignment, kernel_alignment), ring_size);
            block_size = alignment * cdiv(block_size, alignment);
        }
        let block_size = block_size.max(DEFAULT_BLOCK_SIZE);
        let layer_page_bytes = block_size * attn_page_1tok;
        let main_page_bytes = block_size * qsa.kv_row_bytes(kv_dtype);
        let page_of = |spec: Spec| match spec {
            Spec::Gdn | Spec::Ple => layer_page_bytes,
            Spec::Main => main_page_bytes,
            Spec::Ring => ring_size * qsa.ring_row_bytes(),
            Spec::Compressed => {
                qsa.compressed_rows(block_size, dcp_size) * qsa.compressed_row_bytes()
            }
            Spec::Draft => block_size * draft.map_or(0, |d| d.row_bytes()),
        };

        // _get_packed_kv_cache_groups.
        let mut buckets: Vec<Bucket> = Vec::new();
        for &(spec, layer) in &specs {
            let page = page_of(spec);
            let i = match buckets.iter().position(|b| b.role == spec.bucket()) {
                Some(i) => i,
                None => {
                    buckets.push(Bucket {
                        role: spec.bucket(),
                        by_page: Vec::new(),
                        num_layers: 0,
                    });
                    buckets.len() - 1
                }
            };
            let bucket = &mut buckets[i];
            match bucket.by_page.iter_mut().find(|(_, p, _)| *p == page) {
                Some((_, _, layers)) => layers.push(layer),
                None => bucket.by_page.push((spec, page, vec![layer])),
            }
            bucket.num_layers += 1;
        }
        let min_repeats = buckets
            .iter()
            .filter(|b| b.balanced() && b.by_page.len() > 1)
            .map(Bucket::max_layers_per_page_size)
            .max()
            .unwrap_or(0);
        let repeats = if min_repeats > 0 {
            let counts: Vec<i64> = buckets
                .iter()
                .filter(|b| b.balanced())
                .map(Bucket::max_layers_per_page_size)
                .collect();
            Some(approximate_gcd(&counts, min_repeats)?)
        } else {
            None
        };
        let groups_for = |b: &Bucket| match repeats {
            Some(r) if b.balanced() => cdiv(b.max_layers_per_page_size(), r),
            _ => 1,
        };
        // A sliding window splits like a state unless the repeat pattern
        // fixes its groups.
        let is_state =
            |b: &Bucket| b.is_state() || (repeats.is_none() && b.role == GroupRole::Draft);
        let anchor = buckets
            .iter()
            .map(|b| {
                let n = if is_state(b) {
                    b.num_layers as i64
                } else {
                    groups_for(b)
                };
                b.widest_group_bytes(n)
            })
            .max()
            .unwrap_or(0);
        // (role, [(spec, page, layer)] in the group's layer order)
        let mut groups: Vec<(GroupRole, Vec<Member>)> = Vec::new();
        for b in &buckets {
            let mut n = groups_for(b);
            if anchor > 0 && is_state(b) {
                let states_per_block = (anchor / b.by_page[0].1).max(1);
                n = n.max(cdiv(b.num_layers as i64, states_per_block));
            }
            let repeats_of = |k: usize| -> Vec<Member> {
                b.by_page
                    .iter()
                    .filter_map(|(spec, page, layers)| layers.get(k).map(|&l| (*spec, *page, l)))
                    .collect()
            };
            let num_repeats = b.by_page.iter().map(|(_, _, l)| l.len()).min().unwrap_or(0);
            if n == 1 {
                // The bucket's layers in registration order.
                let mut members: Vec<Member> = b
                    .by_page
                    .iter()
                    .flat_map(|(spec, page, layers)| layers.iter().map(|&l| (*spec, *page, l)))
                    .collect();
                members.sort_by_key(|&(spec, _, layer)| (layer, spec));
                groups.push((b.role, members));
                continue;
            }
            let n = n as usize;
            for i in 0..n {
                let members = (i..num_repeats).step_by(n).flat_map(repeats_of).collect();
                groups.push((b.role, members));
            }
        }

        // _place_cache_groups: per group, specs back to back in first-seen
        // order; the block is as wide as the widest group.
        let num_layers = config.layer_types.len();
        let mut mixers: Vec<Option<MixerPlacement>> = vec![None; num_layers];
        let mut ple_offsets: Vec<Option<i64>> = vec![None; num_layers];
        // Ring, compressed and main offsets of each QSA layer.
        let mut qsa_parts: BTreeMap<usize, [Option<i64>; 3]> = BTreeMap::new();
        let mut draft_offsets = vec![0; draft.map_or(0, |d| d.num_layers)];
        let mut group_bytes = Vec::with_capacity(groups.len());
        let mut gdn_groups = 0;
        for (role, members) in &groups {
            let mut order: Vec<Spec> = Vec::new();
            for (spec, _, _) in members {
                if !order.contains(spec) {
                    order.push(*spec);
                }
            }
            let mut offset = 0;
            for spec in &order {
                for &(s, page, layer) in members.iter().filter(|(s, _, _)| s == spec) {
                    match s {
                        Spec::Gdn => {
                            mixers[layer] = Some(MixerPlacement::Gdn {
                                group: gdn_groups,
                                offset,
                            })
                        }
                        Spec::Ple => ple_offsets[layer] = Some(offset),
                        Spec::Ring => qsa_parts.entry(layer).or_default()[0] = Some(offset),
                        Spec::Compressed => qsa_parts.entry(layer).or_default()[1] = Some(offset),
                        Spec::Main => qsa_parts.entry(layer).or_default()[2] = Some(offset),
                        Spec::Draft => draft_offsets[layer] = offset,
                    }
                    offset += page;
                }
            }
            group_bytes.push(offset);
            if *role == GroupRole::Gdn {
                gdn_groups += 1;
            }
        }
        for (layer, parts) in qsa_parts {
            let [Some(ring_offset), Some(compressed_offset), Some(kv_offset)] = parts else {
                return Err(Error::new(format!("QSA layer {layer} lacks a cache")));
            };
            mixers[layer] = Some(MixerPlacement::Qsa(QsaCacheLayout {
                block_size,
                dcp_size,
                dcp_rank,
                ring_size,
                kv_dtype,
                kv_offset,
                compressed_offset,
                ring_offset,
            }));
        }
        let layers = mixers
            .into_iter()
            .zip(ple_offsets)
            .enumerate()
            .map(|(l, (mixer, ple_offset))| {
                let mixer =
                    mixer.ok_or_else(|| Error::new(format!("layer {l} has no mixer state")))?;
                Ok(LayerPlacement { mixer, ple_offset })
            })
            .collect::<Result<Vec<_>>>()?;
        // The ring positions are int64 views of the buffer.
        if let Some(bytes) = group_bytes.iter().find(|&&b| b <= 0 || b % 8 != 0) {
            return Err(Error::new(format!("a group of {bytes} bytes per block")));
        }
        let page_bytes = group_bytes.iter().copied().max().unwrap_or(0);
        let roles: Vec<GroupRole> = groups.iter().map(|(r, _)| *r).collect();
        for role in [
            GroupRole::Ple,
            GroupRole::QsaRing,
            GroupRole::QsaMain,
            GroupRole::Draft,
        ] {
            if roles.iter().filter(|&&r| r == role).count() > 1 {
                return Err(Error::new(format!("more than one {role:?} group")));
            }
        }
        // max_num_blocks_per_req over the DCP span, aligned by the rank's
        // block size (get_block_table_width).
        let max_blocks = cdiv(max_model_len, block_size * dcp_size);
        let alignment = TABLE_TOKEN_ALIGNMENT / gcd(TABLE_TOKEN_ALIGNMENT, block_size);
        Ok(Self {
            kv_dtype,
            max_model_len,
            mamba_align,
            max_num_seqs,
            spec,
            block_size,
            dcp_size,
            dcp_rank,
            page_bytes,
            group_bytes,
            layer_page_bytes,
            main_page_bytes,
            ring_size,
            table_width: cdiv(max_blocks, alignment) * alignment,
            groups: roles,
            layers,
            draft_offsets,
            gdn,
            ple,
            qsa,
        })
    }

    /// The group of each role, the first if several.
    fn group_of(&self, role: GroupRole) -> Result<usize> {
        self.groups
            .iter()
            .position(|&r| r == role)
            .ok_or_else(|| Error::new(format!("no {role:?} group")))
    }

    pub fn qsa_dims(&self) -> &QsaDims {
        &self.qsa
    }

    /// The layout the QSA metadata builder takes (block and ring sizes are
    /// those of every QSA layer).
    pub fn qsa_layout(&self) -> Result<&QsaCacheLayout> {
        self.layers
            .iter()
            .find_map(|p| match &p.mixer {
                MixerPlacement::Qsa(q) => Some(q),
                MixerPlacement::Gdn { .. } => None,
            })
            .ok_or_else(|| Error::new("no QSA layer"))
    }

    /// How the indexer addresses the compressed keys
    /// ([`QsaCacheLayout::compressed_pages`]) in the main group's pages:
    /// with DCP those of the shared pool, the only plan DCP runs with
    /// ([`KvLayout::pools`]).
    pub fn qsa_compressed_pages(&self) -> Result<CompressedPages> {
        self.qsa_layout()?
            .compressed_pages(&self.qsa, self.page_bytes)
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
            GroupRole::QsaMain | GroupRole::Draft => GroupKind::Paged {
                block_size: self.block_size * self.dcp_size,
            },
        }
    }

    /// The most blocks of group `g` the scheduler gives one request
    /// (`max_memory_usage_bytes` over the page): the pools are sized for
    /// them, and a request of `max_model_len` tokens needs them to run.
    pub fn max_blocks_per_request(&self, g: usize) -> usize {
        let blocks = match self.groups[g] {
            // In mode align also the block the state is copied from.
            GroupRole::Gdn | GroupRole::Ple => {
                return 1 + usize::from(self.mamba_align) + self.speculative_blocks()
            }
            GroupRole::QsaRing => 1,
            GroupRole::QsaMain => cdiv(self.max_model_len, self.block_size * self.dcp_size),
            GroupRole::Draft => self
                .spec
                .map_or(0, |s| s.window_blocks(self.block_size, self.max_model_len)),
        };
        usize::try_from(blocks).expect("block counts are positive")
    }

    /// The row length of group `g`'s block table on the worker
    /// (`max_num_blocks_per_req`). A state in mode align lies in the column
    /// of its token's block, null blocks before it; the draft's blocks stay
    /// in their columns when the window has passed them.
    pub fn table_width_of(&self, g: usize) -> usize {
        let per_len = cdiv(self.max_model_len, self.block_size * self.dcp_size);
        let per_len = usize::try_from(per_len).expect("block counts are positive");
        match self.groups[g] {
            GroupRole::Gdn | GroupRole::Ple if self.mamba_align => {
                per_len + self.speculative_blocks()
            }
            GroupRole::Gdn | GroupRole::Ple | GroupRole::QsaRing => self.max_blocks_per_request(g),
            GroupRole::QsaMain | GroupRole::Draft => per_len,
        }
    }

    /// The absolute group of each GDN group.
    fn gdn_groups(&self) -> Vec<usize> {
        (0..self.groups.len())
            .filter(|&g| self.groups[g] == GroupRole::Gdn)
            .collect()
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
            KvPlan::Compact => {
                if self.dcp_size > 1 {
                    // The compact plan serves the NVFP4-KV route only, which
                    // runs without DCP.
                    return Err(Error::new("the compact QSA plan with DCP"));
                }
                let history = self.group_of(GroupRole::QsaMain)?;
                let mut pools = vec![None; n];
                let mut offset = 0;
                for g in (0..n).filter(|&g| g != history).chain([history]) {
                    let blocks = 1 + self.max_num_seqs * self.max_blocks_per_request(g);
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

    /// Fails if the compact plan needs more than the `budget` bytes the KV
    /// cache may take (`_get_compact_qsa_configs`).
    pub fn check_compact_budget(&self, budget: i64) -> Result<()> {
        let required = Self::pool_bytes(&self.pools(KvPlan::Compact)?)?;
        if required > budget {
            return Err(Error::new(format!(
                "compact QSA KV requires {required} bytes for {} full sequences, budget \
                 {budget} bytes",
                self.max_num_seqs
            )));
        }
        Ok(())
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
            KvPlan::Compact => (self.pools(plan)?.iter().enumerate())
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

    /// The attention layers' parts of a block (`KVBlockZeroer`): (group,
    /// byte offset in the group's block, bytes), the rings first, then the
    /// compressed keys, the main KV and the draft's KV.
    fn attention_parts(&self) -> Result<Vec<(usize, i64, i64)>> {
        let ring_group = self.group_of(GroupRole::QsaRing)?;
        let main_group = self.group_of(GroupRole::QsaMain)?;
        let qsa: Vec<QsaCacheLayout> = self
            .layers
            .iter()
            .filter_map(|p| match p.mixer {
                MixerPlacement::Qsa(q) => Some(q),
                MixerPlacement::Gdn { .. } => None,
            })
            .collect();
        let ring = self.ring_size * self.qsa.ring_row_bytes();
        let compressed = self.qsa.compressed_rows(self.block_size, self.dcp_size)
            * self.qsa.compressed_row_bytes();
        let mut parts = Vec::new();
        parts.extend(qsa.iter().map(|q| (ring_group, q.ring_offset, ring)));
        parts.extend(
            qsa.iter()
                .map(|q| (main_group, q.compressed_offset, compressed)),
        );
        parts.extend(
            qsa.iter()
                .map(|q| (main_group, q.kv_offset, self.main_page_bytes)),
        );
        if let Some(spec) = &self.spec {
            let draft_group = self.group_of(GroupRole::Draft)?;
            let page = self.block_size * spec.draft.row_bytes();
            parts.extend(self.draft_offsets.iter().map(|&o| (draft_group, o, page)));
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
        Ok(Self::segments(parts.into_iter().map(|(_, o, b)| (o, b))))
    }

    /// The zeroing segments of each group's own pool (`_by_group`).
    pub fn group_zero_segments(&self) -> Result<Vec<Vec<(i64, i64)>>> {
        let parts = self.attention_parts()?;
        Ok((0..self.groups.len())
            .map(|g| {
                Self::segments(
                    parts
                        .iter()
                        .filter(|(h, _, _)| *h == g)
                        .map(|&(_, o, b)| (o, b)),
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

/// The KV-cache buffer of one rank and every layer's views of it.
#[derive(Debug)]
pub struct KvCache {
    layout: KvLayout,
    plan: KvPlan,
    pools: Vec<GroupPool>,
    buffer: Tensor,
    bytes: i64,
    caches: Vec<LayerCache>,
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
        let gdn_groups = layout.gdn_groups();
        let ple_group = layout.groups.iter().position(|&r| r == GroupRole::Ple);
        let ring_pages = &pages[layout.group_of(GroupRole::QsaRing)?];
        let main_pages = &pages[layout.group_of(GroupRole::QsaMain)?];
        let caches = layout
            .layers
            .iter()
            .map(|p| {
                let mixer = match p.mixer {
                    MixerPlacement::Gdn { group, offset } => {
                        let g = *gdn_groups
                            .get(group)
                            .ok_or_else(|| Error::new(format!("no GDN group {group}")))?;
                        MixerCache::Gdn {
                            state: GdnState::in_pages(&pages[g], offset, &layout.gdn)?,
                            group,
                        }
                    }
                    MixerPlacement::Qsa(q) => MixerCache::Qsa(QsaCache::in_pages(
                        ring_pages,
                        main_pages,
                        &q,
                        &layout.qsa,
                    )?),
                };
                let ple = p
                    .ple_offset
                    .map(|o| {
                        let g =
                            ple_group.ok_or_else(|| Error::new("a PLE layer without a group"))?;
                        PleState::in_pages(&pages[g], o, &layout.ple)
                    })
                    .transpose()?;
                Ok(LayerCache { mixer, ple })
            })
            .collect::<Result<Vec<_>>>()?;
        let base = buffer.data_ptr()?;
        let zeroers = match plan {
            KvPlan::Shared { .. } => Zeroers::Shared(BlockZeroer::new(
                rt,
                base,
                layout.page_bytes,
                &layout.zero_segments()?,
            )?),
            KvPlan::Compact => Zeroers::PerGroup(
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
            KvPlan::Compact => {
                BlockPools::per_group(&self.pools.iter().map(|p| p.blocks).collect::<Vec<_>>())
            }
        }
    }

    pub fn buffer(&self) -> &Tensor {
        &self.buffer
    }

    pub fn layer_caches(&self) -> &[LayerCache] {
        &self.caches
    }

    /// The K/V of the draft model's layers, in order; none without a draft
    /// model.
    pub fn draft_caches(&self) -> Result<Vec<DraftCache>> {
        let Some(spec) = &self.layout.spec else {
            return Ok(Vec::new());
        };
        let pool = &self.pools[self.layout.group_of(GroupRole::Draft)?];
        let blocks = i64::try_from(pool.blocks)
            .map_err(|_| Error::new(format!("{} blocks", pool.blocks)))?;
        let pages = Pages::new(&self.buffer, pool.base, pool.page_bytes, blocks)?;
        let (heads, head_dim) = (spec.draft.num_kv_heads, spec.draft.head_dim);
        self.layout
            .draft_offsets
            .iter()
            .map(|&o| DraftCache::in_pages(&pages, o, self.layout.block_size, heads, head_dim))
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

    pub fn qsa_dims(&self) -> &QsaDims {
        self.layout.qsa_dims()
    }

    /// The layout the QSA metadata builder takes (block and ring sizes are
    /// those of every QSA layer).
    pub fn qsa_layout(&self) -> Result<&QsaCacheLayout> {
        self.layout.qsa_layout()
    }

    /// [`KvLayout::qsa_compressed_pages`].
    pub fn qsa_compressed_pages(&self) -> Result<CompressedPages> {
        self.layout.qsa_compressed_pages()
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn approximate_gcd_prefers_least_padding_then_larger() {
        // The route: 30 GDN layers, 1 PLE layer, 10 rings, 10 + 10 QSA.
        assert_eq!(approximate_gcd(&[30, 1, 10, 10], 10).unwrap(), 10);
        assert_eq!(approximate_gcd(&[12, 8], 1).unwrap(), 4);
        assert_eq!(approximate_gcd(&[6], 9).unwrap(), 9);
    }
}
