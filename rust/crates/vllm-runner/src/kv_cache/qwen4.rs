// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Qwen4's KV cache: fp8 or NVFP4 attention KV (stored as uint8), with or
//! without a DFlash2 draft model.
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
//! - Decode context parallelism (TP4 with DCP2): the GDN, PLE and ring
//!   states are the same on both ranks of a DCP pair, the QSA main K/V is
//!   split between them. The block size B stays the rank's page; the main
//!   group's blocks span `B * dcp_size` tokens for the scheduler and the
//!   block table (`resolve_dcp_kv_block_size`, `max_num_blocks_per_req`),
//!   and a page holds the compressed keys of all of them. The reference's
//!   planner for a faked TP4/DCP2 rank gave this layout
//!   (`kernels-aot/golden/kv_dcp.py`, FINDINGS-PHASE4 §6).
//!
//! [`SpecKv`]: super::SpecKv

use std::collections::BTreeMap;

use vllm_model::gdn::{GdnDims, GdnState};
use vllm_model::model::{LayerCache, MixerCache};
use vllm_model::pages::Pages;
use vllm_model::ple::{PleDims, PleState};
use vllm_model::qsa::{CompressedPages, KvCacheDtype, QsaCache, QsaCacheLayout, QsaDims};
use vllm_model::runtime::cdiv;
use vllm_model::{LayerType, TextConfig, TpRank};
use vllm_sys::{Error, Result};

use super::{
    AttentionPart, GroupRole, KvLayout, KvPlacement, KvSettings, TargetKv, DEFAULT_BLOCK_SIZE,
};

/// The smallest kernel block of the QSA attention backend (`MultipleOf(16)`)
/// and of the indexer backend (any size).
const QSA_KERNEL_BLOCK: i64 = 16;
const INDEXER_KERNEL_BLOCK: i64 = 1;
/// The token alignment of block-table rows (`get_block_table_width`).
const TABLE_TOKEN_ALIGNMENT: i64 = 128;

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

/// What Qwen4's layers keep in the KV cache.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Kv {
    pub kv_dtype: KvCacheDtype,
    /// The padded page of a Mamba layer (an fp8 attention page).
    pub layer_page_bytes: i64,
    /// The page of a QSA main layer.
    pub main_page_bytes: i64,
    /// Rows of the raw-key ring.
    pub ring_size: i64,
    /// Columns of the main group's block table: one per
    /// `block_size * dcp_size` tokens.
    pub table_width: i64,
    pub layers: Vec<LayerPlacement>,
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

/// The layout of TP rank `tp` for a route's `settings`, which
/// [`KvLayout::new`] has checked.
pub(super) fn layout(config: &TextConfig, tp: TpRank, settings: &KvSettings) -> Result<KvLayout> {
    let KvSettings {
        max_model_len,
        kv_dtype,
        dcp_size,
        prefix_caching,
        max_num_seqs,
        max_in_flight_tokens,
        spec,
    } = *settings;
    let num_spec = spec.map_or(0, |s| s.num_tokens);
    let gdn = GdnDims::new(config, tp)?.with_spec_tokens(num_spec);
    let ple = PleDims::new(config)?.with_spec_tokens(num_spec);
    let qsa = QsaDims::new(config, tp)?;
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
        Spec::Compressed => qsa.compressed_rows(block_size, dcp_size) * qsa.compressed_row_bytes(),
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
    let is_state = |b: &Bucket| b.is_state() || (repeats.is_none() && b.role == GroupRole::Draft);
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
    let nowhere = KvPlacement {
        group: 0,
        offset: 0,
    };
    let mut draft_layers = vec![nowhere; draft.map_or(0, |d| d.num_layers)];
    let mut group_bytes = Vec::with_capacity(groups.len());
    let mut gdn_groups = 0;
    for (group, (role, members)) in groups.iter().enumerate() {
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
                    Spec::Draft => draft_layers[layer] = KvPlacement { group, offset },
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
            let mixer = mixer.ok_or_else(|| Error::new(format!("layer {l} has no mixer state")))?;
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
    Ok(KvLayout {
        max_model_len,
        prefix_caching,
        max_num_seqs,
        max_in_flight_tokens,
        spec,
        block_size,
        dcp_size,
        dcp_rank,
        page_bytes,
        group_bytes,
        groups: roles,
        draft_layers,
        target: TargetKv::Qwen4(Box::new(Qwen4Kv {
            kv_dtype,
            layer_page_bytes,
            main_page_bytes,
            ring_size,
            table_width: cdiv(max_blocks, alignment) * alignment,
            layers,
            gdn,
            ple,
            qsa,
        })),
    })
}

impl Qwen4Kv {
    pub fn qsa_dims(&self) -> &QsaDims {
        &self.qsa
    }

    /// The places of the QSA layers' caches.
    fn qsa_layers(&self) -> impl Iterator<Item = &QsaCacheLayout> {
        self.layers.iter().filter_map(|p| match &p.mixer {
            MixerPlacement::Qsa(q) => Some(q),
            MixerPlacement::Gdn { .. } => None,
        })
    }

    /// The layout the QSA metadata builder takes (block and ring sizes are
    /// those of every QSA layer).
    pub fn qsa_layout(&self) -> Result<&QsaCacheLayout> {
        self.qsa_layers()
            .next()
            .ok_or_else(|| Error::new("no QSA layer"))
    }

    /// How the indexer addresses the compressed keys
    /// ([`QsaCacheLayout::compressed_pages`]) in the main group's pages of
    /// `page_bytes`: with DCP those of the shared pool, the only plan DCP
    /// runs with ([`KvLayout::pools`]).
    pub fn qsa_compressed_pages(&self, page_bytes: i64) -> Result<CompressedPages> {
        self.qsa_layout()?.compressed_pages(&self.qsa, page_bytes)
    }

    /// The attention layers' parts of a block: the rings first, then the
    /// compressed keys and the main KV.
    pub(super) fn attention_parts(&self, layout: &KvLayout) -> Result<Vec<AttentionPart>> {
        let ring_group = layout.group_of(GroupRole::QsaRing)?;
        let main_group = layout.group_of(GroupRole::QsaMain)?;
        let ring = self.ring_size * self.qsa.ring_row_bytes();
        let compressed = self.qsa.compressed_rows(layout.block_size, layout.dcp_size)
            * self.qsa.compressed_row_bytes();
        let part = |group, offset, bytes| AttentionPart {
            group,
            offset,
            bytes,
        };
        let mut parts = Vec::new();
        parts.extend((self.qsa_layers()).map(|q| part(ring_group, q.ring_offset, ring)));
        parts
            .extend((self.qsa_layers()).map(|q| part(main_group, q.compressed_offset, compressed)));
        let main = self.main_page_bytes;
        parts.extend((self.qsa_layers()).map(|q| part(main_group, q.kv_offset, main)));
        Ok(parts)
    }

    /// The layers' views of `pages`, the pool of each group of `layout`.
    pub(super) fn caches(&self, layout: &KvLayout, pages: &[Pages<'_>]) -> Result<Vec<LayerCache>> {
        // The absolute group of each GDN group.
        let gdn_groups: Vec<usize> = (0..layout.groups.len())
            .filter(|&g| layout.groups[g] == GroupRole::Gdn)
            .collect();
        let ple_group = layout.groups.iter().position(|&r| r == GroupRole::Ple);
        let ring_pages = &pages[layout.group_of(GroupRole::QsaRing)?];
        let main_pages = &pages[layout.group_of(GroupRole::QsaMain)?];
        self.layers
            .iter()
            .map(|p| {
                let mixer = match p.mixer {
                    MixerPlacement::Gdn { group, offset } => {
                        let g = *gdn_groups
                            .get(group)
                            .ok_or_else(|| Error::new(format!("no GDN group {group}")))?;
                        MixerCache::Gdn {
                            state: GdnState::in_pages(&pages[g], offset, &self.gdn)?,
                            group,
                        }
                    }
                    MixerPlacement::Qsa(q) => {
                        MixerCache::Qsa(QsaCache::in_pages(ring_pages, main_pages, &q, &self.qsa)?)
                    }
                };
                let ple = p
                    .ple_offset
                    .map(|o| {
                        let g =
                            ple_group.ok_or_else(|| Error::new("a PLE layer without a group"))?;
                        PleState::in_pages(&pages[g], o, &self.ple)
                    })
                    .transpose()?;
                Ok(LayerCache { mixer, ple })
            })
            .collect()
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
