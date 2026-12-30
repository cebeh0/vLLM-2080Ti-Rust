// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The coordinator over the group managers (`kv_cache_coordinator.py`):
//! `HybridKVCacheCoordinator` with prefix caching, `KVCacheCoordinatorNoPrefixCache`
//! without.
//!
//! The hybrid cache hit is the longest prefix every cacheable group holds:
//! full attention first (its hit only shrinks), then each set of state
//! groups with one spec and the draft's sliding window, repeated until the
//! length is stable. The state groups hit only at a cached block's end, so
//! the length can drop below the full-attention hit; the request then
//! recomputes up to it and pins the junction (`shared_prefix_boundary`) so
//! its state gets cached there.
//!
//! The groups share one block pool, or each has its own
//! (`num_blocks_per_group`): then a request also has to fit every group's
//! pool, every group looks for hits in its own, and no state is cached while
//! a request decodes (`cache_blocks`).

use super::block_pool::BlockPool;
use super::config::{GroupKind, KvCacheConfig, KvCacheGroup};
use super::single_type::{find_longest_cache_hit, SingleTypeManager};
use super::{cdiv, KvError};
use crate::request::Request;

/// Cacheable groups with one spec and manager (`SpecGroup`).
#[derive(Debug)]
struct SpecGroup {
    kind: GroupKind,
    group_ids: Vec<usize>,
}

#[derive(Debug)]
pub(crate) struct Coordinator {
    /// One pool for all groups, or one per group.
    pools: Vec<BlockPool>,
    /// The index of each group's pool in `pools`.
    pool_of: Vec<usize>,
    /// `num_blocks_per_group` is set.
    per_group: bool,
    pub(crate) managers: Vec<SingleTypeManager>,
    pub(crate) groups: Vec<KvCacheGroup>,
    scheduler_block_size: usize,
    /// Cacheable groups, full attention first; empty without prefix caching.
    attention_groups: Vec<SpecGroup>,
}

impl Coordinator {
    pub(crate) fn new(
        config: &KvCacheConfig,
        enable_caching: bool,
        scheduler_block_size: usize,
        hash_block_size: usize,
    ) -> Result<Self, KvError> {
        if config.groups.is_empty() {
            return Err(KvError::Unsupported("no KV-cache groups".into()));
        }
        if scheduler_block_size % hash_block_size != 0
            || config
                .groups
                .iter()
                .any(|g| scheduler_block_size % g.block_size != 0)
        {
            return Err(KvError::Invalid(format!(
                "scheduler block size {scheduler_block_size} is not a multiple of the hash \
                 block size {hash_block_size} and of every group's block size"
            )));
        }
        if let Some(i) = config.groups.iter().position(|g| {
            matches!(
                g.kind,
                GroupKind::SlidingWindow {
                    window,
                    max_admission_blocks,
                } if window == 0 || max_admission_blocks == 0
            )
        }) {
            return Err(KvError::Invalid(format!("group {i}: an empty window")));
        }
        let n = config.groups.len();
        let per_group = config.num_blocks_per_group.is_some();
        let pool_of = (0..n).map(|g| if per_group { g } else { 0 }).collect();
        let pools = match &config.num_blocks_per_group {
            None => vec![BlockPool::new(
                config.num_blocks,
                enable_caching,
                hash_block_size,
                config.gpu_block_limit,
            )],
            Some(capacities) => {
                if capacities.len() != n {
                    return Err(KvError::Invalid(format!(
                        "block counts of {} groups for {n}",
                        capacities.len()
                    )));
                }
                capacities
                    .iter()
                    .map(|&n| BlockPool::new(n, enable_caching, hash_block_size, 0))
                    .collect()
            }
        };
        let managers = config
            .groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                SingleTypeManager::new(
                    i,
                    g.kind,
                    g.block_size,
                    g.prefix_cacheable,
                    enable_caching,
                    config.needs_kv_cache_zeroing,
                    scheduler_block_size,
                )
            })
            .collect();
        let mut coordinator = Self {
            pools,
            pool_of,
            per_group,
            managers,
            groups: config.groups.clone(),
            scheduler_block_size,
            attention_groups: Vec::new(),
        };
        if enable_caching {
            coordinator.verify_and_split_kv_cache_groups(hash_block_size)?;
        }
        Ok(coordinator)
    }

    fn verify_and_split_kv_cache_groups(&mut self, hash_block_size: usize) -> Result<(), KvError> {
        if self.groups.len() == 1 {
            return Err(KvError::Unsupported(
                "prefix caching with a single KV-cache group (UnitaryKVCacheCoordinator)".into(),
            ));
        }
        for (i, g) in self.groups.iter().enumerate() {
            if !g.prefix_cacheable {
                continue;
            }
            if g.block_size != hash_block_size {
                return Err(KvError::Unsupported(format!(
                    "group {i}: block size {} differs from the hash block size {hash_block_size} \
                     (partial-block hits)",
                    g.block_size
                )));
            }
            if let GroupKind::Mamba { align: false, .. } = g.kind {
                return Err(KvError::Invalid(format!(
                    "group {i}: Mamba prefix caching requires mamba_cache_mode='align'"
                )));
            }
            // Groups with pools of their own are looked up one by one.
            match self.attention_groups.iter_mut().find(|s| {
                let first = s.group_ids[0];
                s.kind == g.kind
                    && self.groups[first].spec == g.spec
                    && self.pool_of[first] == self.pool_of[i]
            }) {
                Some(s) => s.group_ids.push(i),
                None => self.attention_groups.push(SpecGroup {
                    kind: g.kind,
                    group_ids: vec![i],
                }),
            }
        }
        if self.attention_groups.is_empty() {
            return Err(KvError::Invalid(
                "the hybrid coordinator needs a cacheable group".into(),
            ));
        }
        // Stable: full attention first, the rest in group order.
        self.attention_groups
            .sort_by_key(|s| s.kind != GroupKind::FullAttention);
        Ok(())
    }

    /// The pools: the shared one, or one per group.
    pub(crate) fn pools(&self) -> &[BlockPool] {
        &self.pools
    }

    /// Group `g`'s pool.
    pub(crate) fn pool(&self, g: usize) -> &BlockPool {
        &self.pools[self.pool_of[g]]
    }

    /// Whether each group has a pool of its own.
    pub(crate) fn has_group_pools(&self) -> bool {
        self.per_group
    }

    pub(crate) fn enable_caching(&self) -> bool {
        !self.attention_groups.is_empty()
    }

    /// The longest cache hit of `hashes` up to `max_cache_hit_length`
    /// tokens: per group the hit blocks, the hit length and how far the
    /// longest group's hit reaches beyond it.
    pub(crate) fn find_longest_cache_hit(
        &self,
        hashes: &[super::hash::BlockHash],
        max_cache_hit_length: usize,
    ) -> (Vec<Vec<usize>>, usize, usize) {
        let num_groups = self.groups.len();
        if !self.enable_caching() {
            return (vec![Vec::new(); num_groups], 0, 0);
        }
        let mut hit_length = max_cache_hit_length;
        let mut longest_hit_length = 0;
        let mut hit_blocks: Vec<Option<Vec<usize>>> = vec![None; num_groups];
        let mut hit_length_by_group = vec![0; num_groups];
        let is_simple_hybrid = self.attention_groups.len() == 2
            && self.attention_groups[0].kind == GroupKind::FullAttention;
        loop {
            let mut curr = hit_length;
            for sg in &self.attention_groups {
                let first = sg.group_ids[0];
                if sg.kind == GroupKind::FullAttention && hit_blocks[first].is_some() {
                    curr = curr.min(hit_length_by_group[first]);
                    continue;
                }
                let (blocks, new_hit) = find_longest_cache_hit(
                    sg.kind,
                    self.pool(first),
                    hashes,
                    curr,
                    &sg.group_ids,
                    self.managers[first].block_size,
                    self.managers[first].cache_hit_alignment_tokens,
                );
                curr = new_hit;
                for (&g, b) in sg.group_ids.iter().zip(blocks) {
                    hit_blocks[g] = Some(b);
                    hit_length_by_group[g] = new_hit;
                }
                longest_hit_length = longest_hit_length.max(curr);
            }
            if curr >= hit_length {
                break;
            }
            hit_length = curr;
            if is_simple_hybrid {
                break;
            }
        }
        for sg in &self.attention_groups {
            if sg.kind != GroupKind::FullAttention {
                continue;
            }
            let num_blocks = cdiv(hit_length, self.managers[sg.group_ids[0]].block_size);
            for &g in &sg.group_ids {
                if let Some(blocks) = hit_blocks[g].as_mut() {
                    blocks.truncate(num_blocks);
                }
            }
        }
        let blocks = hit_blocks
            .into_iter()
            .map(Option::unwrap_or_default)
            .collect();
        (blocks, hit_length, longest_hit_length - hit_length)
    }

    pub(crate) fn get_num_free_blocks(&self) -> usize {
        self.pools.iter().map(BlockPool::get_num_free_blocks).sum()
    }

    /// The highest usage of a pool.
    pub(crate) fn usage(&self) -> f64 {
        self.pools
            .iter()
            .map(BlockPool::get_usage)
            .fold(0.0, f64::max)
    }

    /// The blocks the request needs over all groups; `None` if a group with
    /// its own pool needs more than are free there (`check_group_limits`,
    /// which both of the manager's calls set).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_num_blocks_to_allocate(
        &mut self,
        id: &str,
        num_tokens: usize,
        new_computed: &[Vec<usize>],
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
        num_tokens_main_model: usize,
        apply_admission_cap: bool,
    ) -> Result<Option<i64>, KvError> {
        let mut total = 0;
        for (i, m) in self.managers.iter_mut().enumerate() {
            let pool = &self.pools[self.pool_of[i]];
            let needed = m.get_num_blocks_to_allocate(
                pool,
                id,
                num_tokens,
                &new_computed[i],
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap,
            )?;
            if self.per_group && needed > pool.get_num_free_blocks() as i64 {
                return Ok(None);
            }
            total += needed;
        }
        Ok(Some(total))
    }

    pub(crate) fn allocate_new_computed_blocks(
        &mut self,
        id: &str,
        new_computed: &[Vec<usize>],
        num_local_computed_tokens: usize,
    ) -> Result<(), KvError> {
        if self
            .managers
            .iter()
            .any(|m| m.num_cached_block.contains_key(id))
        {
            assert!(
                new_computed.iter().all(Vec::is_empty),
                "prefix-hit blocks for a request that holds cached blocks"
            );
            return Ok(());
        }
        for (i, m) in self.managers.iter_mut().enumerate() {
            m.add_local_computed_blocks(
                &mut self.pools[self.pool_of[i]],
                id,
                &new_computed[i],
                num_local_computed_tokens,
            )?;
        }
        Ok(())
    }

    pub(crate) fn allocate_new_blocks(
        &mut self,
        id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
    ) -> Result<Vec<Vec<usize>>, KvError> {
        self.managers
            .iter_mut()
            .zip(&self.pool_of)
            .map(|(m, &p)| {
                m.allocate_new_blocks(&mut self.pools[p], id, num_tokens, num_tokens_main_model)
            })
            .collect()
    }

    fn get_num_cacheable_tokens(&self, num_computed_tokens: usize) -> usize {
        if self.enable_caching() {
            // Hybrid without partial-block hits: whole scheduler blocks.
            num_computed_tokens / self.scheduler_block_size * self.scheduler_block_size
        } else {
            num_computed_tokens
        }
    }

    pub(crate) fn cache_blocks(&mut self, req: &Request, num_computed_tokens: usize) {
        // `replay_boundaries` without eagle: a resend of the prompt is
        // capped at its last token.
        let boundaries = [req.num_prompt_tokens().saturating_sub(1)];
        let n = self.get_num_cacheable_tokens(num_computed_tokens);
        // A group's own pool holds little more than one request. A state
        // cached while it decodes would push out the one at the end of the
        // prompt, the only one a changed reply can go on from.
        let decodes = self.per_group && num_computed_tokens > req.num_prompt_tokens();
        for (m, &p) in self.managers.iter_mut().zip(&self.pool_of) {
            let is_state = matches!(
                m.kind,
                GroupKind::Mamba { .. } | GroupKind::SlidingWindow { .. }
            );
            if !m.enable_caching || (decodes && is_state) {
                continue;
            }
            m.cache_blocks(&mut self.pools[p], req, n, &boundaries);
        }
    }

    pub(crate) fn free(&mut self, id: &str) {
        for (m, &p) in self.managers.iter_mut().zip(&self.pool_of) {
            m.free(&mut self.pools[p], id);
        }
    }

    pub(crate) fn remove_skipped_blocks(&mut self, id: &str, processed: usize) {
        for (m, &p) in self.managers.iter_mut().zip(&self.pool_of) {
            m.remove_skipped_blocks(&mut self.pools[p], id, processed);
        }
    }

    pub(crate) fn get_blocks(&self, id: &str) -> Vec<Vec<usize>> {
        self.managers.iter().map(|m| m.get_blocks(id)).collect()
    }

    pub(crate) fn new_step_starts(&mut self) {
        for m in &mut self.managers {
            m.new_step_starts();
        }
    }
}
