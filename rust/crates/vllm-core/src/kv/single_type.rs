// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The per-group managers (`single_type_kv_cache_manager.py`):
//! `FullAttentionManager`, `SlidingWindowManager`, `CircularBufferManager`
//! and `MambaManager`.
//!
//! A sliding window (the draft model's KV) frees the blocks its window has
//! passed and leaves null blocks in their place. A hit needs only the
//! cached blocks the window reads at the hit's end, so of a request's
//! blocks only those before a reachable boundary are cached.
//!
//! Mamba in `align` mode keeps one state block per request: the state after
//! the last computed block boundary. Positions before it point to the null
//! block. When a step crosses a block boundary the manager hands out the
//! next block and keeps the previous one (`last_state_block_idx`) until the
//! step that read it has finished; the runner copies the state across. A
//! state block is cached only at the request's replay boundary (its last
//! prompt token, block-aligned down) or at a pinned shared-prefix junction
//! (retention interval 0), and not where the step started mid-block. A hit
//! on a state cached in the current step is deferred to the next step.
//!
//! With speculative decoding a request holds one more block per draft of a
//! step, behind its state block. A state that moves one block on takes the
//! first of them; if it moves further, those that would lie before it move
//! to the end (`_relocate_speculative_block`) and leave null blocks. A step
//! takes one new block as without drafts.
//!
//! The request maps behave like the reference's `defaultdict`: the calls
//! that index it create an empty entry.

use std::collections::{BTreeMap, HashMap, HashSet};

use super::block_pool::{BlockPool, NULL_BLOCK_ID};
use super::config::GroupKind;
use super::hash::{BlockHash, HashKey};
use super::{cdiv, floor_div, KvError};
use crate::request::Request;

/// The `align` bookkeeping of a Mamba manager.
#[derive(Debug, Default)]
pub(crate) struct MambaAlign {
    pub(crate) last_state_block_idx: HashMap<String, usize>,
    pub(crate) num_retired_blocks: HashMap<String, usize>,
    pub(crate) allocated_block_reqs: HashSet<String>,
    req_chunk_ranges: HashMap<String, (usize, usize)>,
    /// Blocks whose computation started mid-block: their end state is not
    /// cached (`_mid_block_states`).
    mid_block_states: HashMap<String, BTreeMap<usize, usize>>,
    /// States cached at a block boundary in this step, for a KV connector
    /// to offload: request, group, block, tokens
    /// (`_pending_boundary_state_offloads`).
    pending_boundary_offloads: Vec<(String, usize, usize, usize)>,
}

#[derive(Debug)]
pub(crate) struct SingleTypeManager {
    pub(crate) group_id: usize,
    pub(crate) kind: GroupKind,
    pub(crate) block_size: usize,
    pub(crate) prefix_cacheable: bool,
    pub(crate) enable_caching: bool,
    record_new_block_ids: bool,
    pub(crate) cache_hit_alignment_tokens: usize,
    new_block_ids: Vec<usize>,
    pub(crate) req_to_blocks: HashMap<String, Vec<usize>>,
    pub(crate) num_cached_block: HashMap<String, usize>,
    /// Mamba: hashes cached in the current step (`cached_blocks_this_step`).
    pub(crate) cached_blocks_this_step: HashSet<HashKey>,
    pub(crate) align: Option<MambaAlign>,
}

fn unsupported_partial_hit(group: usize) -> KvError {
    KvError::Unsupported(format!(
        "group {group}: a prefix hit that ends inside a block (partial hits and copy-on-write)"
    ))
}

impl SingleTypeManager {
    pub(crate) fn new(
        group_id: usize,
        kind: GroupKind,
        block_size: usize,
        prefix_cacheable: bool,
        enable_caching: bool,
        needs_kv_cache_zeroing: bool,
        scheduler_block_size: usize,
    ) -> Self {
        let align = matches!(kind, GroupKind::Mamba { align: true, .. }).then(MambaAlign::default);
        Self {
            group_id,
            kind,
            block_size,
            prefix_cacheable,
            enable_caching,
            // Attention specs other than the ring (not Mamba).
            record_new_block_ids: needs_kv_cache_zeroing
                && matches!(
                    kind,
                    GroupKind::FullAttention | GroupKind::SlidingWindow { .. }
                ),
            cache_hit_alignment_tokens: scheduler_block_size,
            new_block_ids: Vec::new(),
            req_to_blocks: HashMap::new(),
            num_cached_block: HashMap::new(),
            cached_blocks_this_step: HashSet::new(),
            align,
        }
    }

    /// `self.req_to_blocks[request_id]` of the `defaultdict`.
    fn blocks_mut(&mut self, id: &str) -> &mut Vec<usize> {
        self.req_to_blocks.entry(id.to_owned()).or_default()
    }

    pub(crate) fn get_blocks(&self, id: &str) -> Vec<usize> {
        self.req_to_blocks.get(id).cloned().unwrap_or_default()
    }

    fn num_evictable(pool: &BlockPool, blocks: &[usize]) -> i64 {
        blocks
            .iter()
            .filter(|&&b| !pool.is_null(b) && pool.block(b).ref_cnt == 0)
            .count() as i64
    }

    fn has_partial_local_hit(&self, new_computed: &[usize], num_local_computed: usize) -> bool {
        !new_computed.is_empty() && num_local_computed % self.block_size != 0
    }

    pub(crate) fn get_num_skipped_tokens(&self, num_computed_tokens: usize) -> i64 {
        match self.kind {
            GroupKind::Mamba { .. } => num_computed_tokens as i64 - 1,
            GroupKind::SlidingWindow { window, .. } => {
                (num_computed_tokens as i64 - window as i64 + 1).max(0)
            }
            GroupKind::FullAttention | GroupKind::CircularBuffer => 0,
        }
    }

    /// `num_speculative_blocks` of a Mamba group.
    fn speculative_blocks(&self) -> usize {
        match self.kind {
            GroupKind::Mamba {
                speculative_blocks, ..
            } => speculative_blocks,
            _ => 0,
        }
    }

    /// Blocks to allocate for `num_tokens` (may be negative for a Mamba
    /// request that holds more blocks than it needs, as in the reference).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn get_num_blocks_to_allocate(
        &mut self,
        pool: &BlockPool,
        id: &str,
        num_tokens: usize,
        new_computed: &[usize],
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
        num_tokens_main_model: usize,
        apply_admission_cap: bool,
    ) -> Result<i64, KvError> {
        match self.kind {
            GroupKind::CircularBuffer => {
                let has = self.req_to_blocks.get(id).is_some_and(|b| !b.is_empty());
                Ok(if has { 0 } else { 1 })
            }
            GroupKind::Mamba { align: true, .. } => self.mamba_align_blocks_to_allocate(
                pool,
                id,
                new_computed,
                total_computed_tokens,
                num_local_computed_tokens,
                num_tokens_main_model,
                apply_admission_cap,
            ),
            GroupKind::Mamba { align: false, .. } => {
                if self.deferred_hit(pool, new_computed) {
                    return Ok(pool.num_gpu_blocks() as i64 + 1);
                }
                self.base_blocks_to_allocate(
                    pool,
                    id,
                    cdiv(num_tokens, self.block_size) + self.speculative_blocks(),
                    new_computed,
                    total_computed_tokens,
                    num_local_computed_tokens,
                )
            }
            GroupKind::FullAttention | GroupKind::SlidingWindow { .. } => {
                let mut required = cdiv(num_tokens, self.block_size);
                if let (
                    true,
                    GroupKind::SlidingWindow {
                        max_admission_blocks,
                        ..
                    },
                ) = (apply_admission_cap, self.kind)
                {
                    required = required.min(max_admission_blocks);
                }
                self.base_blocks_to_allocate(
                    pool,
                    id,
                    required,
                    new_computed,
                    total_computed_tokens,
                    num_local_computed_tokens,
                )
            }
        }
    }

    /// A hit whose last state was cached in this step waits for the next.
    fn deferred_hit(&self, pool: &BlockPool, new_computed: &[usize]) -> bool {
        new_computed.last().is_some_and(|&b| {
            pool.block(b)
                .block_hash
                .is_some_and(|h| self.cached_blocks_this_step.contains(&h))
        })
    }

    fn base_blocks_to_allocate(
        &self,
        pool: &BlockPool,
        id: &str,
        num_required_blocks: usize,
        new_computed: &[usize],
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
    ) -> Result<i64, KvError> {
        let required = num_required_blocks as i64;
        let num_req_blocks = self.req_to_blocks.get(id).map_or(0, Vec::len) as i64;
        if self.num_cached_block.contains_key(id) {
            assert!(
                new_computed.is_empty(),
                "a running request got prefix-hit blocks"
            );
            return Ok((required - num_req_blocks).max(0));
        }
        let skipped_tokens = self.get_num_skipped_tokens(total_computed_tokens);
        let num_local_computed_blocks = new_computed.len() as i64 + num_req_blocks;
        let num_skipped_blocks = floor_div(skipped_tokens, self.block_size);
        let num_new = (required - num_skipped_blocks.max(num_local_computed_blocks)).max(0);
        let skipped_new_computed = (num_skipped_blocks - num_req_blocks).max(0) as usize;
        let evictable = Self::num_evictable(
            pool,
            new_computed.get(skipped_new_computed..).unwrap_or(&[]),
        );
        if self.has_partial_local_hit(new_computed, num_local_computed_tokens) {
            return Err(unsupported_partial_hit(self.group_id));
        }
        Ok(num_new + evictable)
    }

    #[allow(clippy::too_many_arguments)]
    fn mamba_align_blocks_to_allocate(
        &mut self,
        pool: &BlockPool,
        id: &str,
        new_computed: &[usize],
        total_computed_tokens: usize,
        num_local_computed_tokens: usize,
        num_tokens_main_model: usize,
        apply_admission_cap: bool,
    ) -> Result<i64, KvError> {
        if self.deferred_hit(pool, new_computed) {
            return Ok(pool.num_gpu_blocks() as i64 + 1);
        }
        let num_tokens = num_tokens_main_model;
        let speculative = self.speculative_blocks();
        let required = (cdiv(num_tokens, self.block_size) + speculative) as i64;
        let num_req_blocks = self.blocks_mut(id).len() as i64;
        let mut num_new = required - new_computed.len() as i64 - num_req_blocks;
        if self.has_partial_local_hit(new_computed, num_local_computed_tokens) {
            return Err(unsupported_partial_hit(self.group_id));
        }
        let align = self
            .align
            .as_mut()
            .expect("align state of a Mamba align group");
        // No prefill checkpoint blocks: the chunk range only.
        if !apply_admission_cap {
            align
                .req_chunk_ranges
                .insert(id.to_owned(), (total_computed_tokens, num_tokens));
        }
        if num_new > 0 {
            // One state block per step (no checkpoint, no partial hit), and
            // the speculative blocks with the request's first ones.
            let mut cap = 1;
            if !align.allocated_block_reqs.contains(id) {
                cap += speculative as i64;
            }
            num_new = num_new.min(cap);
        }
        Ok(num_new + Self::num_evictable(pool, new_computed))
    }

    /// Takes the request's prefix-hit blocks (`add_local_computed_blocks`).
    pub(crate) fn add_local_computed_blocks(
        &mut self,
        pool: &mut BlockPool,
        id: &str,
        new_computed: &[usize],
        num_local_computed_tokens: usize,
    ) -> Result<(), KvError> {
        if self.kind == GroupKind::CircularBuffer {
            return Ok(());
        }
        assert!(
            self.blocks_mut(id).is_empty(),
            "prefix-hit blocks for a request that holds blocks"
        );
        let skipped_tokens = self.get_num_skipped_tokens(num_local_computed_tokens);
        let num_skipped_blocks = floor_div(skipped_tokens, self.block_size);
        let computed: &[usize] = if num_skipped_blocks > 0 {
            new_computed
                .get(num_skipped_blocks as usize..)
                .unwrap_or(&[])
        } else {
            new_computed
        };
        if self.enable_caching {
            pool.touch(computed);
        } else {
            assert!(
                computed.is_empty(),
                "prefix-hit blocks with prefix caching off"
            );
        }
        let nulls = num_skipped_blocks.max(0) as usize;
        let blocks = self.blocks_mut(id);
        blocks.extend(std::iter::repeat(NULL_BLOCK_ID).take(nulls));
        blocks.extend_from_slice(computed);
        let len = blocks.len();
        self.num_cached_block.insert(id.to_owned(), len);
        if self.has_partial_local_hit(computed, num_local_computed_tokens) {
            return Err(unsupported_partial_hit(self.group_id));
        }
        Ok(())
    }

    /// New blocks for `num_tokens` tokens (`allocate_new_blocks`); Mamba
    /// `align` returns the null padding before its new state block too.
    pub(crate) fn allocate_new_blocks(
        &mut self,
        pool: &mut BlockPool,
        id: &str,
        num_tokens: usize,
        num_tokens_main_model: usize,
    ) -> Result<Vec<usize>, KvError> {
        match self.kind {
            GroupKind::CircularBuffer => {
                if !self.blocks_mut(id).is_empty() {
                    return Ok(Vec::new());
                }
                let new = pool.get_new_blocks(1)?;
                self.blocks_mut(id).extend_from_slice(&new);
                Ok(new)
            }
            GroupKind::Mamba { align: true, .. } => {
                self.mamba_align_allocate(pool, id, num_tokens_main_model)
            }
            GroupKind::Mamba { align: false, .. }
            | GroupKind::FullAttention
            | GroupKind::SlidingWindow { .. } => {
                let required = cdiv(num_tokens, self.block_size) + self.speculative_blocks();
                let have = self.blocks_mut(id).len();
                if required <= have {
                    return Ok(Vec::new());
                }
                let new = pool.get_new_blocks(required - have)?;
                self.blocks_mut(id).extend_from_slice(&new);
                if self.record_new_block_ids {
                    self.new_block_ids.extend_from_slice(&new);
                }
                Ok(new)
            }
        }
    }

    fn mamba_align_allocate(
        &mut self,
        pool: &mut BlockPool,
        id: &str,
        num_tokens: usize,
    ) -> Result<Vec<usize>, KvError> {
        let speculative = self.speculative_blocks();
        let required = cdiv(num_tokens, self.block_size) + speculative;
        let prev_len = self.blocks_mut(id).len();
        let align = self
            .align
            .as_mut()
            .expect("align state of a Mamba align group");
        if required <= prev_len {
            align.allocated_block_reqs.insert(id.to_owned());
            return Ok(Vec::new());
        }
        let allocated = align.allocated_block_reqs.contains(id);
        if allocated {
            assert!(
                prev_len > speculative,
                "an allocated Mamba request without a state block"
            );
            // The state lies before the speculative blocks.
            align
                .last_state_block_idx
                .insert(id.to_owned(), prev_len - 1 - speculative);
        } else if prev_len > 0 {
            // The last block of a prefix hit holds its state.
            align
                .last_state_block_idx
                .insert(id.to_owned(), prev_len - 1);
        }
        align.allocated_block_reqs.insert(id.to_owned());
        let num_skipped_blocks = required - speculative - 1;
        let blocks = self.req_to_blocks.entry(id.to_owned()).or_default();
        if prev_len < num_skipped_blocks {
            blocks.resize(num_skipped_blocks, NULL_BLOCK_ID);
        }
        if allocated {
            // The speculative blocks this step leaves behind move to the
            // end (`_relocate_speculative_block`).
            for i in (prev_len - speculative)..prev_len.min(num_skipped_blocks) {
                let block = pool.block(blocks[i]);
                assert!(
                    blocks[i] != NULL_BLOCK_ID && block.ref_cnt == 1 && block.block_hash.is_none(),
                    "a speculative state block must be the request's own and unhashed"
                );
                blocks.push(blocks[i]);
                blocks[i] = NULL_BLOCK_ID;
            }
        }
        let num_new = required.saturating_sub(blocks.len());
        assert!(
            num_new <= if allocated { 1 } else { 1 + speculative },
            "{num_new} new state blocks in one step"
        );
        let new = pool.get_new_blocks(num_new)?;
        let mut returned = blocks[prev_len..].to_vec();
        blocks.extend_from_slice(&new);
        returned.extend_from_slice(&new);
        Ok(returned)
    }

    pub(crate) fn take_new_block_ids(&mut self) -> Vec<usize> {
        std::mem::take(&mut self.new_block_ids)
    }

    /// Caches the request's newly full blocks (`cache_blocks`).
    pub(crate) fn cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        req: &Request,
        num_tokens: usize,
        replay_boundaries: &[usize],
    ) {
        match self.kind {
            GroupKind::CircularBuffer => {}
            GroupKind::FullAttention | GroupKind::SlidingWindow { .. } => {
                self.base_cache_blocks(pool, req, num_tokens, replay_boundaries)
            }
            GroupKind::Mamba { .. } => {
                self.mamba_cache_blocks(pool, req, num_tokens, replay_boundaries)
            }
        }
    }

    fn base_cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        req: &Request,
        num_tokens: usize,
        replay_boundaries: &[usize],
    ) {
        if !self.prefix_cacheable {
            return;
        }
        let id = req.request_id.as_str();
        let num_cached = self.num_cached_block.get(id).copied().unwrap_or(0);
        let num_hashed_tokens = req.block_hashes().len() * pool.hash_block_size();
        let num_full = num_tokens.min(num_hashed_tokens) / self.block_size;
        if num_cached >= num_full {
            return;
        }
        let mut reachable = replay_boundaries.to_vec();
        if req.shared_prefix_boundary != 0 {
            reachable.push(req.shared_prefix_boundary);
        }
        let mask = self.reachable_block_mask(num_cached, num_full, &reachable);
        let mask = self.refine_block_mask(id, num_cached, num_full, mask);
        let blocks = self.blocks_mut(id).clone();
        pool.cache_full_blocks(
            req.block_hashes(),
            &blocks,
            num_cached,
            num_full,
            self.block_size,
            self.group_id,
            mask.as_deref(),
        );
        self.num_cached_block.insert(id.to_owned(), num_full);
    }

    /// Which of the blocks `start..end` may be cached: all for full
    /// attention; with retention interval 0 for a sliding window those it
    /// reads at a reachable boundary, for Mamba the one that ends there.
    fn reachable_block_mask(
        &self,
        start: usize,
        end: usize,
        reachable: &[usize],
    ) -> Option<Vec<bool>> {
        let alignment = self.cache_hit_alignment_tokens;
        let tail = match self.kind {
            GroupKind::Mamba { .. } => 1,
            // Without block-granular alignment every block is reachable.
            GroupKind::SlidingWindow { .. } if alignment % self.block_size != 0 => return None,
            GroupKind::SlidingWindow { window, .. } => window_blocks(window, self.block_size),
            GroupKind::FullAttention | GroupKind::CircularBuffer => return None,
        };
        let mut mask = vec![false; end - start];
        for &boundary in reachable {
            let last = boundary / alignment * alignment / self.block_size;
            for block in last.saturating_sub(tail).max(start)..last.min(end) {
                mask[block - start] = true;
            }
        }
        Some(mask)
    }

    fn refine_block_mask(
        &self,
        id: &str,
        start: usize,
        end: usize,
        mask: Option<Vec<bool>>,
    ) -> Option<Vec<bool>> {
        let Some(states) = self
            .align
            .as_ref()
            .and_then(|a| a.mid_block_states.get(id))
            .filter(|s| !s.is_empty())
        else {
            return mask;
        };
        let mut mask = mask.unwrap_or_else(|| vec![true; end - start]);
        for &block in states.keys() {
            if start <= block && block < end {
                mask[block - start] = false;
            }
        }
        Some(mask)
    }

    fn mamba_cache_blocks(
        &mut self,
        pool: &mut BlockPool,
        req: &Request,
        num_tokens: usize,
        replay_boundaries: &[usize],
    ) {
        let id = req.request_id.as_str();
        if let Some(align) = self.align.as_mut() {
            if let Some((start, end)) = align.req_chunk_ranges.remove(id) {
                self.record_mid_block_states(req, start, end);
            }
        }
        let before = self.num_cached_block.get(id).copied().unwrap_or(0);
        self.base_cache_blocks(pool, req, num_tokens, replay_boundaries);
        let after = self.num_cached_block.get(id).copied().unwrap_or(0);
        if self.align.is_some() {
            if let Some(key) = self.cache_partial_tail_block(pool, req, num_tokens) {
                self.cached_blocks_this_step.insert(key);
            }
        }
        if after > before {
            let blocks = self.blocks_mut(id).clone();
            for &b in &blocks[before..after] {
                if pool.is_null(b) {
                    continue;
                }
                let block = pool.block(b);
                if let Some(key) = block.block_hash {
                    self.cached_blocks_this_step.insert(key);
                    if let Some(align) = self.align.as_mut() {
                        let tokens = block
                            .block_hash_num_tokens
                            .expect("a cached block without its token count");
                        align.pending_boundary_offloads.push((
                            id.to_owned(),
                            self.group_id,
                            b,
                            tokens,
                        ));
                    }
                }
            }
        }
    }

    /// The state at the prompt's last hash boundary, when a step ends there
    /// (`_cache_partial_tail_block` without checkpoint blocks).
    fn cache_partial_tail_block(
        &mut self,
        pool: &mut BlockPool,
        req: &Request,
        num_tokens: usize,
    ) -> Option<HashKey> {
        let hash_block_size = pool.hash_block_size();
        if num_tokens == 0 || num_tokens % hash_block_size != 0 {
            return None;
        }
        // `get_mamba_prefill_checkpoint_position` without eagle or lookahead.
        let latest_prompt_boundary = (req.num_prompt_tokens() as i64 - 1).max(0) as usize
            / hash_block_size
            * hash_block_size;
        if num_tokens != latest_prompt_boundary {
            return None;
        }
        let block_idx = cdiv(num_tokens, self.block_size) - 1;
        let source = *self.blocks_mut(&req.request_id).get(block_idx)?;
        if pool.is_null(source) || pool.block(source).block_hash_num_tokens == Some(num_tokens) {
            return None;
        }
        let key = pool.cache_partial_block(
            req.block_hashes(),
            source,
            num_tokens,
            self.group_id,
            self.block_size,
            false,
        );
        assert!(
            key.is_none() || num_tokens % self.block_size == 0,
            "a partial state block needs partial-hit support"
        );
        key
    }

    fn record_mid_block_states(&mut self, req: &Request, query_start: usize, query_end: usize) {
        let prefill_end = req
            .num_prompt_tokens()
            .max(req.num_tokens().saturating_sub(1));
        let block_size = self.block_size;
        let Some(align) = self.align.as_mut() else {
            return;
        };
        if query_start + 1 >= prefill_end {
            return;
        }
        let states = align
            .mid_block_states
            .entry(req.request_id.clone())
            .or_default();
        let start_idx = query_start / block_size;
        if query_start % block_size != 0
            && (start_idx as i64) < cdiv(query_end, block_size) as i64 - 1
        {
            states.insert(start_idx, query_start);
        }
    }

    /// The request's blocks, leading null blocks dropped, after forgetting
    /// the request (`pop_blocks_for_free`).
    pub(crate) fn pop_blocks_for_free(&mut self, id: &str) -> Vec<usize> {
        if let Some(align) = self.align.as_mut() {
            align.allocated_block_reqs.remove(id);
            align.last_state_block_idx.remove(id);
            align.num_retired_blocks.remove(id);
            align.req_chunk_ranges.remove(id);
            align.mid_block_states.remove(id);
            align.pending_boundary_offloads.retain(|(r, ..)| r != id);
        }
        let blocks = self.req_to_blocks.remove(id).unwrap_or_default();
        self.num_cached_block.remove(id);
        let head = blocks.iter().take_while(|&&b| b == NULL_BLOCK_ID).count();
        blocks[head..].to_vec()
    }

    /// Frees the request's blocks, last first, so that the tail of a cached
    /// prefix is evicted first.
    pub(crate) fn free(&mut self, pool: &mut BlockPool, id: &str) {
        let blocks = self.pop_blocks_for_free(id);
        pool.free_blocks(blocks.into_iter().rev());
    }

    /// Frees blocks no later step reads (`remove_skipped_blocks`): for
    /// Mamba every state before the last computed one, and the previous
    /// state block once the step that read it has finished.
    pub(crate) fn remove_skipped_blocks(
        &mut self,
        pool: &mut BlockPool,
        id: &str,
        processed: usize,
    ) {
        if self.kind == GroupKind::CircularBuffer {
            return;
        }
        let skipped_tokens = self.get_num_skipped_tokens(processed);
        if skipped_tokens > 0 {
            let len = self.blocks_mut(id).len();
            let num_skipped_blocks = ((skipped_tokens as usize) / self.block_size).min(len);
            self.remove_blocks_in_range(pool, id, 0, num_skipped_blocks);
        }
        let block_size = self.block_size;
        let Some(align) = self.align.as_ref() else {
            return;
        };
        if let Some(&last) = align.last_state_block_idx.get(id) {
            if (last as i64) < cdiv(processed, block_size) as i64 - 1 {
                let blocks = self.blocks_mut(id);
                let block = blocks[last];
                if block != NULL_BLOCK_ID {
                    blocks[last] = NULL_BLOCK_ID;
                    pool.free_blocks([block]);
                }
            }
        }
    }

    fn remove_blocks_in_range(
        &mut self,
        pool: &mut BlockPool,
        id: &str,
        first: usize,
        last: usize,
    ) {
        if let Some(align) = self.align.as_mut() {
            let first = first.max(align.num_retired_blocks.get(id).copied().unwrap_or(0));
            let Some(blocks) = self.req_to_blocks.get_mut(id) else {
                return;
            };
            let last = last.min(blocks.len());
            if first >= last {
                return;
            }
            let mut freed = Vec::new();
            for i in (first..last).rev() {
                if blocks[i] == NULL_BLOCK_ID {
                    continue;
                }
                freed.push(blocks[i]);
                blocks[i] = NULL_BLOCK_ID;
            }
            if !freed.is_empty() {
                pool.free_blocks(freed);
            }
            align.num_retired_blocks.insert(id.to_owned(), last);
            return;
        }
        let Some(blocks) = self.req_to_blocks.get_mut(id) else {
            return;
        };
        if first >= last {
            return;
        }
        let last = last.min(blocks.len());
        let mut freed = Vec::new();
        for i in (first..last).rev() {
            if blocks[i] == NULL_BLOCK_ID {
                break;
            }
            freed.push(blocks[i]);
            blocks[i] = NULL_BLOCK_ID;
        }
        if !freed.is_empty() {
            pool.free_blocks(freed);
        }
    }

    pub(crate) fn take_pending_boundary_offloads(&mut self) -> Vec<(String, usize, usize, usize)> {
        self.align
            .as_mut()
            .map(|a| std::mem::take(&mut a.pending_boundary_offloads))
            .unwrap_or_default()
    }

    pub(crate) fn new_step_starts(&mut self) {
        self.cached_blocks_this_step.clear();
    }
}

/// The cached blocks in a row a sliding window needs for a hit
/// (`_contiguous_blocks_for_hit`): what it reads for the next token.
fn window_blocks(window: usize, block_size: usize) -> usize {
    cdiv(window - 1, block_size)
}

/// The longest cached prefix of a set of groups with one spec
/// (`find_longest_cache_hit`), aligned to `alignment` tokens; the group's
/// block size is the hash block size.
pub(crate) fn find_longest_cache_hit(
    kind: GroupKind,
    pool: &BlockPool,
    hashes: &[BlockHash],
    max_length: usize,
    group_ids: &[usize],
    block_size: usize,
    alignment: usize,
) -> (Vec<Vec<usize>>, usize) {
    let mut computed: Vec<Vec<usize>> = vec![Vec::new(); group_ids.len()];
    match kind {
        GroupKind::FullAttention => {
            for hash in hashes.iter().take(max_length / block_size) {
                let Some(cached) = pool.get_cached_block(hash, group_ids) else {
                    break;
                };
                for (blocks, b) in computed.iter_mut().zip(cached) {
                    blocks.push(b);
                }
            }
            let mut hit = computed[0].len() * block_size;
            hit -= hit % alignment;
            let num_blocks = cdiv(hit, block_size);
            for blocks in &mut computed {
                blocks.truncate(num_blocks);
            }
            (computed, hit)
        }
        GroupKind::Mamba { .. } => {
            for i in (0..max_length / block_size).rev() {
                let Some(cached) = pool.get_cached_block(&hashes[i], group_ids) else {
                    continue;
                };
                if block_size != alignment && (i + 1) * block_size % alignment != 0 {
                    continue;
                }
                for (blocks, b) in computed.iter_mut().zip(cached) {
                    blocks.extend(std::iter::repeat(NULL_BLOCK_ID).take(i));
                    blocks.push(b);
                }
                return (computed, (i + 1) * block_size);
            }
            (computed, 0)
        }
        GroupKind::SlidingWindow { window, .. } => {
            let aligned = |blocks: usize| blocks * block_size % alignment == 0;
            let needed = window_blocks(window, block_size);
            let max_blocks = max_length / block_size;
            for blocks in &mut computed {
                blocks.resize(max_blocks, NULL_BLOCK_ID);
            }
            // The blocks of a hit in a row, from the right.
            let mut run = 0;
            let mut len = None;
            for i in (0..max_blocks).rev() {
                let Some(cached) = pool.get_cached_block(&hashes[i], group_ids) else {
                    run = 0;
                    continue;
                };
                if run == 0 && !aligned(i + 1) {
                    continue;
                }
                for (blocks, b) in computed.iter_mut().zip(cached) {
                    blocks[i] = b;
                }
                run += 1;
                if run >= needed {
                    len = Some(i + run);
                    break;
                }
            }
            // The first blocks are a hit though the window reaches back
            // further.
            let len = len.unwrap_or_else(|| (0..=run).rev().find(|&n| aligned(n)).unwrap_or(0));
            for blocks in &mut computed {
                blocks.truncate(len);
            }
            (computed, len * block_size)
        }
        GroupKind::CircularBuffer => (computed, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::BlockHasher;
    use crate::StopParams;

    const BLOCK: usize = 4;

    fn request(num_blocks: usize) -> Request {
        Request::new(
            "r",
            (0..(num_blocks * BLOCK) as u32).collect(),
            StopParams::max_tokens(1),
            None,
            None,
            Some(BlockHasher::new(BLOCK)),
        )
    }

    /// The hit of a window of `window` tokens on six blocks of which
    /// `cached` are cached; block `i` has the id `i + 1`.
    fn window_hit(window: usize, cached: &[usize], alignment: usize) -> (Vec<usize>, usize) {
        let mut pool = BlockPool::new(16, true, BLOCK, 0);
        let req = request(6);
        let blocks = pool.get_new_blocks(6).unwrap();
        assert_eq!(blocks, [1, 2, 3, 4, 5, 6]);
        let mask: Vec<bool> = (0..6).map(|i| cached.contains(&i)).collect();
        pool.cache_full_blocks(req.block_hashes(), &blocks, 0, 6, BLOCK, 0, Some(&mask));
        let kind = GroupKind::SlidingWindow {
            window,
            max_admission_blocks: 4,
        };
        let max_length = 6 * BLOCK;
        let hashes = req.block_hashes();
        let (mut hit, len) =
            find_longest_cache_hit(kind, &pool, hashes, max_length, &[0], BLOCK, alignment);
        (hit.remove(0), len)
    }

    #[test]
    fn a_window_hits_at_the_last_blocks_it_reads() {
        // One block holds what a window of five tokens reads.
        assert_eq!(window_hit(5, &[1, 3], BLOCK), (vec![0, 0, 0, 4], 16));
        assert_eq!(window_hit(5, &[], BLOCK), (vec![], 0));
        // Nine tokens need two blocks in a row.
        assert_eq!(window_hit(9, &[1, 2, 4], BLOCK), (vec![0, 2, 3], 12));
        // The first blocks are a hit without the full window.
        assert_eq!(window_hit(9, &[0, 2, 4], BLOCK), (vec![1], 4));
        assert_eq!(window_hit(9, &[2, 4], BLOCK), (vec![], 0));
        // A hit ends at the alignment.
        assert_eq!(window_hit(5, &[1, 4], 2 * BLOCK), (vec![0, 2], 8));
        assert_eq!(window_hit(9, &[0], 2 * BLOCK), (vec![], 0));
    }

    #[test]
    fn a_window_keeps_the_blocks_it_still_reads() {
        let kind = GroupKind::SlidingWindow {
            window: 5,
            max_admission_blocks: 4,
        };
        let group = SingleTypeManager::new(0, kind, BLOCK, true, true, true, BLOCK);
        // The token after 7 reads 3 to 6, after 8 it reads 4 to 7.
        let skipped: Vec<i64> = [0, 4, 7, 8, 9]
            .into_iter()
            .map(|n| group.get_num_skipped_tokens(n))
            .collect();
        assert_eq!(skipped, [0, 0, 3, 4, 5]);
    }

    #[test]
    fn speculative_blocks_follow_the_state() {
        let mut pool = BlockPool::new(32, true, BLOCK, 0);
        let kind = GroupKind::Mamba {
            align: true,
            speculative_blocks: 3,
        };
        let mut group = SingleTypeManager::new(0, kind, BLOCK, true, true, true, BLOCK);
        let mut grow = |group: &mut SingleTypeManager, blocks: usize| {
            group
                .allocate_new_blocks(&mut pool, "r", blocks * BLOCK, blocks * BLOCK)
                .unwrap()
        };
        assert_eq!(grow(&mut group, 1), [1, 2, 3, 4]);
        // One block on: the state moves into the first speculative block.
        assert_eq!(grow(&mut group, 2), [5]);
        assert_eq!(group.get_blocks("r"), [1, 2, 3, 4, 5]);
        // Two on: the one before the new state moves to the end.
        assert_eq!(grow(&mut group, 4), [3, 6]);
        assert_eq!(group.get_blocks("r"), [1, 2, 0, 4, 5, 3, 6]);
        // Past all of them: null blocks, then the three and a new one.
        assert_eq!(grow(&mut group, 9), [0, 5, 3, 6, 7]);
        assert_eq!(group.get_blocks("r"), [1, 2, 0, 4, 0, 0, 0, 0, 5, 3, 6, 7]);
    }
}
