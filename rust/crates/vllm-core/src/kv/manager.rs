// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The scheduler's interface to the KV cache (`KVCacheManager` of
//! `kv_cache_manager.py`).

use std::collections::BTreeMap;

use super::config::{GroupKind, KvCacheConfig, ManagerConfig, NewBlockIds};
use super::coordinator::Coordinator;
use super::hash::BlockHasher;
use super::single_type::SingleTypeManager;
use super::KvError;
use crate::request::{Request, RequestStatus};

/// Block ids per KV-cache group, in group order (`KVCacheBlocks`). A set
/// with no block in any group is the reference's empty sentinel.
pub type KvBlocks = Vec<Vec<usize>>;

/// A prefix-cache hit (`get_computed_blocks`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ComputedBlocks {
    pub blocks: KvBlocks,
    /// Prompt tokens the hit covers.
    pub num_computed_tokens: usize,
    /// When a group's hit reaches beyond the common one: where it ends, so
    /// that the shorter groups cache their state there; 0 otherwise.
    pub shared_prefix_boundary: usize,
}

/// The optional arguments of [`KvCacheManager::allocate_slots`]. KV
/// connectors (external tokens), encoders and the zeroing exceptions they
/// bring are not carried.
#[derive(Clone, Copy, Debug)]
pub struct AllocateArgs<'a> {
    pub num_new_computed_tokens: usize,
    /// The hit from `get_computed_blocks`; `None` (or no blocks) when none.
    pub new_computed_blocks: Option<&'a [Vec<usize>]>,
    pub num_lookahead_tokens: usize,
    /// Leave caching the new full blocks to the caller.
    pub delay_cache_blocks: bool,
    /// Admit the request only if its whole sequence fits.
    pub full_sequence_must_fit: bool,
    /// Free blocks the request must leave untouched.
    pub reserved_blocks: usize,
    /// Whether other requests are scheduled in this step (the watermark
    /// applies to waiting requests only then).
    pub has_scheduled_reqs: bool,
}

impl Default for AllocateArgs<'_> {
    fn default() -> Self {
        Self {
            num_new_computed_tokens: 0,
            new_computed_blocks: None,
            num_lookahead_tokens: 0,
            delay_cache_blocks: false,
            full_sequence_must_fit: false,
            reserved_blocks: 0,
            has_scheduled_reqs: true,
        }
    }
}

/// A request's state in one group manager, for tests and diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestSnapshot {
    pub blocks: Vec<usize>,
    pub num_cached_blocks: Option<usize>,
    /// Mamba `align`: the previous state block, the blocks retired so far
    /// and whether the request got its blocks.
    pub last_state_block_idx: Option<usize>,
    pub num_retired_blocks: Option<usize>,
    pub allocated: Option<bool>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupSnapshot {
    pub requests: BTreeMap<String, RequestSnapshot>,
    /// Mamba: hashes cached in the current step.
    pub cached_this_step: Option<usize>,
}

/// The pool and the managers' bookkeeping, for tests and diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManagerSnapshot {
    /// The shared pool, or each group's.
    pub pools: Vec<PoolSnapshot>,
    pub groups: Vec<GroupSnapshot>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PoolSnapshot {
    /// The free queue from head to tail.
    pub free_order: Vec<usize>,
    /// Referenced or cached blocks: id, references, tokens of the hash.
    pub blocks: Vec<(usize, u32, Option<usize>)>,
}

/// One request's boundary states cached in this step:
/// `(group, block, tokens)`.
pub type BoundaryOffloads = Vec<(String, Vec<(usize, usize, usize)>)>;

#[derive(Debug)]
pub struct KvCacheManager {
    coordinator: Coordinator,
    config: KvCacheConfig,
    max_model_len: usize,
    enable_caching: bool,
    hash_block_size: usize,
    watermark_blocks: usize,
}

impl KvCacheManager {
    pub fn new(config: KvCacheConfig, settings: &ManagerConfig) -> Result<Self, KvError> {
        if settings.watermark.is_nan() || settings.watermark < 0.0 {
            return Err(KvError::Invalid(
                "the watermark must be non-negative".into(),
            ));
        }
        let coordinator = Coordinator::new(
            &config,
            settings.enable_caching,
            settings.scheduler_block_size,
            settings.hash_block_size,
        )?;
        let watermark_blocks = (settings.watermark * config.num_blocks as f64) as usize;
        Ok(Self {
            coordinator,
            config,
            max_model_len: settings.max_model_len,
            enable_caching: settings.enable_caching,
            hash_block_size: settings.hash_block_size,
            watermark_blocks,
        })
    }

    /// The block hasher requests need, if prefix caching is on.
    pub fn block_hasher(&self) -> Option<BlockHasher> {
        self.enable_caching
            .then(|| BlockHasher::new(self.hash_block_size))
    }

    pub fn config(&self) -> &KvCacheConfig {
        &self.config
    }

    pub fn num_kv_cache_groups(&self) -> usize {
        self.config.groups.len()
    }

    pub fn usage(&self) -> f64 {
        self.coordinator.usage()
    }

    pub fn get_num_free_blocks(&self) -> usize {
        self.coordinator.get_num_free_blocks()
    }

    pub fn prefix_cache_lookup_enabled(&self, req: &Request) -> bool {
        self.enable_caching && req.prefix_cache_hit_limit != Some(0)
    }

    pub fn get_num_cached_tokens(&self, req: &Request) -> usize {
        if !self.prefix_cache_lookup_enabled(req) {
            return 0;
        }
        self.coordinator
            .find_longest_cache_hit(req.block_hashes(), req.num_tokens().saturating_sub(1))
            .1
    }

    fn empty_blocks(&self) -> KvBlocks {
        vec![Vec::new(); self.num_kv_cache_groups()]
    }

    /// The request's prefix-cache hit, at most `max_cache_hit_length`
    /// tokens long.
    pub fn get_computed_blocks(
        &self,
        req: &Request,
        max_cache_hit_length: Option<usize>,
    ) -> ComputedBlocks {
        if !self.prefix_cache_lookup_enabled(req) {
            return ComputedBlocks {
                blocks: self.empty_blocks(),
                num_computed_tokens: 0,
                shared_prefix_boundary: 0,
            };
        }
        let max = req.get_max_cache_hit_length(max_cache_hit_length);
        let (blocks, hit, uncached) = self
            .coordinator
            .find_longest_cache_hit(req.block_hashes(), max);
        ComputedBlocks {
            blocks,
            num_computed_tokens: hit,
            shared_prefix_boundary: if uncached > 0 { hit + uncached } else { 0 },
        }
    }

    /// Slots for `num_new_tokens` more tokens of the request, taking over
    /// its prefix-cache hit first: the new blocks per group, or `None` if
    /// the pool cannot hold them now.
    pub fn allocate_slots(
        &mut self,
        req: &Request,
        num_new_tokens: usize,
        args: AllocateArgs<'_>,
    ) -> Result<Option<KvBlocks>, KvError> {
        if num_new_tokens == 0 && args.num_new_computed_tokens == 0 {
            return Err(KvError::Invalid(
                "num_new_tokens must be greater than 0 when there are no computed tokens to adopt"
                    .into(),
            ));
        }
        let empty = self.empty_blocks();
        let hit = args
            .new_computed_blocks
            .filter(|b| b.iter().any(|g| !g.is_empty()));
        if let Some(b) = hit {
            if b.len() != self.num_kv_cache_groups() {
                return Err(KvError::Invalid(format!(
                    "prefix-hit blocks for {} groups, the cache has {}",
                    b.len(),
                    self.num_kv_cache_groups()
                )));
            }
        }
        let new_computed: &[Vec<usize>] = hit.unwrap_or(&empty);
        let id = req.request_id.as_str();
        let num_local_computed_tokens = req.num_computed_tokens + args.num_new_computed_tokens;
        let total_computed_tokens = num_local_computed_tokens.min(self.max_model_len);
        let watermark_blocks = if args.has_scheduled_reqs
            && matches!(
                req.status,
                RequestStatus::Waiting | RequestStatus::Preempted
            ) {
            self.watermark_blocks as i64
        } else {
            0
        };
        if args.full_sequence_must_fit {
            let full = req.num_tokens().min(self.max_model_len);
            let Some(needed) = self.coordinator.get_num_blocks_to_allocate(
                id,
                full,
                new_computed,
                total_computed_tokens,
                num_local_computed_tokens,
                full,
                true,
            )?
            else {
                return Ok(None);
            };
            if needed + watermark_blocks > self.coordinator.get_num_free_blocks() as i64 {
                return Ok(None);
            }
        }
        let num_tokens_main_model = total_computed_tokens + num_new_tokens;
        let num_tokens_need_slot =
            (num_tokens_main_model + args.num_lookahead_tokens).min(self.max_model_len);
        self.coordinator.remove_skipped_blocks(
            id,
            total_computed_tokens.saturating_sub(req.num_in_flight_tokens),
        );
        let Some(needed) = self.coordinator.get_num_blocks_to_allocate(
            id,
            num_tokens_need_slot,
            new_computed,
            num_local_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            false,
        )?
        else {
            return Ok(None);
        };
        let available = self.coordinator.get_num_free_blocks() as i64 - args.reserved_blocks as i64;
        if needed + watermark_blocks > available {
            return Ok(None);
        }
        if hit.is_some() {
            self.coordinator.allocate_new_computed_blocks(
                id,
                new_computed,
                num_local_computed_tokens,
            )?;
        }
        let new_blocks = self.coordinator.allocate_new_blocks(
            id,
            num_tokens_need_slot,
            num_tokens_main_model,
        )?;
        if !args.delay_cache_blocks {
            let n = (total_computed_tokens + num_new_tokens).min(req.num_tokens());
            self.coordinator.cache_blocks(req, n);
        }
        Ok(Some(new_blocks))
    }

    /// Frees the request's blocks, last first.
    pub fn free(&mut self, request_id: &str) {
        self.coordinator.free(request_id);
    }

    pub fn remove_skipped_blocks(&mut self, request_id: &str, processed_computed_tokens: usize) {
        self.coordinator
            .remove_skipped_blocks(request_id, processed_computed_tokens);
    }

    pub fn get_blocks(&self, request_id: &str) -> KvBlocks {
        self.coordinator.get_blocks(request_id)
    }

    /// The tokens the request's own blocks cache: per cacheable group the
    /// last cached block's tokens, the least over the groups.
    pub fn estimate_cached_tokens(&self, request_id: &str) -> usize {
        let mut cached: Option<usize> = None;
        for (g, (group, blocks)) in self
            .config
            .groups
            .iter()
            .zip(self.get_blocks(request_id))
            .enumerate()
        {
            if !group.prefix_cacheable {
                continue;
            }
            let pool = self.coordinator.pool(g);
            let group_cached = blocks
                .iter()
                .rev()
                .find_map(|&b| pool.block(b).block_hash_num_tokens.filter(|&n| n > 0))
                .unwrap_or(0);
            cached = Some(cached.map_or(group_cached, |c| c.min(group_cached)));
        }
        cached.unwrap_or(0)
    }

    /// Caches the request's full blocks up to `num_computed_tokens`.
    pub fn cache_blocks(&mut self, req: &Request, num_computed_tokens: usize) {
        if self.enable_caching {
            self.coordinator.cache_blocks(req, num_computed_tokens);
        }
    }

    /// Attention blocks handed out since the last call, to be zeroed.
    pub fn take_new_block_ids(&mut self) -> NewBlockIds {
        let per_group = self.coordinator.has_group_pools();
        let taken = self
            .coordinator
            .managers
            .iter_mut()
            .map(SingleTypeManager::take_new_block_ids);
        if per_group {
            NewBlockIds::PerGroup(
                taken
                    .enumerate()
                    .filter(|(_, ids)| !ids.is_empty())
                    .collect(),
            )
        } else {
            NewBlockIds::Shared(taken.flatten().collect())
        }
    }

    /// Boundary states cached since the last call, per request in order
    /// of first appearance.
    pub fn take_boundary_state_offloads(&mut self) -> BoundaryOffloads {
        let mut out: BoundaryOffloads = Vec::new();
        for m in &mut self.coordinator.managers {
            for (rid, group, block, tokens) in m.take_pending_boundary_offloads() {
                match out.iter_mut().find(|(r, _)| *r == rid) {
                    Some((_, list)) => list.push((group, block, tokens)),
                    None => out.push((rid, vec![(group, block, tokens)])),
                }
            }
        }
        out
    }

    pub fn new_step_starts(&mut self) {
        self.coordinator.new_step_starts();
    }

    pub fn snapshot(&self) -> ManagerSnapshot {
        let pools = self
            .coordinator
            .pools()
            .iter()
            .map(|pool| PoolSnapshot {
                free_order: pool.free_order(),
                blocks: pool
                    .blocks()
                    .iter()
                    .filter(|b| !b.is_null && (b.ref_cnt > 0 || b.block_hash.is_some()))
                    .map(|b| (b.block_id, b.ref_cnt, b.block_hash_num_tokens))
                    .collect(),
            })
            .collect();
        let groups = self
            .coordinator
            .managers
            .iter()
            .map(|m| {
                let requests = m
                    .req_to_blocks
                    .iter()
                    .map(|(rid, blocks)| {
                        let align = m.align.as_ref();
                        let snap = RequestSnapshot {
                            blocks: blocks.clone(),
                            num_cached_blocks: m.num_cached_block.get(rid).copied(),
                            last_state_block_idx: align
                                .and_then(|a| a.last_state_block_idx.get(rid).copied()),
                            num_retired_blocks: align
                                .and_then(|a| a.num_retired_blocks.get(rid).copied()),
                            allocated: align.map(|a| a.allocated_block_reqs.contains(rid)),
                        };
                        (rid.clone(), snap)
                    })
                    .collect();
                GroupSnapshot {
                    requests,
                    cached_this_step: matches!(m.kind, GroupKind::Mamba { .. })
                        .then_some(m.cached_blocks_this_step.len()),
                }
            })
            .collect();
        ManagerSnapshot { pools, groups }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::block_pool::NULL_BLOCK_ID as NULL;
    use crate::kv::config::KvCacheGroup;
    use crate::request::StopParams;

    const MAMBA_ALIGN: GroupKind = GroupKind::Mamba {
        align: true,
        speculative_blocks: 0,
    };

    /// Full attention and one Mamba `align` group, blocks of 4 tokens.
    fn manager() -> KvCacheManager {
        let group = |kind, spec: &str| KvCacheGroup {
            kind,
            block_size: 4,
            prefix_cacheable: true,
            spec: spec.into(),
        };
        let config = KvCacheConfig {
            num_blocks: 32,
            num_blocks_per_group: None,
            groups: vec![
                group(MAMBA_ALIGN, "gdn"),
                group(GroupKind::FullAttention, "fa"),
            ],
            needs_kv_cache_zeroing: true,
            gpu_block_limit: 0,
        };
        let settings = ManagerConfig {
            max_model_len: 64,
            scheduler_block_size: 4,
            hash_block_size: 4,
            enable_caching: true,
            watermark: 0.0,
        };
        KvCacheManager::new(config, &settings).unwrap()
    }

    /// Schedules `n` tokens of `req`; the step has finished (nothing in
    /// flight) when the next one is scheduled.
    fn step(mgr: &mut KvCacheManager, req: &mut Request, n: usize) -> KvBlocks {
        mgr.new_step_starts();
        let blocks = mgr
            .allocate_slots(req, n, AllocateArgs::default())
            .unwrap()
            .expect("the pool holds the request");
        req.status = RequestStatus::Running;
        req.num_computed_tokens += n;
        blocks
    }

    /// The state block the request held for tokens 8..12, and the tokens its
    /// cached hash covers.
    fn junction_block(mgr: &KvCacheManager, req: &Request) -> (usize, Option<usize>) {
        let block = mgr.get_blocks(&req.request_id)[0][2];
        (
            block,
            mgr.coordinator.pool(0).block(block).block_hash_num_tokens,
        )
    }

    fn request(mgr: &KvCacheManager) -> Request {
        let mut req = Request::new(
            "r",
            (100..122).collect(),
            StopParams::max_tokens(8),
            None,
            None,
            mgr.block_hasher(),
        );
        // A shared prefix ends at 12: its state is worth caching.
        req.shared_prefix_boundary = 12;
        req
    }

    #[test]
    fn a_state_reached_at_the_junction_is_cached() {
        let mut mgr = manager();
        let mut req = request(&mgr);
        step(&mut mgr, &mut req, 12);
        // The first step ends at the junction and caches its state there.
        let (block, tokens) = junction_block(&mgr, &req);
        assert_eq!(tokens, Some(12));
        // The second gets the block of token 22, null blocks before it, and
        // keeps the junction's block (the state it reads) until it ends.
        let new = step(&mut mgr, &mut req, 10);
        assert_eq!(new[0].len(), 3);
        assert_eq!(new[0][..2], [NULL, NULL]);
        assert_eq!(junction_block(&mgr, &req), (block, Some(12)));
        let (block, tokens) = junction_block(&mgr, &req);
        assert_ne!(block, NULL);
        assert_eq!(tokens, Some(12));
    }

    #[test]
    fn a_state_left_mid_block_is_not_cached_at_the_junction() {
        // The first step ends at 9, inside the junction's block; the second
        // moves the state on to the block of token 22. The junction's block
        // keeps the state at 9 and must not be cached as the state at 12.
        let mut mgr = manager();
        let mut req = request(&mgr);
        step(&mut mgr, &mut req, 9);
        step(&mut mgr, &mut req, 13);
        let (block, tokens) = junction_block(&mgr, &req);
        assert_ne!(block, NULL);
        assert_eq!(tokens, None);
        let mamba = &mgr.get_blocks(&req.request_id)[0];
        assert_eq!(mamba[..2], [NULL, NULL]);
        assert_eq!(mamba[3..5], [NULL, NULL]);
        // Full attention caches every full block of the step.
        assert_eq!(mgr.estimate_cached_tokens(&req.request_id), 0);
        let fa = &mgr.get_blocks(&req.request_id)[1];
        let cached: Vec<_> = fa
            .iter()
            .map(|&b| mgr.coordinator.pool(0).block(b).block_hash_num_tokens)
            .collect();
        assert_eq!(
            cached,
            [Some(4), Some(8), Some(12), Some(16), Some(20), None]
        );
    }

    /// A pool per group, as the compact plan of NVFP4 KV has them: one state
    /// block of the whole length and main blocks of 4 tokens; `states` and
    /// `main` count the blocks besides the null blocks.
    fn group_pools(states: usize, main: usize) -> Result<KvCacheManager, KvError> {
        let config = KvCacheConfig {
            num_blocks: states + main + 1,
            num_blocks_per_group: Some(vec![1 + states, 1 + main]),
            groups: vec![
                KvCacheGroup {
                    kind: GroupKind::Mamba {
                        align: false,
                        speculative_blocks: 0,
                    },
                    block_size: 64,
                    prefix_cacheable: true,
                    spec: "gdn".into(),
                },
                KvCacheGroup {
                    kind: GroupKind::FullAttention,
                    block_size: 4,
                    prefix_cacheable: true,
                    spec: "fa".into(),
                },
            ],
            needs_kv_cache_zeroing: true,
            gpu_block_limit: 0,
        };
        let settings = ManagerConfig {
            max_model_len: 64,
            scheduler_block_size: 64,
            hash_block_size: 64,
            enable_caching: false,
            watermark: 0.0,
        };
        KvCacheManager::new(config, &settings)
    }

    fn plain_request(id: &str, tokens: u32) -> Request {
        let prompt = (100..100 + tokens).collect();
        Request::new(id, prompt, StopParams::max_tokens(8), None, None, None)
    }

    #[test]
    fn group_pools_number_and_report_their_own_blocks() {
        let mut mgr = group_pools(2, 8).unwrap();
        let mut req = plain_request("a", 10);
        assert_eq!(step(&mut mgr, &mut req, 10), [vec![1], vec![1, 2, 3]]);
        // Only attention blocks are zeroed.
        assert_eq!(
            mgr.take_new_block_ids(),
            NewBlockIds::PerGroup(vec![(1, vec![1, 2, 3])])
        );
        assert!(mgr.take_new_block_ids().is_empty());
        // The fuller pool counts: one of two states, three of eight blocks.
        assert_eq!(mgr.usage(), 0.5);
        assert_eq!(mgr.get_num_free_blocks(), 1 + 5);
        mgr.free("a");
        assert_eq!((mgr.usage(), mgr.get_num_free_blocks()), (0.0, 10));
    }

    #[test]
    fn each_group_pool_limits_a_request() {
        // One state, room for many main blocks: the second request waits.
        let mut mgr = group_pools(1, 8).unwrap();
        let mut first = plain_request("a", 10);
        step(&mut mgr, &mut first, 10);
        let second = plain_request("b", 4);
        let refused = mgr.allocate_slots(&second, 4, AllocateArgs::default());
        assert_eq!(refused.unwrap(), None);
        // Four main blocks: the running request gets no fifth, though the
        // pools together have three free.
        let mut mgr = group_pools(4, 4).unwrap();
        let mut req = plain_request("a", 16);
        step(&mut mgr, &mut req, 16);
        assert_eq!(mgr.get_num_free_blocks(), 3);
        req.append_output_token_ids(&[7]);
        let refused = mgr.allocate_slots(&req, 1, AllocateArgs::default());
        assert_eq!(refused.unwrap(), None);
    }

    /// With prefix caching: states pushed out by those of the answer would
    /// leave nothing for the next turn, so the answer caches none. The two
    /// state groups are alike, but each has its hits in its own pool.
    #[test]
    fn group_pools_keep_the_state_of_the_prompt() {
        let mut config = manager().config;
        config.groups.insert(1, config.groups[0].clone());
        config.num_blocks_per_group = Some(vec![1 + 3, 1 + 3, 1 + 12]);
        let settings = ManagerConfig {
            max_model_len: 64,
            scheduler_block_size: 4,
            hash_block_size: 4,
            enable_caching: true,
            watermark: 0.0,
        };
        let mut mgr = KvCacheManager::new(config, &settings).unwrap();
        let request = |id: &str, prompt: Vec<u32>| {
            let hasher = Some(BlockHasher::new(4));
            Request::new(id, prompt, StopParams::max_tokens(20), None, None, hasher)
        };
        let prompt: Vec<u32> = (100..109).collect();
        let mut req = request("a", prompt.clone());
        step(&mut mgr, &mut req, 8);
        step(&mut mgr, &mut req, 1);
        // Three blocks of answer.
        for token in 0..12 {
            req.append_output_token_ids(&[token]);
            step(&mut mgr, &mut req, 1);
        }
        mgr.free("a");
        // The same prompt goes on at its last state, and so does the next
        // turn: the main pool has the answer's blocks, the state pool only
        // the prompt's.
        let again = mgr.get_computed_blocks(&request("b", prompt.clone()), None);
        assert_eq!(again.num_computed_tokens, 8);
        let turn = prompt.into_iter().chain(0..12).chain([7]).collect();
        let next = mgr.get_computed_blocks(&request("c", turn), None);
        assert_eq!(next.num_computed_tokens, 8);
        assert_eq!(next.shared_prefix_boundary, 20);
    }

    #[test]
    fn a_count_per_group_is_needed() {
        let mut config = group_pools(2, 8).unwrap().config;
        config.num_blocks_per_group = Some(vec![3]);
        let settings = ManagerConfig {
            max_model_len: 64,
            scheduler_block_size: 64,
            hash_block_size: 64,
            enable_caching: false,
            watermark: 0.0,
        };
        assert!(matches!(
            KvCacheManager::new(config, &settings),
            Err(KvError::Invalid(_))
        ));
    }
}
