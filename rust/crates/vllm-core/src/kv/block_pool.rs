// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The block pool (`block_pool.py`, `FreeKVCacheBlockQueue` and
//! `KVCacheBlock` of `kv_cache_utils.py`).
//!
//! Block 0 is the null block, which never enters the free queue. New blocks
//! come from the queue's head. A freed block goes to the head if it holds
//! no cached hash (it is reused first) and to the tail if it does (least
//! recently freed cached blocks are evicted first); a cached block in the
//! queue keeps its hash until it is handed out again. Touching a cached
//! block of a prefix hit takes it out of the queue.

use std::collections::HashMap;

use super::hash::{BlockHash, HashKey};
use super::KvError;

/// The id of the null block: skipped positions of a request point to it.
pub const NULL_BLOCK_ID: usize = 0;

/// A block's metadata (`KVCacheBlock`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvBlock {
    pub block_id: usize,
    pub ref_cnt: u32,
    /// The hash the block is cached under, if any.
    pub block_hash: Option<HashKey>,
    /// Tokens the cached hash covers.
    pub block_hash_num_tokens: Option<usize>,
    pub is_null: bool,
}

/// No link: the block is not in the free queue.
const NONE: usize = usize::MAX;

/// The doubly linked free queue, by block id, with two sentinels after the
/// blocks (head at `n`, tail at `n + 1`).
#[derive(Debug)]
struct FreeQueue {
    prev: Vec<usize>,
    next: Vec<usize>,
    num_free: usize,
}

impl FreeQueue {
    fn new(n: usize) -> Self {
        let (head, tail) = (n, n + 1);
        // Blocks in id order between the head and the tail sentinel.
        let mut prev: Vec<usize> = (0..n)
            .map(|id| if id == 0 { head } else { id - 1 })
            .collect();
        let mut next: Vec<usize> = (0..n)
            .map(|id| if id + 1 == n { tail } else { id + 1 })
            .collect();
        prev.extend([NONE, if n == 0 { head } else { n - 1 }]);
        next.extend([if n == 0 { tail } else { 0 }, NONE]);
        Self {
            prev,
            next,
            num_free: n,
        }
    }

    fn head(&self) -> usize {
        self.prev.len() - 2
    }

    fn tail(&self) -> usize {
        self.prev.len() - 1
    }

    fn popleft_n(&mut self, n: usize) -> Vec<usize> {
        assert!(
            self.num_free >= n,
            "popping {n} of {} free blocks",
            self.num_free
        );
        let head = self.head();
        let mut out = Vec::with_capacity(n);
        let mut cur = self.next[head];
        for _ in 0..n {
            out.push(cur);
            let next = self.next[cur];
            self.prev[cur] = NONE;
            self.next[cur] = NONE;
            cur = next;
        }
        self.next[head] = cur;
        self.prev[cur] = head;
        self.num_free -= n;
        out
    }

    fn remove(&mut self, id: usize) {
        let (p, n) = (self.prev[id], self.next[id]);
        assert!(
            p != NONE && n != NONE,
            "removing block {id}, which is not free"
        );
        self.next[p] = n;
        self.prev[n] = p;
        self.prev[id] = NONE;
        self.next[id] = NONE;
        self.num_free -= 1;
    }

    /// Puts `ids` in order at the head (`prepend_n`).
    fn prepend_n(&mut self, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let head = self.head();
        let first = self.next[head];
        let mut prev = head;
        for &id in ids {
            self.prev[id] = prev;
            self.next[prev] = id;
            prev = id;
        }
        self.next[prev] = first;
        self.prev[first] = prev;
        self.num_free += ids.len();
    }

    /// Puts `ids` in order at the tail (`append_n`).
    fn append_n(&mut self, ids: &[usize]) {
        if ids.is_empty() {
            return;
        }
        let tail = self.tail();
        let mut last = self.prev[tail];
        for &id in ids {
            self.prev[id] = last;
            self.next[last] = id;
            last = id;
        }
        self.next[last] = tail;
        self.prev[tail] = last;
        self.num_free += ids.len();
    }

    fn order(&self) -> Vec<usize> {
        let mut out = Vec::with_capacity(self.num_free);
        let mut cur = self.next[self.head()];
        while cur != self.tail() {
            out.push(cur);
            cur = self.next[cur];
        }
        out
    }
}

/// Cached hash to block (`BlockHashToBlockMap`): a hash may be cached in
/// several blocks; lookups return the first inserted that is still cached.
#[derive(Debug, Default)]
struct HashToBlock {
    first: HashMap<HashKey, usize>,
    /// All blocks of a hash cached more than once, in insertion order.
    dups: HashMap<HashKey, Vec<usize>>,
}

impl HashToBlock {
    fn get_one(&self, key: &HashKey) -> Option<usize> {
        self.first.get(key).copied()
    }

    fn contains(&self, key: &HashKey, id: usize) -> bool {
        match self.dups.get(key) {
            Some(ids) => ids.contains(&id),
            None => self.first.get(key) == Some(&id),
        }
    }

    fn insert(&mut self, key: HashKey, id: usize) {
        let first = *self.first.entry(key).or_insert(id);
        if first != id {
            let ids = self.dups.entry(key).or_insert_with(|| vec![first]);
            if !ids.contains(&id) {
                ids.push(id);
            }
        }
    }

    fn pop(&mut self, key: &HashKey, id: usize) -> Option<usize> {
        match self.dups.get_mut(key) {
            None => {
                if self.first.get(key) != Some(&id) {
                    return None;
                }
                self.first.remove(key);
            }
            Some(ids) => {
                let pos = ids.iter().position(|&b| b == id)?;
                ids.remove(pos);
                self.first.insert(*key, ids[0]);
                if ids.len() == 1 {
                    self.dups.remove(key);
                }
            }
        }
        Some(id)
    }
}

#[derive(Debug)]
pub struct BlockPool {
    num_gpu_blocks: usize,
    enable_caching: bool,
    hash_block_size: usize,
    gpu_block_limit: usize,
    blocks: Vec<KvBlock>,
    free: FreeQueue,
    cached: HashToBlock,
    /// Further hashes a block is cached under besides `block_hash`
    /// (`cached_block_hashes_by_block`).
    extra_hashes: HashMap<usize, Vec<HashKey>>,
}

impl BlockPool {
    pub fn new(
        num_gpu_blocks: usize,
        enable_caching: bool,
        hash_block_size: usize,
        gpu_block_limit: usize,
    ) -> Self {
        assert!(num_gpu_blocks > 0, "the pool needs at least the null block");
        let blocks = (0..num_gpu_blocks)
            .map(|block_id| KvBlock {
                block_id,
                ref_cnt: 0,
                block_hash: None,
                block_hash_num_tokens: None,
                is_null: false,
            })
            .collect();
        let mut pool = Self {
            num_gpu_blocks,
            enable_caching,
            hash_block_size,
            gpu_block_limit,
            blocks,
            free: FreeQueue::new(num_gpu_blocks),
            cached: HashToBlock::default(),
            extra_hashes: HashMap::new(),
        };
        let null = pool.free.popleft_n(1)[0];
        debug_assert_eq!(null, NULL_BLOCK_ID);
        pool.blocks[null].is_null = true;
        pool
    }

    pub fn num_gpu_blocks(&self) -> usize {
        self.num_gpu_blocks
    }

    pub fn hash_block_size(&self) -> usize {
        self.hash_block_size
    }

    pub fn block(&self, id: usize) -> &KvBlock {
        &self.blocks[id]
    }

    pub fn blocks(&self) -> &[KvBlock] {
        &self.blocks
    }

    pub fn is_null(&self, id: usize) -> bool {
        self.blocks[id].is_null
    }

    pub fn get_num_free_blocks(&self) -> usize {
        self.free.num_free
    }

    /// The free queue from head to tail.
    pub fn free_order(&self) -> Vec<usize> {
        self.free.order()
    }

    pub fn get_usage(&self) -> f64 {
        let total = self.num_gpu_blocks - 1;
        if total == 0 {
            return 0.0;
        }
        1.0 - self.get_num_free_blocks() as f64 / total as f64
    }

    /// The cached blocks of `hash` for every group in `group_ids`, or `None`
    /// if one group misses.
    pub fn get_cached_block(&self, hash: &BlockHash, group_ids: &[usize]) -> Option<Vec<usize>> {
        group_ids
            .iter()
            .map(|&g| self.cached.get_one(&HashKey::new(*hash, g)))
            .collect()
    }

    /// Caches the full blocks `blocks[num_cached..num_full]` under the
    /// request's hashes, skipping null blocks and those `mask` excludes
    /// (`cache_full_blocks`; the group's block size is the hash block size).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn cache_full_blocks(
        &mut self,
        hashes: &[BlockHash],
        blocks: &[usize],
        num_cached: usize,
        num_full: usize,
        block_size: usize,
        group: usize,
        mask: Option<&[bool]>,
    ) {
        if num_cached >= num_full {
            return;
        }
        debug_assert_eq!(block_size, self.hash_block_size);
        if let Some(mask) = mask {
            assert_eq!(mask.len(), num_full - num_cached);
        }
        for i in 0..num_full - num_cached {
            let id = blocks[num_cached + i];
            if self.blocks[id].is_null || mask.is_some_and(|m| !m[i]) {
                continue;
            }
            let key = HashKey::new(hashes[num_cached + i], group);
            let num_hash_tokens = (num_cached + i + 1) * block_size;
            if self.blocks[id].block_hash.is_some() {
                let old = self.blocks[id].block_hash_num_tokens;
                assert!(
                    old.is_some_and(|n| n < num_hash_tokens),
                    "block {id} is already cached for {old:?} tokens"
                );
                self.remove_cached_block_hashes(id);
            }
            self.insert_block_hash(key, id, Some(num_hash_tokens));
        }
    }

    /// Caches `block` under the hash of the request's first `num_tokens`
    /// tokens (`cache_partial_block`); returns the key.
    pub(crate) fn cache_partial_block(
        &mut self,
        hashes: &[BlockHash],
        id: usize,
        num_tokens: usize,
        group: usize,
        block_size: usize,
        replace_existing_hashes: bool,
    ) -> Option<HashKey> {
        if self.blocks[id].is_null {
            return None;
        }
        assert_eq!(block_size % self.hash_block_size, 0);
        assert_eq!(num_tokens % self.hash_block_size, 0);
        let num_hash_blocks = num_tokens / self.hash_block_size;
        assert!(num_hash_blocks > 0 && num_hash_blocks <= hashes.len());
        let key = HashKey::new(hashes[num_hash_blocks - 1], group);
        let hashed_tokens = num_hash_blocks * self.hash_block_size;
        let block = &self.blocks[id];
        let already_cached = block.block_hash == Some(key) || self.cached.contains(&key, id);
        let outdated = !already_cached
            && block.block_hash.is_some()
            && block
                .block_hash_num_tokens
                .is_some_and(|n| n < hashed_tokens);
        if replace_existing_hashes || outdated {
            self.remove_cached_block_hashes(id);
        }
        self.insert_block_hash(key, id, Some(hashed_tokens));
        Some(key)
    }

    fn remove_cached_block_hashes(&mut self, id: usize) -> Vec<HashKey> {
        let Some(first) = self.blocks[id].block_hash else {
            return Vec::new();
        };
        let mut keys = vec![first];
        keys.extend(self.extra_hashes.remove(&id).unwrap_or_default());
        let removed = keys
            .into_iter()
            .filter(|key| self.cached.pop(key, id).is_some())
            .collect();
        let block = &mut self.blocks[id];
        block.block_hash = None;
        block.block_hash_num_tokens = None;
        removed
    }

    fn insert_block_hash(&mut self, key: HashKey, id: usize, num_tokens: Option<usize>) {
        let block = &mut self.blocks[id];
        match block.block_hash {
            None => {
                assert!(block.block_hash_num_tokens.is_none());
                block.block_hash = Some(key);
                block.block_hash_num_tokens = num_tokens;
            }
            Some(own) => {
                if own == key || self.cached.contains(&key, id) {
                    return;
                }
                let extra = self.extra_hashes.entry(id).or_default();
                if !extra.contains(&key) {
                    extra.push(key);
                }
            }
        }
        self.cached.insert(key, id);
    }

    /// `n` blocks from the free queue's head; a cached one loses its hash.
    pub(crate) fn get_new_blocks(&mut self, n: usize) -> Result<Vec<usize>, KvError> {
        if n > self.get_num_free_blocks() {
            return Err(KvError::NotEnoughFreeBlocks {
                requested: n,
                free: self.get_num_free_blocks(),
            });
        }
        let ids = self.free.popleft_n(n);
        for &id in &ids {
            if self.enable_caching && self.blocks[id].block_hash.is_some() {
                self.remove_cached_block_hashes(id);
            }
            let block = &mut self.blocks[id];
            assert_eq!(block.ref_cnt, 0, "free block {id} is referenced");
            block.ref_cnt = 1;
        }
        Ok(ids)
    }

    /// Takes a reference on the blocks of a prefix hit; a block without
    /// references leaves the free queue.
    pub(crate) fn touch(&mut self, ids: &[usize]) {
        for &id in ids {
            if self.blocks[id].is_null {
                continue;
            }
            if self.blocks[id].ref_cnt == 0 {
                self.free.remove(id);
            }
            self.blocks[id].ref_cnt += 1;
        }
    }

    /// Drops one reference on each block, in order; blocks without
    /// references go back to the free queue (`free_blocks`).
    pub(crate) fn free_blocks(&mut self, ordered: impl IntoIterator<Item = usize>) {
        let mut evict_first = Vec::new();
        let mut evict_last = Vec::new();
        for id in ordered {
            let block = &mut self.blocks[id];
            if block.is_null {
                continue;
            }
            assert!(block.ref_cnt > 0, "freeing block {id} without references");
            block.ref_cnt -= 1;
            if block.ref_cnt == 0 {
                if self.gpu_block_limit != 0 && id >= self.gpu_block_limit {
                    evict_last.push(id);
                } else if block.block_hash.is_none() || !self.enable_caching {
                    evict_first.push(id);
                } else {
                    evict_last.push(id);
                }
            }
        }
        self.free.prepend_n(&evict_first);
        self.free.append_n(&evict_last);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash(n: u8) -> BlockHash {
        [n; 32]
    }

    #[test]
    fn free_queue_hands_out_from_the_head_and_frees_by_hash() {
        let mut pool = BlockPool::new(8, true, 4, 0);
        assert_eq!(pool.free_order(), vec![1, 2, 3, 4, 5, 6, 7]);
        let a = pool.get_new_blocks(3).unwrap();
        assert_eq!(a, vec![1, 2, 3]);
        // Cache blocks 1 and 2, then free all three tail first: the cached
        // ones go to the tail in that order, the uncached one to the head.
        pool.cache_full_blocks(&[hash(1), hash(2)], &a, 0, 2, 4, 0, None);
        pool.free_blocks(a.iter().rev().copied());
        assert_eq!(pool.free_order(), vec![3, 4, 5, 6, 7, 2, 1]);
        assert_eq!(pool.get_cached_block(&hash(1), &[0]), Some(vec![1]));
        // A hit takes the cached block out of the queue.
        pool.touch(&[1]);
        assert_eq!(pool.free_order(), vec![3, 4, 5, 6, 7, 2]);
        // Handing out a cached block evicts its hash.
        let b = pool.get_new_blocks(6).unwrap();
        assert_eq!(b, vec![3, 4, 5, 6, 7, 2]);
        assert_eq!(pool.get_cached_block(&hash(2), &[0]), None);
        assert_eq!(
            pool.get_new_blocks(1),
            Err(KvError::NotEnoughFreeBlocks {
                requested: 1,
                free: 0
            })
        );
    }

    #[test]
    fn a_hash_cached_twice_falls_back_to_the_next_block() {
        let mut pool = BlockPool::new(4, true, 4, 0);
        let a = pool.get_new_blocks(2).unwrap();
        pool.cache_full_blocks(&[hash(9)], &a[..1], 0, 1, 4, 0, None);
        pool.cache_full_blocks(&[hash(9)], &a[1..], 0, 1, 4, 0, None);
        assert_eq!(pool.get_cached_block(&hash(9), &[0]), Some(vec![a[0]]));
        pool.free_blocks([a[0]]);
        let c = pool.get_new_blocks(2).unwrap();
        assert_eq!(c, vec![3, a[0]]);
        assert_eq!(pool.get_cached_block(&hash(9), &[0]), Some(vec![a[1]]));
    }
}
