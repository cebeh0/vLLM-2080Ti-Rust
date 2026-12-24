// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Block allocation of the reference's KV-cache manager without prefix
//! caching (`v1/core/block_pool.py`, `single_type_kv_cache_manager.py`,
//! `kv_cache_coordinator.py`): one pool of page ids shared by all KV-cache
//! groups, or with the compact QSA plan (`num_blocks_per_group`) one pool
//! per group; id 0 of a pool is its null block. A request takes the blocks
//! of each group in group order from the front of its pool's free queue
//! (`popleft_n`) as its tokens grow; when it finishes, each group's blocks
//! go back to the front of the queue in reverse order
//! (`free_blocks(reversed(blocks))`, `prepend_n`). The block ids decide
//! only where a request's state lives, but the port hands them out as the
//! reference does, so its tables match the tapes.

use std::collections::VecDeque;

use vllm_sys::{Error, Result};

/// How a KV-cache group grows with a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GroupKind {
    /// `blocks` blocks for the life of the request: the GDN and PLE states
    /// (block size `max_model_len`), one and one more per speculative
    /// token, and the QSA raw-key ring (a circular buffer), one.
    State { blocks: usize },
    /// `cdiv(tokens, block_size)` blocks: the QSA main and compressed KV,
    /// and the draft's KV, of which these pools keep also the blocks its
    /// window has passed. New blocks of such a group are zeroed before the
    /// step that first uses them (`needs_kv_cache_zeroing`).
    Paged { block_size: i64 },
}

impl GroupKind {
    /// The blocks a request of `tokens` tokens holds in the group.
    pub fn blocks_for(self, tokens: i64) -> usize {
        match self {
            Self::State { blocks } => blocks,
            Self::Paged { block_size } => usize::try_from((tokens + block_size - 1) / block_size)
                .expect("token counts are positive"),
        }
    }
}

/// The free-block queue of the pool.
#[derive(Debug)]
pub struct BlockPool {
    free: VecDeque<i32>,
    num_blocks: usize,
}

impl BlockPool {
    /// A pool of `num_blocks` pages; ids `1..num_blocks` start free, in
    /// order.
    pub fn new(num_blocks: usize) -> Result<Self> {
        let top =
            i32::try_from(num_blocks).map_err(|_| Error::new(format!("{num_blocks} blocks")))?;
        if top < 2 {
            return Err(Error::new(format!(
                "{num_blocks} blocks leave none besides the null block"
            )));
        }
        Ok(Self {
            free: (1..top).collect(),
            num_blocks,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    pub fn num_free(&self) -> usize {
        self.free.len()
    }

    /// `popleft_n`: the first `n` free blocks.
    fn take(&mut self, n: usize) -> Result<Vec<i32>> {
        if n > self.free.len() {
            return Err(Error::new(format!(
                "{n} blocks requested, {} free",
                self.free.len()
            )));
        }
        Ok(self.free.drain(..n).collect())
    }

    /// `prepend_n(reversed(blocks))`: the blocks go to the front of the
    /// queue, the last one first.
    fn give_back(&mut self, blocks: &[i32]) {
        for &b in blocks {
            self.free.push_front(b);
        }
    }
}

/// The pools of the KV-cache groups.
#[derive(Debug)]
pub struct BlockPools {
    pools: Vec<BlockPool>,
    /// The pool of each group.
    pool_of: Vec<usize>,
}

impl BlockPools {
    /// One pool of `num_blocks` shared by `num_groups` groups.
    pub fn shared(num_groups: usize, num_blocks: usize) -> Result<Self> {
        Ok(Self {
            pools: vec![BlockPool::new(num_blocks)?],
            pool_of: vec![0; num_groups],
        })
    }

    /// One pool per group with the given capacities.
    pub fn per_group(capacities: &[usize]) -> Result<Self> {
        Ok(Self {
            pools: capacities
                .iter()
                .map(|&n| BlockPool::new(n))
                .collect::<Result<_>>()?,
            pool_of: (0..capacities.len()).collect(),
        })
    }

    pub fn num_groups(&self) -> usize {
        self.pool_of.len()
    }

    /// The free blocks of group `g`'s pool.
    pub fn num_free(&self, g: usize) -> usize {
        self.pools[self.pool_of[g]].num_free()
    }

    /// The blocks of group `g`'s pool, the null block included.
    pub fn num_blocks(&self, g: usize) -> usize {
        self.pools[self.pool_of[g]].num_blocks()
    }

    /// Fails unless every id of `groups` (one list per group) names a
    /// block of its group's pool: ids from a plan address the KV buffer.
    pub fn check_ids(&self, groups: &[Vec<i32>]) -> Result<()> {
        if groups.len() != self.num_groups() {
            return Err(Error::new(format!(
                "blocks of {} groups for {}",
                groups.len(),
                self.num_groups()
            )));
        }
        for (g, ids) in groups.iter().enumerate() {
            let n = self.num_blocks(g);
            if let Some(bad) = ids.iter().find(|&&id| id < 0 || id as usize >= n) {
                return Err(Error::new(format!(
                    "block {bad} of group {g} is outside its pool of {n}"
                )));
            }
        }
        Ok(())
    }
}

/// A request's blocks in each KV-cache group.
#[derive(Debug)]
pub struct RequestBlocks {
    kinds: Vec<GroupKind>,
    groups: Vec<Vec<i32>>,
}

impl RequestBlocks {
    /// A request that holds no blocks yet.
    pub fn new(kinds: &[GroupKind]) -> Self {
        Self {
            kinds: kinds.to_vec(),
            groups: vec![Vec::new(); kinds.len()],
        }
    }

    /// The blocks of group `g`, in table order.
    pub fn group(&self, g: usize) -> &[i32] {
        &self.groups[g]
    }

    /// Allocates what the request needs to hold `tokens` tokens, group by
    /// group (`allocate_new_blocks`); returns per group its new blocks that
    /// must be zeroed before the step's forward (those of the paged groups,
    /// `take_new_block_ids`).
    pub fn grow(&mut self, pools: &mut BlockPools, tokens: i64) -> Result<Vec<Vec<i32>>> {
        if tokens <= 0 {
            return Err(Error::new(format!("a request of {tokens} tokens")));
        }
        if pools.num_groups() != self.groups.len() {
            return Err(Error::new(format!(
                "pools of {} groups for a request of {}",
                pools.num_groups(),
                self.groups.len()
            )));
        }
        let needed: Vec<usize> = self
            .kinds
            .iter()
            .zip(&self.groups)
            .map(|(kind, have)| kind.blocks_for(tokens).saturating_sub(have.len()))
            .collect();
        for (p, pool) in pools.pools.iter().enumerate() {
            let total: usize = needed
                .iter()
                .zip(&pools.pool_of)
                .filter(|(_, &q)| q == p)
                .map(|(n, _)| n)
                .sum();
            if total > pool.num_free() {
                return Err(Error::new(format!(
                    "{tokens} tokens need {total} more blocks, {} free",
                    pool.num_free()
                )));
            }
        }
        let mut to_zero = Vec::with_capacity(self.groups.len());
        for (g, ((kind, have), n)) in self
            .kinds
            .iter()
            .zip(&mut self.groups)
            .zip(needed)
            .enumerate()
        {
            let new = pools.pools[pools.pool_of[g]].take(n)?;
            to_zero.push(if matches!(kind, GroupKind::Paged { .. }) {
                new.clone()
            } else {
                Vec::new()
            });
            have.extend(new);
        }
        Ok(to_zero)
    }

    /// Returns all blocks to their pools (`coordinator.free`: group by
    /// group, each in reverse order to the front of the queue).
    pub fn free(&mut self, pools: &mut BlockPools) {
        for (g, blocks) in self.groups.iter_mut().enumerate() {
            pools.pools[pools.pool_of[g]].give_back(blocks);
            blocks.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_from_plans_stay_in_their_pools() {
        let shared = BlockPools::shared(2, 8).unwrap();
        shared.check_ids(&[vec![1, 7], vec![]]).unwrap();
        assert!(shared.check_ids(&[vec![8], vec![]]).is_err());
        assert!(shared.check_ids(&[vec![], vec![-1]]).is_err());
        assert!(shared.check_ids(&[vec![1]]).is_err());
        let per_group = BlockPools::per_group(&[4, 16]).unwrap();
        per_group.check_ids(&[vec![3], vec![15]]).unwrap();
        assert!(per_group.check_ids(&[vec![4], vec![15]]).is_err());
    }

    /// The route's groups: three GDN groups, PLE, the QSA ring and the QSA
    /// main KV.
    const KINDS: [GroupKind; 6] = [
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::Paged { block_size: 2112 },
    ];

    fn ids(r: &RequestBlocks) -> Vec<Vec<i32>> {
        (0..KINDS.len()).map(|g| r.group(g).to_vec()).collect()
    }

    /// The new blocks to zero, all groups together (one shared pool).
    fn flat(new: Vec<Vec<i32>>) -> Vec<i32> {
        new.concat()
    }

    #[test]
    fn requests_get_the_blocks_of_the_tape_run() {
        // The tape run's plan: short-sky-blue (28 + 4), medium-04 (2689),
        // raw-repeat-9k (9280 in chunks of 4096) and very-long-64k.
        let mut pool = BlockPools::shared(KINDS.len(), 668).unwrap();
        let mut ssb = RequestBlocks::new(&KINDS);
        assert_eq!(flat(ssb.grow(&mut pool, 28).unwrap()), vec![6]);
        assert_eq!(flat(ssb.grow(&mut pool, 31).unwrap()), Vec::<i32>::new());
        assert_eq!(
            ids(&ssb),
            [vec![1], vec![2], vec![3], vec![4], vec![5], vec![6]]
        );
        ssb.free(&mut pool);

        let mut med = RequestBlocks::new(&KINDS);
        assert_eq!(flat(med.grow(&mut pool, 2689).unwrap()), vec![1, 7]);
        assert_eq!(
            ids(&med),
            [vec![6], vec![5], vec![4], vec![3], vec![2], vec![1, 7]]
        );
        med.free(&mut pool);

        let mut rr9k = RequestBlocks::new(&KINDS);
        assert_eq!(flat(rr9k.grow(&mut pool, 4096).unwrap()), vec![5, 6]);
        assert_eq!(flat(rr9k.grow(&mut pool, 8192).unwrap()), vec![8, 9]);
        assert_eq!(flat(rr9k.grow(&mut pool, 9280).unwrap()), vec![10]);
        assert_eq!(
            ids(&rr9k),
            [
                vec![7],
                vec![1],
                vec![2],
                vec![3],
                vec![4],
                vec![5, 6, 8, 9, 10]
            ]
        );
        rr9k.free(&mut pool);

        let mut vl64k = RequestBlocks::new(&KINDS);
        let mut first = Vec::new();
        for chunk_end in (4096..=57_344).step_by(4096) {
            first.extend(flat(vl64k.grow(&mut pool, chunk_end).unwrap()));
        }
        assert_eq!(
            &ids(&vl64k)[..5],
            [vec![10], vec![9], vec![8], vec![6], vec![5]]
        );
        assert_eq!(vl64k.group(5)[..5], [4, 3, 2, 1, 7]);
        assert_eq!(vl64k.group(5)[5..], (11..=33).collect::<Vec<_>>()[..]);
        assert_eq!(first.len(), 28);
        assert_eq!(flat(vl64k.grow(&mut pool, 61_440).unwrap()), vec![34, 35]);
        assert_eq!(flat(vl64k.grow(&mut pool, 64_029).unwrap()), vec![36]);
    }

    #[test]
    fn a_request_larger_than_the_pool_is_refused_without_taking_blocks() {
        let mut pool = BlockPools::shared(KINDS.len(), 10).unwrap();
        let mut r = RequestBlocks::new(&KINDS);
        assert!(r.grow(&mut pool, 2112 * 5).is_err());
        assert_eq!(pool.num_free(0), 9);
        assert!(BlockPool::new(1).is_err());
    }

    /// The compact plan of the NVFP4-KV route (server log of capture c5):
    /// five GDN groups, PLE and ring of 2 blocks each, the main history of
    /// 100 (1 + cdiv(208896, 2112)).
    const COMPACT_KINDS: [GroupKind; 8] = [
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::State { blocks: 1 },
        GroupKind::Paged { block_size: 2112 },
    ];

    #[test]
    fn compact_pools_hand_out_ids_per_group() {
        let mut pools = BlockPools::per_group(&[2, 2, 2, 2, 2, 2, 2, 100]).unwrap();
        let mut a = RequestBlocks::new(&COMPACT_KINDS);
        let new = a.grow(&mut pools, 2113).unwrap();
        assert_eq!(new[..7], vec![Vec::<i32>::new(); 7][..]);
        assert_eq!(new[7], [1, 2]);
        assert!((0..7).all(|g| a.group(g) == [1]));
        assert_eq!(
            a.grow(&mut pools, 208_896).unwrap()[7],
            (3..=99).collect::<Vec<_>>()
        );
        // The history pool is full; the state pools have no block left.
        assert_eq!(pools.num_free(7), 0);
        assert_eq!(pools.num_free(0), 0);
        a.free(&mut pools);
        assert_eq!(pools.num_free(7), 99);
        let mut b = RequestBlocks::new(&COMPACT_KINDS);
        // Freed in reverse to the front: the last block comes back first.
        assert_eq!(b.grow(&mut pools, 1).unwrap()[7], [99]);
        // 100 blocks do not fit a pool of 99 usable ones.
        assert!(b.grow(&mut pools, 2112 * 99 + 1).is_err());
    }
}
