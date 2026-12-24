// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the manager needs of the KV-cache config the engine core plans
//! (`KVCacheConfig`, `KVCacheGroupSpec`) and of the engine's settings.

/// The manager a group's spec maps to (`KVCacheSpecRegistry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupKind {
    /// `FullAttentionSpec`, including the QSA compressed keys (an MLA spec):
    /// `FullAttentionManager`.
    FullAttention,
    /// `SlidingWindowSpec` (the KV of the DFlash2 draft model):
    /// `SlidingWindowManager` without extra retained tokens. A request
    /// keeps the blocks of its last `window` tokens.
    SlidingWindow {
        window: usize,
        /// `max_admission_blocks_per_request`: the most blocks a request
        /// holds while its steps free what the window has passed. Admission
        /// counts no more than these for a whole request.
        max_admission_blocks: usize,
    },
    /// `CircularBufferSpec` (the QSA ring): `CircularBufferManager`, one
    /// block per request, never cached.
    CircularBuffer,
    /// `MambaSpec` (GDN, PLE): `MambaManager`. `align` is
    /// `mamba_cache_mode == "align"` (prefix caching on), else `none`.
    Mamba {
        align: bool,
        /// `num_speculative_blocks`: the blocks a request holds behind that
        /// of its state, one per draft of a step (0 without speculative
        /// decoding). The step writes the state after each draft there, so
        /// that rejecting drafts goes back to one of them.
        speculative_blocks: usize,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheGroup {
    pub kind: GroupKind,
    /// Tokens per block of the group's manager.
    pub block_size: usize,
    /// Whether the group takes part in prefix caching
    /// (`spec.prefix_cacheable`; false for the ring).
    pub prefix_cacheable: bool,
    /// Identity of the group's spec: groups of the same kind whose specs
    /// are equal (`group.spec == spec`) share one cache-hit lookup in the
    /// hybrid coordinator, e.g. the GDN groups.
    pub spec: String,
}

/// Attention blocks handed out in a step, to be zeroed before use
/// (`take_new_block_ids`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NewBlockIds {
    /// Blocks of the shared pool.
    Shared(Vec<usize>),
    /// Per group with new blocks: the group and the blocks of its pool.
    PerGroup(Vec<(usize, Vec<usize>)>),
}

impl NewBlockIds {
    pub fn is_empty(&self) -> bool {
        match self {
            Self::Shared(ids) => ids.is_empty(),
            Self::PerGroup(groups) => groups.iter().all(|(_, ids)| ids.is_empty()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Blocks of the shared pool, the null block included; with a pool per
    /// group the reference's aggregate, which only the watermark reads.
    pub num_blocks: usize,
    /// `num_blocks_per_group`: a pool per group of these sizes (the compact
    /// QSA plan of NVFP4 KV) instead of the shared one, each with its null
    /// block. Without prefix caching only, as the launcher runs it.
    pub num_blocks_per_group: Option<Vec<usize>>,
    pub groups: Vec<KvCacheGroup>,
    /// Whether newly allocated attention blocks are reported for zeroing
    /// (`needs_kv_cache_zeroing`; the full-attention and sliding-window
    /// groups only).
    pub needs_kv_cache_zeroing: bool,
    /// `qsa_gpu_block_limit`: freed blocks at or above it go to the free
    /// queue's tail; 0 when there is none.
    pub gpu_block_limit: usize,
}

/// The engine settings the manager reads.
#[derive(Clone, Debug, PartialEq)]
pub struct ManagerConfig {
    pub max_model_len: usize,
    /// `resolve_kv_cache_block_sizes`: the block size of the scheduler and
    /// of the prefix hashes.
    pub scheduler_block_size: usize,
    pub hash_block_size: usize,
    pub enable_caching: bool,
    /// Fraction of the pool kept free when admitting waiting requests.
    pub watermark: f64,
}
