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
    /// `CircularBufferSpec` (the QSA ring): `CircularBufferManager`, one
    /// block per request, never cached.
    CircularBuffer,
    /// `MambaSpec` (GDN, PLE): `MambaManager`. `align` is
    /// `mamba_cache_mode == "align"` (prefix caching on), else `none`.
    Mamba { align: bool },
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

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvCacheConfig {
    /// Blocks of the shared pool, the null block included.
    pub num_blocks: usize,
    pub groups: Vec<KvCacheGroup>,
    /// Whether newly allocated attention blocks are reported for zeroing
    /// (`needs_kv_cache_zeroing`; the full-attention groups only).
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
