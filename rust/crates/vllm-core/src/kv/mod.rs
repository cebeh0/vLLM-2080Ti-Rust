// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The KV-cache manager of the scheduler (`vllm/v1/core/kv_cache_manager.py`,
//! `kv_cache_coordinator.py`, `single_type_kv_cache_manager.py`,
//! `block_pool.py`), for the configurations the launcher's routes run:
//!
//! - one pool shared by all groups, or without prefix caching one per
//!   group (`num_blocks_per_group`, the compact QSA plan of NVFP4 KV);
//! - prefix caching on, with full-attention groups, the sliding window of
//!   a DFlash2 draft, the QSA ring (`CircularBufferSpec`) and Mamba groups
//!   in `align` mode, hash block, scheduler block and every cacheable
//!   group's block of one size (so no partial-block hits and no
//!   copy-on-write), no prefill checkpoint blocks (the SM75 GDN prefill
//!   backend exports none), retention interval 0; or prefix caching off
//!   (Mamba mode `none`);
//! - in both modes with or without speculative blocks in the Mamba groups.
//!
//! [`KvCacheConfig`] has no way to express the rest (eagle blocks, tokens
//! retained behind a window, checkpoint blocks, retention intervals, KV
//! connectors and events). Building a manager refuses with
//! [`KvError::Unsupported`] a cacheable group whose block differs from the
//! hash block (partial-block hits), prefix caching over a single group (the
//! reference's unitary coordinator) and prefix caching with a pool per
//! group; nothing is approximated.

pub mod block_pool;
pub mod config;
mod coordinator;
pub mod hash;
mod manager;
mod single_type;

pub use block_pool::{BlockPool, KvBlock, NULL_BLOCK_ID};
pub use config::{GroupKind, KvCacheConfig, KvCacheGroup, ManagerConfig, NewBlockIds};
pub use hash::{BlockHash, BlockHasher, HashKey};
pub use manager::{
    AllocateArgs, BoundaryOffloads, ComputedBlocks, GroupSnapshot, KvBlocks, KvCacheManager,
    ManagerSnapshot, PoolSnapshot, RequestSnapshot,
};

use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvError {
    /// The pool has fewer free blocks than requested (`get_new_blocks`).
    NotEnoughFreeBlocks { requested: usize, free: usize },
    /// A configuration or call the port does not carry (see the module).
    Unsupported(String),
    /// A call the reference rejects as well.
    Invalid(String),
}

impl fmt::Display for KvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotEnoughFreeBlocks { requested, free } => {
                write!(
                    f,
                    "cannot get {requested} free blocks from the pool ({free} free)"
                )
            }
            Self::Unsupported(what) => write!(f, "unsupported KV-cache configuration: {what}"),
            Self::Invalid(what) => write!(f, "invalid KV-cache call: {what}"),
        }
    }
}

impl std::error::Error for KvError {}

/// `cdiv`.
pub(crate) fn cdiv(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// Python's `a // b` for a possibly negative `a` and a positive `b`.
pub(crate) fn floor_div(a: i64, b: usize) -> i64 {
    a.div_euclid(b as i64)
}
