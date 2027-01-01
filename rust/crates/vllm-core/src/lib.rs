// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The scheduler side of the engine, after the reference's `vllm/v1/core`
//! and `vllm/v1/request.py`: requests and their block hashes, the KV-cache
//! manager (block pool with free queue and LRU, the hybrid coordinator,
//! prefix caching and Mamba `align`), Phase 5, building block 3, the scheduler with
//! its stop checks, building block 4, and the image embeddings the worker holds,
//! building block 13.
//!
//! Pure CPU bookkeeping: nothing here touches the GPU. The runner gets the
//! block ids this crate hands out and moves the states between them.

#![forbid(unsafe_code)]

pub mod encoder_cache;
pub mod kv;
mod py_set;
pub mod request;
pub mod sched;

pub use encoder_cache::EncoderCacheManager;
pub use kv::{AllocateArgs, ComputedBlocks, KvCacheManager, KvError};
pub use request::{
    prefix_cache_hit_limit, FinishReason, PrefillStats, PromptSpan, RepetitionDetection, Request,
    RequestStatus, StopParams, StopReason,
};
pub use sched::{
    CachedRequestData, DraftMetrics, DraftMetricsLevel, DraftTotals, EngineCoreOutput,
    ModelRunnerOutput, NewRequestData, SchedError, Scheduler, SchedulerConfig, SchedulerOutput,
    SchedulerTotals, SpecDecoding,
};
