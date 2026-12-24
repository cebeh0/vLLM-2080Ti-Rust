// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the golden replays share: the golden files, the synthetic prompts
//! of the drivers (`kernels-aot/golden/kv_manager.py`) and the route's
//! KV-cache config as the golden's `config.json` records it.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` (`scripts/cargo-in-reference.sh` sets it).

// Each test binary uses its own subset.
#![allow(dead_code)]

pub mod sched;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use serde_json::Value as Json;
use vllm_core::kv::{GroupKind, KvCacheConfig, KvCacheGroup, ManagerConfig};

/// The output directory of the golden run `run`.
pub fn golden_dir(run: &str) -> PathBuf {
    let golden = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&golden).join(run).join("out")
}

pub fn read_json(path: &Path) -> Json {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

pub fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Token `i` of the prompt segment with `seed` (`seg_token` of the driver).
pub fn seg_token(seed: u64, i: u64) -> u32 {
    (1000 + splitmix64((seed << 32) | i) % 100_000) as u32
}

pub fn usize_of(v: &Json) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("not a count: {v}")) as usize
}

pub fn opt_usize(v: &Json) -> Option<usize> {
    (!v.is_null()).then(|| usize_of(v))
}

pub fn ids_of(v: &Json) -> Vec<usize> {
    v.as_array().unwrap().iter().map(usize_of).collect()
}

/// The block counts of `v["num_blocks_per_group"]`; `None` with one pool.
pub fn group_counts(v: &Json) -> Option<Vec<usize>> {
    let counts = v.get("num_blocks_per_group").filter(|c| !c.is_null());
    counts.map(ids_of)
}

/// The manager's configuration as the golden's `config.json` records it.
pub fn configs(cfg: &Json, num_blocks: usize) -> (KvCacheConfig, ManagerConfig) {
    assert_eq!(cfg["retention_interval"], 0);
    assert_eq!(cfg["watermark_blocks"], 0);
    assert_eq!(cfg["use_eagle"], false);
    assert_eq!(cfg["enable_partial_hash_hits"], false);
    assert_eq!(cfg["num_hash_lookahead_tokens"], 0);
    let caching = cfg["prefix_caching"].as_bool().unwrap();
    let zeroing = cfg["needs_kv_cache_zeroing"].as_bool().unwrap();
    // Groups the reference's hybrid coordinator looks up together.
    let mut spec_of: HashMap<usize, String> = HashMap::new();
    for (n, ag) in cfg["attention_groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for g in ids_of(&ag[1]) {
            spec_of.insert(g, format!("spec{n}"));
        }
    }
    let groups = cfg["groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let spec = &g["spec"];
            assert_eq!(
                spec["num_prefill_checkpoint_blocks"].as_u64().unwrap_or(0),
                0
            );
            let cap = opt_usize(&g["max_admission_blocks_per_request"]);
            let kind = match g["manager"].as_str().unwrap() {
                "FullAttentionManager" => GroupKind::FullAttention,
                "SlidingWindowManager" => {
                    assert_eq!(spec["extra_retained_tokens"], 0, "group {i}");
                    GroupKind::SlidingWindow {
                        window: usize_of(&spec["sliding_window"]),
                        max_admission_blocks: cap.expect("a window without a cap"),
                    }
                }
                "CircularBufferManager" => GroupKind::CircularBuffer,
                "MambaManager" => GroupKind::Mamba {
                    align: spec["mamba_cache_mode"] == "align",
                    speculative_blocks: usize_of(&spec["num_speculative_blocks"]),
                },
                other => panic!("group {i}: manager {other}"),
            };
            let window = matches!(kind, GroupKind::SlidingWindow { .. });
            assert_eq!(cap.is_some(), window, "group {i}: admission cap");
            assert_eq!(
                g["records_new_block_ids"].as_bool().unwrap(),
                zeroing && (window || kind == GroupKind::FullAttention),
                "group {i}: zeroing of new blocks"
            );
            KvCacheGroup {
                kind,
                block_size: usize_of(&g["block_size"]),
                prefix_cacheable: spec["prefix_cacheable"].as_bool().unwrap(),
                spec: spec_of
                    .get(&i)
                    .cloned()
                    .unwrap_or_else(|| format!("group{i}")),
            }
        })
        .collect();
    let kv = KvCacheConfig {
        num_blocks,
        num_blocks_per_group: group_counts(cfg),
        groups,
        needs_kv_cache_zeroing: zeroing,
        gpu_block_limit: usize_of(&cfg["qsa_gpu_block_limit"]),
    };
    let settings = ManagerConfig {
        max_model_len: usize_of(&cfg["max_model_len"]),
        scheduler_block_size: usize_of(&cfg["scheduler_block_size"]),
        hash_block_size: usize_of(&cfg["hash_block_size"]),
        enable_caching: caching,
        watermark: 0.0,
    };
    (kv, settings)
}
