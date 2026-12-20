// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Shared by the runner tests: the parity route's settings and the served
//! records of the tape run (`p2-tape`). A test binary declares the
//! `vllm-model` test helpers as `common` before this module.

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

use vllm_runner::rank::RouteFiles;

use crate::common;

pub const WORLD: usize = 2;
pub const DEVICES: [i32; WORLD] = [0, 1];
/// The tape run's KV-cache blocks.
pub const NUM_BLOCKS: usize = 668;
pub const MAX_MODEL_LEN: i64 = 1_048_576;
pub const MAX_NUM_BATCHED_TOKENS: i64 = 4096;
pub const NUM_LOGPROBS: i64 = 20;

pub fn route_files() -> RouteFiles {
    RouteFiles {
        model_dir: common::model_dir(),
        triton_aot: common::triton_aot_dir(),
        humming_aot: common::humming_aot_dir(),
    }
}

/// The served record of a prompt of the tape run.
#[derive(Debug)]
pub struct Served {
    pub label: &'static str,
    pub prompt: Vec<i64>,
    pub tokens: Vec<i64>,
    pub top_logprobs: Vec<Vec<(i64, f64)>>,
    /// Recorded steps; the run recorded the request from its first step
    /// when `skip` is 0.
    pub steps: usize,
    pub skip: usize,
}

pub fn served(label: &'static str) -> Served {
    let record = common::served_record(label);
    let ints = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_i64().unwrap())
            .collect()
    };
    let top_logprobs = record["top_logprobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|position| {
            position
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e[0].as_i64().unwrap(), e[1].as_f64().unwrap()))
                .collect()
        })
        .collect();
    assert_eq!(record["finish_reason"], "length", "{label}");
    Served {
        label,
        prompt: ints(&record["prompt_token_ids"]),
        tokens: ints(&record["output_token_ids"]),
        top_logprobs,
        steps: record["steps"].as_u64().unwrap() as usize,
        skip: record["skip"].as_u64().unwrap() as usize,
    }
}
