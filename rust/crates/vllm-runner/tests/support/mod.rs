// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Shared by the runner tests: the parity routes with their tape runs and
//! the served records of a tape run. A test binary declares the
//! `vllm-model` test helpers as `common` before this module.

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use vllm_loader::SafetensorsFile;
use vllm_model::ops;
use vllm_runner::rank::RouteFiles;
use vllm_runner::route::{Route, FP8_KV, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, INT4, NVFP4_KV};

use vllm_sys::{DType, Error, Result, Tensor};

use crate::common;

pub const WORLD: usize = 2;
pub const DEVICES: [i32; WORLD] = [0, 1];

/// Held by every GPU test for its whole run: a test binary runs its tests
/// on parallel threads, and two runners do not fit on the GPUs together.
/// The other ranks' processes run only their one test.
pub fn gpus() -> MutexGuard<'static, ()> {
    static GPUS: Mutex<()> = Mutex::new(());
    GPUS.lock().unwrap_or_else(PoisonError::into_inner)
}
pub const NUM_LOGPROBS: i64 = 20;

/// A route and the tape run of its parity reference.
#[derive(Debug, Clone, Copy)]
pub struct TapeRoute {
    pub route: Route,
    pub tape: &'static str,
}

pub const FP8_TAPE: TapeRoute = TapeRoute {
    route: FP8_KV,
    tape: common::P2_TAPE,
};

/// `RUSTPORT_ROUTE=nvfp4kv run_tape.sh p3-tape-nvfp4kv` (Phase 3, block 9).
pub const NVFP4_TAPE: TapeRoute = TapeRoute {
    route: NVFP4_KV,
    tape: "p3-tape-nvfp4kv",
};

/// `RUSTPORT_ROUTE=int4 run_tape.sh p3-tape-int4` (Phase 3, block 10).
pub const INT4_TAPE: TapeRoute = TapeRoute {
    route: INT4,
    tape: "p3-tape-int4",
};

/// The checkpoint and kernels of `route`.
pub fn route_files(route: &Route) -> RouteFiles {
    if route.name == INT4.name {
        let aot = common::int4_aot_dir();
        return RouteFiles {
            model_dir: common::int4_model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
        };
    }
    let multi = [
        (FP8_KV_4X.name, "4x262K"),
        (FP8_KV_3X.name, "3x300K"),
        (FP8_KV_2X.name, "2x524K"),
    ];
    if let Some((_, size)) = multi.iter().find(|(name, _)| *name == route.name) {
        let aot = common::multi_aot_dir(size);
        return RouteFiles {
            model_dir: common::model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
        };
    }
    if route.name == NVFP4_KV.name {
        let aot = common::nvfp4kv_aot_dir();
        return RouteFiles {
            model_dir: common::model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
        };
    }
    assert_eq!(
        route.name, FP8_KV.name,
        "no kernels for route {}",
        route.name
    );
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

/// The served record of `label` in tape run `tape`.
pub fn served(tape: &str, label: &'static str) -> Served {
    let record = common::served_record_in(tape, label);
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

/// The dump of a recorded QSA block selection (`qsa_indexer._topk`).
pub const TOPK_DUMP: &str = "qsa_topk";

/// Tensor `key` of a recorded selection, on `like`'s device.
pub fn recorded(file: &SafetensorsFile, key: &str, like: &Tensor) -> Result<Tensor> {
    let info = file.info(key)?;
    let sizes: Vec<i64> = info.shape.iter().map(|&d| d as i64).collect();
    Tensor::from_bytes(&file.read(key)?, &sizes, info.dtype, like.device()?)
}

/// Fills one selection from the next recorded one, after checking that the
/// forward asks for the same rows with the same visible blocks.
pub fn replay_next(
    queue: &RefCell<VecDeque<PathBuf>>,
    visible: &Tensor,
    block_indices: &Tensor,
) -> Result<bool> {
    let path = queue
        .borrow_mut()
        .pop_front()
        .ok_or_else(|| Error::new("the forward selects more often than the tape recorded"))?;
    let file = SafetensorsFile::open(&path)?;
    let recorded_visible = recorded(&file, "visible_blocks", visible)?;
    let recorded_indices = recorded(&file, "block_indices", block_indices)?;
    let what = path.display();
    if recorded_visible.dtype()? != DType::I32 || visible.dtype()? != DType::I32 {
        return Err(Error::new(format!("{what}: visible blocks are not int32")));
    }
    if recorded_visible.to_vec::<i32>()? != visible.to_vec::<i32>()? {
        return Err(Error::new(format!(
            "{what}: the forward's visible blocks differ from the recorded ones"
        )));
    }
    if recorded_indices.sizes()? != block_indices.sizes()?
        || recorded_indices.dtype()? != block_indices.dtype()?
    {
        return Err(Error::new(format!(
            "{what}: recorded selection {:?} {:?}, the forward's {:?} {:?}",
            recorded_indices.sizes()?,
            recorded_indices.dtype()?,
            block_indices.sizes()?,
            block_indices.dtype()?
        )));
    }
    ops::copy_(block_indices, &recorded_indices, false)?;
    Ok(true)
}
