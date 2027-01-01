// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Shared by the runner tests: the parity routes with their tape runs and
//! the served records of a tape run. A test binary declares the
//! `vllm-model` test helpers as `common` before this module.

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

pub mod draft;
pub mod tape;

use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, PoisonError};

use vllm_loader::SafetensorsFile;
use vllm_model::model::{EMBED_TOKENS, LOGITS_PROCESSOR, TEXT_MODEL};
use vllm_model::muse::model::{MUSE_LOGITS_PROCESSOR, MUSE_TEXT_MODEL};
use vllm_model::{ops, NewKernels};
use vllm_runner::kv_cache::KvPlan;
use vllm_runner::rank::RouteFiles;
use vllm_runner::route::{
    Route, FP8_KV, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, INT4, MUSE, MUSE_INT4, NVFP4_KV_1X,
};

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

/// What the older recordings with NVFP4 KV ran: a profile for 208,896 tokens,
/// with smaller steps and without prefix caching. The port has no kernels for
/// its block table.
pub const NVFP4_KV_208K: Route = Route {
    kv_plan: KvPlan::Compact {
        spare_states: false,
    },
    max_model_len: 208_896,
    max_num_batched_tokens: 2048,
    prefix_caching: false,
    paced_prefills: false,
    ..NVFP4_KV_1X
};

/// The same with the wider block table of the route whose kernels it runs,
/// which changes no result.
pub const TAPED_NVFP4_KV: Route = Route {
    max_model_len: NVFP4_KV_1X.max_model_len,
    ..NVFP4_KV_208K
};

/// `RUSTPORT_ROUTE=int4 run_tape.sh p3-tape-int4` (Phase 3, block 10).
pub const INT4_TAPE: TapeRoute = TapeRoute {
    route: INT4,
    tape: "p3-tape-int4",
};

/// The checkpoint and kernels of `route`.
pub fn route_files(route: &Route) -> RouteFiles {
    if route.name == INT4.name {
        let aot = common::kernels("int4align");
        return RouteFiles {
            model_dir: common::int4_model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
            new_kernels: NewKernels::NONE,
            kv_scales: None,
        };
    }
    let multi = [
        (FP8_KV_4X.name, "fp8kv4x"),
        (FP8_KV_3X.name, "fp8kv3x"),
        (FP8_KV_2X.name, "fp8kv2x"),
        (FP8_KV_1X.name, "fp8kv1x"),
        (NVFP4_KV_1X.name, "nvfp4kv1x"),
    ];
    if let Some((_, kernels)) = multi.iter().find(|(name, _)| *name == route.name) {
        let aot = common::kernels(kernels);
        return RouteFiles {
            model_dir: common::model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
            new_kernels: NewKernels::NONE,
            kv_scales: None,
        };
    }
    if route.name == MUSE.name {
        let aot = common::kernels("muse");
        return RouteFiles {
            model_dir: common::MUSE_NVFP4.model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
            new_kernels: NewKernels::NONE,
            kv_scales: None,
        };
    }
    if route.name == MUSE_INT4.name {
        let aot = common::kernels("museint4");
        return RouteFiles {
            model_dir: common::MUSE_INT4.model_dir(),
            triton_aot: aot.join("triton"),
            humming_aot: aot.join("humming"),
            new_kernels: NewKernels::NONE,
            kv_scales: None,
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
        new_kernels: NewKernels::NONE,
        kv_scales: None,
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

/// The root module's dump: it is the text model's. With Qwen4 no module output
/// is compared with it, as the text model has a dump of its own. The one of
/// Muse Glimmer has none, because nothing runs its hooks.
const ROOT: &str = "";

/// The recorded block selections of a step on a rank, in call order.
pub fn step_selections(tape: &str, scenario: &str, rank: usize, step: usize) -> VecDeque<PathBuf> {
    let dir = common::tape_run_trace_dir(tape)
        .join("tape")
        .join(scenario)
        .join(format!("rank{rank}"))
        .join(format!("step{step}"));
    if !dir.exists() {
        return VecDeque::new();
    }
    common::StepDumps::open_in(tape, scenario, rank, &format!("step{step}"))
        .files
        .into_iter()
        .filter(|(_, module, _)| module == TOPK_DUMP)
        .map(|(_, _, path)| path)
        .collect()
}

/// The module comparison of the step the runner is in.
#[derive(Debug, Default)]
pub struct Position {
    rank: usize,
    tape: &'static str,
    /// The scenario whose steps the run dumped every module of.
    full_dumps: Option<&'static str>,
    scenario: String,
    step: usize,
    /// How often each module ran so far in the step.
    seen: BTreeMap<String, usize>,
    /// The step's dumps and those of its sampling, once a module ran.
    dumps: Option<(common::StepDumps, common::StepDumps)>,
    compared: Vec<String>,
    problems: Vec<String>,
}

impl Position {
    pub fn new(rank: usize, tape: &'static str, full_dumps: Option<&'static str>) -> Self {
        Self {
            rank,
            tape,
            full_dumps,
            ..Self::default()
        }
    }

    pub fn begin(&mut self, scenario: &str, step: usize) {
        self.scenario = scenario.to_owned();
        self.step = step;
        self.seen.clear();
        self.dumps = None;
        self.compared.clear();
    }

    fn step_dir(&self) -> String {
        format!("step{}", self.step)
    }

    fn what(&self) -> String {
        format!("rank {} {} {}", self.rank, self.scenario, self.step_dir())
    }

    /// Compares a module's outputs with their dump, right as the module
    /// returns them.
    pub fn observe(&mut self, module: &str, outputs: &[&Tensor]) {
        let module = match module {
            MUSE_TEXT_MODEL => ROOT,
            module => module,
        };
        let count = self.seen.entry(module.to_owned()).or_default();
        let occurrence = *count;
        *count += 1;
        if self.dumps.is_none() {
            let step = self.step_dir();
            self.dumps = Some((
                common::StepDumps::open_in(self.tape, &self.scenario, self.rank, &step),
                common::StepDumps::open_in(
                    self.tape,
                    &self.scenario,
                    self.rank,
                    &format!("{step}.sample"),
                ),
            ));
        }
        let (dumps, sample) = self.dumps.as_ref().expect("opened above");
        let mut files = if [LOGITS_PROCESSOR, MUSE_LOGITS_PROCESSOR].contains(&module) {
            sample.of(module)
        } else {
            dumps.of(module)
        };
        if occurrence >= files.len() {
            if self.full_dumps == Some(self.scenario.as_str()) {
                self.problems.push(format!(
                    "{} {module}: run {} of the module, the tape dumped {}",
                    self.what(),
                    occurrence + 1,
                    files.len()
                ));
            }
            return;
        }
        let file = files.remove(occurrence);
        let is_model = [ROOT, TEXT_MODEL].contains(&module);
        if is_model && file.tensors().len() != outputs.len() {
            self.problems.push(format!(
                "{} {module}: {} outputs, the tape dumped {}",
                self.what(),
                outputs.len(),
                file.tensors().len()
            ));
            return;
        }
        for (i, t) in outputs.iter().enumerate() {
            // The text model returns its hidden states and, with a draft
            // model, the list of the auxiliary ones.
            let key = match i {
                1.. if is_model => format!("out.1.{}", i - 1),
                _ => format!("out.{i}"),
            };
            let what = format!("{} {module} {key}", self.what());
            if let Some(mismatch) = common::compare_with_dump(&what, t, &file, &key) {
                self.problems.push(mismatch);
            }
        }
        self.compared.push(module.to_owned());
    }

    /// The step's problems, after checking that every dump was compared.
    pub fn end(&mut self) -> Vec<String> {
        match &self.dumps {
            None => {
                let dir = common::tape_run_trace_dir(self.tape)
                    .join("tape")
                    .join(&self.scenario)
                    .join(format!("rank{}", self.rank))
                    .join(self.step_dir());
                if dir.exists() {
                    self.problems.push(format!(
                        "{}: the tape dumped modules, the runner ran none",
                        self.what()
                    ));
                }
            }
            Some((dumps, sample)) => {
                let mut compared: Vec<&str> = self.compared.iter().map(String::as_str).collect();
                let is_muse = compared.contains(&ROOT);
                // The draft model runs after the sampling and embeds its
                // tokens with the target's embedding.
                let sample = (sample.files.iter())
                    .filter(|(_, m, _)| m != EMBED_TOKENS && !m.starts_with("draft."));
                let mut expected: Vec<&str> = dumps
                    .files
                    .iter()
                    .chain(sample)
                    .map(|(_, module, _)| module.as_str())
                    .filter(|m| *m != TOPK_DUMP && (*m != ROOT || is_muse))
                    .collect();
                expected.sort_unstable();
                compared.sort_unstable();
                if compared != expected {
                    let missing: Vec<&&str> = expected
                        .iter()
                        .filter(|m| !compared.contains(m))
                        .take(5)
                        .collect();
                    self.problems.push(format!(
                        "{}: compared {} modules, the tape dumped {} (not compared: {missing:?})",
                        self.what(),
                        compared.len(),
                        expected.len()
                    ));
                }
                if !is_muse && !compared.contains(&TEXT_MODEL) {
                    self.problems
                        .push(format!("{}: no {TEXT_MODEL} output", self.what()));
                }
                eprintln!("{}: compared {} modules", self.what(), compared.len());
            }
        }
        std::mem::take(&mut self.problems)
    }
}
