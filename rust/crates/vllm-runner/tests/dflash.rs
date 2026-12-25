// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The DFlash2 draft model (Phase 6, Baustein 6) on both ranks against tape
//! runs of `parity/tape_multi.py` with `"draft": true`.
//!
//! The target model does not run here: what it left of each step (hidden
//! states, positions, sampled and rejected counts, block table) comes from
//! the tape. The draft model starts with an empty KV cache of the route's
//! layout and follows the recorded steps in order, so that every step reads
//! the keys and values the steps before it wrote. Of each step every module
//! output, the inputs its kernel prepared, the context's keys and values,
//! the candidates, their scores and the drafts equal the reference's dumps
//! bit for bit.
//!
//! Runs, all in mode `safe`:
//! - `p6-b6-tape`: route fp8kv4x with 399 blocks. draft-short has up to
//!   four requests per step with all kinds of rejected drafts; draft-window
//!   has requests inside their prompts (whose anchor is a prompt token) and
//!   one of 9,000 tokens, whose first blocks the window leaves.
//! - `p6-b6-tape-1x`, `p6-b6-tape-nvfp4kv`: one request at a time with the
//!   kernels of routes fp8kv1x and nvfp4kv, the latter with a pool per KV
//!   group; steps inside a prompt ask for no drafts and store the context
//!   only.
//!
//! The draft model computes the same on every route: the recordings also run
//! with the kernels and the KV layout of the routes fp8kv2x, fp8kv3x and
//! int4align, and must give the same bits.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::rc::Rc;

use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_model::dflash::{
    DraftConfig, DraftLimits, DraftModel, DraftWeights, TargetHead, TargetStep,
};
use vllm_model::embedding::VocabShard;
use vllm_model::weights::WeightLoader;
use vllm_model::{ops, Runtime, TextConfig, TpRank};
use vllm_runner::kv_cache::{DraftKv, GroupRole, KvCache, KvLayout, KvPlan, KvSettings, SpecKv};
use vllm_runner::route::{Route, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, INT4_ALIGN, NVFP4_KV};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Result, Tensor};

use support::{route_files, DEVICES, WORLD};

/// `num_speculative_tokens` of the launcher's DFlash2 routes.
const NUM_SPEC: i64 = 7;

/// The buffers `draft.inputs` reports, by the names the tape gave them.
const INPUTS: [&str; 11] = [
    "input_ids",
    "positions",
    "is_padding",
    "query_start_loc",
    "seq_lens",
    "query_slot_mapping",
    "context_positions",
    "context_slot_mapping",
    "sample_indices",
    "sample_pos",
    "sample_idx_mapping",
];

/// A tape run that dumped the draft model.
#[derive(Debug, Clone, Copy)]
struct DraftTape {
    tape: &'static str,
    /// The route whose kernels and KV layout the draft model runs with.
    route: Route,
    plan: KvPlan,
    /// `max_num_seqs` of the recorded route.
    max_num_reqs: i64,
    /// In the order they were recorded: the KV cache lives on.
    scenarios: &'static [&'static str],
    /// Steps that ask for no drafts.
    without_drafts: usize,
}

const SEVERAL: DraftTape = DraftTape {
    tape: "p6-b6-tape",
    route: FP8_KV_4X,
    plan: KvPlan::Shared { num_blocks: 399 },
    max_num_reqs: 4,
    scenarios: &["draft-short", "draft-window"],
    without_drafts: 0,
};

const ALONE: DraftTape = DraftTape {
    tape: "p6-b6-tape-1x",
    route: FP8_KV_1X,
    plan: KvPlan::Shared { num_blocks: 510 },
    max_num_reqs: 1,
    scenarios: &["draft-alone"],
    without_drafts: 1,
};

const ALONE_NVFP4: DraftTape = DraftTape {
    tape: "p6-b6-tape-nvfp4kv",
    route: NVFP4_KV,
    plan: KvPlan::Compact,
    max_num_reqs: 1,
    scenarios: &["draft-alone"],
    without_drafts: 2,
};

#[test]
fn draft_model_follows_several_requests() {
    replay("draft_model_follows_several_requests", SEVERAL);
}

#[test]
fn draft_model_follows_one_request() {
    replay("draft_model_follows_one_request", ALONE);
}

#[test]
fn draft_model_follows_one_request_with_pools_per_group() {
    replay(
        "draft_model_follows_one_request_with_pools_per_group",
        ALONE_NVFP4,
    );
}

#[test]
fn draft_model_runs_with_the_kernels_of_2x524k() {
    let run = DraftTape {
        route: FP8_KV_2X,
        ..SEVERAL
    };
    replay("draft_model_runs_with_the_kernels_of_2x524k", run);
}

#[test]
fn draft_model_runs_with_the_kernels_of_3x300k() {
    let run = DraftTape {
        route: FP8_KV_3X,
        ..SEVERAL
    };
    replay("draft_model_runs_with_the_kernels_of_3x300k", run);
}

#[test]
fn draft_model_runs_with_the_kernels_of_int4() {
    let run = DraftTape {
        route: INT4_ALIGN,
        ..ALONE
    };
    replay("draft_model_runs_with_the_kernels_of_int4", run);
}

/// The precompiled Triton kernels of the run's route, those with DFlash2.
fn triton_dir(route: &Route) -> PathBuf {
    let size = match route.name {
        n if n == FP8_KV_1X.name => "1x1M",
        n if n == INT4_ALIGN.name => "int4",
        _ => return route_files(route).triton_aot,
    };
    common::multi_aot_dir(size).join("triton")
}

/// The comparison of the draft's modules with a step's dumps.
#[derive(Debug, Default)]
struct Dumps {
    what: String,
    files: Vec<(String, PathBuf)>,
    /// How often each module ran so far in the step.
    seen: HashMap<String, usize>,
    compared: BTreeSet<PathBuf>,
    problems: Vec<String>,
}

impl Dumps {
    fn begin(&mut self, what: String, dumps: common::StepDumps) {
        self.what = what;
        self.files = dumps
            .files
            .into_iter()
            .filter(|(_, m, _)| m.starts_with("draft."))
            .map(|(_, m, p)| (m, p))
            .collect();
        self.seen.clear();
        self.compared.clear();
    }

    fn has(&self, module: &str) -> bool {
        self.files.iter().any(|(m, _)| m == module)
    }

    fn file(&self, module: &str) -> SafetensorsFile {
        let (_, path) = self
            .files
            .iter()
            .find(|(m, _)| m == module)
            .unwrap_or_else(|| panic!("{}: no dump of {module}", self.what));
        SafetensorsFile::open(path).unwrap()
    }

    fn observe(&mut self, module: &str, outputs: &[&Tensor]) {
        // All layers share the rotary embedding: the tape has it as the
        // first layer's, once per layer.
        let module = match module.strip_suffix(".self_attn.rotary_emb") {
            Some(_) => "draft.layers.0.self_attn.rotary_emb",
            None => module,
        };
        let run = self.seen.entry(module.to_owned()).or_default();
        *run += 1;
        let path = self
            .files
            .iter()
            .filter(|(m, _)| m == module)
            .nth(*run - 1)
            .map(|(_, p)| p.clone());
        let what = format!("{} {module}", self.what);
        let Some(path) = path else {
            self.problems.push(format!("{what}: no dump of run {run}"));
            return;
        };
        let file = SafetensorsFile::open(&path).unwrap();
        self.compared.insert(path);
        let keys: Vec<String> = match module {
            "draft.inputs" => INPUTS.iter().map(|k| format!("out.{k}")).collect(),
            "draft.walk" => vec!["out.draft_tokens".into(), "out.scores".into()],
            _ => (0..outputs.len()).map(|i| format!("out.{i}")).collect(),
        };
        let dumped: BTreeSet<&str> = file
            .tensors()
            .keys()
            .map(String::as_str)
            .filter(|k| k.starts_with("out."))
            .collect();
        if keys.len() != outputs.len() || dumped != keys.iter().map(String::as_str).collect() {
            self.problems.push(format!(
                "{what}: {} outputs, the tape dumped {dumped:?}",
                outputs.len()
            ));
            return;
        }
        for (key, t) in keys.iter().zip(outputs) {
            let what = format!("{what} {key}");
            self.problems
                .extend(common::compare_with_dump(&what, t, &file, key));
        }
    }

    /// How many dumps the step compared; every one but those of `skipped`
    /// must be among them.
    fn end(&mut self, skipped: &[&str]) -> usize {
        for (module, path) in &self.files {
            if !self.compared.contains(path) && !skipped.contains(&module.as_str()) {
                self.problems
                    .push(format!("{}: {module} did not run", self.what));
            }
        }
        self.compared.len()
    }
}

/// The recorded steps with a sampling, in order: the draft model ran after
/// each.
fn recorded_steps(tape: &str, scenario: &str, rank: usize) -> Vec<usize> {
    let dir = common::tape_run_trace_dir(tape)
        .join("tape")
        .join(scenario)
        .join(format!("rank{rank}"));
    let mut steps: Vec<usize> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|entry| {
            let name = entry.unwrap().file_name().into_string().unwrap();
            let number = name.strip_prefix("step")?.strip_suffix(".sample")?;
            Some(number.parse().unwrap())
        })
        .collect();
    steps.sort_unstable();
    assert!(!steps.is_empty(), "{}: no steps", dir.display());
    steps
}

/// The draft model's part of `RankSetup::with_sized_runner`, without the
/// target model. `f` also gets the width of the draft group's block table.
fn with_draft_model<R>(
    group: &ProcessGroup,
    run: &DraftTape,
    f: impl FnOnce(&Runtime, &TpCommunicator, &DraftModel<'_>, i64) -> Result<R>,
) -> Result<R> {
    let rank = group.rank();
    let device_index = DEVICES[rank];
    cuda::set_device(device_index)?;
    let device = Device::Cuda(device_index);
    let comm = TpCommunicator::new(group, &DEVICES)?;
    let tp = TpRank::new(rank, WORLD)?;
    let rt = Runtime::new(device_index, &triton_dir(&run.route))?;

    let target_dir = common::model_dir();
    let target_ckpt = Checkpoint::open(&target_dir)?;
    let target = TextConfig::from_checkpoint(&target_dir)?;
    let loader = WeightLoader::new(&target_ckpt, &target, tp, device)?;
    let (embed_tokens, lm_head) = (loader.embed_tokens()?, loader.lm_head()?);

    let draft_dir = common::draft_model_dir();
    let config = DraftConfig::from_dir(&draft_dir)?;
    let weights = DraftWeights::load(&Checkpoint::open(&draft_dir)?, &config, tp, device)?;

    let route = &run.route;
    let settings = KvSettings {
        spec: Some(SpecKv {
            num_tokens: NUM_SPEC,
            max_in_flight_tokens: 2 * route.max_num_batched_tokens,
            draft: DraftKv::new(&config, tp)?,
        }),
        ..route.kv_settings()
    };
    let kv = KvCache::new(&rt, KvLayout::new(&target, tp, &settings)?, run.plan)?;
    // The replay would not notice views that lie elsewhere in the buffer,
    // where the target's layers have theirs.
    let layout = kv.layout();
    let group_id = (0..layout.groups.len())
        .find(|&g| layout.groups[g] == GroupRole::Draft)
        .unwrap();
    let caches = kv.draft_caches()?;
    assert_eq!(caches.len(), layout.draft_offsets.len());
    for (cache, &offset) in caches.iter().zip(&layout.draft_offsets) {
        let start = kv.buffer().data_ptr()? + (kv.pools()[group_id].base + offset) as u64;
        let value = start + layout.spec.unwrap().draft.row_bytes() as u64 / 2;
        assert_eq!(
            (cache.key.data_ptr()?, cache.value.data_ptr()?),
            (start, value)
        );
        let page = kv.pools()[group_id].page_bytes / 2;
        assert_eq!(cache.key.strides()?, [page, 256, 256, 1]);
    }
    let model = DraftModel::new(
        &rt,
        &config,
        &weights,
        TargetHead {
            embed_tokens: &embed_tokens,
            lm_head: &lm_head,
            vocab: VocabShard::new(target.vocab_size, 64, rank as i64, WORLD as i64)?,
            vocab_size: target.vocab_size,
        },
        tp,
        DraftLimits {
            max_num_reqs: run.max_num_reqs,
            max_num_tokens: route.max_num_batched_tokens,
            max_model_len: route.max_model_len,
            num_drafts: NUM_SPEC,
        },
        caches,
    )?;
    f(
        &rt,
        &comm,
        &model,
        kv.layout().table_width_of(group_id) as i64,
    )
}

/// What the replay met, to check that the run covers what it is for.
#[derive(Debug, Default)]
struct Covered {
    steps: usize,
    compared: usize,
    without_drafts: usize,
    /// Requests inside their prompt.
    in_prompt: usize,
    /// Numbers of rejected drafts of requests that had some.
    rejected: BTreeSet<i32>,
    most_requests: usize,
    /// Requests whose first block the window has left.
    behind_window: usize,
}

fn replay(name: &str, run: DraftTape) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let rank = group.rank();
        with_draft_model(group, &run, |rt, comm, model, table_width| {
            let dumps = Rc::new(RefCell::new(Dumps::default()));
            let observer = Rc::clone(&dumps);
            rt.set_observer(Some(Box::new(move |module, outputs| {
                observer.borrow_mut().observe(module, outputs);
                Ok(())
            })));
            let mut covered = Covered::default();
            for &scenario in run.scenarios {
                for k in recorded_steps(run.tape, scenario, rank) {
                    let what = format!("rank {rank} {scenario} step{k}");
                    let step = format!("step{k}.sample");
                    dumps.borrow_mut().begin(
                        what,
                        common::StepDumps::open_in(run.tape, scenario, rank, &step),
                    );
                    replay_step(rt, comm, model, table_width, &dumps, &mut covered)?;
                }
            }
            rt.set_observer(None);
            println!("rank {rank} {}: {covered:?}", run.tape);
            let problems = std::mem::take(&mut dumps.borrow_mut().problems);
            check_coverage(&run, &covered);
            Ok(problems)
        })
    })
    .unwrap();
    let shown = problems.len().min(12);
    assert!(
        problems.is_empty(),
        "{} problems, the first:\n{}",
        problems.len(),
        problems[..shown].join("\n")
    );
}

fn check_coverage(run: &DraftTape, covered: &Covered) {
    assert_eq!(covered.without_drafts, run.without_drafts, "{covered:?}");
    if run.max_num_reqs > 1 {
        assert_eq!(covered.most_requests, 4, "{covered:?}");
        assert_eq!(covered.rejected.len(), 8, "{covered:?}");
        assert!(covered.behind_window > 0, "{covered:?}");
    }
    assert!(covered.in_prompt > 0, "{covered:?}");
}

/// A recorded block table with the columns of the route that runs it, whose
/// texts may be longer or shorter.
fn with_width(table: &Tensor, width: i64) -> Result<Tensor> {
    let recorded = table.sizes()?[1];
    if width <= recorded {
        return ops::contiguous(&ops::narrow(table, 1, 0, width)?);
    }
    let sizes = [table.sizes()?[0], width - recorded];
    let rest = ops::full(&sizes, 0.0, table.dtype()?, table.device()?)?;
    ops::cat(&[table, &rest], 1)
}

/// Gives the draft model a recorded step of the target and compares what it
/// does.
fn replay_step(
    rt: &Runtime,
    comm: &TpCommunicator,
    model: &DraftModel<'_>,
    table_width: i64,
    dumps: &RefCell<Dumps>,
    covered: &mut Covered,
) -> Result<()> {
    let (inputs, hidden, drafts) = {
        let dumps = dumps.borrow();
        let hidden = dumps.file("draft.combine");
        (dumps.file("draft.inputs"), hidden, dumps.has("draft.model"))
    };
    let device = rt.device();
    let given = |key: &str| common::dump_tensor(&inputs, &format!("in.{key}"), device);
    let width = model.config().hidden_size;
    let joined = common::dump_tensor(&hidden, "in.hidden_states", device);
    let aux = model.config().target_layer_ids.len() as i64;
    let aux_hidden_states = (0..aux)
        .map(|i| ops::contiguous(&ops::narrow(&joined, 1, i * width, width)?))
        .collect::<Result<Vec<_>>>()?;
    let num_tokens: Vec<i64> = given("num_scheduled_tokens")
        .to_vec::<i32>()?
        .into_iter()
        .map(i64::from)
        .collect();
    let (num_sampled, num_rejected) = (given("num_sampled"), given("num_rejected"));
    let block_table = with_width(&given("block_table"), table_width)?;

    let sampled = num_sampled.to_vec::<i32>()?;
    covered.steps += 1;
    covered.most_requests = covered.most_requests.max(num_tokens.len());
    covered.in_prompt += sampled.iter().filter(|&&n| n == 0).count();
    for (i, &rejected) in num_rejected.to_vec::<i32>()?.iter().enumerate() {
        if num_tokens[i] == NUM_SPEC + 1 {
            covered.rejected.insert(rejected);
        }
    }
    covered.behind_window += block_table
        .to_vec::<i32>()?
        .chunks(table_width as usize)
        .filter(|row| row[0] == 0 && row.iter().any(|&b| b != 0))
        .count();

    let step = TargetStep {
        num_tokens: &num_tokens,
        aux_hidden_states: &aux_hidden_states,
        positions: &given("positions"),
        query_start_loc: &given("query_start_loc"),
        idx_mapping: &given("idx_mapping"),
        num_sampled: &num_sampled,
        num_rejected: &num_rejected,
        last_sampled: &given("last_sampled"),
        next_prefill_tokens: &given("next_prefill_tokens"),
        temperature: &given("temperature"),
        seeds: &given("seeds"),
        block_table: &block_table,
    };
    if drafts {
        let tokens = model.propose(rt, comm, &step)?;
        dumps.borrow_mut().observe("draft.propose", &[&tokens]);
        covered.compared += dumps.borrow_mut().end(&[]);
    } else {
        // The reference hands on the drafts of the pass before, which its
        // runner then drops.
        model.store_context(rt, &step)?;
        covered.without_drafts += 1;
        covered.compared += dumps.borrow_mut().end(&["draft.propose"]);
    }
    Ok(())
}
