// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The DFlash2 draft model (Phase 6, building block 6) on both ranks against tape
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
//! - `p8-b7-tape`: Muse Glimmer's draft, whose layers have a KV group each.
//!   Its embedding and head are the target's modules, so the target is
//!   loaded, but does not run.
//!
//! Qwen4's draft model computes the same on every route: the recordings also run
//! with the kernels and the KV layout of the routes fp8kv2x, fp8kv3x and
//! int4align, and must give the same bits.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::cell::RefCell;
use std::collections::{BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use vllm_loader::Checkpoint;
use vllm_model::dflash::{
    DraftConfig, DraftLimits, DraftModel, DraftShared, DraftWeights, SharedLayers, TargetHead,
    TargetStep,
};
use vllm_model::embedding::VocabShard;
use vllm_model::muse::{MuseModel, MuseWeights};
use vllm_model::weights::WeightLoader;
use vllm_model::{ops, ModelConfig, ModelFamily, Runtime, TpRank};
use vllm_runner::kv_cache::{DraftKv, KvCache, KvLayout, KvPlan, KvSettings, SpecKv};
use vllm_runner::route::{
    Route, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, INT4_ALIGN, MUSE, MUSE_INT4, NVFP4_KV,
};
use vllm_sys::dist::{run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::library::{load_reference_libraries, load_sm75_muse, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device, Result, Tensor};

use support::draft::DraftDumps;
use support::{route_files, DEVICES, WORLD};

/// `num_speculative_tokens` of the launcher's DFlash2 routes.
const NUM_SPEC: i64 = 7;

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
    plan: KvPlan::Compact {
        spare_states: false,
    },
    max_num_reqs: 1,
    scenarios: &["draft-alone"],
    without_drafts: 2,
};

/// With the blocks of one request of the route's length, fewer than the route
/// has: the target's weights are on the cards as well.
const MUSE_ALONE: DraftTape = DraftTape {
    tape: common::MUSE_NVFP4.draft_tape,
    route: MUSE,
    plan: KvPlan::Shared { num_blocks: 17_161 },
    max_num_reqs: 1,
    scenarios: &["muse-draft"],
    without_drafts: 2,
};

const MUSE_INT4_ALONE: DraftTape = DraftTape {
    tape: common::MUSE_INT4.draft_tape,
    route: MUSE_INT4,
    ..MUSE_ALONE
};

#[test]
fn draft_model_of_muse_follows_one_request() {
    replay("draft_model_of_muse_follows_one_request", MUSE_ALONE);
}

#[test]
fn draft_model_of_muse_int4_follows_one_request() {
    replay(
        "draft_model_of_muse_int4_follows_one_request",
        MUSE_INT4_ALONE,
    );
}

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
    match route.name == INT4_ALIGN.name {
        true => common::multi_aot_dir("int4").join("triton"),
        false => route_files(route).triton_aot,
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

/// What [`with_draft_model`] hands on: the draft model and the columns of
/// its block tables.
type Draft<'a> = (&'a DraftModel<'a>, i64);

/// The draft model's part of `RankSetup::with_sized_runner`, without a
/// target model that runs.
fn with_draft_model<R>(
    group: &ProcessGroup,
    run: &DraftTape,
    f: impl FnOnce(&Runtime, &TpCommunicator, Draft<'_>) -> Result<R>,
) -> Result<R> {
    let rank = group.rank();
    let device_index = DEVICES[rank];
    cuda::set_device(device_index)?;
    let device = Device::Cuda(device_index);
    let comm = TpCommunicator::new(group, &DEVICES)?;
    let tp = TpRank::new(rank, WORLD)?;
    let rt = Runtime::new(device_index, &triton_dir(&run.route))?;
    let muse = if run.route.name == MUSE_INT4.name {
        common::MUSE_INT4
    } else {
        common::MUSE_NVFP4
    };
    let (target_dir, draft_dir) = match run.route.family {
        ModelFamily::Muse => (muse.model_dir(), muse.draft_dir()),
        ModelFamily::Qwen4 => (common::model_dir(), common::draft_model_dir()),
    };
    let target_ckpt = Checkpoint::open(&target_dir)?;
    let target = ModelConfig::from_checkpoint(&target_dir)?;
    let draft_ckpt = Checkpoint::open(&draft_dir)?;
    let config = DraftConfig::from_dir(&draft_dir)?;
    let load = |repack| DraftWeights::load(&draft_ckpt, &config, tp, device, repack);
    let run_draft = |shared: DraftShared<'_>| -> Result<R> {
        let kv = draft_kv(&rt, run, &target, &config, tp)?;
        let limits = DraftLimits {
            max_num_reqs: run.max_num_reqs,
            max_num_tokens: run.route.max_num_batched_tokens,
            max_model_len: run.route.max_model_len,
            num_drafts: NUM_SPEC,
        };
        let model = DraftModel::new(&rt, &config, shared, tp, limits, kv.draft_caches()?)?
            .for_graphs(&rt)?;
        let layout = kv.layout();
        let widths: BTreeSet<usize> = (layout.draft_groups())
            .map(|g| layout.table_width_of(g))
            .collect();
        assert_eq!(widths.len(), 1, "block tables of {widths:?} columns");
        f(
            &rt,
            &comm,
            (&model, widths.into_iter().next().unwrap() as i64),
        )
    };
    if let ModelConfig::Muse(text) = &target {
        load_sm75_muse()?;
        let humming = muse.humming(device_index)?;
        let repack = humming.as_ref().map(|h| &h.repack);
        let dense = humming.as_ref().map(|h| &h.dispatch);
        let target_weights = MuseWeights::load(&target_ckpt, text, tp, device, repack)?;
        let target_model = MuseModel::new(text, tp, &target_weights, dense, &rt)?;
        return run_draft(DraftShared {
            weights: &load(repack)?,
            head: target_model.target_head(),
            dense,
        });
    }
    let loader = WeightLoader::new(&target_ckpt, target.qwen4()?, tp, device)?;
    let (embed_tokens, lm_head) = (loader.embed_tokens()?, loader.lm_head()?);
    run_draft(DraftShared {
        weights: &load(None)?,
        head: TargetHead {
            layers: SharedLayers::Half {
                embed_tokens: &embed_tokens,
                lm_head: &lm_head,
            },
            vocab: VocabShard::new(target.vocab_size(), 64, rank as i64, WORLD as i64)?,
            vocab_size: target.vocab_size(),
        },
        dense: None,
    })
}

/// The KV cache of the run's route with the draft's keys and values, checked
/// for where they lie: the replay would not notice views that lie elsewhere
/// in the buffer, where the target's layers have theirs.
fn draft_kv(
    rt: &Runtime,
    run: &DraftTape,
    target: &ModelConfig,
    config: &DraftConfig,
    tp: TpRank,
) -> Result<KvCache> {
    let settings = KvSettings {
        spec: Some(SpecKv {
            num_tokens: NUM_SPEC,
            draft: DraftKv::new(config, tp)?,
        }),
        ..run.route.kv_settings()
    };
    let kv = KvCache::new(rt, KvLayout::new(target, tp, &settings)?, run.plan)?;
    let layout = kv.layout();
    let groups: Vec<usize> = layout.draft_groups().collect();
    let caches = kv.draft_caches()?;
    assert_eq!(caches.len(), layout.draft_layers.len());
    let row = layout.spec.unwrap().draft.row_bytes();
    for (cache, place) in caches.iter().zip(&layout.draft_layers) {
        assert_eq!(groups[cache.group], place.group);
        let pool = &kv.pools()[place.group];
        let start = kv.buffer().data_ptr()? + (pool.base + place.offset) as u64;
        let value = start + 2 * config.head_dim as u64;
        assert_eq!(
            (cache.key.data_ptr()?, cache.value.data_ptr()?),
            (start, value)
        );
        let strides = [pool.page_bytes / 2, row / 2, 2 * config.head_dim, 1];
        assert_eq!(cache.key.strides()?, strides);
    }
    Ok(kv)
}

/// The graph of the draft model follows eight tokens of each request. In a
/// step with fewer, the rows behind them still hold tokens of the step before,
/// whose places in the KV cache may belong to others by now: they must not be
/// written again.
#[test]
fn a_graph_writes_no_rows_behind_a_short_step() {
    let name = "a_graph_writes_no_rows_behind_a_short_step";
    let _gpus = support::gpus();
    run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let rank = group.rank();
        with_draft_model(group, &SEVERAL, |rt, _, (model, table_width)| {
            let mut dumps = DraftDumps::default();
            let slots_of = |step: &TargetStep<'_>, rows: Range<usize>| -> Result<Vec<i64>> {
                model.prepare_graph(rt, step)?;
                Ok(model.inputs().context_slots[0].to_vec::<i64>()?[rows].to_vec())
            };
            // Steps whose last tokens a shorter one leaves behind its own.
            let mut left = 0;
            for k in recorded_steps(SEVERAL.tape, "draft-short", rank) {
                let step = format!("step{k}.sample");
                dumps.begin(
                    format!("rank {rank} step{k}"),
                    common::StepDumps::open_in(SEVERAL.tape, "draft-short", rank, &step),
                );
                let mut recorded = Recorded::read(&dumps, model, table_width, rt.device())?;
                if recorded.num_tokens.iter().any(|&n| n != NUM_SPEC + 1) {
                    continue;
                }
                let tokens = recorded.step().total_tokens() as usize;
                let behind = tokens - 3..tokens;
                let whole = slots_of(&recorded.step(), behind.clone())?;
                left += usize::from(whole.iter().all(|&slot| slot >= 0));
                recorded.shorten(3)?;
                let short = slots_of(&recorded.step(), behind)?;
                assert_eq!(short, [-1; 3], "step{k}, before {whole:?}");
            }
            assert!(left > 0, "no step stored its last tokens");
            Ok(())
        })
    })
    .unwrap();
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
        with_draft_model(group, &run, |rt, comm, (model, table_width)| {
            let dumps = Rc::new(RefCell::new(DraftDumps::default()));
            let observer = Rc::clone(&dumps);
            rt.set_observer(Some(Box::new(move |module, outputs| {
                // The embedding is a module of Muse Glimmer's, and the rotary
                // embedding, with the parameters of the draft's, the same
                // object: the tape has both under the target's names.
                let shared = run.route.family == ModelFamily::Muse
                    && module.ends_with(".self_attn.rotary_emb");
                if module.starts_with("draft.") && !shared {
                    observer.borrow_mut().observe(module, outputs);
                }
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
                    replay_step(rt, comm, (model, table_width), &dumps, &mut covered)?;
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

/// A recorded step of the target.
struct Recorded {
    num_tokens: Vec<i64>,
    aux_hidden_states: Vec<Tensor>,
    /// The other inputs, by the names of the dump.
    given: HashMap<&'static str, Tensor>,
    /// Of each of the draft's KV groups.
    block_tables: Vec<Tensor>,
}

impl Recorded {
    fn read(
        dumps: &DraftDumps,
        model: &DraftModel<'_>,
        table_width: i64,
        device: Device,
    ) -> Result<Self> {
        // The reference prepares the inputs once for each KV group.
        let groups = dumps.all("draft.inputs");
        let (inputs, hidden) = (&groups[0], dumps.file("draft.combine"));
        let read = |key: &str| common::dump_tensor(inputs, &format!("in.{key}"), device);
        let width = model.config().hidden_size;
        let joined = common::dump_tensor(&hidden, "in.hidden_states", device);
        let aux = model.config().target_layer_ids.len() as i64;
        let aux_hidden_states = (0..aux)
            .map(|i| ops::contiguous(&ops::narrow(&joined, 1, i * width, width)?))
            .collect::<Result<Vec<_>>>()?;
        let num_tokens = read("num_scheduled_tokens")
            .to_vec::<i32>()?
            .into_iter()
            .map(i64::from)
            .collect();
        let given: HashMap<_, _> = [
            "positions",
            "query_start_loc",
            "idx_mapping",
            "num_sampled",
            "num_rejected",
            "last_sampled",
            "next_prefill_tokens",
            "temperature",
            "seeds",
        ]
        .into_iter()
        .map(|key| (key, read(key)))
        .collect();
        let block_tables = (groups.iter())
            .map(|inputs| {
                let table = common::dump_tensor(inputs, "in.block_table", device);
                with_width(&table, table_width)
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            num_tokens,
            aux_hidden_states,
            given,
            block_tables,
        })
    }

    /// Takes `n` tokens from the last request, as if it had come with fewer
    /// drafts and kept none of them.
    fn shorten(&mut self, n: i64) -> Result<()> {
        let last = self.num_tokens.len() - 1;
        self.num_tokens[last] -= n;
        let (total, of_last) = (self.num_tokens.iter().sum(), self.num_tokens[last]);
        let first = |t: &Tensor| ops::contiguous(&ops::narrow(t, 0, 0, total)?);
        for hidden in &mut self.aux_hidden_states {
            *hidden = first(hidden)?;
        }
        let positions = first(&self.given["positions"])?;
        self.given.insert("positions", positions);
        let as_i32 = |v: i64| i32::try_from(v).unwrap();
        let starts = &self.given["query_start_loc"];
        let mut values = starts.to_vec::<i32>()?;
        for start in &mut values {
            *start = (*start).min(as_i32(total));
        }
        starts.write(&values)?;
        for (key, value) in [("num_sampled", 1), ("num_rejected", as_i32(of_last) - 1)] {
            let mut counts = self.given[key].to_vec::<i32>()?;
            counts[last] = value;
            self.given[key].write(&counts)?;
        }
        Ok(())
    }

    fn step(&self) -> TargetStep<'_> {
        TargetStep {
            num_tokens: &self.num_tokens,
            aux_hidden_states: &self.aux_hidden_states,
            positions: &self.given["positions"],
            query_start_loc: &self.given["query_start_loc"],
            idx_mapping: &self.given["idx_mapping"],
            num_sampled: &self.given["num_sampled"],
            num_rejected: &self.given["num_rejected"],
            last_sampled: &self.given["last_sampled"],
            next_prefill_tokens: &self.given["next_prefill_tokens"],
            temperature: &self.given["temperature"],
            seeds: &self.given["seeds"],
            block_tables: &self.block_tables,
        }
    }
}

/// Gives the draft model a recorded step of the target and compares what it
/// does.
fn replay_step(
    rt: &Runtime,
    comm: &TpCommunicator,
    (model, table_width): Draft<'_>,
    dumps: &RefCell<DraftDumps>,
    covered: &mut Covered,
) -> Result<()> {
    let (recorded, drafts) = {
        let dumps = dumps.borrow();
        let recorded = Recorded::read(&dumps, model, table_width, rt.device())?;
        (recorded, dumps.has("draft.model"))
    };
    let step = recorded.step();
    let num_tokens = step.num_tokens;

    let sampled = step.num_sampled.to_vec::<i32>()?;
    covered.steps += 1;
    covered.most_requests = covered.most_requests.max(num_tokens.len());
    covered.in_prompt += sampled.iter().filter(|&&n| n == 0).count();
    for (i, &rejected) in step.num_rejected.to_vec::<i32>()?.iter().enumerate() {
        if num_tokens[i] == NUM_SPEC + 1 {
            covered.rejected.insert(rejected);
        }
    }
    covered.behind_window += step.block_tables[0]
        .to_vec::<i32>()?
        .chunks(table_width as usize)
        .filter(|row| row[0] == 0 && row.iter().any(|&b| b != 0))
        .count();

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
