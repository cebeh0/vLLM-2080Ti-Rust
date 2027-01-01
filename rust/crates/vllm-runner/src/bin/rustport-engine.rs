// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Repeats an engine parity run of the reference
//! (`rust/parity/run_engine.sh`, Phase 5, building block 6) with the port's engine:
//! the same requests with the same ids enter the scheduler between the same
//! plans and outputs, over a KV cache of the same number of blocks; with NVFP4
//! KV the route's plan fixes them on both sides. Writes to `--out`:
//!   requests.jsonl       per request what the reference's client recorded
//!   schedule/port.jsonl  the port's schedule tape
//!   spec/port.jsonl      with speculative decoding its drafts, step by step
//! which `rust/parity/engine_compare.py` sets beside the reference's.
//!
//! With `--topk` every rank takes the reference's recorded QSA block
//! selections instead of its own (`trace/topk/rank<r>.bin`, deviation A6):
//! then nothing in the forward is left to chance, and every request of any
//! length must match bit for bit. A full CUDA graph selects for itself, so the
//! target runs without them then.
//!
//! With `--draft-model-dir` the engine decodes speculatively with the DFlash2
//! draft model there, as the run must have done (Phase 6). A request
//! that samples without a seed then gets the tokens the reference drew: with
//! others it would accept other drafts, and every later step would differ.
//!
//! One process per rank, as in `rustport-parity`.
//!
//! Usage: rustport-engine --run DIR --out DIR --route ROUTE
//!            [--mode safe|fast|normal|aggressive] [--topk] [--draft-model-dir DIR] [--model-dir DIR]
//!            [--triton-aot DIR] [--humming-aot DIR] [--new-kernels LIST] [--devices 0,1]
//!
//! The directories default as in `rustport-parity`.

#![forbid(unsafe_code)]

use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::rc::Rc;
use std::time::Instant;

use vllm_core::{DraftMetricsLevel, Scheduler, SpecDecoding};
use vllm_loader::Checkpoint;
use vllm_model::{ModelConfig, NewKernels, TpRank};
use vllm_runner::engine::{
    kv_cache_config, scheduler_config, serve_plans, EngineCore, EngineRequest, RankExecutor,
};
use vllm_runner::engine_parity::{
    request_name, run_arrivals, sampled_tokens, DraftTape, EngineRecord, PlacedRequest,
    ScheduleTape, TapeConfig, TapeWriter, TapedExecutor, TopkTape,
};
use vllm_runner::kv_cache::{KvLayout, KvPlan};
use vllm_runner::rank::{
    DraftSetup, KvBlockCount, RankSetup, RouteFiles, DFLASH_DRAFTS, KV_SCALES_VARIABLE,
};
use vllm_runner::request::RouteSampling;
use vllm_runner::route::{Mode, PrefillPace, Route};
use vllm_runner::runner::Runner;
use vllm_sys::dist::{log_line, run_ranks, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, reference_dir};
use vllm_sys::{Error, Result};

const USAGE: &str =
    "usage: rustport-engine --run DIR --out DIR --route fp8kv1x|fp8kv2x|fp8kv3x|fp8kv4x|muse \
[--mode safe|fast|normal|aggressive] [--topk] [--draft-model-dir DIR] [--model-dir DIR] [--triton-aot DIR] [--humming-aot DIR] [--new-kernels LIST] \
[--devices 0,1]";

#[derive(Debug)]
struct Args {
    run: PathBuf,
    out: PathBuf,
    files: RouteFiles,
    devices: Vec<i32>,
    route: Route,
    topk: bool,
    draft_model_dir: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let env_dir = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (mut run, mut out, mut route) = (None, None, None);
    let mut model_dir = env_dir("RUSTPORT_MODEL_DIR");
    let mut triton_aot = env_dir("RUSTPORT_TRITON_AOT");
    let mut humming_aot = env_dir("RUSTPORT_HUMMING_AOT");
    let mut new_kernels = NewKernels::NONE;
    let mut devices = vec![0, 1];
    let mut mode = Mode::default();
    let mut topk = false;
    let mut draft_model_dir = None;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| Error::new(format!("{flag} needs a value\n{USAGE}")))
        };
        match flag.as_str() {
            "--run" => run = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--route" => route = Some(Route::named(&value()?)?),
            "--mode" => mode = Mode::named(&value()?)?,
            "--topk" => topk = true,
            "--draft-model-dir" => draft_model_dir = Some(PathBuf::from(value()?)),
            "--model-dir" => model_dir = Some(PathBuf::from(value()?)),
            "--triton-aot" => triton_aot = Some(PathBuf::from(value()?)),
            "--humming-aot" => humming_aot = Some(PathBuf::from(value()?)),
            "--new-kernels" => new_kernels = value()?.parse()?,
            "--devices" => {
                devices = value()?
                    .split(',')
                    .map(|d| {
                        d.trim()
                            .parse()
                            .map_err(|_| Error::new(format!("device {d:?}")))
                    })
                    .collect::<Result<_>>()?
            }
            "-h" | "--help" => return Err(Error::new(USAGE)),
            other => return Err(Error::new(format!("unknown argument {other:?}\n{USAGE}"))),
        }
    }
    let need = |v: Option<PathBuf>, what: &str| {
        v.ok_or_else(|| Error::new(format!("{what} is required\n{USAGE}")))
    };
    Ok(Args {
        run: need(run, "--run")?,
        out: need(out, "--out")?,
        files: RouteFiles {
            model_dir: need(model_dir, "--model-dir (or RUSTPORT_MODEL_DIR)")?,
            triton_aot: need(triton_aot, "--triton-aot (or RUSTPORT_TRITON_AOT)")?,
            humming_aot: need(humming_aot, "--humming-aot (or RUSTPORT_HUMMING_AOT)")?,
            new_kernels,
            kv_scales: env_dir(KV_SCALES_VARIABLE),
        },
        devices,
        route: route
            .ok_or_else(|| Error::new(format!("--route is required\n{USAGE}")))?
            .in_mode(mode, draft_model_dir.is_some())?,
        topk,
        draft_model_dir,
    })
}

/// The run's requests in arrival order with the parameters the reference's
/// server gives them, and the client's records by engine id. Requests without
/// a seed get their tokens from `sampled`, if the run has them.
fn placed_requests(
    tape: &ScheduleTape,
    records: Vec<EngineRecord>,
    sampling: &RouteSampling,
    mut sampled: Option<HashMap<String, Vec<i64>>>,
) -> Result<(Vec<PlacedRequest>, HashMap<String, EngineRecord>)> {
    let mut by_name: HashMap<String, EngineRecord> =
        records.into_iter().map(|r| (r.id.clone(), r)).collect();
    let mut by_id = HashMap::new();
    let mut placed = Vec::with_capacity(tape.arrivals.len());
    for a in &tape.arrivals {
        let id = &a.request_id;
        let record = request_name(id)
            .and_then(|name| by_name.remove(name))
            .ok_or_else(|| Error::new(format!("{id}: not in requests.jsonl")))?;
        if record.prompt_token_ids != a.prompt_token_ids {
            return Err(Error::new(format!("{id}: the tape has another prompt")));
        }
        let params = sampling
            .params(&record.body, record.prompt_token_ids.len())
            .map_err(|e| Error::new(format!("{id}: {e}")))?;
        let unseeded = params.temperature > 0.0 && params.seed.is_none();
        let mut request = EngineRequest::new(
            id.clone(),
            record.prompt_token_ids.clone(),
            params,
            tape.config.max_model_len,
            record.salt.clone(),
        )?;
        if let Some(sampled) = sampled.as_mut().filter(|_| unseeded) {
            let tokens = sampled.remove(id);
            let tokens =
                tokens.ok_or_else(|| Error::new(format!("{id}: not in the drafts tape")))?;
            request.forced_output = Some(tokens);
        }
        placed.push(PlacedRequest {
            schedules: a.schedules,
            updates: a.updates,
            request,
        });
        by_id.insert(id.clone(), record);
    }
    if !by_name.is_empty() {
        let mut left: Vec<&String> = by_name.keys().collect();
        left.sort();
        return Err(Error::new(format!("requests that never arrived: {left:?}")));
    }
    Ok((placed, by_id))
}

fn create(path: &Path) -> Result<BufWriter<File>> {
    File::create(path)
        .map(BufWriter::new)
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

/// Rank 0: the engine over both ranks' runners.
fn drive(
    args: &Args,
    setup: &RankSetup<'_>,
    runner: &mut Runner<'_, '_, '_>,
    tape: &ScheduleTape,
) -> Result<()> {
    let route = &args.route;
    let tp = TpRank::new(0, setup.group.world_size())?;
    let layout = KvLayout::new(setup.config, tp, &setup.kv_settings(tp)?)?;
    let c = &tape.config;
    let plan = match route.kv_plan {
        KvPlan::Shared { .. } => KvPlan::Shared {
            num_blocks: c.num_blocks,
        },
        plan @ KvPlan::Compact { .. } => plan,
    };
    let (kv, manager) = kv_cache_config(&layout, plan)?;
    let spec = (setup.draft)
        .map(|draft| {
            usize::try_from(draft.num_tokens)
                .map(|n| SpecDecoding::dflash(n, DraftMetricsLevel::Detailed))
                .map_err(|_| Error::new("negative number of drafts"))
        })
        .transpose()?;
    let num_drafts = spec.as_ref().map(|spec| spec.num_tokens);
    // A run of v0.3.8 has the pace of its launcher, on every route.
    let pace = if c.long_prefill_token_threshold == PrefillPace::V0_3_8.token_threshold {
        PrefillPace::V0_3_8
    } else {
        route.prefill_pace(num_drafts.is_some(), setup.group.world_size())
    };
    let settings = scheduler_config(route, pace, None, spec)?;
    // What the reference's scheduler ran with must be the route's.
    let own = TapeConfig {
        // Of pools per group the tape has the first.
        num_blocks: (kv.num_blocks_per_group.as_ref()).map_or(kv.num_blocks, |groups| groups[0]),
        prefix_caching: manager.enable_caching,
        max_model_len: manager.max_model_len,
        max_num_seqs: settings.max_num_seqs,
        max_num_batched_tokens: settings.max_num_batched_tokens,
        long_prefill_token_threshold: settings.long_prefill_token_threshold,
    };
    if own != *c {
        return Err(Error::new(format!(
            "the run's scheduler settings {c:?}, the route's {own:?}"
        )));
    }
    let records = EngineRecord::read_all(&args.run.join("requests.jsonl"))?;
    let sampled = num_drafts
        .map(|_| sampled_tokens(&args.run.join("trace/spec/rank0.jsonl")))
        .transpose()?;
    let (requests, by_id) = placed_requests(tape, records, &setup.route_sampling()?, sampled)?;
    let total = requests.len();
    let scheduler =
        Scheduler::new(settings, kv, &manager).map_err(|e| Error::new(e.to_string()))?;
    let drafts = num_drafts
        .map(|_| create(&args.out.join("spec/port.jsonl")).map(DraftTape::new))
        .transpose()?;
    let executor = TapedExecutor::new(RankExecutor::new(runner, setup.group)?, drafts);
    let mut engine = EngineCore::new(scheduler, executor, c.max_model_len);
    let mut results = create(&args.out.join("requests.jsonl"))?;
    let schedule = create(&args.out.join("schedule/port.jsonl"))?;
    let mut writer = TapeWriter::new(schedule, num_drafts);
    writer.config(&own);
    let start = Instant::now();
    let run = run_arrivals(
        &mut engine,
        requests,
        &mut writer,
        |id, outputs, arrived| {
            let record = by_id
                .get(id)
                .ok_or_else(|| Error::new(format!("output of unknown request {id}")))?;
            let mut line = record.result_line(outputs);
            let seconds = |t: Instant| (t.duration_since(start).as_secs_f64() * 1e3).round() / 1e3;
            line["sent_s"] = seconds(arrived).into();
            line["done_s"] = seconds(Instant::now()).into();
            println!(
                "{:>36}: {:>7} + {:>4} {:<6} {:8.1} .. {:8.1} s",
                record.id,
                record.prompt_token_ids.len(),
                line["output_token_ids"].as_array().map_or(0, Vec::len),
                line["finish_reason"].as_str().unwrap_or("-"),
                seconds(arrived),
                seconds(Instant::now()),
            );
            writeln!(results, "{line}")
                .and_then(|()| results.flush())
                .map_err(|e| Error::new(format!("requests.jsonl: {e}")))
        },
    )?;
    writer.finish()?;
    engine.into_executor().finish()?;
    println!(
        "done: {total} requests, {} plans, {} outputs, {:.1} s",
        run.schedules,
        run.updates,
        start.elapsed().as_secs_f64()
    );
    if !run.forced.is_empty() {
        println!(
            "the schedule left the tape: {} requests let in early, first {}",
            run.forced.len(),
            run.forced[0]
        );
    }
    Ok(())
}

/// One rank's part of [`run`].
fn run_group(args: &Args, group: &ProcessGroup) -> Result<()> {
    load_reference_libraries(&reference_dir())?;
    let trace = args.run.join("trace");
    let tape = ScheduleTape::read(&ScheduleTape::find(&trace.join("schedule"))?)?;
    let selections = if args.topk {
        let path = trace.join(format!("topk/rank{}.bin", group.rank()));
        Some(Rc::new(RefCell::new(TopkTape::open(&path)?)))
    } else {
        None
    };
    let ckpt = Checkpoint::open(&args.files.model_dir)?;
    let config = ModelConfig::from_checkpoint(&args.files.model_dir)?;
    let draft = (args.draft_model_dir.as_ref())
        .map(|dir| DraftSetup::open(dir, DFLASH_DRAFTS))
        .transpose()?;
    let setup = RankSetup {
        files: &args.files,
        ckpt: &ckpt,
        config: &config,
        group,
        devices: &args.devices,
        route: args.route,
        images: None,
        draft: draft.as_ref(),
    };
    let blocks = match args.route.kv_plan {
        KvPlan::Shared { .. } => KvBlockCount::Fixed(tape.config.num_blocks),
        KvPlan::Compact { .. } => KvBlockCount::Route,
    };
    setup.with_sized_runner(blocks, |runner, _| {
        if let Some(selections) = &selections {
            runner.release_target_graphs();
            let source = Rc::clone(selections);
            runner
                .runtime()
                .set_topk_replay(Some(Box::new(move |visible, out| {
                    source.borrow_mut().replay(visible, out)
                })));
        }
        if group.rank() == 0 {
            drive(args, &setup, runner, &tape)?;
        } else {
            serve_plans(group, runner)?;
        }
        runner.runtime().set_topk_replay(None);
        Ok(())
    })?;
    if let Some(selections) = &selections {
        let mut selections = selections.borrow_mut();
        let used = selections.calls();
        if selections.next_selection()?.is_some() {
            return Err(Error::new(format!(
                "rank {}: the run ended after {used} selections, the tape has more",
                group.rank()
            )));
        }
        println!("rank {}: {used} recorded selections replayed", group.rank());
    }
    Ok(())
}

fn run() -> Result<()> {
    let args = parse_args()?;
    for name in ["schedule", "spec"] {
        let dir = args.out.join(name);
        std::fs::create_dir_all(&dir).map_err(|e| Error::new(format!("{}: {e}", dir.display())))?;
    }
    let rank_args: Vec<_> = std::env::args_os().skip(1).collect();
    run_ranks(args.devices.len(), &rank_args, |group| {
        run_group(&args, group)
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            log_line(e);
            ExitCode::FAILURE
        }
    }
}
