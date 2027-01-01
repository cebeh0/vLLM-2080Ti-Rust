// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Scores recorded texts on a route: the probability that the model gives each
//! of their tokens ([`vllm_runner::score`]).
//!
//! The texts come from `rust/parity/score_texts.py`, one JSON object per line
//! with `id`, `kind`, `prompt_token_ids` and `output_token_ids`; the latter are
//! scored. `rust/parity/quality.py` compares the results of two runs, for
//! example those of two sets of kernels.
//!
//! One process per rank, as in `rustport-parity`.
//!
//! Usage: rustport-score --texts FILE --out FILE --route fp8kv1x|...|muse
//!            [--mode safe|fast|normal|aggressive] [--shape steps|prompt]
//!            [--at-once N] [--draft-model-dir DIR] [--first N] [--model-dir DIR]
//!            [--triton-aot DIR] [--humming-aot DIR] [--new-kernels LIST] [--devices 0,1]
//!            [--gpu-memory-utilization 0.95]
//!
//! `--shape steps` (the default) reads the texts in the steps of a decode, with
//! a draft model in steps of eight tokens, without one token by token;
//! `--shape prompt` in the chunks of a prefill. With `--at-once` a step reads
//! that many texts, by default one. The directories default as in
//! `rustport-parity`.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use vllm_core::{DraftMetricsLevel, Scheduler, SpecDecoding};
use vllm_loader::Checkpoint;
use vllm_model::{ModelConfig, NewKernels, TpRank};
use vllm_runner::engine::{
    kv_cache_config, scheduler_config, serve_plans, EngineCore, NoHooks, RankExecutor,
    RequestOutput,
};
use vllm_runner::kv_cache::KvLayout;
use vllm_runner::rank::{
    DraftSetup, KvBlockCount, KvSizing, RankSetup, RouteFiles, DFLASH_DRAFTS, KV_SCALES_VARIABLE,
};
use vllm_runner::route::{Mode, Route};
use vllm_runner::runner::Runner;
use vllm_runner::score::{ScoreText, Shape};
use vllm_sys::dist::{log_line, run_ranks, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, reference_dir};
use vllm_sys::{cuda, Error, Result};

const USAGE: &str = "usage: rustport-score --texts FILE --out FILE --route fp8kv1x|...|muse \
[--mode safe|fast|normal|aggressive] [--shape steps|prompt] [--at-once N] \
[--draft-model-dir DIR] [--first N] \
[--model-dir DIR] [--triton-aot DIR] [--humming-aot DIR] [--new-kernels LIST] [--devices 0,1] \
[--gpu-memory-utilization 0.95]";

#[derive(Debug)]
struct Args {
    texts: PathBuf,
    out: PathBuf,
    shape: Shape,
    at_once: usize,
    first: usize,
    files: RouteFiles,
    devices: Vec<i32>,
    route: Route,
    draft_model_dir: Option<PathBuf>,
    gpu_memory_utilization: f64,
}

fn parse_args() -> Result<Args> {
    let env_dir = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let (mut texts, mut out, mut route, mut draft_model_dir) = (None, None, None, None);
    let mut model_dir = env_dir("RUSTPORT_MODEL_DIR");
    let mut triton_aot = env_dir("RUSTPORT_TRITON_AOT");
    let mut humming_aot = env_dir("RUSTPORT_HUMMING_AOT");
    let mut new_kernels = NewKernels::NONE;
    let mut devices = vec![0, 1];
    let mut mode = Mode::default();
    let mut shape = Shape::Steps;
    let mut at_once = 1;
    let mut first = usize::MAX;
    let mut gpu_memory_utilization = 0.95;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let bad = |value: &str| Error::new(format!("{flag} {value:?}\n{USAGE}"));
        let mut value = || {
            args.next()
                .ok_or_else(|| Error::new(format!("{flag} needs a value\n{USAGE}")))
        };
        match flag.as_str() {
            "--texts" => texts = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--route" => route = Some(Route::named(&value()?)?),
            "--mode" => mode = Mode::named(&value()?)?,
            "--shape" => shape = Shape::named(&value()?)?,
            "--at-once" => {
                let n = value()?;
                at_once = (n.parse().ok().filter(|n| *n > 0)).ok_or_else(|| bad(&n))?;
            }
            "--first" => {
                let n = value()?;
                first = n.parse().map_err(|_| bad(&n))?;
            }
            "--draft-model-dir" => draft_model_dir = Some(PathBuf::from(value()?)),
            "--model-dir" => model_dir = Some(PathBuf::from(value()?)),
            "--triton-aot" => triton_aot = Some(PathBuf::from(value()?)),
            "--humming-aot" => humming_aot = Some(PathBuf::from(value()?)),
            "--new-kernels" => new_kernels = value()?.parse()?,
            "--devices" => {
                let list = value()?;
                let ids = list.split(',').map(|d| d.trim().parse());
                devices = ids
                    .collect::<std::result::Result<_, _>>()
                    .map_err(|_| bad(&list))?;
            }
            "--gpu-memory-utilization" => {
                let share = value()?;
                gpu_memory_utilization = share.parse().map_err(|_| bad(&share))?;
            }
            "-h" | "--help" => return Err(Error::new(USAGE)),
            other => return Err(Error::new(format!("unknown argument {other:?}\n{USAGE}"))),
        }
    }
    let need = |v: Option<PathBuf>, what: &str| {
        v.ok_or_else(|| Error::new(format!("{what} is required\n{USAGE}")))
    };
    Ok(Args {
        texts: need(texts, "--texts")?,
        out: need(out, "--out")?,
        shape,
        at_once,
        first,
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
        draft_model_dir,
        gpu_memory_utilization,
    })
}

/// Rank 0: scores the texts with an engine over the runners of all ranks.
fn drive(
    args: &Args,
    setup: &RankSetup<'_>,
    runner: &mut Runner<'_, '_, '_>,
    sizing: &KvSizing,
) -> Result<()> {
    let mut texts = ScoreText::read_all(&args.texts)?;
    texts.truncate(args.first);
    let world = setup.group.world_size();
    let tp = TpRank::new(0, world)?;
    let layout = KvLayout::new(setup.config, tp, &setup.kv_settings(tp)?)?;
    let (kv, manager) = kv_cache_config(&layout, sizing.plan)?;
    let spec = (setup.draft)
        .map(|draft| {
            usize::try_from(draft.num_tokens)
                .map(|n| SpecDecoding::dflash(n, DraftMetricsLevel::Detailed))
                .map_err(|_| Error::new("negative number of drafts"))
        })
        .transpose()?;
    let pace = args.route.prefill_pace(spec.is_some(), world);
    let settings = scheduler_config(&args.route, pace, None, spec)?;
    let scheduler =
        Scheduler::new(settings, kv, &manager).map_err(|e| Error::new(e.to_string()))?;
    let sampling = setup.route_sampling()?;
    let io = |e: std::io::Error| Error::new(format!("{}: {e}", args.out.display()));
    let mut out = BufWriter::new(File::create(&args.out).map_err(io)?);
    let executor = RankExecutor::new(runner, setup.group)?;
    let mut engine = EngineCore::new(scheduler, executor, manager.max_model_len);
    let start = Instant::now();
    let (mut tokens, mut sum, mut steps) = (0, 0.0, 0);
    let mut waiting = texts.iter();
    let mut running: Vec<(&ScoreText, Vec<RequestOutput>)> = Vec::new();
    loop {
        for text in waiting.by_ref().take(args.at_once - running.len()) {
            engine.add_request(text.request(args.shape, &sampling, manager.max_model_len)?)?;
            running.push((text, Vec::new()));
        }
        if !engine.has_work() {
            break;
        }
        let step = engine.step(&mut NoHooks)?;
        steps += usize::from(step.model_executed);
        for output in step.outputs {
            let of_text = running
                .iter_mut()
                .find(|(text, _)| text.id == output.request_id);
            let (_, outputs) = of_text
                .ok_or_else(|| Error::new(format!("output of no text: {}", output.request_id)))?;
            outputs.push(output);
        }
        let is_done = |outputs: &[RequestOutput]| outputs.iter().any(|o| o.finish_reason.is_some());
        for (text, outputs) in running.iter().filter(|(_, outputs)| is_done(outputs)) {
            let score = text.score(args.shape, outputs)?;
            tokens += score.logprobs.len();
            sum += score.logprobs.iter().sum::<f64>();
            writeln!(out, "{}", text.to_json_line(&score)).map_err(io)?;
        }
        running.retain(|(_, outputs)| !is_done(outputs));
    }
    if let Some((text, _)) = running.first() {
        return Err(Error::new(format!("{}: no end", text.id)));
    }
    out.flush().map_err(io)?;
    let executor = engine.executor_mut();
    println!(
        "{} texts, {tokens} tokens in {steps} steps, {:?} of them in full graphs, mean logprob \
         {:.6}, {:.1} s",
        texts.len(),
        executor.runner().graph_steps(),
        sum / tokens.max(1) as f64,
        start.elapsed().as_secs_f64()
    );
    executor.shutdown()
}

/// One rank's part of [`run`].
fn run_group(args: &Args, group: &ProcessGroup) -> Result<()> {
    load_reference_libraries(&reference_dir())?;
    // As in the server, so that the cards hold the same KV cache.
    cuda::default_to_expandable_segments()?;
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
    let blocks = KvBlockCount::Measured {
        gpu_memory_utilization: args.gpu_memory_utilization,
    };
    setup.with_sized_runner(blocks, |runner, sizing| {
        runner.draft_forced_outputs();
        match group.rank() {
            0 => drive(args, &setup, runner, sizing),
            _ => serve_plans(group, runner),
        }
    })
}

fn run() -> Result<()> {
    let args = parse_args()?;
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
