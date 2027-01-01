// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Results of the Rust runtime for the parity sets, in the format of
//! `rust/parity/reference.py`, so `compare.py` and `spread.py` check them
//! against the reference's.
//!
//! The requests come from a result file of the reference: prompt token ids
//! (the reference server tokenized them), `max_tokens`, `ignore_eos` and,
//! for the sampling set (`sampling.py`), the request body's sampling fields
//! and the check (`exact`, `forced`, `distribution`). A Phase-2 record is a
//! greedy request with 20 logprobs. The port turns the fields into sampling
//! parameters as the reference's server does (`RouteSampling`). Forced
//! requests commit the reference's output tokens. With `--record` every
//! result also carries per position the port's own token, its sampling
//! path and the sha256 of the logits it drew from.
//!
//! The route is the parity server's (`rust/parity/server.sh`, routes in
//! `rust/parity/routes.sh`, here [`vllm_runner::route`]): TP over the given
//! devices, one request at a time, the route's chunked prefill, KV cache
//! and `max_model_len`, one process per rank. This process is rank 0 and
//! writes the results; it starts the other ranks as copies of itself with
//! the same arguments.
//!
//! Usage: rustport-parity --requests REF.jsonl --out OUT.jsonl
//!            [--route fp8kv|nvfp4kv|int4|simtp4] [--model-dir DIR] [--triton-aot DIR]
//!            [--humming-aot DIR] [--devices 0,1] [--num-blocks N]
//!            [--only ID,...] [--record]
//!
//! The route defaults to `RUSTPORT_ROUTE`, else `fp8kv`; the directories
//! to `RUSTPORT_MODEL_DIR`, `RUSTPORT_TRITON_AOT` and
//! `RUSTPORT_HUMMING_AOT` (as `scripts/cargo-in-reference.sh` sets them).
//! A route with one shared block pool uses the reference run's block
//! count, so the kernels see the same cache sizes; `--num-blocks` sets
//! another.
//!
//! Route `simtp4` (TP4 with DCP2 on two GPUs, `--devices 0,1,0,1`) needs a
//! build with feature `sim-tp`: ranks that share a GPU exchange the TP
//! group's tensors through the host, as the simulated reference does.

#![forbid(unsafe_code)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use vllm_loader::Checkpoint;
use vllm_model::{ModelConfig, NewKernels};
use vllm_runner::kv_cache::KvPlan;
use vllm_runner::parity::{read_requests, Check, ParityRequest, ParityResult};
use vllm_runner::rank::{RankSetup, RouteFiles};
use vllm_runner::route::{Route, FP8_KV};
use vllm_runner::runner::GenerateRequest;
use vllm_sys::dist::{log_line, run_ranks, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, reference_dir};
use vllm_sys::{Error, Result};

#[derive(Debug)]
struct Args {
    requests: PathBuf,
    out: PathBuf,
    files: RouteFiles,
    devices: Vec<i32>,
    route: Route,
    only: Vec<String>,
    record: bool,
}

const USAGE: &str = "usage: rustport-parity --requests REF.jsonl --out OUT.jsonl \
[--route fp8kv|nvfp4kv|int4|simtp4] [--model-dir DIR] [--triton-aot DIR] [--humming-aot DIR] \
[--devices 0,1] [--num-blocks N] [--only ID,...] [--record]";

fn parse_args() -> Result<Args> {
    let mut requests = None;
    let mut out = None;
    let env_dir = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let mut model_dir = env_dir("RUSTPORT_MODEL_DIR");
    let mut triton_aot = env_dir("RUSTPORT_TRITON_AOT");
    let mut humming_aot = env_dir("RUSTPORT_HUMMING_AOT");
    let mut devices = vec![0, 1];
    let mut route = match std::env::var("RUSTPORT_ROUTE") {
        Ok(name) => Route::named(&name)?,
        Err(_) => FP8_KV,
    };
    let mut num_blocks = None;
    let mut only = Vec::new();
    let mut record = false;
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| Error::new(format!("{flag} needs a value\n{USAGE}")))
        };
        match flag.as_str() {
            "--requests" => requests = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--route" => route = Route::named(&value()?)?,
            "--model-dir" => model_dir = Some(PathBuf::from(value()?)),
            "--triton-aot" => triton_aot = Some(PathBuf::from(value()?)),
            "--humming-aot" => humming_aot = Some(PathBuf::from(value()?)),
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
            "--num-blocks" => {
                let v = value()?;
                num_blocks = Some(
                    v.parse()
                        .map_err(|_| Error::new(format!("--num-blocks {v:?}")))?,
                )
            }
            "--only" => only = value()?.split(',').map(str::to_owned).collect(),
            "--record" => record = true,
            "-h" | "--help" => return Err(Error::new(USAGE)),
            other => return Err(Error::new(format!("unknown argument {other:?}\n{USAGE}"))),
        }
    }
    if let Some(n) = num_blocks {
        match route.kv_plan {
            KvPlan::Shared { .. } => route.kv_plan = KvPlan::Shared { num_blocks: n },
            KvPlan::Compact { .. } => {
                return Err(Error::new(format!(
                    "--num-blocks: route {} sizes a pool per group",
                    route.name
                )))
            }
        }
    }
    let need = |v: Option<PathBuf>, what: &str| {
        v.ok_or_else(|| Error::new(format!("{what} is required\n{USAGE}")))
    };
    Ok(Args {
        requests: need(requests, "--requests")?,
        out: need(out, "--out")?,
        files: RouteFiles {
            model_dir: need(model_dir, "--model-dir (or RUSTPORT_MODEL_DIR)")?,
            triton_aot: need(triton_aot, "--triton-aot (or RUSTPORT_TRITON_AOT)")?,
            humming_aot: need(humming_aot, "--humming-aot (or RUSTPORT_HUMMING_AOT)")?,
            new_kernels: NewKernels::NONE,
            kv_scales: None,
        },
        devices,
        route,
        only,
        record,
    })
}

/// Runs the requests on this process's rank; rank 0 writes the results.
fn run_rank(
    setup: &RankSetup<'_>,
    requests: &[ParityRequest],
    out: &Path,
    record: bool,
) -> Result<()> {
    let mut writer = if setup.group.rank() == 0 {
        let file = File::create(out).map_err(|e| Error::new(format!("{}: {e}", out.display())))?;
        Some(BufWriter::new(file))
    } else {
        None
    };
    let route = setup.route_sampling()?;
    // Every request's parameters first: a body the port cannot serve stops
    // the run before the model loads.
    let params = requests
        .iter()
        .map(|r| {
            route
                .params(&r.sampling_body(), r.prompt_token_ids.len())
                .map_err(|e| Error::new(format!("{}: {e}", r.id)))
        })
        .collect::<Result<Vec<_>>>()?;
    setup.with_runner(|runner| {
        for (request, params) in requests.iter().zip(&params) {
            let generation = runner.generate(&GenerateRequest {
                prompt_token_ids: &request.prompt_token_ids,
                params,
                forced_output: (request.check == Check::Forced)
                    .then_some(request.reference_output.as_slice()),
                record,
            })?;
            let Some(writer) = writer.as_mut() else {
                continue;
            };
            let result = ParityResult {
                request: request.clone(),
                output_token_ids: generation.output_token_ids,
                finish_reason: generation.finish_reason,
                top_logprobs: generation.top_logprobs,
                wall_s: generation.wall_s,
                steps: generation.steps,
            };
            writeln!(writer, "{}", result.to_json_line())
                .and_then(|()| writer.flush())
                .map_err(|e| Error::new(format!("{}: {e}", out.display())))?;
            println!(
                "{:>22}: {:>7} + {:>4} {:<6} {:8.1}s",
                request.id,
                request.prompt_token_ids.len(),
                result.output_token_ids.len(),
                result.finish_reason.as_str(),
                result.wall_s
            );
        }
        Ok(())
    })
}

fn run() -> Result<()> {
    let args = parse_args()?;
    let rank_args: Vec<_> = std::env::args_os().skip(1).collect();
    run_ranks(args.devices.len(), &rank_args, |group| {
        run_group(&args, group)
    })
}

/// One rank's part of [`run`].
fn run_group(args: &Args, group: &ProcessGroup) -> Result<()> {
    load_reference_libraries(&reference_dir())?;
    let mut requests = read_requests(&args.requests)?;
    if !args.only.is_empty() {
        requests.retain(|r| args.only.contains(&r.id));
        if requests.len() != args.only.len() {
            return Err(Error::new(format!(
                "--only names {} requests, {} found",
                args.only.len(),
                requests.len()
            )));
        }
    }
    let ckpt = Checkpoint::open(&args.files.model_dir)?;
    let config = ModelConfig::from_checkpoint(&args.files.model_dir)?;
    let setup = RankSetup {
        files: &args.files,
        ckpt: &ckpt,
        config: &config,
        group,
        devices: &args.devices,
        route: args.route,
        images: None,
        draft: None,
    };
    run_rank(&setup, &requests, &args.out, args.record)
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
