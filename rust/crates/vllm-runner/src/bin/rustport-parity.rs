// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Greedy results of the Rust runtime for the parity set, in the format of
//! `rust/parity/reference.py`, so `compare.py` checks them against the
//! reference's.
//!
//! The requests (prompt token ids, `max_tokens`, `ignore_eos`) come from a
//! result file of `reference.py`: the reference server tokenized them. The
//! route is the parity server's (`rust/parity/server.sh`): TP over the
//! given devices, one request at a time, chunked prefill of 4096 tokens,
//! `max_model_len` 1048576, 20 logprobs, one process with a thread per
//! rank.
//!
//! Usage: rustport-parity --requests REF.jsonl --out OUT.jsonl
//!            [--model-dir DIR] [--triton-aot DIR] [--humming-aot DIR]
//!            [--devices 0,1] [--num-blocks 668] [--only ID,...]
//!
//! The directories default to `RUSTPORT_MODEL_DIR`, `RUSTPORT_TRITON_AOT`
//! and `RUSTPORT_HUMMING_AOT` (as `scripts/cargo-in-reference.sh` sets
//! them). `--num-blocks` defaults to the reference run's 668 blocks, so the
//! kernels see the same cache sizes.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use vllm_loader::Checkpoint;
use vllm_model::TextConfig;
use vllm_runner::parity::{read_requests, ParityRequest, ParityResult};
use vllm_runner::rank::{RankSetup, RouteFiles};
use vllm_runner::runner::GenerateRequest;
use vllm_sys::dist::ThreadGroup;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Result};

const MAX_NUM_BATCHED_TOKENS: i64 = 4096;
const MAX_MODEL_LEN: i64 = 1_048_576;
const NUM_LOGPROBS: i64 = 20;
const NUM_BLOCKS: usize = 668;

#[derive(Debug)]
struct Args {
    requests: PathBuf,
    out: PathBuf,
    files: RouteFiles,
    devices: Vec<i32>,
    num_blocks: usize,
    only: Vec<String>,
}

const USAGE: &str = "usage: rustport-parity --requests REF.jsonl --out OUT.jsonl \
[--model-dir DIR] [--triton-aot DIR] [--humming-aot DIR] [--devices 0,1] \
[--num-blocks 668] [--only ID,...]";

fn parse_args() -> Result<Args> {
    let mut requests = None;
    let mut out = None;
    let env_dir = |name: &str| std::env::var_os(name).map(PathBuf::from);
    let mut model_dir = env_dir("RUSTPORT_MODEL_DIR");
    let mut triton_aot = env_dir("RUSTPORT_TRITON_AOT");
    let mut humming_aot = env_dir("RUSTPORT_HUMMING_AOT");
    let mut devices = vec![0, 1];
    let mut num_blocks = NUM_BLOCKS;
    let mut only = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(flag) = args.next() {
        let mut value = || {
            args.next()
                .ok_or_else(|| Error::new(format!("{flag} needs a value\n{USAGE}")))
        };
        match flag.as_str() {
            "--requests" => requests = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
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
                num_blocks = v
                    .parse()
                    .map_err(|_| Error::new(format!("--num-blocks {v:?}")))?
            }
            "--only" => only = value()?.split(',').map(str::to_owned).collect(),
            "-h" | "--help" => return Err(Error::new(USAGE)),
            other => return Err(Error::new(format!("unknown argument {other:?}\n{USAGE}"))),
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
        },
        devices,
        num_blocks,
        only,
    })
}

/// Runs the requests on rank `rank`; rank 0 writes the results.
fn run_rank(
    setup: &RankSetup<'_>,
    rank: usize,
    requests: &[ParityRequest],
    out: &Path,
) -> Result<()> {
    let mut writer = if rank == 0 {
        let file = File::create(out).map_err(|e| Error::new(format!("{}: {e}", out.display())))?;
        Some(BufWriter::new(file))
    } else {
        None
    };
    setup.with_runner(rank, |runner| {
        for request in requests {
            let generation = runner.generate(&GenerateRequest {
                prompt_token_ids: &request.prompt_token_ids,
                max_tokens: request.max_tokens,
                ignore_eos: request.ignore_eos,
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
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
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
    let config = TextConfig::from_checkpoint(&args.files.model_dir)?;
    let group = ThreadGroup::new(args.devices.len())?;
    let setup = RankSetup {
        files: &args.files,
        ckpt: &ckpt,
        config: &config,
        group: &group,
        devices: &args.devices,
        num_blocks: args.num_blocks,
        max_num_batched_tokens: MAX_NUM_BATCHED_TOKENS,
        max_model_len: MAX_MODEL_LEN,
        num_logprobs: NUM_LOGPROBS,
    };
    std::thread::scope(|s| {
        for rank in 0..args.devices.len() {
            let (setup, requests, out) = (&setup, &requests, &args.out);
            s.spawn(move || {
                if let Err(e) = run_rank(setup, rank, requests, out) {
                    // The other ranks would wait in a collective forever.
                    eprintln!("rank {rank}: {e}");
                    std::process::exit(1);
                }
            });
        }
    });
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
