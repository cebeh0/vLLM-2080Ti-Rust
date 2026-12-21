// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Every batch composition the runner forms on the routes with several
//! requests finds its Triton variants in the route's kernels-aot build
//! (Phase 5, Baustein 2; open point of BEFUND-PHASE5 §5): `TritonCache`
//! reports a missing variant as an error and does not fall back.
//!
//! On each route the test runs, for every split of one to `max_num_seqs`
//! requests into decodes and prompts, three steps: the requests that decode
//! later start together; they decode next to the new prompts; then all of
//! them decode. Three patterns vary the prompt lengths (the number of
//! tokens decides the layer norm's rows per block, the QSA configuration and
//! the alignment of views at a token offset) and the sampling parameters in
//! a batch: the capture workload's mix of seeded, greedy and unseeded
//! requests (`kernels-aot/capture/workload.py`, phase `multi`), only unseeded
//! random requests (the FlashInfer path), and greedy requests next to seeded
//! filters and logprobs. Requests stay within their first block: the runner
//! does not move `align` states yet (Baustein 3), so long contexts and
//! chunked prompts are not part of the sweep.
//!
//! Nothing is compared with the reference here; `multi.rs` does that for the
//! steps the tape recorded. Each row must give a token of the vocabulary and
//! finite logprobs.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::path::Path;

use serde_json::{json, Value as Json};
use vllm_loader::Checkpoint;
use vllm_model::TextConfig;
use vllm_runner::rank::RankSetup;
use vllm_runner::request::RouteSampling;
use vllm_runner::route::{Route, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X};
use vllm_runner::runner::{CachedRequest, NewRequest, Runner, StepPlan};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{Error, Result};

use support::{route_files, DEVICES, WORLD};

/// Per pattern: the prompt lengths of the requests that decode later, and
/// those of the prompts next to their decodes. The first `n` of a list are
/// used; every list fits the budget of 4 096 tokens and keeps each request
/// within one block of 2 112 tokens with the two decode steps.
const PATTERNS: [([usize; 4], [usize; 4]); 3] = [
    ([40, 2000, 129, 1100], [1, 3, 5, 7]),
    ([7, 300, 1501, 64], [150, 201, 263, 97]),
    ([2047, 17, 990, 256], [1000, 1500, 700, 333]),
];

/// The sampling parameters of pattern `k`'s requests, used in turn.
fn mix(k: usize) -> Vec<Json> {
    let mix = match k {
        // workload.py, phase multi (n = 2 as its seed alone).
        0 => vec![
            json!({}),
            json!({"temperature": 0.7, "top_k": 20, "top_p": 0.95, "seed": 11}),
            json!({"temperature": 1.0, "top_p": 0.9, "top_k": 0, "seed": 12, "logprobs": 5}),
            json!({"temperature": 1.0, "min_p": 0.05, "seed": 13,
                   "presence_penalty": 0.5, "frequency_penalty": 0.5}),
            json!({"repetition_penalty": 1.1, "logprobs": 2}),
            json!({"temperature": 0.8, "seed": 14}),
        ],
        // Unseeded random requests only.
        1 => vec![
            json!({"temperature": 1.0, "top_p": 0.9, "top_k": 0}),
            json!({"temperature": 1.0, "top_k": 20, "top_p": 1.0}),
            json!({"temperature": 0.6, "top_k": 50, "top_p": 0.95}),
            json!({"temperature": 1.0, "min_p": 0.05}),
            json!({"temperature": 0.7, "logprobs": 20}),
        ],
        // Greedy requests next to seeded filters and logprobs.
        _ => vec![
            json!({"temperature": 0.0}),
            json!({"temperature": 1.0, "top_p": 0.9, "top_k": 0, "seed": 5}),
            json!({"temperature": 0.0, "repetition_penalty": 1.1, "logprobs": 1}),
            json!({"temperature": 1.0, "top_k": 20, "top_p": 1.0, "seed": 6}),
            json!({"logprobs": 10}),
        ],
    };
    mix.into_iter()
        .map(|mut body| {
            body["max_tokens"] = json!(64);
            body
        })
        .collect()
}

/// A prompt of `len` token ids from a fixed sequence, away from the special
/// tokens.
fn prompt(len: usize, request: usize) -> Vec<i64> {
    (0..len)
        .map(|i| 1000 + ((request * 7919 + i * 104_729) % 100_000) as i64)
        .collect()
}

/// The steps of one route.
struct Sweep<'a, 'm, 'w, 'c> {
    runner: &'a mut Runner<'m, 'w, 'c>,
    sampling: &'a RouteSampling,
    vocab_size: i64,
    num_groups: usize,
    num_blocks: i32,
    next_block: i32,
    next_request: usize,
    /// The running requests with their computed tokens.
    running: Vec<(String, i64)>,
    steps: usize,
    rows: usize,
}

impl<'a, 'm, 'w, 'c> Sweep<'a, 'm, 'w, 'c> {
    fn new(
        runner: &'a mut Runner<'m, 'w, 'c>,
        sampling: &'a RouteSampling,
        route: &Route,
        vocab_size: i64,
    ) -> Result<Self> {
        let kv = runner.kv_cache();
        let num_groups = kv.group_roles().len();
        let num_blocks = match route.kv_plan {
            vllm_runner::kv_cache::KvPlan::Shared { num_blocks } => num_blocks,
            plan => return Err(Error::new(format!("{}: plan {plan:?}", route.name))),
        };
        Ok(Self {
            runner,
            sampling,
            vocab_size,
            num_groups,
            num_blocks: i32::try_from(num_blocks).map_err(|_| Error::new("block count"))?,
            next_block: 1,
            next_request: 0,
            running: Vec::new(),
            steps: 0,
            rows: 0,
        })
    }

    /// A block id of the shared pool, past the null block 0. The requests of
    /// one composition hold at most `max_num_seqs * groups` blocks, far fewer
    /// than the pool, so the ids in use never repeat.
    fn take_block(&mut self) -> i32 {
        let block = self.next_block;
        self.next_block = if block + 1 < self.num_blocks {
            block + 1
        } else {
            1
        };
        block
    }

    /// One step: the running requests decode if `decode`, next to new
    /// prompts of `lengths`.
    fn step(&mut self, lengths: &[usize], mix: &[Json], decode: bool) -> Result<()> {
        let mut plan = StepPlan::default();
        if decode {
            for (id, computed) in &self.running {
                plan.cached.push(CachedRequest {
                    id: id.clone(),
                    num_computed_tokens: *computed,
                    new_block_ids: None,
                });
                plan.num_scheduled_tokens.push((id.clone(), 1));
            }
        }
        let mut started = Vec::new();
        for &len in lengths {
            let k = self.next_request;
            self.next_request += 1;
            let id = format!("r{k}");
            let params = self.sampling.params(&mix[k % mix.len()], len)?;
            let block_ids = (0..self.num_groups)
                .map(|_| vec![self.take_block()])
                .collect();
            plan.num_scheduled_tokens.push((id.clone(), len as i64));
            plan.new.push(NewRequest {
                id: id.clone(),
                prompt_token_ids: prompt(len, k),
                params,
                block_ids,
                num_computed_tokens: 0,
                forced_output: None,
                record: false,
            });
            started.push((id, len as i64));
        }
        let scheduled = plan.num_scheduled_tokens.len();
        let rows = self.runner.step(&plan)?;
        if rows.len() != scheduled {
            return Err(Error::new(format!(
                "step {}: {} rows for {scheduled} requests",
                self.steps,
                rows.len()
            )));
        }
        for row in &rows {
            let token = row.token.ok_or_else(|| {
                Error::new(format!(
                    "step {}: request {} gave no token",
                    self.steps, row.id
                ))
            })?;
            if !(0..self.vocab_size).contains(&token) {
                return Err(Error::new(format!(
                    "step {}: request {} sampled {token}",
                    self.steps, row.id
                )));
            }
            for &(id, logprob) in row.top_logprobs.iter().flatten() {
                if !logprob.is_finite() || logprob > 0.0 || !(0..self.vocab_size).contains(&id) {
                    return Err(Error::new(format!(
                        "step {}: request {} logprob {logprob} of {id}",
                        self.steps, row.id
                    )));
                }
            }
        }
        if decode {
            for (_, computed) in &mut self.running {
                *computed += 1;
            }
        }
        self.running.extend(started);
        self.steps += 1;
        self.rows += rows.len();
        Ok(())
    }

    fn finish_all(&mut self) -> Result<()> {
        let finished = self.running.drain(..).map(|(id, _)| id).collect();
        let rows = self.runner.step(&StepPlan {
            finished,
            ..StepPlan::default()
        })?;
        if !rows.is_empty() {
            return Err(Error::new("a step without tokens gave rows"));
        }
        Ok(())
    }

    /// Every split of 1 to `max_num_seqs` requests in every pattern.
    fn run(&mut self, max_num_seqs: usize) -> Result<usize> {
        let mut compositions = 0;
        for (k, (decoding, prompts)) in PATTERNS.iter().enumerate() {
            let mix = mix(k);
            for total in 1..=max_num_seqs {
                for decodes in 0..=total {
                    let new = total - decodes;
                    if decodes > 0 {
                        self.step(&decoding[..decodes], &mix, false)?;
                    }
                    self.step(&prompts[..new], &mix, decodes > 0)?;
                    self.step(&[], &mix, true)?;
                    self.finish_all()?;
                    compositions += 1;
                }
            }
        }
        Ok(compositions)
    }
}

fn sweep(name: &str, route: Route) {
    let _gpus = support::gpus();
    let summaries = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = TextConfig::from_checkpoint(&files.model_dir)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route,
        };
        let sampling = setup.route_sampling()?;
        let summary = setup.with_runner(|runner| {
            let mut sweep = Sweep::new(runner, &sampling, &route, config.vocab_size)?;
            let compositions = sweep.run(route.max_num_seqs)?;
            Ok(format!(
                "rank {} {}: {compositions} compositions, {} steps, {} rows",
                group.rank(),
                route.name,
                sweep.steps,
                sweep.rows
            ))
        })?;
        group.all_gather_strings(&[summary])
    })
    .unwrap();
    for summary in summaries.into_iter().flatten() {
        eprintln!("{summary}");
    }
}

#[test]
fn compositions_of_fp8kv4x_find_their_kernels() {
    sweep("compositions_of_fp8kv4x_find_their_kernels", FP8_KV_4X);
}

#[test]
fn compositions_of_fp8kv3x_find_their_kernels() {
    sweep("compositions_of_fp8kv3x_find_their_kernels", FP8_KV_3X);
}

#[test]
fn compositions_of_fp8kv2x_find_their_kernels() {
    sweep("compositions_of_fp8kv2x_find_their_kernels", FP8_KV_2X);
}
