// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Every batch composition the runner forms on the routes with several
//! requests finds its Triton variants in the route's kernels-aot build
//! (Phase 5, building block 2; open point of FINDINGS-PHASE5 §5): `TritonCache`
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
//! filters and logprobs. These requests stay within their first block.
//!
//! The long sweep (building block 3) adds contexts past the block size of mode
//! `align`: for one to `max_num_seqs` requests, prompts of several blocks
//! run in chunks that end on block boundaries (the last chunk and the
//! prompt's tail boundary aside, as `_mamba_block_aligned_split` cuts them),
//! next to the decodes of requests whose prompts are done, past the QSA
//! indexer budget; then as many requests start from prefix-cache hits on
//! their blocks (the state block of the last whole block before each
//! prompt's end and the attention blocks before it), with their own
//! suffixes. Every request decodes three tokens, so one in each pattern
//! crosses a block boundary while decoding. The blocks are the test's own;
//! the scheduler's exact steps are building block 4's.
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
use vllm_model::ModelConfig;
use vllm_runner::kv_cache::GroupRole;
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

/// The prompt lengths of the long sweep's requests per pattern; the first
/// `n` are used. 6334 decodes across 6336, 4223 across 4224.
const LONG_PATTERNS: [[usize; 4]; 2] = [[6334, 2200, 4500, 9000], [2113, 8448, 4223, 3000]];
/// The suffix lengths of the requests that start from prefix-cache hits.
const SUFFIXES: [usize; 4] = [300, 1, 2111, 77];
/// Decodes of each request of the long sweep.
const LONG_DECODES: usize = 3;
/// `max_num_batched_tokens` of the routes.
const BUDGET: i64 = 4096;

/// A request of the long sweep.
#[derive(Debug, Clone)]
struct LongRequest {
    id: String,
    prompt: Vec<i64>,
    params: Json,
    computed: i64,
    /// Each group's blocks, in table order.
    blocks: Vec<Vec<i32>>,
    decodes_left: usize,
    /// Whether the runner has the request.
    started: bool,
}

/// The tokens of the next chunk of a prompt from `start`, with `budget`
/// tokens left in the step: chunks end on a block boundary unless they end
/// the prompt, and stop at the prompt's tail boundary (the last whole block
/// before its last token), whose state the block manager caches.
fn align_chunk(start: i64, prompt_len: i64, budget: i64, block_size: i64) -> i64 {
    let mut end = (start + budget).min(prompt_len);
    if end < prompt_len {
        end = end / block_size * block_size;
    }
    let tail = (prompt_len - 1) / block_size * block_size;
    if start < tail && tail < end {
        end = tail;
    }
    (end - start).max(0)
}

/// The steps of one route.
struct Sweep<'a, 'm, 'w, 'c> {
    runner: &'a mut Runner<'m, 'w, 'c>,
    sampling: &'a RouteSampling,
    vocab_size: i64,
    num_groups: usize,
    roles: Vec<GroupRole>,
    /// The tokens of a block of mode `align`.
    block_size: i64,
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
        let roles = kv.group_roles().to_vec();
        let num_groups = roles.len();
        let block_size = kv.layout().block_size;
        let num_blocks = match route.kv_plan {
            vllm_runner::kv_cache::KvPlan::Shared { num_blocks } => num_blocks,
            plan => return Err(Error::new(format!("{}: plan {plan:?}", route.name))),
        };
        Ok(Self {
            runner,
            sampling,
            vocab_size,
            num_groups,
            roles,
            block_size,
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
                prefill_token_ids: prompt(len, k),
                prompt_len: len as i64,
                images: Vec::new(),
                params,
                block_ids,
                num_computed_tokens: 0,
                forced_output: None,
                record: false,
            });
            started.push((id, len as i64));
        }
        self.run_plan(&plan, &[])?;
        if decode {
            for (_, computed) in &mut self.running {
                *computed += 1;
            }
        }
        self.running.extend(started);
        Ok(())
    }

    /// Runs a plan and checks every row it sampled; the requests in
    /// `chunks` run a prompt chunk that does not finish their prompt and
    /// give no token.
    fn run_plan(&mut self, plan: &StepPlan, chunks: &[String]) -> Result<()> {
        let scheduled = plan.num_scheduled_tokens.len();
        let rows = self.runner.step(plan)?;
        if rows.len() != scheduled {
            return Err(Error::new(format!(
                "step {}: {} rows for {scheduled} requests",
                self.steps,
                rows.len()
            )));
        }
        for row in &rows {
            let partial = chunks.contains(&row.id);
            if row.tokens.len() != usize::from(!partial) {
                return Err(Error::new(format!(
                    "step {}: request {} gave tokens {:?}",
                    self.steps, row.id, row.tokens
                )));
            }
            let valid = |t: &i64| (0..self.vocab_size).contains(t);
            if row.own_tokens.len() != 1 || !row.tokens.iter().chain(&row.own_tokens).all(valid) {
                return Err(Error::new(format!(
                    "step {}: request {} sampled {:?} and gave {:?}",
                    self.steps, row.id, row.own_tokens, row.tokens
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

    /// The blocks a request of `tokens` tokens holds in group `g` in mode
    /// `align`: one per block of tokens, the ring's one.
    fn blocks_for(&self, g: usize, tokens: i64) -> usize {
        match self.roles[g] {
            GroupRole::QsaRing => 1,
            _ => usize::try_from((tokens + self.block_size - 1) / self.block_size)
                .expect("positive token counts"),
        }
    }

    /// One step of the long sweep: each request in order gets its next
    /// chunk or decode within the budget; a request whose turn does not fit
    /// waits.
    fn long_step(&mut self, requests: &mut [LongRequest]) -> Result<bool> {
        let mut plan = StepPlan::default();
        let mut chunks = Vec::new();
        let mut budget = BUDGET;
        for r in requests.iter_mut() {
            let prompt_len = r.prompt.len() as i64;
            let n = if r.computed < prompt_len {
                align_chunk(r.computed, prompt_len, budget, self.block_size)
            } else if r.decodes_left > 0 && budget > 0 {
                1
            } else {
                0
            };
            if n == 0 {
                continue;
            }
            budget -= n;
            let held: Vec<usize> = r.blocks.iter().map(Vec::len).collect();
            for g in 0..self.num_groups {
                while r.blocks[g].len() < self.blocks_for(g, r.computed + n) {
                    let block = self.take_block();
                    r.blocks[g].push(block);
                }
            }
            if r.started {
                let added: Vec<Vec<i32>> = r
                    .blocks
                    .iter()
                    .zip(&held)
                    .map(|(blocks, &h)| blocks[h..].to_vec())
                    .collect();
                plan.cached.push(CachedRequest {
                    id: r.id.clone(),
                    num_computed_tokens: r.computed,
                    new_block_ids: added.iter().any(|b| !b.is_empty()).then_some(added),
                });
            } else {
                plan.new.push(NewRequest {
                    id: r.id.clone(),
                    prefill_token_ids: r.prompt.clone(),
                    prompt_len: r.prompt.len() as i64,
                    images: Vec::new(),
                    params: self.sampling.params(&r.params, r.prompt.len())?,
                    block_ids: r.blocks.clone(),
                    num_computed_tokens: r.computed,
                    forced_output: None,
                    record: false,
                });
                r.started = true;
            }
            plan.num_scheduled_tokens.push((r.id.clone(), n));
            if r.computed >= prompt_len {
                r.decodes_left -= 1;
            } else if r.computed + n < prompt_len {
                chunks.push(r.id.clone());
            }
            r.computed += n;
        }
        if plan.num_scheduled_tokens.is_empty() {
            return Ok(false);
        }
        self.run_plan(&plan, &chunks)?;
        Ok(true)
    }

    /// Runs `requests` until each has decoded, then finishes them.
    fn long_run(&mut self, requests: &mut [LongRequest]) -> Result<()> {
        while self.long_step(requests)? {}
        if let Some(r) = requests.iter().find(|r| r.decodes_left > 0) {
            return Err(Error::new(format!("request {} never ran", r.id)));
        }
        let finished = requests.iter().map(|r| r.id.clone()).collect();
        self.runner.step(&StepPlan {
            finished,
            ..StepPlan::default()
        })?;
        Ok(())
    }

    fn long_request(&mut self, prompt: Vec<i64>, mix: &[Json]) -> LongRequest {
        let k = self.next_request;
        self.next_request += 1;
        LongRequest {
            id: format!("r{k}"),
            params: mix[k % mix.len()].clone(),
            prompt,
            computed: 0,
            blocks: vec![Vec::new(); self.num_groups],
            decodes_left: LONG_DECODES,
            started: false,
        }
    }

    /// For 1 to `max_num_seqs` requests in each long pattern: the prompts
    /// from scratch, then requests on prefix-cache hits of their blocks.
    fn run_long(&mut self, max_num_seqs: usize) -> Result<usize> {
        let mut compositions = 0;
        for (k, lengths) in LONG_PATTERNS.iter().enumerate() {
            let mix = mix(k);
            for total in 1..=max_num_seqs {
                let mut fresh: Vec<LongRequest> = lengths[..total]
                    .iter()
                    .map(|&len| {
                        let p = prompt(len, self.next_request);
                        self.long_request(p, &mix)
                    })
                    .collect();
                self.long_run(&mut fresh)?;
                let mut hits = Vec::new();
                for (i, source) in fresh.iter().enumerate() {
                    let len = source.prompt.len() as i64;
                    // The last whole block before the prompt's last token:
                    // a chunk ended there, its state stayed in its column.
                    let hit = (len - 1) / self.block_size * self.block_size;
                    if hit == 0 {
                        continue;
                    }
                    let whole = usize::try_from(hit / self.block_size).expect("positive hit");
                    let mut p = source.prompt[..whole * self.block_size as usize].to_vec();
                    p.extend(prompt(SUFFIXES[i], self.next_request + 1000));
                    let mut r = self.long_request(p, &mix);
                    r.computed = hit;
                    for g in 0..self.num_groups {
                        r.blocks[g] = match self.roles[g] {
                            GroupRole::QsaRing => Vec::new(),
                            GroupRole::QsaMain => source.blocks[g][..whole].to_vec(),
                            GroupRole::Gdn | GroupRole::Ple => {
                                let mut b = vec![0; whole - 1];
                                b.push(source.blocks[g][whole - 1]);
                                b
                            }
                            GroupRole::Window | GroupRole::Full | GroupRole::Draft => {
                                unreachable!("Qwen4's routes without a draft")
                            }
                        };
                    }
                    hits.push(r);
                }
                self.long_run(&mut hits)?;
                compositions += 1;
            }
        }
        Ok(compositions)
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

fn sweep(name: &str, route: Route, long: bool) {
    let _gpus = support::gpus();
    let summaries = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = ModelConfig::from_checkpoint(&files.model_dir)?;
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route,
            images: None,
            draft: None,
        };
        let sampling = setup.route_sampling()?;
        let summary = setup.with_runner(|runner| {
            let mut sweep = Sweep::new(runner, &sampling, &route, config.vocab_size())?;
            let compositions = if long {
                sweep.run_long(route.max_num_seqs)?
            } else {
                sweep.run(route.max_num_seqs)?
            };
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
    sweep(
        "compositions_of_fp8kv4x_find_their_kernels",
        FP8_KV_4X,
        false,
    );
}

#[test]
fn compositions_of_fp8kv3x_find_their_kernels() {
    sweep(
        "compositions_of_fp8kv3x_find_their_kernels",
        FP8_KV_3X,
        false,
    );
}

#[test]
fn compositions_of_fp8kv2x_find_their_kernels() {
    sweep(
        "compositions_of_fp8kv2x_find_their_kernels",
        FP8_KV_2X,
        false,
    );
}

#[test]
fn long_compositions_of_fp8kv4x_find_their_kernels() {
    sweep(
        "long_compositions_of_fp8kv4x_find_their_kernels",
        FP8_KV_4X,
        true,
    );
}

#[test]
fn long_compositions_of_fp8kv3x_find_their_kernels() {
    sweep(
        "long_compositions_of_fp8kv3x_find_their_kernels",
        FP8_KV_3X,
        true,
    );
}

#[test]
fn long_compositions_of_fp8kv2x_find_their_kernels() {
    sweep(
        "long_compositions_of_fp8kv2x_find_their_kernels",
        FP8_KV_2X,
        true,
    );
}
