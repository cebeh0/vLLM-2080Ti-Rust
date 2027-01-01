// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The engine core (`vllm_runner::engine`) against the scheduler goldens of
//! `kernels-aot/golden/scheduler.py` (run `p5-scheduler-2`), without a GPU:
//! - the scheduler settings the engine derives from the runner's KV layout
//!   and the route equal those the reference recorded per route;
//! - every scenario run through the engine core gives the golden's events
//!   (plans, sampled tokens, scheduler states, outputs, finishes). A
//!   stand-in of the runner keeps the runner's request states from the
//!   plans alone (as the other ranks do) and emits the driver's fake
//!   tokens as forced outputs, in an order of its own; every plan passes
//!   the ranks' encoding first;
//! - aborts that arrive while a step runs apply before its output;
//! - the engine loop serves requests and aborts from its channels;
//! - a stop string found in the text ends its request in the engine, and
//!   the readers get text, finish reasons and prefix-cache counts;
//! - a parity run's schedule tape repeats: the arrivals read back from the
//!   port's own tape give the same tape again.
//!
//! On the GPUs, rank 0's engine core drives the real runner of route
//! fp8kv4x on both ranks (`RankExecutor`, `serve_plans`) through a subset
//! of the scenarios, with and without prefix caching: the same events,
//! with the runner admitting, preempting, resuming and finishing requests
//! from the plans, its forced tokens, and prompt logprobs with a request's
//! first tokens (their values are building block 6's). The runners' pools are
//! measured like the server's, so the scenarios also show that the memory
//! beside the pool suffices; after each one rank 0 reports its device
//! memory. A further test measures the block count of the four FP8 routes
//! from the ranks' own memory with the profiles' `GPU_UTIL` 0.95 and runs
//! the profile's step beside the pool it leaves.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and the checkpoint's `config.json`
//! (`scripts/cargo-in-reference.sh` provides both); the tests named
//! `ranks_*` need the GPUs.

#[path = "../../vllm-sys/tests/common/again.rs"]
mod again;
#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
#[path = "../../vllm-core/tests/common/mod.rs"]
mod golden;
mod support;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use again::{case, run_case};
use golden::sched::{
    context, finished_status, out_token, outputs_json, plan_json,
    scheduler_config as golden_scheduler_config, state_json, Spec, Tally, GROUP_POOL_ROUTES,
    GROUP_POOL_RUN, ROUTES, RUN,
};
use golden::{configs, golden_dir, group_counts, read_json, seg_token, usize_of};
use serde_json::{json, Value as Json};
use vllm_core::{
    EngineCoreOutput, FinishReason, ModelRunnerOutput, Scheduler, SchedulerOutput, StopParams,
};
use vllm_loader::Checkpoint;
use vllm_model::sampler::{SamplerConfig, SamplingParams};
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::engine::{
    engine_channels, kv_cache_config, run_engine, scheduler_config, serve_plans, EngineClient,
    EngineCore, EngineEvent, EngineRequest, RankExecutor, RequestOutput, StepExecutor, StepHooks,
};
use vllm_runner::engine_parity::{
    run_arrivals, ArrivalRun, PlacedRequest, ScheduleTape, TapeConfig, TapeWriter,
};
use vllm_runner::images::ImageSettings;
use vllm_runner::kv_cache::{KvLayout, KvPlan, KvSettings};
use vllm_runner::plan::RankMessage;
use vllm_runner::rank::{DraftSetup, KvBlockCount, KvSizing, RankSetup, DFLASH_DRAFTS};
use vllm_runner::route::{
    Mode, PrefillPace, Route, FP8_KV, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X,
};
use vllm_runner::runner::{
    profile_request_lens, profile_run_blocks, PromptLogprobs, RunnerConfig, SampledRow, StepPlan,
};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Error, Result};
use vllm_text::output::StopReason;
use vllm_text::{OutputParams, OutputProcessor, Tokenizer};

/// `GPU_UTIL` of the FP8 profiles for 2 × 2080 Ti
/// (`profiles/qwen4-35b-a3b/nvfp4_w4a16/2x22G/tp2/dflash2-fp8kv-*.env`).
const GPU_UTIL: f64 = 0.95;

use support::{route_files, DEVICES, NVFP4_KV_208K, WORLD};

/// The runner route of a golden route, and whether it caches prefixes.
fn route_of(name: &str) -> (Route, bool) {
    match name {
        "4x262K" => (FP8_KV_4X, true),
        "4x262K-nocache" => (FP8_KV_4X, false),
        "3x300K" => (FP8_KV_3X, true),
        "2x524K" => (FP8_KV_2X, true),
        "1x1M" => (FP8_KV_1X, true),
        "1x208K-nvfp4kv" => (NVFP4_KV_208K, false),
        other => panic!("no runner route for {other}"),
    }
}

/// The memory profile's requests on the FP8 routes: the 4 096 tokens of a
/// step over the route's sequences, the remainder on the last ones, at most
/// a Mamba block each in align mode.
#[test]
fn profile_requests_spread_the_step_budget() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let expected: [(Route, &[i64]); 5] = [
        (FP8_KV, &[4096]),
        (FP8_KV_1X, &[2112]),
        (FP8_KV_2X, &[2048, 2048]),
        (FP8_KV_3X, &[1365, 1365, 1366]),
        (FP8_KV_4X, &[1024, 1024, 1024, 1024]),
    ];
    for (route, lens) in expected {
        let layout =
            KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &route.kv_settings()).unwrap();
        let runner = RunnerConfig {
            max_num_batched_tokens: route.max_num_batched_tokens,
            max_model_len: route.max_model_len,
            prefix_caching: route.prefix_caching,
            full_graphs: route.full_graphs,
            broken_graphs: route.broken_graphs,
            sampler: SamplerConfig {
                max_num_reqs: route.max_num_seqs,
                max_model_len: route.max_model_len as usize,
                vocab_size: config.vocab_size(),
                engine_seed: 0,
                use_flashinfer: route.flashinfer_sampler,
                reasoning: None,
                num_spec_tokens: 0,
            },
        };
        let name = format!("{} align {}", route.name, route.prefix_caching);
        assert_eq!(
            profile_request_lens(&runner, &layout).unwrap(),
            lens,
            "{name}"
        );
        let blocks: usize = lens.iter().map(|&n| layout.run_blocks(n)).sum();
        assert_eq!(
            profile_run_blocks(&runner, &layout).unwrap(),
            blocks + 1,
            "{name}"
        );
    }
}

#[test]
fn scheduler_settings_follow_the_runner_layout() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let runs = ROUTES.iter().map(|&name| (RUN, name));
    // The route's own counts: the second golden plans two sequences.
    for (run, name) in runs.chain([(GROUP_POOL_RUN, GROUP_POOL_ROUTES[0])]) {
        let cfg = read_json(&golden_dir(run).join(name).join("config.json"));
        let (route, caching) = route_of(name);
        assert_eq!(cfg["prefix_caching"], caching, "{name}: prefix caching");
        let num_blocks = usize_of(&cfg["num_blocks"]);
        let settings = KvSettings {
            prefix_caching: caching,
            ..route.kv_settings()
        };
        let layout = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap();
        let (kv, settings) = kv_cache_config(&layout, route.kv_plan).unwrap();
        let (ref_kv, ref_settings) = configs(&cfg, num_blocks);
        assert_eq!(settings, ref_settings, "{name}: manager settings");
        assert_eq!(
            (kv.num_blocks, &kv.num_blocks_per_group),
            (ref_kv.num_blocks, &ref_kv.num_blocks_per_group),
            "{name}: blocks of the route"
        );
        assert_eq!(kv.needs_kv_cache_zeroing, ref_kv.needs_kv_cache_zeroing);
        assert_eq!(kv.gpu_block_limit, ref_kv.gpu_block_limit);
        assert_eq!(kv.groups.len(), ref_kv.groups.len(), "{name}: groups");
        for (i, (g, r)) in kv.groups.iter().zip(&ref_kv.groups).enumerate() {
            assert_eq!(
                (g.kind, g.block_size, g.prefix_cacheable),
                (r.kind, r.block_size, r.prefix_cacheable),
                "{name}: group {i}"
            );
            // The groups the coordinator looks up together; without
            // prefix caching it looks up none.
            if !caching {
                continue;
            }
            for (j, (g2, r2)) in kv.groups.iter().zip(&ref_kv.groups).enumerate() {
                assert_eq!(
                    g.spec == g2.spec,
                    r.spec == r2.spec,
                    "{name}: groups {i} and {j} looked up together"
                );
            }
        }
        let ours = scheduler_config(&route, PrefillPace::OFF, None, None).unwrap();
        let theirs = golden_scheduler_config(&cfg, 0);
        assert_eq!(
            (
                ours.max_num_seqs,
                ours.max_num_batched_tokens,
                ours.enable_chunked_prefill,
                ours.scheduler_reserve_full_isl
            ),
            (
                theirs.max_num_seqs,
                theirs.max_num_batched_tokens,
                theirs.enable_chunked_prefill,
                theirs.scheduler_reserve_full_isl
            ),
            "{name}: scheduler settings"
        );
        let ours = Scheduler::new(ours, kv, &settings).unwrap();
        let theirs = Scheduler::new(theirs, ref_kv, &ref_settings).unwrap();
        assert_eq!(ours.max_num_active_reqs(), theirs.max_num_active_reqs());
        assert_eq!(
            ours.max_num_scheduled_tokens(),
            theirs.max_num_scheduled_tokens()
        );
        assert_eq!(ours.mamba_align_block(), theirs.mamba_align_block());
    }
}

/// The runner's view of a request, from the plans alone.
#[derive(Debug)]
struct StandInRequest {
    prompt_len: usize,
    prefill_len: usize,
    tokens: Vec<i64>,
    num_computed_tokens: i64,
    forced: Vec<i64>,
}

/// The runner without a model: it keeps the request states the runner
/// keeps and emits each request's forced tokens.
#[derive(Debug, Default)]
struct StandIn {
    requests: HashMap<String, StandInRequest>,
    /// Requests the plans finished or preempted, in plan order.
    gone: Vec<String>,
}

impl StepExecutor for StandIn {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        // What the other ranks get.
        let RankMessage::Step(plan) =
            RankMessage::decode(&RankMessage::Step(Box::new(plan.clone())).encode()?)?
        else {
            return Err(Error::new("a step became another message"));
        };
        if plan.zero_block_ids.is_none() {
            return Err(Error::new("the engine passes the scheduler's zero list"));
        }
        for id in plan.finished.iter().chain(&plan.preempted) {
            if self.requests.remove(id).is_some() {
                self.gone.push(id.clone());
            }
        }
        for new in &plan.new {
            let prefill_len = new.prefill_token_ids.len();
            if self.requests.contains_key(&new.id) || new.prompt_len as usize > prefill_len {
                return Err(Error::new(format!("bad admission of {}", new.id)));
            }
            self.requests.insert(
                new.id.clone(),
                StandInRequest {
                    prompt_len: new.prompt_len as usize,
                    prefill_len,
                    tokens: new.prefill_token_ids.clone(),
                    num_computed_tokens: new.num_computed_tokens,
                    forced: new.forced_output.clone().unwrap_or_default(),
                },
            );
        }
        for cached in &plan.cached {
            let state = self
                .requests
                .get_mut(&cached.id)
                .ok_or_else(|| Error::new(format!("{} is not running", cached.id)))?;
            state.num_computed_tokens = cached.num_computed_tokens;
        }
        let mut rows = Vec::new();
        for (id, n) in &plan.num_scheduled_tokens {
            let state = self
                .requests
                .get_mut(id)
                .ok_or_else(|| Error::new(format!("{id} is scheduled but not running")))?;
            let complete = state.num_computed_tokens + n >= state.prefill_len as i64;
            let token = if complete {
                let k = state.tokens.len() - state.prompt_len;
                let t = *state
                    .forced
                    .get(k)
                    .ok_or_else(|| Error::new(format!("{id}: no forced token {k}")))?;
                state.tokens.push(t);
                Some(t)
            } else {
                None
            };
            rows.push(SampledRow {
                id: id.clone(),
                tokens: token.into_iter().collect(),
                own_tokens: vec![token.unwrap_or(0)],
                ..SampledRow::default()
            });
        }
        // The runner orders its batch itself (decodes first).
        rows.reverse();
        Ok(rows)
    }
}

/// What the engine's steps showed, as the driver records it.
#[derive(Debug, Default)]
struct Recorder {
    events: Vec<Json>,
    /// The tokens of the steps that ran since the driver last looked.
    sampled: Vec<(u64, Json)>,
    outputs: Vec<EngineCoreOutput>,
    preempted: HashMap<String, usize>,
    preemptions: usize,
    early: Vec<String>,
}

impl StepHooks for Recorder {
    fn early_aborts(&mut self) -> Vec<String> {
        std::mem::take(&mut self.early)
    }

    fn scheduled(&mut self, step: u64, plan: &SchedulerOutput, scheduler: &Scheduler) {
        self.events.push(json!({
            "ev": "schedule", "step": step, "out": plan_json(plan, false, false),
            "state": state_json(scheduler),
        }));
        self.preemptions += plan.preempted_req_ids.len();
        for id in &plan.preempted_req_ids {
            *self.preempted.entry(id.clone()).or_default() += 1;
        }
    }

    fn executed(&mut self, step: u64, plan: &SchedulerOutput, output: &ModelRunnerOutput) {
        // The driver lists the sampled tokens in plan order.
        let sampled: Vec<Json> = plan
            .num_scheduled_tokens
            .iter()
            .map(|(id, _)| {
                let tokens = output
                    .req_ids
                    .iter()
                    .position(|r| r == id)
                    .map(|i| output.sampled_token_ids[i].clone())
                    .unwrap_or_default();
                json!([id, tokens])
            })
            .collect();
        self.sampled.push((step, json!(sampled)));
    }

    fn updated(&mut self, step: u64, outputs: &[EngineCoreOutput], scheduler: &Scheduler) {
        self.events.push(json!({
            "ev": "update", "step": step, "outputs": outputs_json(outputs, false),
            "state": state_json(scheduler),
        }));
        self.outputs = outputs.to_vec();
    }
}

/// The driver's tokens of `spec` as forced outputs: past `max_tokens` for
/// the step the engine plans before it sees the stop.
fn forced(spec: &Spec, stop_token: u32, eos_token: u32) -> Vec<i64> {
    (0..spec.max_tokens + 2)
        .map(|k| i64::from(spec.token(k, stop_token, eos_token)))
        .collect()
}

/// Sampling parameters for a golden request (its JSON) of `prompt_len`
/// prompt tokens.
type ParamsOf<'a> = &'a dyn Fn(&Json, usize) -> SamplingParams;

fn engine_request(
    spec: &Spec,
    raw: &Json,
    specs: &[Spec],
    (stop_token, eos_token): (u32, u32),
    params: ParamsOf<'_>,
) -> EngineRequest {
    let prompt_token_ids: Vec<i64> = spec
        .prompt(specs, stop_token, eos_token)
        .into_iter()
        .map(i64::from)
        .collect();
    EngineRequest {
        id: spec.id.clone(),
        params: params(raw, prompt_token_ids.len()),
        prompt_token_ids,
        images: Vec::new(),
        stop: spec.stop_params(stop_token, eos_token),
        prefix_cache_hit_limit: spec.hit_limit(),
        cache_salt: spec.salt.clone(),
        forced_output: Some(forced(spec, stop_token, eos_token)),
        record: false,
    }
}

/// The scheduler of a golden scenario.
fn golden_scheduler(cfg: &Json, golden: &Json) -> Scheduler {
    let (mut kv, settings) = configs(cfg, usize_of(&golden["num_blocks"]));
    kv.num_blocks_per_group = group_counts(golden).or(kv.num_blocks_per_group);
    Scheduler::new(
        golden_scheduler_config(cfg, usize_of(&golden["threshold"])),
        kv,
        &settings,
    )
    .unwrap()
}

fn tokens_of(cfg: &Json) -> (u32, u32) {
    let s = &cfg["scheduler"];
    (
        usize_of(&s["stop_token"]) as u32,
        usize_of(&s["eos_token"]) as u32,
    )
}

/// Runs one scenario through the engine core and compares it event by
/// event.
/// Returns the engine's outputs.
fn replay<E: StepExecutor>(
    cfg: &Json,
    path: &Path,
    engine: &mut EngineCore<E>,
    tally: &mut Tally,
    params: ParamsOf<'_>,
) -> Vec<RequestOutput> {
    let golden = read_json(path);
    let (stop_token, eos_token) = tokens_of(cfg);
    let raw = golden["requests"].as_array().unwrap();
    let specs: Vec<Spec> = raw.iter().map(Spec::from_json).collect();
    let mut served: Vec<RequestOutput> = Vec::new();
    let mut pending: Vec<&Spec> = specs.iter().collect();
    let mut aborts: Vec<(usize, String)> = specs
        .iter()
        .filter_map(|s| s.abort_at.map(|at| (at, s.id.clone())))
        .collect();
    aborts.sort();
    let mut aborts: VecDeque<(usize, String)> = aborts.into();
    let events = golden["events"].as_array().unwrap();
    let mut next = 0usize;
    let mut check = |ours: Json| {
        let ev = events
            .get(next)
            .unwrap_or_else(|| panic!("{}: port has event {next} more: {ours}", path.display()));
        let ctx = context(path, next, ev);
        assert_eq!(ours["ev"], ev["ev"], "{ctx}: event kind");
        for (key, value) in ours.as_object().unwrap() {
            if value != &ev[key] {
                panic!(
                    "{ctx}: {key} differs\n  port:      {value}\n  reference: {}",
                    ev[key]
                );
            }
        }
        next += 1;
    };

    // The driver notes a step's tokens with its plan; the engine runs the step
    // later.
    let plans = events.iter().filter(|ev| ev["ev"] == "schedule");
    let mut to_sample: VecDeque<(&Json, &Json)> =
        plans.map(|ev| (&ev["step"], &ev["sampled"])).collect();

    let mut rec = Recorder::default();
    let mut emitted: HashMap<String, usize> = HashMap::new();
    let mut added: Vec<String> = Vec::new();
    let mut finished: Vec<String> = Vec::new();
    let mut it = 0usize;
    loop {
        assert!(it < 200_000, "{}: no end", path.display());
        let arrivals: Vec<&Spec> = pending
            .iter()
            .copied()
            .filter(|s| {
                s.at.is_some_and(|at| at <= it)
                    || s.after.as_ref().is_some_and(|a| finished.contains(a))
            })
            .collect();
        for spec in arrivals {
            pending.retain(|s| s.id != spec.id);
            let at = specs.iter().position(|s| s.id == spec.id).unwrap();
            let req = engine_request(spec, &raw[at], &specs, (stop_token, eos_token), params);
            check(json!({
                "ev": "add", "req": spec.id, "num_tokens": req.prompt_token_ids.len(),
                "hit_limit": req.prefix_cache_hit_limit,
            }));
            engine.add_request(req).unwrap();
            added.push(spec.id.clone());
        }
        while aborts.front().is_some_and(|(at, _)| *at <= it) {
            let (_, id) = aborts.pop_front().unwrap();
            let done = engine.abort_requests(&[id.as_str()]).unwrap();
            check(json!({ "ev": "abort", "req": id, "aborted": done }));
            if done.contains(&id) {
                finished.push(id.clone());
                check(json!({
                    "ev": "finished", "req": id, "status": "FINISHED_ABORTED",
                    "num_output_tokens": emitted.get(&id).copied().unwrap_or(0),
                    "num_preemptions": rec.preempted.get(&id).copied().unwrap_or(0),
                }));
                *tally
                    .finishes
                    .entry("FINISHED_ABORTED".to_owned())
                    .or_default() += 1;
            }
        }
        it += 1;
        if !engine.has_work() {
            if !pending.is_empty() || !aborts.is_empty() {
                continue;
            }
            break;
        }
        let result = engine
            .step(&mut rec)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        for ev in std::mem::take(&mut rec.events) {
            check(ev);
        }
        for (step, sampled) in std::mem::take(&mut rec.sampled) {
            let expected = to_sample.pop_front();
            assert_eq!(
                Some((&json!(step), &sampled)),
                expected,
                "{}: tokens of step {step}",
                path.display()
            );
        }
        let outputs = std::mem::take(&mut rec.outputs);
        if result.outputs.is_empty() && outputs.is_empty() {
            continue;
        }
        // The engine's outputs are the scheduler's, with the rows' extras.
        assert_eq!(result.outputs.len(), outputs.len(), "{}", path.display());
        for (ours, core) in result.outputs.iter().zip(&outputs) {
            assert_eq!(ours.request_id, core.request_id);
            assert_eq!(
                ours.new_token_ids,
                core.new_token_ids
                    .iter()
                    .map(|&t| i64::from(t))
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                (ours.finish_reason, ours.stop_reason),
                (core.finish_reason, core.stop_reason)
            );
            assert!(ours.logprobs.is_empty());
        }
        served.extend(result.outputs);
        for o in &outputs {
            if o.finish_reason.is_some() {
                finished.push(o.request_id.clone());
            }
            *emitted.entry(o.request_id.clone()).or_default() += o.new_token_ids.len();
        }
        for id in &added {
            let Some(o) = outputs
                .iter()
                .find(|o| &o.request_id == id && o.finish_reason.is_some())
            else {
                continue;
            };
            let status = finished_status(o.finish_reason);
            check(json!({
                "ev": "finished", "req": id, "status": status,
                "num_output_tokens": emitted.get(id).copied().unwrap_or(0),
                "num_preemptions": rec.preempted.get(id).copied().unwrap_or(0),
            }));
            *tally.finishes.entry(status.to_owned()).or_default() += 1;
        }
    }
    assert_eq!(
        next,
        events.len(),
        "{}: the reference has {} events more",
        path.display(),
        events.len() - next
    );
    assert!(
        to_sample.is_empty(),
        "{}: steps that never ran",
        path.display()
    );
    assert!(pending.is_empty() && finished.len() == specs.len());
    tally.scenarios += 1;
    tally.steps += usize_of(&golden["stats"]["steps"]);
    tally.events += next;
    tally.preemptions += rec.preemptions;
    served
}

fn scenario_files(rdir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(rdir)
        .unwrap_or_else(|e| panic!("{}: {e}", rdir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "json") && !p.ends_with("config.json"))
        .collect();
    files.sort();
    files
}

#[test]
fn engine_core_matches_reference_step_sequences() {
    let mut total = Tally::default();
    let pooled = GROUP_POOL_ROUTES.map(|route| (GROUP_POOL_RUN, route));
    for (run, route) in ROUTES.map(|route| (RUN, route)).into_iter().chain(pooled) {
        let rdir = golden_dir(run).join(route);
        let cfg = read_json(&rdir.join("config.json"));
        let max_model_len = usize_of(&cfg["max_model_len"]);
        let mut tally = Tally::default();
        for path in scenario_files(&rdir) {
            let golden = read_json(&path);
            let mut engine = EngineCore::new(
                golden_scheduler(&cfg, &golden),
                StandIn::default(),
                max_model_len,
            );
            let served = replay(&cfg, &path, &mut engine, &mut tally, &|_, _| {
                SamplingParams::default()
            });
            assert!(served.iter().all(|o| o.prompt_logprobs.is_none()));
            let stand_in = engine.into_executor();
            assert!(
                stand_in.requests.is_empty(),
                "{}: the runner still holds {:?}",
                path.display(),
                stand_in.requests.keys().collect::<Vec<_>>()
            );
        }
        println!(
            "{route}: {} scenarios, {} steps, {} events, {} preemptions, finishes {:?}",
            tally.scenarios, tally.steps, tally.events, tally.preemptions, tally.finishes
        );
        total.add(tally);
    }
    println!(
        "total: {} scenarios, {} steps, {} events, {} preemptions, finishes {:?}",
        total.scenarios, total.steps, total.events, total.preemptions, total.finishes
    );
    assert!(total.scenarios > 0);
}

/// A request of `len` prompt tokens that runs `max_tokens` tokens.
fn plain_request(id: &str, seed: u64, len: u64, max_tokens: usize) -> EngineRequest {
    EngineRequest {
        id: id.to_owned(),
        prompt_token_ids: (0..len).map(|i| i64::from(seg_token(seed, i))).collect(),
        images: Vec::new(),
        params: SamplingParams::default(),
        stop: StopParams {
            max_tokens,
            eos_token_id: None,
            stop_token_ids: Vec::new(),
            min_tokens: 0,
            repetition: None,
        },
        prefix_cache_hit_limit: None,
        cache_salt: None,
        forced_output: Some(
            (0..max_tokens as u64 + 2)
                .map(|k| i64::from(out_token(seed, k)))
                .collect(),
        ),
        record: false,
    }
}

/// The 4x262K route's scheduler with `num_blocks` blocks.
fn route_scheduler(num_blocks: usize) -> (Scheduler, usize) {
    scheduler_of("4x262K", num_blocks)
}

fn scheduler_of(route: &str, num_blocks: usize) -> (Scheduler, usize) {
    let cfg = read_json(&golden_dir(RUN).join(route).join("config.json"));
    let (kv, settings) = configs(&cfg, num_blocks);
    let scheduler = Scheduler::new(golden_scheduler_config(&cfg, 0), kv, &settings).unwrap();
    (scheduler, usize_of(&cfg["max_model_len"]))
}

fn collect(tokens: &mut HashMap<String, Vec<i64>>, outputs: Vec<RequestOutput>) {
    for o in outputs {
        tokens
            .entry(o.request_id.clone())
            .or_default()
            .extend(&o.new_token_ids);
    }
}

#[test]
fn aborts_during_a_step_apply_before_its_output() {
    let (scheduler, max_model_len) = route_scheduler(667);
    let mut engine = EngineCore::new(scheduler, StandIn::default(), max_model_len);
    engine.add_request(plain_request("a", 1, 300, 8)).unwrap();
    engine.add_request(plain_request("b", 2, 300, 8)).unwrap();
    let mut rec = Recorder::default();
    let mut tokens: HashMap<String, Vec<i64>> = HashMap::new();
    // Until both decode.
    while tokens.get("a").map_or(0, Vec::len) < 2 {
        collect(&mut tokens, engine.step(&mut rec).unwrap().outputs);
    }
    let before = tokens["a"].len();
    rec.early = vec!["a".to_owned()];
    // The next step that takes an output back aborts `a` first.
    loop {
        let result = engine.step(&mut rec).unwrap();
        if rec.early.is_empty() {
            assert!(
                result.outputs.iter().all(|o| o.request_id != "a"),
                "an output of the aborted request"
            );
            collect(&mut tokens, result.outputs);
            break;
        }
        collect(&mut tokens, result.outputs);
    }
    assert!(engine.scheduler().request("a").is_none());
    while engine.has_work() {
        collect(&mut tokens, engine.step(&mut rec).unwrap().outputs);
    }
    assert_eq!(tokens["a"].len(), before, "tokens of a after its abort");
    let b: Vec<i64> = (0..8).map(|k| i64::from(out_token(2, k))).collect();
    assert_eq!(tokens["b"], b);
    let stand_in = engine.into_executor();
    assert!(stand_in.requests.is_empty());
    assert!(stand_in.gone.contains(&"a".to_owned()));
}

#[test]
fn the_engine_loop_serves_its_channels() {
    let (client, inbox, events) = engine_channels();
    // Everything is queued before the loop starts: it takes the commands
    // in order before its first step.
    assert!(client.add(plain_request("a", 1, 3000, 6)));
    assert!(client.add(plain_request("b", 2, 5000, 6)));
    assert!(client.add(plain_request("c", 3, 100, 6)));
    assert!(client.add(plain_request("a", 4, 10, 6)));
    assert!(client.add(plain_request("empty", 5, 0, 6)));
    assert!(client.abort(vec!["c".to_owned()]));
    drop(client);
    let runner = std::thread::spawn(move || {
        let (scheduler, max_model_len) = route_scheduler(667);
        let mut engine = EngineCore::new(scheduler, StandIn::default(), max_model_len);
        run_engine(&mut engine, &inbox).map(|()| engine.into_executor())
    });
    let mut tokens: HashMap<String, Vec<i64>> = HashMap::new();
    let mut finishes: HashMap<String, Vec<FinishReason>> = HashMap::new();
    let mut rejected = Vec::new();
    let mut last_stats = None;
    for event in events {
        match event {
            EngineEvent::Outputs(outputs) => {
                for o in outputs {
                    tokens
                        .entry(o.request_id.clone())
                        .or_default()
                        .extend(&o.new_token_ids);
                    if let Some(r) = o.finish_reason {
                        finishes.entry(o.request_id).or_default().push(r);
                    }
                }
            }
            EngineEvent::Stats(stats) => last_stats = Some(stats),
            EngineEvent::Rejected { request_id, error } => {
                rejected.push(request_id);
                assert!(!error.is_empty());
            }
        }
    }
    let stand_in = runner.join().unwrap().unwrap();
    assert!(stand_in.requests.is_empty());
    assert_eq!(rejected, ["a", "empty"]);
    let last_stats = last_stats.unwrap();
    assert_eq!((last_stats.running, last_stats.waiting), (0, 0));
    assert_eq!(last_stats.kv_cache_usage, 0.0);
    for (id, seed) in [("a", 1), ("b", 2)] {
        let want: Vec<i64> = (0..6).map(|k| i64::from(out_token(seed, k))).collect();
        assert_eq!(tokens[id], want, "{id}");
        assert_eq!(finishes[id], [FinishReason::Length], "{id}");
    }
    assert!(!tokens.contains_key("c") && !finishes.contains_key("c"));
}

/// A stand-in during whose first step two requests come in.
#[derive(Debug)]
struct Arrivals {
    inner: StandIn,
    client: Option<EngineClient>,
    /// The requests each step admitted, for the steps that did.
    admitted: Vec<Vec<String>>,
}

impl StepExecutor for Arrivals {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        if !plan.new.is_empty() {
            self.admitted
                .push(plan.new.iter().map(|new| new.id.clone()).collect());
        }
        if let Some(client) = self.client.take() {
            assert!(client.add(plain_request("b", 2, 300, 4)));
            assert!(client.add(plain_request("c", 3, 200, 4)));
        }
        self.inner.execute(plan)
    }
}

/// The route takes two requests at a time. `ahead` ends with its first
/// token, so in the reference both others start in the step after its output:
/// by the time they come in, it has planned as far as it can.
#[test]
fn requests_that_come_in_during_a_step_wait_for_its_output() {
    let (client, inbox, events) = engine_channels();
    assert!(client.add(plain_request("ahead", 1, 1500, 1)));
    let (scheduler, max_model_len) = scheduler_of("2x524K", 667);
    let stand_in = Arrivals {
        inner: StandIn::default(),
        client: Some(client),
        admitted: Vec::new(),
    };
    let mut engine = EngineCore::new(scheduler, stand_in, max_model_len);
    run_engine(&mut engine, &inbox).unwrap();
    drop(inbox);
    let mut tokens: HashMap<String, Vec<i64>> = HashMap::new();
    for event in events {
        if let EngineEvent::Outputs(outputs) = event {
            collect(&mut tokens, outputs);
        }
    }
    assert_eq!(
        engine.into_executor().admitted,
        [vec!["ahead"], vec!["b", "c"]]
    );
    for (id, seed, len) in [("ahead", 1, 1), ("b", 2, 4), ("c", 3, 4)] {
        let want: Vec<i64> = (0..len).map(|k| i64::from(out_token(seed, k))).collect();
        assert_eq!(tokens[id], want, "{id}");
    }
}

/// Counts the steps that ran.
#[derive(Debug, Default)]
struct Counting {
    inner: StandIn,
    ran: usize,
}

impl StepExecutor for Counting {
    fn execute(&mut self, plan: &StepPlan) -> Result<Vec<SampledRow>> {
        self.ran += 1;
        self.inner.execute(plan)
    }
}

/// A token leaves the engine when its step has run, not one step later.
#[test]
fn a_steps_output_leaves_before_the_next_step_runs() {
    let (scheduler, max_model_len) = route_scheduler(667);
    let mut engine = EngineCore::new(scheduler, Counting::default(), max_model_len);
    // The prompt takes two steps.
    engine.add_request(plain_request("a", 1, 3000, 5)).unwrap();
    let mut rec = Recorder::default();
    let mut ran = Vec::new();
    while engine.has_work() {
        let outputs = engine.step(&mut rec).unwrap().outputs;
        let ended = engine.scheduler().request("a").is_none();
        for output in outputs {
            assert_eq!(output.new_token_ids.len(), 1);
            assert_eq!(output.finish_reason.is_some(), ended);
            ran.push(engine.executor_mut().ran);
        }
    }
    assert_eq!(ran, [2, 3, 4, 5, 6]);
}

/// The engine's outputs through the text side: the stop string is only
/// known there, so the engine gets an abort.
#[test]
fn a_stop_string_ends_its_request_in_the_engine() {
    let dir = std::env::var("RUSTPORT_MODEL_DIR").expect("RUSTPORT_MODEL_DIR");
    let tokenizer = std::sync::Arc::new(Tokenizer::from_dir(Path::new(&dir)).unwrap());
    let (scheduler, max_model_len) = route_scheduler(667);
    let mut engine = EngineCore::new(scheduler, StandIn::default(), max_model_len);
    let mut processor = OutputProcessor::new(tokenizer.clone());
    let mut rec = Recorder::default();
    let mut answers: HashMap<String, Vec<vllm_text::RequestOutput>> = HashMap::new();
    let text = "One two three. STOP four five six seven eight nine ten eleven twelve";
    let forced: Vec<i64> = tokenizer
        .encode(text, false)
        .unwrap()
        .into_iter()
        .map(i64::from)
        .collect();
    let mut run = |id: &str, params: &OutputParams| {
        // Long enough for the prefix cache; the same prompt each time.
        let mut request = plain_request(id, 7, 5000, forced.len());
        request.forced_output = Some([&forced[..], &[0, 0]].concat());
        let prompt: Vec<u32> = (0..5000).map(|i| seg_token(7, i)).collect();
        for engine_id in processor.add_request(id, &prompt, params) {
            request.id = engine_id;
            engine.add_request(request.clone()).unwrap();
        }
        let mut num_tokens = 0;
        while engine.has_work() {
            let outputs = engine.step(&mut rec).unwrap().outputs;
            num_tokens += outputs.iter().map(|o| o.new_token_ids.len()).sum::<usize>();
            let outputs = outputs.into_iter().map(|o| o.into_engine_output().unwrap());
            let done = processor.process(outputs.collect());
            rec.early.extend(done.to_abort);
            for (id, output) in done.outputs {
                answers.entry(id).or_default().push(output);
            }
        }
        assert!(!processor.has_unfinished_requests());
        num_tokens
    };

    let stop = OutputParams {
        stream: true,
        stop: vec![" STOP".to_owned()],
        ..OutputParams::default()
    };
    let computed = run("stopped", &stop);
    assert!(computed < forced.len(), "the engine ran on: {computed}");
    let two = OutputParams {
        n: 2,
        ..OutputParams::default()
    };
    assert_eq!(run("whole", &two), 2 * forced.len());
    assert!(engine.into_executor().requests.is_empty());

    let pieces = &answers["stopped"];
    let shown: String = pieces.iter().map(|o| o.outputs[0].text.as_str()).collect();
    assert_eq!(shown, "One two three.");
    let (last, before) = pieces.split_last().unwrap();
    assert!(last.finished && before.iter().all(|o| !o.finished));
    assert_eq!(last.outputs[0].finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        last.outputs[0].stop_reason,
        Some(StopReason::String(" STOP".to_owned()))
    );
    assert_eq!(last.num_cached_tokens, 0);
    assert!(last.num_cache_creation_tokens > 0);

    let [whole] = &answers["whole"][..] else {
        panic!("without streaming there is one output");
    };
    assert!(whole.finished && whole.num_cached_tokens > 0);
    for (i, answer) in whole.outputs.iter().enumerate() {
        assert_eq!((answer.index, answer.text.as_str()), (i, text));
        assert_eq!(answer.finish_reason, Some(FinishReason::Length));
    }
    assert_eq!(whole.outputs.len(), 2);
}

/// Runs `requests` with a fresh engine; returns the schedule tape, each
/// request's tokens and what the driver saw.
fn taped_run(requests: Vec<PlacedRequest>) -> (Vec<u8>, HashMap<String, Vec<i64>>, ArrivalRun) {
    let (scheduler, max_model_len) = route_scheduler(667);
    let mut engine = EngineCore::new(scheduler, StandIn::default(), max_model_len);
    let mut bytes = Vec::new();
    let mut tape = TapeWriter::new(&mut bytes, None);
    tape.config(&TapeConfig {
        num_blocks: 667,
        prefix_caching: true,
        max_model_len,
        max_num_seqs: 4,
        max_num_batched_tokens: 4096,
        long_prefill_token_threshold: 0,
    });
    let mut tokens: HashMap<String, Vec<i64>> = HashMap::new();
    let run = run_arrivals(&mut engine, requests, &mut tape, |_, outputs, _| {
        collect(&mut tokens, outputs.to_vec());
        Ok(())
    })
    .unwrap();
    tape.finish().unwrap();
    assert!(engine.into_executor().requests.is_empty());
    (bytes, tokens, run)
}

#[test]
fn recorded_arrivals_repeat_the_schedule() {
    let request = |id: &str| match id {
        // `twin` finds the blocks of `long` cached, `late` comes to an idle
        // engine.
        "long" | "twin" => plain_request(id, 1, 9000, 40),
        "short" => plain_request(id, 2, 50, 70),
        "chunks" => plain_request(id, 3, 12_000, 5),
        _ => plain_request(id, 4, 300, 3),
    };
    let place = |id: &str, schedules, updates| PlacedRequest {
        schedules,
        updates,
        request: request(id),
    };
    let (tape, tokens, first) = taped_run(vec![
        place("long", 0, 0),
        place("short", 1, 0),
        place("chunks", 9, 8),
        place("twin", 30, 29),
        place("late", 100_000, 100_000),
    ]);
    assert_eq!(first.forced, ["late"], "let in once the engine was idle");
    let path = std::env::temp_dir().join(format!("rustport-tape-{}.jsonl", std::process::id()));
    std::fs::write(&path, &tape).unwrap();
    let read = ScheduleTape::read(&path);
    std::fs::remove_file(&path).unwrap();
    let read = read.unwrap();
    assert_eq!(read.config.num_blocks, 667);
    let places: Vec<(&str, u64, u64)> = read
        .arrivals
        .iter()
        .map(|a| (a.request_id.as_str(), a.schedules, a.updates))
        .collect();
    assert_eq!(
        places[..4],
        [
            ("long", 0, 0),
            ("short", 1, 0),
            ("chunks", 9, 8),
            ("twin", 30, 29)
        ]
    );
    assert_eq!(places[4], ("late", places[4].1, places[4].1), "idle");
    let replayed = |shift: u64| {
        read.arrivals
            .iter()
            .map(|a| {
                let shift = if a.request_id == "chunks" { shift } else { 0 };
                place(&a.request_id, a.schedules + shift, a.updates + shift)
            })
            .collect::<Vec<_>>()
    };
    let (again, same_tokens, second) = taped_run(replayed(0));
    assert!(second.forced.is_empty(), "{:?}", second.forced);
    assert_eq!(
        (second.schedules, second.updates),
        (first.schedules, first.updates)
    );
    assert_eq!(same_tokens, tokens);
    assert!(again == tape, "the repeated run's tape differs");
    // One step later is another schedule with the same tokens.
    let (shifted, same_tokens, _) = taped_run(replayed(1));
    assert!(shifted != tape, "a later arrival left no trace");
    assert_eq!(same_tokens, tokens);
}

/// Scenarios of route 4x262K on the ranks: aborts, continuations, edge
/// lengths, prefix hits at block junctions, prompt logprobs, a pool of 30
/// blocks (LRU), preemption with and without resumption, salts, stops and
/// twins in one step.
const RANK_SCENARIOS: [&str; 11] = [
    "aborts",
    "continuation",
    "edges",
    "junction",
    "logprobs",
    "lru",
    "preempt_queue@1024",
    "preempt_resume",
    "repeat_and_salt",
    "stops",
    "twins_same_step@512",
];

const RANK_SCENARIOS_NOCACHE: [&str; 4] =
    ["junction", "preempt_queue@1024", "preempt_resume", "stops"];

#[test]
fn ranks_run_the_engine_on_the_route() {
    on_the_ranks(
        "ranks_run_the_engine_on_the_route",
        "4x262K",
        FP8_KV_4X,
        &RANK_SCENARIOS,
    );
}

#[test]
fn ranks_run_the_engine_without_prefix_caching() {
    on_the_ranks(
        "ranks_run_the_engine_without_prefix_caching",
        "4x262K-nocache",
        Route {
            prefix_caching: false,
            ..FP8_KV_4X
        },
        &RANK_SCENARIOS_NOCACHE,
    );
}

/// The prompt logprobs of a request that asked for `n` of them: once, with
/// its first tokens, a row per prompt position after the first, each led
/// by the prompt token.
fn prompt_logprob_problems(
    id: &str,
    prompt: &[i64],
    n: i64,
    outputs: &[&RequestOutput],
) -> Vec<String> {
    let with: Vec<&PromptLogprobs> = outputs
        .iter()
        .filter_map(|o| o.prompt_logprobs.as_ref())
        .collect();
    let first = outputs.iter().position(|o| !o.new_token_ids.is_empty());
    let p = match (with.as_slice(), first) {
        ([p], Some(i)) if outputs[i].prompt_logprobs.is_some() => *p,
        _ => {
            return vec![format!(
                "{id}: prompt logprobs in {} outputs, first tokens in output {first:?}",
                with.len()
            )]
        }
    };
    let mut problems = Vec::new();
    let width = usize::try_from(n).expect("a count of prompt logprobs") + 1;
    if p.width != width || p.num_rows() + 1 != prompt.len() {
        problems.push(format!(
            "{id}: {} rows of {} columns for a prompt of {} tokens and {n} logprobs",
            p.num_rows(),
            p.width,
            prompt.len()
        ));
        return problems;
    }
    for r in 0..p.num_rows() {
        let lp = p.logprobs[r * width];
        if p.token_ids[r * width] != prompt[r + 1] || p.ranks[r] < 1 || lp.is_nan() || lp > 0.0 {
            problems.push(format!(
                "{id}: row {r}: token {} (prompt {}), rank {}, logprob {lp}",
                p.token_ids[r * width],
                prompt[r + 1],
                p.ranks[r]
            ));
            break;
        }
    }
    problems
}

/// Replays `scenarios` of `golden_route` with rank 0's engine core over
/// the runners of both ranks.
fn on_the_ranks(name: &str, golden_route: &str, route: Route, scenarios: &[&str]) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        // The pool is the server's, and so is the memory around it.
        cuda::default_to_expandable_segments()?;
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
        let blocks = KvBlockCount::Measured {
            gpu_memory_utilization: GPU_UTIL,
        };
        let (problems, sizing) = setup.with_sized_runner(blocks, |runner, sizing| {
            if group.rank() != 0 {
                serve_plans(group, runner)?;
                return Ok((Vec::new(), rank_line(sizing)));
            }
            let rdir = golden_dir(RUN).join(golden_route);
            let cfg = read_json(&rdir.join("config.json"));
            let caching = cfg["prefix_caching"].as_bool().unwrap();
            assert_eq!(caching, route.prefix_caching, "the runner's align mode");
            let max_model_len = usize_of(&cfg["max_model_len"]);
            let tokens = tokens_of(&cfg);
            let layout = KvLayout::new(&config, TpRank::new(0, WORLD)?, &route.kv_settings())?;
            // The request bodies: prompt logprobs from the first position
            // (the API sets no other start).
            let params = |raw: &Json, prompt_len: usize| {
                let mut body = json!({ "max_tokens": raw["max_tokens"] });
                if raw["prompt_logprob_start"].is_null() {
                    body["prompt_logprobs"] = raw["prompt_logprobs"].clone();
                }
                sampling.params(&body, prompt_len).unwrap()
            };
            let mut problems = Vec::new();
            let mut tally = Tally::default();
            let mut executor = RankExecutor::new(runner, group)?;
            for scenario in scenarios {
                let path = rdir.join(format!("{scenario}.json"));
                let golden = read_json(&path);
                let plan = KvPlan::Shared {
                    num_blocks: usize_of(&golden["num_blocks"]),
                };
                let (kv, settings) = kv_cache_config(&layout, plan)?;
                let pace = PrefillPace {
                    token_threshold: usize_of(&golden["threshold"]),
                    ..PrefillPace::OFF
                };
                let config = scheduler_config(&route, pace, None, None)?;
                let scheduler =
                    Scheduler::new(config, kv, &settings).map_err(|e| Error::new(e.to_string()))?;
                let start = Instant::now();
                let mut engine = EngineCore::new(scheduler, executor, max_model_len);
                let served = replay(&cfg, &path, &mut engine, &mut tally, &params);
                executor = engine.into_executor();
                let raw = golden["requests"].as_array().unwrap();
                let specs: Vec<Spec> = raw.iter().map(Spec::from_json).collect();
                for (spec, raw) in specs.iter().zip(raw) {
                    let outputs: Vec<&RequestOutput> =
                        served.iter().filter(|o| o.request_id == spec.id).collect();
                    match raw["prompt_logprobs"].as_i64() {
                        Some(n) if raw["prompt_logprob_start"].is_null() => {
                            let prompt: Vec<i64> = spec
                                .prompt(&specs, tokens.0, tokens.1)
                                .into_iter()
                                .map(i64::from)
                                .collect();
                            problems
                                .extend(prompt_logprob_problems(&spec.id, &prompt, n, &outputs));
                        }
                        _ => {
                            if outputs.iter().any(|o| o.prompt_logprobs.is_some()) {
                                problems.push(format!(
                                    "{scenario}: {}: prompt logprobs unasked",
                                    spec.id
                                ));
                            }
                        }
                    }
                }
                eprintln!(
                    "{golden_route}/{scenario}: {:.1} s; {}",
                    start.elapsed().as_secs_f64(),
                    memory_line(DEVICES[0])?
                );
            }
            executor.shutdown()?;
            eprintln!(
                "{golden_route}: {} scenarios, {} steps, {} events, {} preemptions, finishes {:?}",
                tally.scenarios, tally.steps, tally.events, tally.preemptions, tally.finishes
            );
            Ok((problems, rank_line(sizing)))
        })?;
        for line in group.all_gather_strings(&[sizing])?.concat() {
            if group.rank() == 0 {
                eprintln!("{golden_route}: {line}");
            }
        }
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

const GIB: f64 = (1u64 << 30) as f64;

/// A rank's pool, and how often its driver needed memory the allocator held.
fn rank_line(sizing: &KvSizing) -> String {
    format!(
        "{}; launches repeated for the driver's memory: {}",
        sizing_line(sizing),
        cuda::driver_memory_retries()
    )
}

/// The device's free memory and the caching allocator's counters (GiB).
fn memory_line(device: i32) -> Result<String> {
    let info = cuda::mem_get_info(device)?;
    let stats = cuda::memory_stats(device)?;
    Ok(format!(
        "free {:.2} GiB, allocated {:.2} (peak {:.2}), reserved {:.2} (peak {:.2})",
        info.free_bytes as f64 / GIB,
        stats.allocated_bytes as f64 / GIB,
        stats.allocated_peak_bytes as f64 / GIB,
        stats.reserved_bytes as f64 / GIB,
        stats.reserved_peak_bytes as f64 / GIB,
    ))
}

/// A rank's pool and memory profile on one line.
fn sizing_line(sizing: &KvSizing) -> String {
    match &sizing.profile {
        None => format!("{:?}", sizing.plan),
        Some(p) => format!(
            "{:?}; rank's count {}: total {:.2} GiB, free after the communicators {:.2}, \
             requested {:.2}, consumed {:.2}, peak headroom {:.2}, graphs {:.3}, \
             available {:.2} GiB, block {:.2} MiB",
            sizing.plan,
            p.num_blocks,
            p.total as f64 / GIB,
            p.init_free as f64 / GIB,
            p.requested as f64 / GIB,
            p.consumed as f64 / GIB,
            p.peak_headroom as f64 / GIB,
            p.graphs as f64 / GIB,
            p.available as f64 / GIB,
            p.page_bytes as f64 / (1u64 << 20) as f64,
        ),
    }
}

/// The launcher's images: up to 64 per request, of up to 1,048,576 pixels.
const IMAGES: ImageSettings = ImageSettings {
    per_prompt: 64,
    largest: [1, 64, 64],
    largest_tokens: 1024,
    profiled: true,
};

#[test]
fn ranks_measure_their_kv_blocks() {
    measured_blocks("ranks_measure_their_kv_blocks", Profiled::Target);
}

/// With the draft model, whose steps run in the profile, too. The reference
/// counts 538 to 539 blocks on these routes in mode `safe`
/// (docs/rust-port/FINDINGS-PHASE6.md, section 4).
#[test]
fn ranks_measure_their_kv_blocks_beside_a_draft() {
    measured_blocks(
        "ranks_measure_their_kv_blocks_beside_a_draft",
        Profiled::Draft,
    );
}

/// In mode `fast`, whose graphs take memory as well: the reference counts 520
/// to 538 blocks.
#[test]
fn ranks_measure_their_kv_blocks_beside_graphs() {
    measured_blocks(
        "ranks_measure_their_kv_blocks_beside_graphs",
        Profiled::Graphs(Mode::Fast),
    );
}

/// The reference counts 499 to 527 blocks in mode `normal`.
#[test]
fn ranks_measure_their_kv_blocks_beside_broken_graphs() {
    measured_blocks(
        "ranks_measure_their_kv_blocks_beside_broken_graphs",
        Profiled::Graphs(Mode::Normal),
    );
}

/// The reference counts 492 to 520 blocks in mode `aggressive`.
#[test]
fn ranks_measure_their_kv_blocks_beside_all_graphs() {
    measured_blocks(
        "ranks_measure_their_kv_blocks_beside_all_graphs",
        Profiled::Graphs(Mode::Aggressive),
    );
}

/// What takes memory beside the KV cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Profiled {
    /// The target model alone.
    Target,
    /// The draft model as well.
    Draft,
    /// Both with the CUDA graphs of the mode.
    Graphs(Mode),
}

/// The GiB that the graphs of a route take at most (measured: up to 0.33).
const MOST_FOR_GRAPHS: f64 = 0.35;

/// Every route is measured in processes of its own, as a server does it: what
/// the kernels of a route keep on the device stays until the process ends.
fn measured_blocks(name: &str, what: Profiled) {
    let with_draft = what != Profiled::Target;
    let mode = match what {
        Profiled::Graphs(mode) => mode,
        _ => Mode::Safe,
    };
    let beside_draft = |blocks: [usize; 4]| {
        let [on_1x, on_2x, on_3x, on_4x] = blocks;
        [
            (FP8_KV_1X, on_1x),
            (FP8_KV_2X, on_2x),
            (FP8_KV_3X, on_3x),
            (FP8_KV_4X, on_4x),
        ]
    };
    let routes = match what {
        Profiled::Target => [(FP8_KV, 0), (FP8_KV_2X, 0), (FP8_KV_3X, 0), (FP8_KV_4X, 0)],
        Profiled::Draft => beside_draft([538, 539, 539, 538]),
        Profiled::Graphs(Mode::Normal) => beside_draft([527, 508, 505, 499]),
        Profiled::Graphs(Mode::Aggressive) => beside_draft([520, 500, 496, 492]),
        Profiled::Graphs(_) => beside_draft([538, 537, 536, 520]),
    };
    let Some(measured_route) = case() else {
        let _gpus = support::gpus();
        for (route, _) in routes {
            let ended = run_case(name, route.name, Duration::from_secs(120));
            eprint!("{}", ended.stderr);
            assert!(
                ended.status.is_some_and(|s| s.success()),
                "{}: {:?} after {:?}",
                route.name,
                ended.status,
                ended.took
            );
        }
        return;
    };
    let lines = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        // As the server does.
        cuda::default_to_expandable_segments()?;
        let draft = match with_draft {
            false => None,
            true => Some(DraftSetup::open(&common::draft_model_dir(), DFLASH_DRAFTS)?),
        };
        let mut lines = Vec::new();
        for (route, with_drafts) in routes {
            if route.name != measured_route {
                continue;
            }
            let route = route.in_mode(mode, with_draft)?;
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
                images: Some(IMAGES),
                draft: draft.as_ref(),
            };
            let measured = KvBlockCount::Measured {
                gpu_memory_utilization: GPU_UTIL,
            };
            let start = Instant::now();
            let line = setup.with_sized_runner(measured, |runner, sizing| {
                let started = start.elapsed();
                // The graphs take what the profile kept free for them.
                let graphs = sizing.profile.as_ref().map_or(0, |p| p.graphs);
                assert_eq!(runner.has_graphs(), mode != Mode::Safe);
                assert_eq!(graphs > 0, mode != Mode::Safe, "{graphs} bytes");
                // All graphs of a rank share their memory. Of graphs that keep
                // what their steps handed on, those of four requests take
                // 0.44 GiB instead of 0.24.
                let in_gib = graphs as f64 / GIB;
                assert!(in_gib <= MOST_FOR_GRAPHS, "{in_gib:.3} GiB for graphs");
                let KvPlan::Shared { num_blocks } = sizing.plan else {
                    return Err(Error::new("a measured pool that is not shared"));
                };
                // The pool the rank got, and the reference's.
                let theirs = match route.kv_plan {
                    _ if with_draft => with_drafts,
                    KvPlan::Shared { num_blocks } => num_blocks,
                    KvPlan::Compact { .. } => {
                        return Err(Error::new("a route without a shared pool"))
                    }
                };
                assert_eq!(runner.kv_cache().plan(), sizing.plan);
                if let Some(p) = &sizing.profile {
                    let beside = p.consumed + p.peak_headroom + p.graphs;
                    assert_eq!(p.available, p.requested - beside);
                }
                // The graphs cost the port no block that the reference has.
                if mode != Mode::Safe {
                    assert!(num_blocks >= theirs, "{num_blocks} of {theirs} blocks");
                }
                // The profile's step fits beside the pool it left.
                runner.profile_run(&IMAGES.profile(&route)?)?;
                assert_eq!(runner.num_embedded_images(), 0);
                let layout = runner.kv_cache().layout();
                let all_fit = layout.check_concurrency(sizing.plan).is_ok();
                Ok(format!(
                    "{} rank {}: {num_blocks} blocks (reference {theirs}) for {} tokens, \
                         {} x {} {}; {}; {:.2} GiB free, ready after {:.1} s",
                    route.name,
                    group.rank(),
                    layout.capacity_tokens(sizing.plan)?,
                    route.max_num_seqs,
                    route.max_model_len,
                    if all_fit { "fit" } else { "do not fit" },
                    sizing_line(sizing),
                    cuda::mem_get_info(runner.runtime().device_index())?.free_bytes as f64 / GIB,
                    started.as_secs_f64(),
                ))
            })?;
            lines.push(line);
        }
        group.all_gather_strings(&lines)
    })
    .unwrap();
    for line in lines.concat() {
        eprintln!("{line}");
    }
}
