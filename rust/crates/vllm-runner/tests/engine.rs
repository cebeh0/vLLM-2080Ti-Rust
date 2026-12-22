// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The engine core (`vllm_runner::engine`) against the scheduler goldens of
//! `kernels-aot/golden/scheduler.py` (run `p5-scheduler`), without a GPU:
//! - the scheduler settings the engine derives from the runner's KV layout
//!   and the route equal those the reference recorded per route;
//! - every scenario run through the engine core gives the golden's events
//!   (plans, sampled tokens, scheduler states, outputs, finishes). A
//!   stand-in of the runner keeps the runner's request states from the
//!   plans alone (as the other ranks do) and emits the driver's fake
//!   tokens as forced outputs, in an order of its own; every plan passes
//!   the ranks' encoding first;
//! - aborts that arrive while a step runs apply before its output;
//! - the engine loop serves requests and aborts from its channels.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and the checkpoint's `config.json`
//! (`scripts/cargo-in-reference.sh` provides both).

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
#[path = "../../vllm-core/tests/common/mod.rs"]
mod golden;

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};

use golden::sched::{
    context, finished_status, out_token, outputs_json, plan_json,
    scheduler_config as golden_scheduler_config, state_json, Spec, Tally, ROUTES, RUN,
};
use golden::{configs, golden_dir, read_json, seg_token, usize_of};
use serde_json::{json, Value as Json};
use vllm_core::{
    EngineCoreOutput, FinishReason, ModelRunnerOutput, Scheduler, SchedulerOutput, StopParams,
};
use vllm_model::sampler::SamplingParams;
use vllm_model::{TextConfig, TpRank};
use vllm_runner::engine::{
    engine_channels, kv_cache_config, run_engine, scheduler_config, EngineCore, EngineEvent,
    EngineRequest, RequestOutput, StepExecutor, StepHooks,
};
use vllm_runner::kv_cache::{KvLayout, KvPlan};
use vllm_runner::plan::RankMessage;
use vllm_runner::route::{Route, FP8_KV, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X};
use vllm_runner::runner::{SampledRow, StepPlan};
use vllm_sys::{Error, Result};

/// The runner route of a golden route, and whether it caches prefixes.
fn route_of(name: &str) -> (Route, bool) {
    match name {
        "4x262K" => (FP8_KV_4X, true),
        "4x262K-nocache" => (FP8_KV_4X, false),
        "3x300K" => (FP8_KV_3X, true),
        "2x524K" => (FP8_KV_2X, true),
        "1x1M" => (FP8_KV, true),
        other => panic!("no runner route for {other}"),
    }
}

#[test]
fn scheduler_settings_follow_the_runner_layout() {
    let config = TextConfig::from_checkpoint(&common::model_dir()).unwrap();
    let dir = golden_dir(RUN);
    for name in ROUTES {
        let cfg = read_json(&dir.join(name).join("config.json"));
        let (route, caching) = route_of(name);
        assert_eq!(cfg["prefix_caching"], caching, "{name}: prefix caching");
        let num_blocks = usize_of(&cfg["num_blocks"]);
        let KvPlan::Shared { num_blocks: ours } = route.kv_plan else {
            panic!("{name}: the route has no shared pool");
        };
        assert_eq!(ours, num_blocks, "{name}: blocks of the route");
        let layout = KvLayout::new(
            &config,
            TpRank::new(0, 2).unwrap(),
            route.dcp_size,
            route.max_model_len,
            route.kv_cache_dtype,
        )
        .unwrap();
        let (kv, settings) = kv_cache_config(&layout, num_blocks, caching).unwrap();
        let (ref_kv, ref_settings) = configs(&cfg, num_blocks);
        assert_eq!(settings, ref_settings, "{name}: manager settings");
        assert_eq!(kv.num_blocks, ref_kv.num_blocks);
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
        let ours = scheduler_config(&route, 0).unwrap();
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
            RankMessage::decode(&RankMessage::Step(plan.clone()).encode()?)?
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
                token,
                own_token: token.unwrap_or(0),
                top_logprobs: None,
                record: None,
                prompt_logprobs: None,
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
    outputs: Vec<EngineCoreOutput>,
    preempted: HashMap<String, usize>,
    preemptions: usize,
    early: Vec<String>,
}

impl StepHooks for Recorder {
    fn early_aborts(&mut self) -> Vec<String> {
        std::mem::take(&mut self.early)
    }

    fn scheduled(
        &mut self,
        step: u64,
        plan: &SchedulerOutput,
        output: &ModelRunnerOutput,
        scheduler: &Scheduler,
    ) {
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
        self.events.push(json!({
            "ev": "schedule", "step": step, "out": plan_json(plan), "sampled": sampled,
            "state": state_json(scheduler),
        }));
        self.preemptions += plan.preempted_req_ids.len();
        for id in &plan.preempted_req_ids {
            *self.preempted.entry(id.clone()).or_default() += 1;
        }
    }

    fn updated(&mut self, step: u64, outputs: &[EngineCoreOutput], scheduler: &Scheduler) {
        self.events.push(json!({
            "ev": "update", "step": step, "outputs": outputs_json(outputs),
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

fn engine_request(spec: &Spec, specs: &[Spec], stop_token: u32, eos_token: u32) -> EngineRequest {
    EngineRequest {
        id: spec.id.clone(),
        prompt_token_ids: spec
            .prompt(specs, stop_token, eos_token)
            .into_iter()
            .map(i64::from)
            .collect(),
        params: SamplingParams::default(),
        stop: spec.stop_params(stop_token, eos_token),
        prefix_cache_hit_limit: spec.hit_limit(),
        cache_salt: spec.salt.clone(),
        forced_output: Some(forced(spec, stop_token, eos_token)),
        record: false,
    }
}

/// The scheduler of a golden scenario.
fn golden_scheduler(cfg: &Json, golden: &Json) -> Scheduler {
    let (kv, settings) = configs(cfg, usize_of(&golden["num_blocks"]));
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
fn replay<E: StepExecutor>(cfg: &Json, path: &Path, engine: &mut EngineCore<E>, tally: &mut Tally) {
    let golden = read_json(path);
    let (stop_token, eos_token) = tokens_of(cfg);
    let specs: Vec<Spec> = golden["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(Spec::from_json)
        .collect();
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
            let req = engine_request(spec, &specs, stop_token, eos_token);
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
            assert!(ours.logprobs.is_empty() && ours.prompt_logprobs.is_none());
        }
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
    assert!(pending.is_empty() && finished.len() == specs.len());
    tally.scenarios += 1;
    tally.steps += usize_of(&golden["stats"]["steps"]);
    tally.events += next;
    tally.preemptions += rec.preemptions;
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
    let dir = golden_dir(RUN);
    let mut total = Tally::default();
    for route in ROUTES {
        let rdir = dir.join(route);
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
            replay(&cfg, &path, &mut engine, &mut tally);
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
    let cfg = read_json(&golden_dir(RUN).join("4x262K").join("config.json"));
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
            EngineEvent::Rejected { request_id, error } => {
                rejected.push(request_id);
                assert!(!error.is_empty());
            }
        }
    }
    let stand_in = runner.join().unwrap().unwrap();
    assert!(stand_in.requests.is_empty());
    assert_eq!(rejected, ["a", "empty"]);
    for (id, seed) in [("a", 1), ("b", 2)] {
        let want: Vec<i64> = (0..6).map(|k| i64::from(out_token(seed, k))).collect();
        assert_eq!(tokens[id], want, "{id}");
        assert_eq!(finishes[id], [FinishReason::Length], "{id}");
    }
    assert!(!tokens.contains_key("c") && !finishes.contains_key("c"));
}
