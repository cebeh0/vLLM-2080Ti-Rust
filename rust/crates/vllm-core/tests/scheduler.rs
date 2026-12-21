// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Runs the port's scheduler through the reference's synthetic loads and
//! compares every step with the reference's (`kernels-aot/golden/
//! scheduler.py`, run `p5-scheduler`).
//!
//! The test drives the engine core's loop with two steps in flight against
//! the driver's fake worker, as the golden did: requests arrive and are
//! aborted at the same loop iterations, the worker samples the same tokens
//! (from the request's seed and output index), and after every plan and
//! every output the port's plan, outputs, queues, per-request counters and
//! free blocks must equal the reference's. Nothing is taken from the
//! golden but the loads; the port plans every step itself.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` (`scripts/cargo-in-reference.sh` sets it).

mod common;

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::path::{Path, PathBuf};

use common::{configs, golden_dir, ids_of, read_json, seg_token, splitmix64, usize_of};
use serde_json::{json, Value as Json};
use vllm_core::{
    prefix_cache_hit_limit, FinishReason, ModelRunnerOutput, RepetitionDetection, Request,
    RequestStatus, Scheduler, SchedulerConfig, SchedulerOutput, StopParams, StopReason,
};

const RUN: &str = "p5-scheduler";
const ROUTES: [&str; 5] = ["4x262K", "3x300K", "2x524K", "1x1M", "4x262K-nocache"];

/// `out_token` of the driver: the fake worker's `k`-th sampled token.
fn out_token(seed: u64, k: u64) -> u32 {
    (1000 + splitmix64((seed << 40) ^ k.wrapping_mul(0x9E37) ^ 0xAB_CDEF) % 100_000) as u32
}

/// A request of the load, as the driver specifies it.
struct Spec {
    id: String,
    segments: Vec<(u64, usize)>,
    max_tokens: usize,
    seed: u64,
    at: Option<usize>,
    after: Option<String>,
    salt: Option<String>,
    stop_at: Option<usize>,
    eos_at: Option<usize>,
    repeat: Option<(usize, usize)>,
    min_tokens: usize,
    repetition: Option<RepetitionDetection>,
    ignore_eos: bool,
    prompt_logprobs: bool,
    prompt_logprob_start: Option<usize>,
    abort_at: Option<usize>,
    /// The conversation so far: another request's prompt and its first
    /// sampled tokens precede the segments.
    prefix_of: Option<(String, usize)>,
}

fn opt_count(v: &Json) -> Option<usize> {
    (!v.is_null()).then(|| usize_of(v))
}

impl Spec {
    fn from_json(r: &Json) -> Self {
        let pair = |v: &Json| {
            let ids = ids_of(v);
            assert_eq!(ids.len(), 2, "{v}");
            (ids[0], ids[1])
        };
        Self {
            id: r["id"].as_str().unwrap().to_owned(),
            segments: r["segments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| {
                    let (seed, len) = pair(s);
                    (seed as u64, len)
                })
                .collect(),
            max_tokens: usize_of(&r["max_tokens"]),
            seed: r["seed"].as_u64().unwrap(),
            at: opt_count(&r["at"]),
            after: r["after"].as_str().map(str::to_owned),
            salt: r["salt"].as_str().map(str::to_owned),
            stop_at: opt_count(&r["stop_at"]),
            eos_at: opt_count(&r["eos_at"]),
            repeat: (!r["repeat"].is_null()).then(|| pair(&r["repeat"])),
            min_tokens: usize_of(&r["min_tokens"]),
            repetition: (!r["repetition"].is_null()).then(|| {
                let v = ids_of(&r["repetition"]);
                RepetitionDetection {
                    max_pattern_size: v[0],
                    min_pattern_size: v[1],
                    min_count: v[2],
                }
            }),
            ignore_eos: r["ignore_eos"].as_bool().unwrap(),
            prompt_logprobs: !r["prompt_logprobs"].is_null(),
            prompt_logprob_start: opt_count(&r["prompt_logprob_start"]),
            abort_at: opt_count(&r["abort_at"]),
            prefix_of: (!r["prefix_of"].is_null()).then(|| {
                let p = r["prefix_of"].as_array().unwrap();
                (p[0].as_str().unwrap().to_owned(), usize_of(&p[1]))
            }),
        }
    }

    /// The driver's `fake_token`.
    fn token(&self, k: usize, stop_token: u32, eos_token: u32) -> u32 {
        if self.stop_at == Some(k) {
            return stop_token;
        }
        if self.eos_at == Some(k) {
            return eos_token;
        }
        let k = match self.repeat {
            Some((from, period)) if k >= from => from + (k - from) % period,
            _ => k,
        };
        out_token(self.seed, k as u64)
    }

    /// The driver's `full_prompt`.
    fn prompt(&self, specs: &[Spec], stop_token: u32, eos_token: u32) -> Vec<u32> {
        let mut tokens = Vec::new();
        if let Some((rid, num_outputs)) = &self.prefix_of {
            let prev = specs.iter().find(|s| &s.id == rid).unwrap();
            tokens = prev.prompt(specs, stop_token, eos_token);
            tokens.extend((0..*num_outputs).map(|k| prev.token(k, stop_token, eos_token)));
        }
        tokens.extend(
            self.segments
                .iter()
                .flat_map(|&(seed, len)| (0..len as u64).map(move |i| seg_token(seed, i))),
        );
        tokens
    }

    fn request(
        &self,
        specs: &[Spec],
        sched: &Scheduler,
        stop_token: u32,
        eos_token: u32,
    ) -> Request {
        let prompt = self.prompt(specs, stop_token, eos_token);
        let stop = StopParams {
            max_tokens: self.max_tokens,
            eos_token_id: (!self.ignore_eos).then_some(eos_token),
            stop_token_ids: vec![stop_token],
            min_tokens: self.min_tokens,
            repetition: self.repetition,
        };
        // The driver sets `skip_reading_prefix_cache=False` with a first
        // scored row.
        let skip = self.prompt_logprob_start.map(|_| false);
        let limit = prefix_cache_hit_limit(self.prompt_logprobs, self.prompt_logprob_start, skip);
        Request::new(
            self.id.clone(),
            prompt,
            stop,
            self.salt.clone(),
            limit,
            sched.kv_cache_manager().block_hasher(),
        )
    }
}

fn status_name(s: RequestStatus) -> &'static str {
    match s {
        RequestStatus::Waiting => "WAITING",
        RequestStatus::Running => "RUNNING",
        RequestStatus::Preempted => "PREEMPTED",
        RequestStatus::FinishedStopped => "FINISHED_STOPPED",
        RequestStatus::FinishedLengthCapped => "FINISHED_LENGTH_CAPPED",
        RequestStatus::FinishedAborted => "FINISHED_ABORTED",
        RequestStatus::FinishedIgnored => "FINISHED_IGNORED",
        RequestStatus::FinishedError => "FINISHED_ERROR",
        RequestStatus::FinishedRepetition => "FINISHED_REPETITION",
    }
}

/// The driver's `summarize` of a plan.
fn plan_json(out: &SchedulerOutput) -> Json {
    json!({
        "tokens": out.num_scheduled_tokens.iter().map(|(id, n)| json!([id, n])).collect::<Vec<_>>(),
        "total": out.total_num_scheduled_tokens,
        "new": out.scheduled_new_reqs.iter().map(|r| {
            json!([r.req_id, r.block_ids, r.num_computed_tokens, r.prefill_token_ids.len()])
        }).collect::<Vec<_>>(),
        "cached": out.scheduled_cached_reqs.iter().map(|r| {
            json!([r.req_id, r.new_block_ids, r.num_computed_tokens, r.num_output_tokens])
        }).collect::<Vec<_>>(),
        "finished": out.finished_req_ids,
        "preempted": out.preempted_req_ids,
        "zero": out.new_block_ids_to_zero,
    })
}

/// The driver's `state` of the scheduler.
fn state_json(sched: &Scheduler) -> Json {
    let reqs: serde_json::Map<String, Json> = sched
        .requests()
        .map(|r| {
            (
                r.request_id.clone(),
                json!([
                    status_name(r.status),
                    r.num_tokens(),
                    r.num_computed_tokens,
                    r.num_in_flight_tokens,
                    r.num_output_placeholders,
                    r.num_stale_output_tokens,
                    r.num_preemptions,
                    r.is_prefill_chunk
                ]),
            )
        })
        .collect();
    json!({
        "running": sched.running(),
        "waiting": sched.waiting().collect::<Vec<_>>(),
        "reqs": reqs,
        "free": sched.kv_cache_manager().get_num_free_blocks(),
    })
}

fn stop_reason_json(r: Option<StopReason>) -> Json {
    match r {
        None => Json::Null,
        Some(StopReason::Token(t)) => json!(t),
        Some(StopReason::RepetitionDetected) => json!("repetition_detected"),
    }
}

/// The scheduler's settings as the golden's `config.json` records them;
/// what the port does not carry must be off.
fn scheduler_config(cfg: &Json, threshold: usize) -> SchedulerConfig {
    let s = &cfg["scheduler"];
    for (key, off) in [
        ("long_prefill_token_threshold_adaptive", json!(false)),
        ("policy", json!("FCFS")),
        ("cache_aware_window", json!(0)),
        ("local_prefill_interval", json!(1)),
        ("sm75_isolate_prefill", json!(false)),
        ("requires_kv_delivery", json!(false)),
        ("defer_block_free", json!(false)),
        ("num_sampled_tokens_per_step", json!(1)),
        ("decode_stagger", json!(1)),
        ("num_spec_tokens", json!(0)),
        ("num_lookahead_tokens", json!(0)),
        ("num_prefill_lookahead", json!(0)),
        ("prefix_replay_tokens", json!(0)),
        ("use_eagle_block_drop", json!(false)),
        ("mamba_partial_cache_hit", json!(false)),
        ("mamba_has_prefill_checkpoint_blocks", json!(false)),
        ("mamba_shared_prefix_checkpoint", json!(false)),
        ("num_hash_lookahead_tokens", json!(0)),
        ("long_prefill_token_threshold", json!(0)),
    ] {
        assert_eq!(s[key], off, "scheduler {key}");
    }
    assert_eq!(cfg["scheduler_cls"], "AsyncScheduler");
    assert_eq!(cfg["async_scheduling"], true);
    let max_num_seqs = usize_of(&s["max_num_running_reqs"]);
    let active = usize_of(&s["max_num_active_reqs"]);
    SchedulerConfig {
        max_num_seqs,
        max_num_active_seqs: (active != max_num_seqs).then_some(active),
        max_num_batched_tokens: usize_of(&s["max_num_batched_tokens"]),
        max_num_scheduled_tokens: Some(usize_of(&s["max_num_scheduled_tokens"])),
        long_prefill_token_threshold: threshold,
        enable_chunked_prefill: s["enable_chunked_prefill"].as_bool().unwrap(),
        scheduler_reserve_full_isl: s["scheduler_reserve_full_isl"].as_bool().unwrap(),
    }
}

#[derive(Debug, Default)]
struct Tally {
    scenarios: usize,
    steps: usize,
    events: usize,
    preemptions: usize,
    finishes: BTreeMap<String, usize>,
}

fn context(path: &Path, n: usize, ev: &Json) -> String {
    format!(
        "{} event {n} ({} step {})",
        path.display(),
        ev["ev"],
        ev.get("step").unwrap_or(&Json::Null)
    )
}

/// Runs one scenario and compares it event by event.
fn replay(cfg: &Json, path: &Path, tally: &mut Tally) {
    let golden = read_json(path);
    let threshold = usize_of(&golden["threshold"]);
    let num_blocks = usize_of(&golden["num_blocks"]);
    let (kv, settings) = configs(cfg, num_blocks);
    let mut sched = Scheduler::new(scheduler_config(cfg, threshold), kv, &settings)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let s = &cfg["scheduler"];
    assert_eq!(
        sched.max_num_active_reqs(),
        usize_of(&s["max_num_active_reqs"])
    );
    assert_eq!(
        sched.max_num_scheduled_tokens(),
        usize_of(&s["max_num_scheduled_tokens"])
    );
    let align = s["need_mamba_block_aligned_split"].as_bool().unwrap();
    assert_eq!(
        sched.mamba_align_block(),
        align.then(|| usize_of(&s["mamba_block_size"])),
        "Mamba align block"
    );
    let (stop_token, eos_token) = (
        usize_of(&s["stop_token"]) as u32,
        usize_of(&s["eos_token"]) as u32,
    );

    let specs: Vec<Spec> = golden["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(Spec::from_json)
        .collect();
    let spec_of = |id: &str| specs.iter().find(|s| s.id == id).unwrap();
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

    // Tokens each request emitted, and its preemptions.
    let mut emitted: HashMap<String, usize> = HashMap::new();
    let mut preempted: HashMap<String, usize> = HashMap::new();
    let mut added: Vec<String> = Vec::new();
    let mut finished: Vec<String> = Vec::new();
    let mut queue: VecDeque<(ModelRunnerOutput, SchedulerOutput, usize)> = VecDeque::new();
    let (mut it, mut step) = (0usize, 0usize);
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
            let req = spec.request(&specs, &sched, stop_token, eos_token);
            check(json!({
                "ev": "add", "req": spec.id, "num_tokens": req.num_tokens(),
                "hit_limit": req.prefix_cache_hit_limit,
            }));
            sched.add_request(req).unwrap();
            added.push(spec.id.clone());
        }
        while aborts.front().is_some_and(|(at, _)| *at <= it) {
            let (_, id) = aborts.pop_front().unwrap();
            assert!(added.contains(&id), "{id} aborted before it arrived");
            let done = sched
                .finish_requests(&[id.as_str()], RequestStatus::FinishedAborted)
                .unwrap();
            check(json!({ "ev": "abort", "req": id, "aborted": done }));
            if done.contains(&id) {
                finished.push(id.clone());
                check(json!({
                    "ev": "finished", "req": id, "status": "FINISHED_ABORTED",
                    "num_output_tokens": emitted.get(&id).copied().unwrap_or(0),
                    "num_preemptions": preempted.get(&id).copied().unwrap_or(0),
                }));
                *tally
                    .finishes
                    .entry("FINISHED_ABORTED".to_owned())
                    .or_default() += 1;
            }
        }
        it += 1;
        if sched.has_requests() {
            let out = sched
                .schedule()
                .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
            let mut req_ids = Vec::new();
            let mut sampled = Vec::new();
            for (id, _) in &out.num_scheduled_tokens {
                let req = sched.request(id).unwrap();
                req_ids.push(id.clone());
                if req.is_prefill_chunk {
                    sampled.push(Vec::new());
                    continue;
                }
                let k = req.num_output_tokens() + req.num_output_placeholders - 1;
                sampled.push(vec![spec_of(id).token(k, stop_token, eos_token)]);
            }
            check(json!({
                "ev": "schedule", "step": step, "out": plan_json(&out),
                "sampled": req_ids.iter().zip(&sampled).map(|(id, t)| json!([id, t])).collect::<Vec<_>>(),
                "state": state_json(&sched),
            }));
            tally.preemptions += out.preempted_req_ids.len();
            for id in &out.preempted_req_ids {
                *preempted.entry(id.clone()).or_default() += 1;
            }
            let executed = out.total_num_scheduled_tokens > 0;
            let output = if executed {
                ModelRunnerOutput {
                    req_ids,
                    sampled_token_ids: sampled,
                }
            } else {
                ModelRunnerOutput::default()
            };
            queue.push_front((output, out, step));
            step += 1;
            if queue.len() < 2 && (executed || sched.has_requests()) {
                continue;
            }
        } else if queue.is_empty() {
            if !pending.is_empty() || !aborts.is_empty() {
                continue;
            }
            break;
        }
        let (output, out, out_step) = queue.pop_back().unwrap();
        let outputs = sched
            .update_from_output(&out, &output)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let outs: Vec<Json> = outputs
            .iter()
            .map(|o| {
                json!([
                    o.request_id,
                    o.new_token_ids,
                    o.finish_reason.map(|r| format!("{r:?}").to_uppercase()),
                    stop_reason_json(o.stop_reason)
                ])
            })
            .collect();
        check(
            json!({ "ev": "update", "step": out_step, "outputs": outs, "state": state_json(&sched) }),
        );
        // Requests finished by this output, in the order they were added.
        for o in &outputs {
            if o.finish_reason.is_some() {
                finished.push(o.request_id.clone());
            }
        }
        for o in &outputs {
            *emitted.entry(o.request_id.clone()).or_default() += o.new_token_ids.len();
        }
        for id in &added {
            let Some(o) = outputs
                .iter()
                .find(|o| &o.request_id == id && o.finish_reason.is_some())
            else {
                continue;
            };
            let status = match (o.finish_reason, o.stop_reason) {
                (Some(FinishReason::Stop), _) => "FINISHED_STOPPED",
                (Some(FinishReason::Length), _) => "FINISHED_LENGTH_CAPPED",
                (Some(FinishReason::Repetition), _) => "FINISHED_REPETITION",
                other => panic!("{id}: unexpected finish {other:?}"),
            };
            check(json!({
                "ev": "finished", "req": id, "status": status,
                "num_output_tokens": emitted.get(id).copied().unwrap_or(0),
                "num_preemptions": preempted.get(id).copied().unwrap_or(0),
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
    tally.steps += step;
    tally.events += next;
}

#[test]
fn scheduler_matches_reference_step_sequences() {
    let dir = golden_dir(RUN);
    let mut total = Tally::default();
    for route in ROUTES {
        let rdir = dir.join(route);
        let cfg = read_json(&rdir.join("config.json"));
        let mut files: Vec<PathBuf> = std::fs::read_dir(&rdir)
            .unwrap_or_else(|e| panic!("{}: {e}", rdir.display()))
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "json") && !p.ends_with("config.json"))
            .collect();
        files.sort();
        let mut tally = Tally::default();
        for path in &files {
            replay(&cfg, path, &mut tally);
        }
        println!(
            "{route}: {} scenarios, {} steps, {} events, {} preemptions, finishes {:?}",
            tally.scenarios, tally.steps, tally.events, tally.preemptions, tally.finishes
        );
        total.scenarios += tally.scenarios;
        total.steps += tally.steps;
        total.events += tally.events;
        total.preemptions += tally.preemptions;
        for (k, v) in tally.finishes {
            *total.finishes.entry(k).or_default() += v;
        }
    }
    println!(
        "total: {} scenarios, {} steps, {} events, {} preemptions, finishes {:?}",
        total.scenarios, total.steps, total.events, total.preemptions, total.finishes
    );
    assert!(total.scenarios > 0);
}
