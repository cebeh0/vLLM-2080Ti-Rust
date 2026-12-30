// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the scheduler replays share (`kernels-aot/golden/scheduler.py`):
//! the driver's requests and fake tokens, its summaries of plans and
//! scheduler states, and the scheduler settings of `config.json`. The
//! scheduler's replay (`tests/scheduler.rs`) and the engine's
//! (`vllm-runner/tests/engine.rs`) use them.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use serde_json::{json, Value as Json};
use vllm_core::kv::NewBlockIds;
use vllm_core::{
    prefix_cache_hit_limit, DraftMetricsLevel, EngineCoreOutput, FinishReason, KvCacheManager,
    PromptSpan, RepetitionDetection, Request, RequestStatus, Scheduler, SchedulerConfig,
    SchedulerOutput, SpecDecoding, StopParams, StopReason,
};

use super::{ids_of, seg_token, splitmix64, usize_of};

pub const RUN: &str = "p5-scheduler-2";
pub const ROUTES: [&str; 5] = ["4x262K", "3x300K", "2x524K", "1x1M", "4x262K-nocache"];

/// NVFP4 KV, a pool per group: the route, and with two sequences.
pub const GROUP_POOL_RUN: &str = "p5-scheduler-pools";
pub const GROUP_POOL_ROUTES: [&str; 2] = ["1x208K-nvfp4kv", "2x208K-nvfp4kv"];

/// Requests with images, on every route.
pub const IMAGES_RUN: &str = "p5-scheduler-images";
pub const IMAGES_ROUTES: [&str; 5] = [
    "4x262K",
    "2x524K",
    "1x1M",
    "4x262K-nocache",
    "2x208K-nvfp4kv",
];

/// The routes with DFlash2, and two that no profile has: their model length
/// is where the padding of a prefix hit does not fit anymore.
pub const DRAFT_RUN: &str = "p6-scheduler";
pub const DRAFT_ROUTES: [&str; 10] = [
    "4x262K",
    "3x300K",
    "2x524K",
    "4x262K-nocache",
    "1x1M",
    "1x420K-int4",
    "1x208K-nvfp4kv",
    "2x208K-nvfp4kv",
    "4x16136",
    "4x16137",
];

/// Requests with images and DFlash2.
pub const DRAFT_IMAGES_RUN: &str = "p6-scheduler-images";
pub const DRAFT_IMAGES_ROUTES: [&str; 5] =
    ["4x262K", "2x524K", "1x1M", "1x420K-int4", "1x208K-nvfp4kv"];

/// NVFP4 KV with prefix caching and paced prefills, as weicj's v0.3.8 runs it:
/// the profiles 1x1M and 2x524K, with DFlash2, with images and without drafts.
pub const POOL_CACHE_ROUTES: [&str; 2] = ["1x1M-nvfp4kv", "2x524K-nvfp4kv"];
pub const POOL_CACHE_RUN: &str = "p10-paced";
pub const POOL_CACHE_IMAGES_RUN: &str = "p10-paced-images";
pub const POOL_CACHE_NODRAFT_RUN: &str = "p10-paced-nodraft";

/// Muse Glimmer, whose cache has groups with a sliding window: with DFlash2 and
/// without, and without prefix caching; then the same with images.
pub const MUSE_RUN: &str = "p8-scheduler";
pub const MUSE_ROUTES: [&str; 3] = ["1x32K", "1x32K-nodraft", "1x32K-nocache"];
pub const MUSE_IMAGES_RUN: &str = "p8-scheduler-images";
pub const MUSE_IMAGES_ROUTES: [&str; 2] = ["1x32K", "1x32K-nodraft"];

/// The driver's `IMAGE_TOKEN`.
const IMAGE_TOKEN: u32 = 9;

/// `out_token` of the driver: the fake worker's `k`-th sampled token.
pub fn out_token(seed: u64, k: u64) -> u32 {
    (1000 + splitmix64((seed << 40) ^ k.wrapping_mul(0x9E37) ^ 0xAB_CDEF) % 100_000) as u32
}

/// A request of the load, as the driver specifies it.
pub struct Spec {
    pub id: String,
    pub segments: Vec<(u64, usize)>,
    pub max_tokens: usize,
    pub seed: u64,
    pub at: Option<usize>,
    pub after: Option<String>,
    pub salt: Option<String>,
    pub stop_at: Option<usize>,
    pub eos_at: Option<usize>,
    pub repeat: Option<(usize, usize)>,
    pub min_tokens: usize,
    pub repetition: Option<RepetitionDetection>,
    pub ignore_eos: bool,
    pub prompt_logprobs: bool,
    pub prompt_logprob_start: Option<usize>,
    pub abort_at: Option<usize>,
    /// The conversation so far: another request's prompt and its first
    /// sampled tokens precede the segments.
    pub prefix_of: Option<(String, usize)>,
    /// The images among the segments, their places from the first of these.
    pub images: Vec<PromptSpan>,
    /// How many drafts its successive steps accept, repeated.
    pub accept: Vec<usize>,
}

pub fn opt_count(v: &Json) -> Option<usize> {
    (!v.is_null()).then(|| usize_of(v))
}

impl Spec {
    pub fn from_json(r: &Json) -> Self {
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
            images: (r.get("images").and_then(Json::as_array).into_iter())
                .flatten()
                .map(|image| PromptSpan {
                    identifier: image[0].as_str().unwrap().into(),
                    offset: usize_of(&image[1]),
                    length: usize_of(&image[2]),
                    // Only the images of Muse Glimmer have one.
                    frame: image.get(3).map_or(0, usize_of),
                })
                .collect(),
            accept: r.get("accept").map(ids_of).unwrap_or_default(),
        }
    }

    /// The driver's `fake_token`.
    pub fn token(&self, k: usize, stop_token: u32, eos_token: u32) -> u32 {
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
    pub fn prompt(&self, specs: &[Spec], stop_token: u32, eos_token: u32) -> Vec<u32> {
        let mut tokens = Vec::new();
        if let Some((rid, num_outputs)) = &self.prefix_of {
            let prev = specs.iter().find(|s| &s.id == rid).unwrap();
            tokens = prev.prompt(specs, stop_token, eos_token);
            tokens.extend((0..*num_outputs).map(|k| prev.token(k, stop_token, eos_token)));
        }
        let start = tokens.len();
        tokens.extend(
            self.segments
                .iter()
                .flat_map(|&(seed, len)| (0..len as u64).map(move |i| seg_token(seed, i))),
        );
        for image in &self.images {
            tokens[start + image.offset..start + image.end()].fill(IMAGE_TOKEN);
        }
        tokens
    }

    /// The driver's `full_images`.
    pub fn all_images(&self, specs: &[Spec], stop_token: u32, eos_token: u32) -> Vec<PromptSpan> {
        let mut images = Vec::new();
        let mut start = 0;
        if let Some((rid, num_outputs)) = &self.prefix_of {
            let prev = specs.iter().find(|s| &s.id == rid).unwrap();
            images = prev.all_images(specs, stop_token, eos_token);
            start = prev.prompt(specs, stop_token, eos_token).len() + num_outputs;
        }
        images.extend(self.images.iter().map(|image| PromptSpan {
            offset: start + image.offset,
            ..image.clone()
        }));
        images
    }

    /// What the driver's request checks for a stop.
    pub fn stop_params(&self, stop_token: u32, eos_token: u32) -> StopParams {
        StopParams {
            max_tokens: self.max_tokens,
            eos_token_id: (!self.ignore_eos).then_some(eos_token),
            stop_token_ids: vec![stop_token],
            min_tokens: self.min_tokens,
            repetition: self.repetition,
        }
    }

    /// The request's prefix-cache limit: the driver sets
    /// `skip_reading_prefix_cache=False` with a first scored row.
    pub fn hit_limit(&self) -> Option<usize> {
        let skip = self.prompt_logprob_start.map(|_| false);
        prefix_cache_hit_limit(self.prompt_logprobs, self.prompt_logprob_start, skip)
    }

    pub fn request(
        &self,
        specs: &[Spec],
        sched: &Scheduler,
        stop_token: u32,
        eos_token: u32,
    ) -> Request {
        Request::new(
            self.id.clone(),
            self.prompt(specs, stop_token, eos_token),
            self.stop_params(stop_token, eos_token),
            self.salt.clone(),
            self.hit_limit(),
            sched.kv_cache_manager().block_hasher(),
        )
        .with_images(self.all_images(specs, stop_token, eos_token))
    }
}

/// The driver's fake worker with drafts: it samples one token more than the
/// drafts it accepts.
#[derive(Debug, Default)]
pub struct DraftWorker {
    /// The tokens sampled so far, and the steps that verified drafts.
    produced: HashMap<String, usize>,
    verified: HashMap<String, usize>,
    /// The requests its last step made drafts for.
    drafted: HashSet<String>,
}

impl DraftWorker {
    /// The tokens of the plan's rows, in plan order.
    pub fn sample(
        &mut self,
        out: &SchedulerOutput,
        sched: &Scheduler,
        token: impl Fn(&str, usize) -> u32,
        accept: impl Fn(&str, usize) -> usize,
    ) -> Vec<Vec<u32>> {
        for id in &out.preempted_req_ids {
            self.drafted.remove(id);
        }
        let mut rows = Vec::new();
        for (id, _) in &out.num_scheduled_tokens {
            if sched.request(id).unwrap().is_prefill_chunk {
                rows.push(Vec::new());
                continue;
            }
            let drafts = (out.num_scheduled_drafts.iter())
                .find(|(of, _)| of == id)
                .map_or(0, |(_, n)| *n);
            let mut accepted = 0;
            if drafts > 0 && self.drafted.contains(id) {
                let step = self.verified.entry(id.clone()).or_default();
                accepted = accept(id, *step).min(drafts);
                *step += 1;
            }
            if out.skip_drafts {
                self.drafted.remove(id);
            } else {
                self.drafted.insert(id.clone());
            }
            let first = self.produced.entry(id.clone()).or_default();
            rows.push((*first..=*first + accepted).map(|k| token(id, k)).collect());
            *first += 1 + accepted;
        }
        rows
    }
}

/// The status of a request that finished with `reason`.
pub fn finished_status(reason: Option<FinishReason>) -> &'static str {
    match reason {
        Some(FinishReason::Stop) => "FINISHED_STOPPED",
        Some(FinishReason::Length) => "FINISHED_LENGTH_CAPPED",
        Some(FinishReason::Repetition) => "FINISHED_REPETITION",
        Some(FinishReason::Abort) => "FINISHED_ABORTED",
        Some(FinishReason::Error) => "FINISHED_ERROR",
        other => panic!("unexpected finish {other:?}"),
    }
}

/// The driver's summary of a step's outputs, with the counts of the drafts if
/// there are any.
pub fn outputs_json(outputs: &[EngineCoreOutput], drafts: bool) -> Vec<Json> {
    outputs
        .iter()
        .map(|o| {
            let mut output = json!([
                o.request_id,
                o.new_token_ids,
                o.finish_reason.map(|r| format!("{r:?}").to_uppercase()),
                stop_reason_json(o.stop_reason),
                o.prefill_stats.map(|s| [
                    s.num_prompt_tokens,
                    s.num_cached_tokens,
                    s.num_cache_creation_tokens,
                ]),
            ]);
            if drafts {
                let metrics = o.draft_metrics.as_ref().map(|m| {
                    json!([
                        m.histogram,
                        m.num_draft_tokens,
                        m.per_step_accepted,
                        m.per_step_drafted
                    ])
                });
                output.as_array_mut().unwrap().push(json!(metrics));
            }
            output
        })
        .collect()
}

pub fn status_name(s: RequestStatus) -> &'static str {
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

/// The driver's `summarize` of a plan, with what it says of images and of
/// drafts if the load has any.
pub fn plan_json(out: &SchedulerOutput, images: bool, drafts: bool) -> Json {
    let mut plan = json!({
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
        "zero": out.new_block_ids_to_zero.as_ref().map(zero_json),
    });
    if images {
        plan["encoder"] = json!(out.scheduled_encoder_inputs);
        plan["free_encoder"] = (out.free_encoder_mm_hashes.iter().map(|hash| &**hash)).collect();
    }
    if drafts {
        plan["drafts"] = json!(out.num_scheduled_drafts);
        plan["skip_drafts"] = json!(out.skip_drafts);
    } else {
        assert!(out.num_scheduled_drafts.is_empty() && !out.skip_drafts);
    }
    plan
}

/// The blocks to zero: a list, or with a pool per group one per group that
/// has any, by the group's number.
fn zero_json(ids: &NewBlockIds) -> Json {
    match ids {
        NewBlockIds::Shared(ids) => json!(ids),
        NewBlockIds::PerGroup(groups) => groups
            .iter()
            .map(|(g, ids)| (g.to_string(), json!(ids)))
            .collect::<serde_json::Map<String, Json>>()
            .into(),
    }
}

/// The free blocks of the shared pool, or of every group's.
fn free_json(mgr: &KvCacheManager) -> Json {
    if mgr.config().num_blocks_per_group.is_none() {
        return json!(mgr.get_num_free_blocks());
    }
    let pools = mgr.snapshot().pools;
    let free: Vec<usize> = pools.iter().map(|p| p.free_order.len()).collect();
    assert_eq!(free.iter().sum::<usize>(), mgr.get_num_free_blocks());
    json!(free)
}

/// The driver's `state` of the scheduler, with the encoder cache and the
/// drafts if there are any.
pub fn state_json(sched: &Scheduler) -> Json {
    let drafts = sched.config().spec.is_some();
    let reqs: serde_json::Map<String, Json> = sched
        .requests()
        .map(|r| {
            let mut state = json!([
                status_name(r.status),
                r.num_tokens(),
                r.num_computed_tokens,
                r.num_in_flight_tokens,
                r.num_output_placeholders,
                r.num_stale_output_tokens,
                r.num_preemptions,
                r.is_prefill_chunk
            ]);
            if drafts {
                state.as_array_mut().unwrap().push(json!(r.num_spec_tokens));
            }
            (r.request_id.clone(), state)
        })
        .collect();
    let mut state = json!({
        "running": sched.running(),
        "waiting": sched.waiting().collect::<Vec<_>>(),
        "reqs": reqs,
        "free": free_json(sched.kv_cache_manager()),
    });
    let cache = sched.encoder_cache();
    if cache.size() > 0 {
        let (free, reclaimable) = cache.space();
        state["encoder"] = json!([free, reclaimable, cache.freeable().collect::<Vec<_>>()]);
    }
    if drafts {
        let totals = &sched.totals().drafts;
        state["verified"] = json!([
            totals.num_drafts,
            totals.num_draft_tokens,
            totals.num_accepted_tokens,
            totals.num_accepted_tokens_per_pos,
        ]);
    }
    state
}

pub fn stop_reason_json(r: Option<StopReason>) -> Json {
    match r {
        None => Json::Null,
        Some(StopReason::Token(t)) => json!(t),
        Some(StopReason::RepetitionDetected) => json!("repetition_detected"),
    }
}

/// The scheduler's settings as the golden's `config.json` records them;
/// what the port does not carry must be off.
pub fn scheduler_config(cfg: &Json, threshold: usize) -> SchedulerConfig {
    let s = &cfg["scheduler"];
    // The settings of v0.3.8's launcher, for every model.
    let paced = s["local_prefill_interval"] == 4;
    for (key, off) in [
        ("long_prefill_token_threshold_adaptive", json!(false)),
        ("policy", json!("FCFS")),
        ("cache_aware_window", json!(0)),
        ("sm75_isolate_prefill", json!(false)),
        ("requires_kv_delivery", json!(false)),
        ("defer_block_free", json!(false)),
        ("num_sampled_tokens_per_step", json!(1)),
        ("decode_stagger", json!(1)),
        ("prefix_replay_tokens", json!(0)),
        ("use_eagle_block_drop", json!(false)),
        ("mamba_partial_cache_hit", json!(false)),
        ("mamba_has_prefill_checkpoint_blocks", json!(false)),
        ("mamba_shared_prefix_checkpoint", json!(false)),
        ("num_hash_lookahead_tokens", json!(0)),
    ] {
        assert_eq!(s[key], off, "scheduler {key}");
    }
    assert_eq!(cfg["scheduler_cls"], "AsyncScheduler");
    assert_eq!(cfg["async_scheduling"], true);
    let images = |key: &str| s.get(key).map_or(0, usize_of);
    let max_num_seqs = usize_of(&s["max_num_running_reqs"]);
    let active = usize_of(&s["max_num_active_reqs"]);
    // The drafter, and what the launcher sets with it.
    let num_spec_tokens = usize_of(&s["num_spec_tokens"]);
    let spec = (num_spec_tokens > 0)
        .then(|| SpecDecoding::dflash(num_spec_tokens, DraftMetricsLevel::Detailed));
    let (lookahead, prefill_lookahead) = match &spec {
        Some(spec) => {
            assert_eq!(s["spec_decode_metrics_level"], "detailed");
            assert_eq!(s["can_skip_drafts"], true);
            (spec.num_lookahead_tokens, spec.num_prefill_lookahead_tokens)
        }
        None => (0, 0),
    };
    let long_prefill = match max_num_seqs {
        _ if paced => 128,
        2.. if spec.is_some() => 2560,
        _ => 0,
    };
    assert_eq!(s["num_lookahead_tokens"], lookahead);
    assert_eq!(s["num_prefill_lookahead"], prefill_lookahead);
    assert_eq!(s["long_prefill_token_threshold"], long_prefill);
    SchedulerConfig {
        max_num_seqs,
        max_num_active_seqs: (active != max_num_seqs).then_some(active),
        max_num_batched_tokens: usize_of(&s["max_num_batched_tokens"]),
        max_num_scheduled_tokens: Some(usize_of(&s["max_num_scheduled_tokens"])),
        long_prefill_token_threshold: threshold,
        prefill_schedule_interval: usize_of(&s["local_prefill_interval"]),
        enable_chunked_prefill: s["enable_chunked_prefill"].as_bool().unwrap(),
        scheduler_reserve_full_isl: s["scheduler_reserve_full_isl"].as_bool().unwrap(),
        max_num_encoder_input_tokens: images("max_num_encoder_input_tokens"),
        encoder_cache_size: images("encoder_cache_size"),
        spec,
    }
}

#[derive(Debug, Default)]
pub struct Tally {
    pub scenarios: usize,
    pub steps: usize,
    pub events: usize,
    pub preemptions: usize,
    /// Images computed.
    pub images: usize,
    /// Steps without a prefill that had begun.
    pub held_back: usize,
    /// Requests that joined a step padded to the rows of a decode.
    pub padded: usize,
    /// Decodes with fewer drafts than the drafter makes.
    pub cut_drafts: usize,
    /// Steps after which no drafts were made.
    pub skipped_drafts: usize,
    /// Requests that ended with the output of a step before a preemption.
    pub stale_stops: usize,
    pub finishes: BTreeMap<String, usize>,
}

impl Tally {
    pub fn line(&self) -> String {
        format!(
            "{} scenarios, {} steps, {} events, {} preemptions, {} images, {} with a \
             prefill held back, {} padded, \
             {} with fewer drafts, {} steps without drafting, {} stale stops, finishes {:?}",
            self.scenarios,
            self.steps,
            self.events,
            self.preemptions,
            self.images,
            self.held_back,
            self.padded,
            self.cut_drafts,
            self.skipped_drafts,
            self.stale_stops,
            self.finishes
        )
    }

    pub fn add(&mut self, other: Tally) {
        self.scenarios += other.scenarios;
        self.steps += other.steps;
        self.events += other.events;
        self.preemptions += other.preemptions;
        self.images += other.images;
        self.held_back += other.held_back;
        self.padded += other.padded;
        self.cut_drafts += other.cut_drafts;
        self.skipped_drafts += other.skipped_drafts;
        self.stale_stops += other.stale_stops;
        for (k, v) in other.finishes {
            *self.finishes.entry(k).or_default() += v;
        }
    }
}

pub fn context(path: &Path, n: usize, ev: &Json) -> String {
    format!(
        "{} event {n} ({} step {})",
        path.display(),
        ev["ev"],
        ev.get("step").unwrap_or(&Json::Null)
    )
}
