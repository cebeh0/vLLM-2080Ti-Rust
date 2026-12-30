// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Runs the port's scheduler through the reference's synthetic loads and
//! compares every step with the reference's (`kernels-aot/golden/
//! scheduler.py`, run `p5-scheduler-2`; with DFlash2 `p6-scheduler`).
//!
//! The test drives the engine core's loop with two steps in flight against
//! the driver's fake worker, as the golden did: requests arrive and are
//! aborted at the same loop iterations, the worker samples the same tokens
//! (from the request's seed and output index), and after every plan and
//! every output the port's plan, outputs, queues, per-request counters and
//! free blocks must equal the reference's. Nothing is taken from the
//! golden but the loads, which say with DFlash2 also how many drafts each step
//! accepts; the port plans every step itself.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` (`scripts/cargo-in-reference.sh` sets it).

mod common;

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};

use common::sched::{
    context, finished_status, outputs_json, plan_json, scheduler_config, state_json, DraftWorker,
    Spec, Tally, DRAFT_IMAGES_ROUTES, DRAFT_IMAGES_RUN, DRAFT_ROUTES, DRAFT_RUN, GROUP_POOL_ROUTES,
    GROUP_POOL_RUN, IMAGES_ROUTES, IMAGES_RUN, MUSE_IMAGES_ROUTES, MUSE_IMAGES_RUN, MUSE_ROUTES,
    MUSE_RUN, POOL_CACHE_IMAGES_RUN, POOL_CACHE_NODRAFT_RUN, POOL_CACHE_ROUTES, POOL_CACHE_RUN,
    ROUTES, RUN,
};
use common::{configs, golden_dir, group_counts, read_json, usize_of};
use serde_json::{json, Value as Json};
use vllm_core::{ModelRunnerOutput, RequestStatus, Scheduler, SchedulerOutput};

/// Runs one scenario and compares it event by event.
/// Whether two steps have the same outputs, whatever the order of the requests
/// that end with an error at the end of it: the reference keeps these in a
/// `set` of strings, whose order Python draws anew for each process.
fn same_outputs(ours: &Json, reference: &Json) -> bool {
    let sorted = |outputs: &Json| {
        let mut outputs = outputs.as_array().unwrap().clone();
        let first = (outputs.iter().rposition(|o| o[2] != "ERROR")).map_or(0, |at| at + 1);
        outputs[first..].sort_by_key(|o| o[0].to_string());
        outputs
    };
    sorted(ours) == sorted(reference)
}

fn replay(cfg: &Json, path: &Path, tally: &mut Tally) {
    let golden = read_json(path);
    let threshold = usize_of(&golden["threshold"]);
    let num_blocks = usize_of(&golden["num_blocks"]);
    let (mut kv, settings) = configs(cfg, num_blocks);
    kv.num_blocks_per_group = group_counts(&golden).or(kv.num_blocks_per_group);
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

    let images = sched.encoder_cache().size() > 0;
    let num_spec_tokens = sched.config().spec.as_ref().map(|spec| spec.num_tokens);
    let drafts = num_spec_tokens.is_some();
    let mut worker = DraftWorker::default();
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
            if value != &ev[key] && !(key == "outputs" && same_outputs(value, &ev[key])) {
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
                req_ids.push(id.clone());
                if drafts {
                    continue;
                }
                let req = sched.request(id).unwrap();
                if req.is_prefill_chunk {
                    sampled.push(Vec::new());
                    continue;
                }
                let k = req.num_output_tokens() + req.num_output_placeholders - 1;
                sampled.push(vec![spec_of(id).token(k, stop_token, eos_token)]);
            }
            if let Some(num_spec_tokens) = num_spec_tokens {
                let accept = |id: &str, step: usize| {
                    let pattern = &spec_of(id).accept;
                    pattern[step % pattern.len()]
                };
                let token = |id: &str, k| spec_of(id).token(k, stop_token, eos_token);
                sampled = worker.sample(&out, &sched, token, accept);
                for (id, rows) in &out.num_scheduled_drafts {
                    tally.cut_drafts += usize::from(*rows < num_spec_tokens);
                    tally.padded += (out.scheduled_new_reqs.iter())
                        .filter(|new| &new.req_id == id)
                        .count();
                }
                tally.skipped_drafts += usize::from(out.skip_drafts && !req_ids.is_empty());
            }
            check(json!({
                "ev": "schedule", "step": step, "out": plan_json(&out, images, drafts),
                "sampled": req_ids.iter().zip(&sampled).map(|(id, t)| json!([id, t])).collect::<Vec<_>>(),
                "state": state_json(&sched),
            }));
            tally.preemptions += out.preempted_req_ids.len();
            tally.images += (out.scheduled_encoder_inputs.iter())
                .map(|(_, inputs)| inputs.len())
                .sum::<usize>();
            for id in &out.preempted_req_ids {
                *preempted.entry(id.clone()).or_default() += 1;
            }
            let waits = |id: &str| {
                let is_prefill = sched.request(id).is_some_and(|r| r.is_prefill_chunk);
                is_prefill && !out.num_scheduled_tokens.iter().any(|(of, _)| of == id)
            };
            tally.held_back += usize::from(sched.running().iter().any(|id| waits(id)));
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
        let stale: HashSet<String> = (out.num_scheduled_tokens.iter())
            .filter(|(id, _)| (sched.request(id)).is_some_and(|r| r.num_stale_output_tokens > 0))
            .map(|(id, _)| id.clone())
            .collect();
        let outputs = sched
            .update_from_output(&out, &output)
            .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let outs = outputs_json(&outputs, drafts);
        tally.stale_stops += (outputs.iter())
            .filter(|o| o.finish_reason.is_some() && stale.contains(&o.request_id))
            .count();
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
            let status = finished_status(o.finish_reason);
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
    replay_routes(RUN, &ROUTES);
}

/// NVFP4 KV: every group has its own pool, which limits admission and
/// decoding on its own.
#[test]
fn scheduler_matches_reference_with_a_pool_per_group() {
    let total = replay_routes(GROUP_POOL_RUN, &GROUP_POOL_ROUTES);
    assert!(total.preemptions > 0, "no load reached a group's limit");
}

/// Requests with images: which embeddings a step computes and which the
/// worker drops, what has to wait for them, and images in the prefix cache.
#[test]
fn scheduler_matches_reference_with_images() {
    let total = replay_routes(IMAGES_RUN, &IMAGES_ROUTES);
    assert!(total.images > 0 && total.preemptions > 0);
    assert!(total.finishes.contains_key("FINISHED_ERROR"));
}

/// DFlash2: drafts accepted and rejected by given patterns, padded requests,
/// drafts cut at the model's length, preemptions with a step in flight, and
/// the long-prefill threshold.
#[test]
fn scheduler_matches_reference_with_drafts() {
    let total = replay_routes(DRAFT_RUN, &DRAFT_ROUTES);
    assert!(total.preemptions > 0 && total.stale_stops > 0);
    assert!(total.padded > 0 && total.cut_drafts > 0 && total.skipped_drafts > 0);
}

/// Images with DFlash2, which reads one token further than the step.
#[test]
fn scheduler_matches_reference_with_drafts_and_images() {
    let total = replay_routes(DRAFT_IMAGES_RUN, &DRAFT_IMAGES_ROUTES);
    assert!(total.images > 0 && total.preemptions > 0);
}

/// NVFP4 KV with prefix caching: every group looks for hits in its own pool,
/// which has room for one state more than the requests need. The prefills are
/// paced: at most every fourth step computes some while another request decodes.
#[test]
fn scheduler_matches_reference_with_prefix_caching_and_a_pool_per_group() {
    let total = replay_routes(POOL_CACHE_RUN, &POOL_CACHE_ROUTES);
    assert!(total.preemptions > 0 && total.padded > 0 && total.cut_drafts > 0);
    assert!(total.held_back > 0, "no prefill had to wait");
    let total = replay_routes(POOL_CACHE_IMAGES_RUN, &POOL_CACHE_ROUTES);
    assert!(total.images > 0);
    let total = replay_routes(POOL_CACHE_NODRAFT_RUN, &POOL_CACHE_ROUTES[1..]);
    assert!(total.preemptions > 0);
}

/// Muse Glimmer: groups with a sliding window, which give blocks back while a
/// request runs and shorten the prefix hits.
#[test]
fn scheduler_matches_reference_for_muse() {
    let total = replay_routes(MUSE_RUN, &MUSE_ROUTES);
    assert!(total.padded > 0 && total.cut_drafts > 0 && total.skipped_drafts > 0);
}

/// Its images have a token before and one after those of the embeddings.
#[test]
fn scheduler_matches_reference_for_muse_with_images() {
    let total = replay_routes(MUSE_IMAGES_RUN, &MUSE_IMAGES_ROUTES);
    assert!(total.images > 0 && total.finishes.contains_key("FINISHED_ERROR"));
}

/// Each running request has a row in the drafter's pass for every place it
/// writes: the token budget limits how many can run.
#[test]
fn the_drafters_rows_limit_the_running_requests() {
    let cfg = read_json(&golden_dir(DRAFT_RUN).join("4x262K").join("config.json"));
    let (kv, settings) = configs(&cfg, usize_of(&cfg["num_blocks"]));
    let mut config = scheduler_config(&cfg, 0);
    assert_eq!(config.max_num_seqs, 4);
    config.max_num_batched_tokens = 23;
    config.max_num_scheduled_tokens = None;
    let mut sched = Scheduler::new(config, kv, &settings).unwrap();
    assert_eq!(sched.max_num_active_reqs(), 2);
    for id in ["a", "b", "c"] {
        let stop = vllm_core::StopParams::max_tokens(9);
        let hasher = sched.kv_cache_manager().block_hasher();
        let request = vllm_core::Request::new(id, vec![5], stop, None, None, hasher);
        sched.add_request(request).unwrap();
    }
    let out = sched.schedule().unwrap();
    assert_eq!(out.num_scheduled_tokens.len(), 2);
    assert_eq!(sched.waiting().collect::<Vec<_>>(), ["c"]);
}

fn replay_routes(run: &str, routes: &[&str]) -> Tally {
    let dir = golden_dir(run);
    let mut total = Tally::default();
    for route in routes {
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
        println!("{route}: {}", tally.line());
        total.add(tally);
    }
    println!("total: {}", total.line());
    assert!(total.scenarios > 0);
    total
}
