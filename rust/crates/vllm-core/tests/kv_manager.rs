// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the reference's KV-cache manager on the port's
//! (`kernels-aot/golden/kv_manager.py`): run `p5-kv-manager` without
//! speculative decoding, run `p6-kv-manager` with a DFlash2 draft (seven
//! drafts per step, blocks of 2 304 tokens, the draft's sliding window),
//! with prefix caching over one pool and, on the NVFP4-KV routes, without
//! it and with a pool per group. Run `p10-paced-kv-manager` has both,
//! prefix caching and a pool per group. Run `p8-kv-manager` is Muse
//! Glimmer's: blocks of 64 tokens in groups with and without a sliding
//! window.
//!
//! The golden drove the reference's scheduler over synthetic loads and
//! logged every call it made on the manager: the request's state before the
//! call, the arguments, the result and the free blocks after it, and at
//! each step's start the free queue, the referenced and cached blocks and
//! every group manager's bookkeeping. The replay rebuilds the requests from
//! their prompt segments, sets their state as logged, makes the same calls
//! on the port's manager and compares everything: hit lengths, block lists,
//! the free queue's order, reference counts and the `align` state.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` (`scripts/cargo-in-reference.sh` sets it).

mod common;

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use common::{
    configs, golden_dir, group_counts, ids_of, opt_usize, read_json, seg_token, usize_of,
};
use serde_json::{json, Value as Json};
use vllm_core::kv::{AllocateArgs, KvCacheManager, ManagerSnapshot, NewBlockIds};
use vllm_core::{Request, RequestStatus, StopParams};

/// The routes of a run with their scenario counts.
const RUN: &str = "p5-kv-manager";
const ROUTES: [(&str, usize); 5] = [
    ("4x262K", 8),
    ("3x300K", 8),
    ("2x524K", 8),
    ("1x1M", 8),
    ("4x262K-nocache", 8),
];
const DRAFT_RUN: &str = "p6-kv-manager";
/// The last two are the profile 1x1M with larger step budgets than any
/// profile has, so that a chunk spans several blocks.
const DRAFT_ROUTES: [(&str, usize); 10] = [
    ("4x262K", 26),
    ("3x300K", 26),
    ("2x524K", 26),
    ("1x1M", 22),
    ("1x420K-int4", 22),
    ("4x262K-nocache", 26),
    ("1x208K-nvfp4kv", 21),
    ("2x208K-nvfp4kv", 24),
    ("1x1M-batch9216", 23),
    ("1x1M-batch23040", 23),
];

/// NVFP4 KV with prefix caching (weicj's v0.3.8).
const POOL_CACHE_RUN: &str = "p10-paced-kv-manager";
const POOL_CACHE_ROUTES: [(&str, usize); 2] = [("1x1M-nvfp4kv", 21), ("2x524K-nvfp4kv", 24)];

const MUSE_RUN: &str = "p8-kv-manager";
const MUSE_ROUTES: [(&str, usize); 3] =
    [("1x32K", 27), ("1x32K-nodraft", 13), ("1x32K-nocache", 27)];

fn groups_of(v: &Json) -> Vec<Vec<usize>> {
    v["blocks"].as_array().unwrap().iter().map(ids_of).collect()
}

fn blocks_json(groups: &[Vec<usize>]) -> Json {
    json!({ "blocks": groups })
}

fn status_of(name: &str) -> RequestStatus {
    match name {
        "WAITING" => RequestStatus::Waiting,
        "RUNNING" => RequestStatus::Running,
        "PREEMPTED" => RequestStatus::Preempted,
        "FINISHED_STOPPED" => RequestStatus::FinishedStopped,
        "FINISHED_LENGTH_CAPPED" => RequestStatus::FinishedLengthCapped,
        "FINISHED_ABORTED" => RequestStatus::FinishedAborted,
        "FINISHED_IGNORED" => RequestStatus::FinishedIgnored,
        "FINISHED_ERROR" => RequestStatus::FinishedError,
        other => panic!("request status {other} is not carried by the port"),
    }
}

/// The golden's `pool_state` of the port's manager.
fn pool_json(snap: &ManagerSnapshot, cfg: &Json) -> Json {
    let managers: Vec<Json> = snap
        .groups
        .iter()
        .zip(cfg["groups"].as_array().unwrap())
        .map(|(g, c)| {
            let reqs: serde_json::Map<String, Json> = g
                .requests
                .iter()
                .map(|(rid, r)| {
                    let mut rec = json!({ "blocks": r.blocks, "cached": r.num_cached_blocks });
                    if let Some(allocated) = r.allocated {
                        rec["last_state"] = json!(r.last_state_block_idx);
                        rec["retired"] = json!(r.num_retired_blocks);
                        rec["allocated"] = json!(allocated);
                    }
                    (rid.clone(), rec)
                })
                .collect();
            let mut rec = json!({ "cls": c["manager"], "reqs": reqs });
            if let Some(n) = g.cached_this_step {
                rec["cached_this_step"] = json!(n);
            }
            rec
        })
        .collect();
    let pools: Vec<Json> = snap
        .pools
        .iter()
        .map(|pool| {
            let blocks: Vec<Json> = pool
                .blocks
                .iter()
                .map(|&(id, r, t)| json!([id, r, t]))
                .collect();
            json!({ "free_order": pool.free_order, "blocks": blocks })
        })
        .collect();
    json!({ "pools": pools, "managers": managers })
}

/// Compares the pools (the golden's one pool, or its `pools` with one per
/// group) and the managers' bookkeeping.
fn compare_state(ours: &Json, golden: &Json, ctx: &str) {
    let pools = ours["pools"].as_array().unwrap();
    match golden.get("pools") {
        None => {
            assert_eq!(pools.len(), 1, "{ctx}: pools");
            compare_pool(&pools[0], golden, ctx);
        }
        Some(golden) => {
            let golden = golden.as_array().unwrap();
            assert_eq!(pools.len(), golden.len(), "{ctx}: pools");
            for (g, (o, r)) in pools.iter().zip(golden).enumerate() {
                compare_pool(o, r, &format!("{ctx}, pool {g}"));
            }
        }
    }
    compare_managers(ours, golden, ctx);
}

fn compare_pool(ours: &Json, golden: &Json, ctx: &str) {
    let (a, b) = (ids_of(&ours["free_order"]), ids_of(&golden["free_order"]));
    if a != b {
        let at = a
            .iter()
            .zip(&b)
            .position(|(x, y)| x != y)
            .unwrap_or(a.len().min(b.len()));
        panic!(
            "{ctx}: free queue differs at {at} (port {} blocks, reference {}): port {:?}, reference {:?}",
            a.len(),
            b.len(),
            &a[at..(at + 8).min(a.len())],
            &b[at..(at + 8).min(b.len())]
        );
    }
    assert_eq!(
        ours["blocks"], golden["blocks"],
        "{ctx}: referenced and cached blocks"
    );
}

fn compare_managers(ours: &Json, golden: &Json, ctx: &str) {
    let (om, gm) = (
        ours["managers"].as_array().unwrap(),
        golden["managers"].as_array().unwrap(),
    );
    assert_eq!(om.len(), gm.len(), "{ctx}: groups");
    for (g, (o, r)) in om.iter().zip(gm).enumerate() {
        // Request order is the reference's dict order; compare as maps.
        let ours: BTreeMap<_, _> = o["reqs"].as_object().unwrap().iter().collect();
        let theirs: BTreeMap<_, _> = r["reqs"].as_object().unwrap().iter().collect();
        assert_eq!(ours, theirs, "{ctx}: group {g} requests");
        assert_eq!(o["cls"], r["cls"], "{ctx}: group {g} manager");
        assert_eq!(
            o.get("cached_this_step"),
            r.get("cached_this_step"),
            "{ctx}: group {g} states cached this step"
        );
    }
}

#[derive(Debug, Default)]
struct Tally {
    ops: usize,
    hits: usize,
    hit_tokens: usize,
    refused: usize,
    preemptions: usize,
    snapshots: usize,
}

fn replay(route: &str, cfg: &Json, path: &Path) -> Tally {
    let golden = read_json(path);
    let scenario = golden["scenario"].as_str().unwrap().to_owned();
    let (mut kv, settings) = configs(cfg, usize_of(&golden["num_blocks"]));
    // The scenario's own pools: some give a group fewer blocks.
    let counts = group_counts(&golden);
    assert_eq!(counts.is_some(), kv.num_blocks_per_group.is_some());
    kv.num_blocks_per_group = counts;
    let mut mgr =
        KvCacheManager::new(kv, &settings).unwrap_or_else(|e| panic!("{route}/{scenario}: {e}"));
    let mut reqs: HashMap<String, Request> = HashMap::new();
    let mut tally = Tally::default();
    for (n, op) in golden["ops"].as_array().unwrap().iter().enumerate() {
        let name = op["op"].as_str().unwrap();
        let ctx = format!("{route}/{scenario} op {n} ({name}, step {})", op["step"]);
        match name {
            "add_request" => {
                let id = op["req"].as_str().unwrap().to_owned();
                let mut prompt = Vec::new();
                for seg in op["segments"].as_array().unwrap() {
                    let (seed, len) = (seg[0].as_u64().unwrap(), seg[1].as_u64().unwrap());
                    prompt.extend((0..len).map(|i| seg_token(seed, i)));
                }
                let sum = prompt.iter().map(|&t| t as u64).sum::<u64>() % (1 << 61);
                assert_eq!(
                    prompt.len(),
                    usize_of(&op["num_tokens"]),
                    "{ctx}: prompt length"
                );
                assert_eq!(
                    sum,
                    op["token_sum"].as_u64().unwrap(),
                    "{ctx}: prompt tokens"
                );
                let salt = op["salt"].as_str().map(str::to_owned);
                let limit = opt_usize(&op["hit_limit"]);
                reqs.insert(
                    id.clone(),
                    Request::new(
                        id,
                        prompt,
                        // The manager reads no stop parameters.
                        StopParams::max_tokens(1),
                        salt,
                        limit,
                        mgr.block_hasher(),
                    ),
                );
                continue;
            }
            "append" => {
                let tokens: Vec<u32> = ids_of(&op["tokens"])
                    .into_iter()
                    .map(|t| t as u32)
                    .collect();
                reqs.get_mut(op["req"].as_str().unwrap())
                    .unwrap_or_else(|| panic!("{ctx}: unknown request"))
                    .append_output_token_ids(&tokens);
                continue;
            }
            // The scheduler's own steps and statistics (building block 4).
            "schedule" | "finished" | "record_prefix_cache_stats" => continue,
            _ => {}
        }
        tally.ops += 1;
        // The request's state as the scheduler had it before the call.
        if let Some(state) = op.get("state") {
            let r = reqs
                .get_mut(state["id"].as_str().unwrap())
                .unwrap_or_else(|| panic!("{ctx}: unknown request"));
            assert_eq!(
                r.num_tokens(),
                usize_of(&state["num_tokens"]),
                "{ctx}: tokens"
            );
            assert_eq!(
                r.num_prompt_tokens(),
                usize_of(&state["num_prompt_tokens"]),
                "{ctx}: prompt"
            );
            assert_eq!(
                r.block_hashes().len(),
                usize_of(&state["num_block_hashes"]),
                "{ctx}: block hashes"
            );
            r.num_computed_tokens = usize_of(&state["num_computed_tokens"]);
            r.num_in_flight_tokens = usize_of(&state["num_in_flight_tokens"]);
            r.num_output_placeholders = usize_of(&state["num_output_placeholders"]);
            r.shared_prefix_boundary = usize_of(&state["shared_prefix_boundary"]);
            r.status = status_of(state["status"].as_str().unwrap());
            r.prefix_cache_hit_limit = opt_usize(&state["hit_limit"]);
        }
        let args = op["args"].as_array().unwrap();
        let kwargs = &op["kwargs"];
        let req = |i: usize| -> &Request {
            let id = args[i]["req"]
                .as_str()
                .unwrap_or_else(|| panic!("{ctx}: argument {i} is no request"));
            &reqs[id]
        };
        let ret: Json = match name {
            "get_computed_blocks" => {
                let hit = mgr.get_computed_blocks(req(0), opt_usize(&args[1]));
                if hit.num_computed_tokens > 0 {
                    tally.hits += 1;
                    tally.hit_tokens += hit.num_computed_tokens;
                }
                json!([
                    blocks_json(&hit.blocks),
                    hit.num_computed_tokens,
                    hit.shared_prefix_boundary
                ])
            }
            "allocate_slots" => {
                let kw = |k: &str| kwargs.get(k);
                assert_eq!(
                    kw("num_external_computed_tokens").map_or(0, usize_of),
                    0,
                    "{ctx}"
                );
                assert_eq!(kw("num_encoder_tokens").map_or(0, usize_of), 0, "{ctx}");
                assert!(
                    kw("skip_zeroing_group_ids").map_or(true, |v| v.as_array().unwrap().is_empty()),
                    "{ctx}"
                );
                let hit = kw("new_computed_blocks")
                    .filter(|v| !v.is_null())
                    .map(groups_of);
                let a = AllocateArgs {
                    num_new_computed_tokens: kw("num_new_computed_tokens").map_or(0, usize_of),
                    new_computed_blocks: hit.as_deref(),
                    num_lookahead_tokens: kw("num_lookahead_tokens").map_or(0, usize_of),
                    delay_cache_blocks: kw("delay_cache_blocks").is_some_and(|v| v == true),
                    full_sequence_must_fit: kw("full_sequence_must_fit").is_some_and(|v| v == true),
                    reserved_blocks: kw("reserved_blocks").map_or(0, usize_of),
                    has_scheduled_reqs: kw("has_scheduled_reqs").map_or(true, |v| v == true),
                };
                let r = req(0);
                let out = mgr
                    .allocate_slots(r, usize_of(&args[1]), a)
                    .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                match out {
                    Some(b) => blocks_json(&b),
                    None => {
                        tally.refused += 1;
                        Json::Null
                    }
                }
            }
            "cache_blocks" => {
                let r = req(0);
                mgr.cache_blocks(r, usize_of(&args[1]));
                Json::Null
            }
            "estimate_cached_tokens" => json!(mgr.estimate_cached_tokens(&req(0).request_id)),
            "free" => {
                let id = req(0).request_id.clone();
                mgr.free(&id);
                Json::Null
            }
            "get_blocks" => blocks_json(&mgr.get_blocks(args[0].as_str().unwrap())),
            "take_new_block_ids" => match mgr.take_new_block_ids() {
                NewBlockIds::Shared(ids) => json!(ids),
                NewBlockIds::PerGroup(groups) => groups
                    .into_iter()
                    .map(|(g, ids)| (g.to_string(), json!(ids)))
                    .collect(),
            },
            "take_boundary_state_offloads" => {
                let map: serde_json::Map<String, Json> = mgr
                    .take_boundary_state_offloads()
                    .into_iter()
                    .map(|(rid, list)| {
                        (
                            rid,
                            json!(list
                                .iter()
                                .map(|&(g, b, t)| json!([g, b, t]))
                                .collect::<Vec<_>>()),
                        )
                    })
                    .collect();
                Json::Object(map)
            }
            "new_step_starts" => {
                let ours = pool_json(&mgr.snapshot(), cfg);
                compare_state(&ours, &op["pool"], &ctx);
                tally.snapshots += 1;
                mgr.new_step_starts();
                Json::Null
            }
            // Without KV events, copy-on-write and partial-block hits the
            // reference hands out nothing here; the port has neither.
            "take_events" => json!([]),
            "take_kv_cache_block_copies" => json!([[], []]),
            other => panic!("{ctx}: the replay does not know the call {other}"),
        };
        assert_eq!(ret, op["ret"], "{ctx}: result");
        assert_eq!(
            mgr.get_num_free_blocks(),
            usize_of(&op["free"]),
            "{ctx}: free blocks"
        );
    }
    let stats = &golden["stats"];
    assert_eq!(
        tally.hits,
        usize_of(&stats["hits"]),
        "{route}/{scenario}: hits"
    );
    assert_eq!(
        tally.hit_tokens,
        usize_of(&stats["hit_tokens"]),
        "{route}/{scenario}: hit tokens"
    );
    assert_eq!(
        tally.refused,
        usize_of(&stats["refused"]),
        "{route}/{scenario}: refused allocations"
    );
    tally.preemptions = usize_of(&stats["preemptions"]);
    println!(
        "{route}/{scenario}: {} calls, {} step snapshots, {} hits ({} tokens), {} refused, {} preemptions",
        tally.ops, tally.snapshots, tally.hits, tally.hit_tokens, tally.refused, tally.preemptions
    );
    tally
}

fn replay_run(run: &str, routes: &[(&str, usize)]) -> Tally {
    let dir = golden_dir(run);
    let mut total = Tally::default();
    for &(route, scenarios) in routes {
        let rdir = dir.join(route);
        let cfg = read_json(&rdir.join("config.json"));
        let mut files: Vec<PathBuf> = std::fs::read_dir(&rdir)
            .unwrap_or_else(|e| panic!("{}: {e}", rdir.display()))
            .map(|e| e.unwrap().path())
            .filter(|p| p.extension().is_some_and(|x| x == "json") && !p.ends_with("config.json"))
            .collect();
        files.sort();
        assert_eq!(files.len(), scenarios, "{route}: scenarios");
        for f in &files {
            let t = replay(route, &cfg, f);
            total.ops += t.ops;
            total.snapshots += t.snapshots;
            total.hits += t.hits;
            total.refused += t.refused;
            total.preemptions += t.preemptions;
        }
    }
    println!(
        "{run}: {} manager calls, {} step snapshots, {} prefix hits, {} refused, {} preemptions",
        total.ops, total.snapshots, total.hits, total.refused, total.preemptions
    );
    total
}

#[test]
fn kv_manager_matches_reference_goldens() {
    replay_run(RUN, &ROUTES);
}

#[test]
fn kv_manager_matches_reference_goldens_with_drafts() {
    let total = replay_run(DRAFT_RUN, &DRAFT_ROUTES);
    // The loads reach what the drafts change.
    assert!(total.hits > 0 && total.refused > 0 && total.preemptions > 0);
}

#[test]
fn kv_manager_matches_reference_goldens_with_prefix_caching_and_a_pool_per_group() {
    let total = replay_run(POOL_CACHE_RUN, &POOL_CACHE_ROUTES);
    assert!(total.hits > 0 && total.refused > 0 && total.preemptions > 0);
}

#[test]
fn kv_manager_matches_reference_goldens_of_muse() {
    let total = replay_run(MUSE_RUN, &MUSE_ROUTES);
    assert!(total.hits > 0);
}
