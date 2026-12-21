// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Replays the reference's KV-cache manager on the port's
//! (`kernels-aot/golden/kv_manager.py`, run `p5-kv-manager`).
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

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Value as Json};
use vllm_core::kv::{
    AllocateArgs, GroupKind, KvCacheConfig, KvCacheGroup, KvCacheManager, ManagerConfig,
    ManagerSnapshot,
};
use vllm_core::{Request, RequestStatus};

const RUN: &str = "p5-kv-manager";
const ROUTES: [&str; 5] = ["4x262K", "3x300K", "2x524K", "1x1M", "4x262K-nocache"];

fn golden_dir() -> PathBuf {
    let golden = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&golden).join(RUN).join("out")
}

fn read_json(path: &Path) -> Json {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

fn splitmix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Token `i` of the prompt segment with `seed` (`seg_token` of the driver).
fn seg_token(seed: u64, i: u64) -> u32 {
    (1000 + splitmix64((seed << 32) | i) % 100_000) as u32
}

fn usize_of(v: &Json) -> usize {
    v.as_u64().unwrap_or_else(|| panic!("not a count: {v}")) as usize
}

fn opt_usize(v: &Json) -> Option<usize> {
    (!v.is_null()).then(|| usize_of(v))
}

fn ids_of(v: &Json) -> Vec<usize> {
    v.as_array().unwrap().iter().map(usize_of).collect()
}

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

/// The manager's configuration as the golden's `config.json` records it.
fn configs(cfg: &Json, num_blocks: usize) -> (KvCacheConfig, ManagerConfig) {
    assert!(cfg["num_blocks_per_group"].is_null(), "per-group pools");
    assert_eq!(cfg["retention_interval"], 0);
    assert_eq!(cfg["watermark_blocks"], 0);
    assert_eq!(cfg["use_eagle"], false);
    assert_eq!(cfg["enable_partial_hash_hits"], false);
    assert_eq!(cfg["num_hash_lookahead_tokens"], 0);
    let caching = cfg["prefix_caching"].as_bool().unwrap();
    let zeroing = cfg["needs_kv_cache_zeroing"].as_bool().unwrap();
    // Groups the reference's hybrid coordinator looks up together.
    let mut spec_of: HashMap<usize, String> = HashMap::new();
    for (n, ag) in cfg["attention_groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        for g in ids_of(&ag[1]) {
            spec_of.insert(g, format!("spec{n}"));
        }
    }
    let groups = cfg["groups"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, g)| {
            let spec = &g["spec"];
            assert_eq!(spec["num_speculative_blocks"].as_u64().unwrap_or(0), 0);
            assert_eq!(
                spec["num_prefill_checkpoint_blocks"].as_u64().unwrap_or(0),
                0
            );
            assert!(g["max_admission_blocks_per_request"].is_null());
            let kind = match g["manager"].as_str().unwrap() {
                "FullAttentionManager" => GroupKind::FullAttention,
                "CircularBufferManager" => GroupKind::CircularBuffer,
                "MambaManager" => GroupKind::Mamba {
                    align: spec["mamba_cache_mode"] == "align",
                },
                other => panic!("group {i}: manager {other}"),
            };
            assert_eq!(
                g["records_new_block_ids"].as_bool().unwrap(),
                zeroing && kind == GroupKind::FullAttention,
                "group {i}: zeroing of new blocks"
            );
            KvCacheGroup {
                kind,
                block_size: usize_of(&g["block_size"]),
                prefix_cacheable: spec["prefix_cacheable"].as_bool().unwrap(),
                spec: spec_of
                    .get(&i)
                    .cloned()
                    .unwrap_or_else(|| format!("group{i}")),
            }
        })
        .collect();
    let kv = KvCacheConfig {
        num_blocks,
        groups,
        needs_kv_cache_zeroing: zeroing,
        gpu_block_limit: usize_of(&cfg["qsa_gpu_block_limit"]),
    };
    let settings = ManagerConfig {
        max_model_len: usize_of(&cfg["max_model_len"]),
        scheduler_block_size: usize_of(&cfg["scheduler_block_size"]),
        hash_block_size: usize_of(&cfg["hash_block_size"]),
        enable_caching: caching,
        watermark: 0.0,
    };
    (kv, settings)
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
    let blocks: Vec<Json> = snap
        .blocks
        .iter()
        .map(|&(id, r, t)| json!([id, r, t]))
        .collect();
    json!({ "free_order": snap.free_order, "blocks": blocks, "managers": managers })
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
    snapshots: usize,
}

fn replay(route: &str, cfg: &Json, path: &Path) -> Tally {
    let golden = read_json(path);
    let scenario = golden["scenario"].as_str().unwrap().to_owned();
    let (kv, settings) = configs(cfg, usize_of(&golden["num_blocks"]));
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
                    Request::new(id, prompt, salt, limit, mgr.block_hasher()),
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
            // The scheduler's own steps and statistics (Baustein 4).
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
            "take_new_block_ids" => json!(mgr.take_new_block_ids()),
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
                compare_pool(&ours, &op["pool"], &ctx);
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
    println!(
        "{route}/{scenario}: {} calls, {} step snapshots, {} hits ({} tokens), {} refused, {} preemptions",
        tally.ops, tally.snapshots, tally.hits, tally.hit_tokens, tally.refused, stats["preemptions"]
    );
    tally
}

#[test]
fn kv_manager_matches_reference_goldens() {
    let dir = golden_dir();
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
        assert_eq!(files.len(), 8, "{route}: scenarios");
        for f in &files {
            let t = replay(route, &cfg, f);
            total.ops += t.ops;
            total.snapshots += t.snapshots;
            total.hits += t.hits;
        }
    }
    println!(
        "all routes: {} manager calls, {} step snapshots, {} prefix hits",
        total.ops, total.snapshots, total.hits
    );
}
