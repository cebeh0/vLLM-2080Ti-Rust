// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The KV layout with a DFlash2 draft against the reference's planner
//! (Phase 6, building block 3). The golden run `p6-kv-manager`
//! (`kernels-aot/golden/kv_manager.py`) planned the cache of the routes
//! with the draft model and wrote the plan (`plan` in each `config.json`):
//! the groups with their layers, pages and block counts, and the tensors
//! with the offsets of every layer, once as one pool for all groups and on
//! the NVFP4-KV routes as a pool per group. The scheduler's KV-cache config
//! the runner derives from the layout must be the reference's too. The same for
//! Muse Glimmer, with a draft and without (run `p8-kv-manager`).
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and the checkpoint's `config.json`; no GPU.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
#[path = "../../vllm-core/tests/common/mod.rs"]
mod golden;
mod support;

use golden::{configs, golden_dir, group_counts, ids_of, read_json, usize_of};
use serde_json::Value;
use vllm_core::kv::KvCacheManager;
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::engine::kv_cache_config;
use vllm_runner::kv_cache::{
    DraftKv, GroupRole, KvLayout, KvPlan, KvSettings, MixerPlacement, SpecKv,
};
use vllm_runner::route::{
    Route, FP8_KV_1X, FP8_KV_2X, FP8_KV_3X, FP8_KV_4X, MUSE, NVFP4_KV_1X, NVFP4_KV_2X,
};

use support::NVFP4_KV_208K;

const RUN: &str = "p6-kv-manager";
/// The golden routes with the runner's; the last two are the profile
/// 1x1M with larger step budgets than any profile has.
const ROUTES: [(&str, Route); 10] = [
    ("4x262K", FP8_KV_4X),
    ("4x262K-nocache", FP8_KV_4X),
    ("3x300K", FP8_KV_3X),
    ("2x524K", FP8_KV_2X),
    ("1x1M", FP8_KV_1X),
    (
        "1x420K-int4",
        Route {
            max_model_len: 420_000,
            ..FP8_KV_1X
        },
    ),
    ("1x208K-nvfp4kv", NVFP4_KV_208K),
    ("2x208K-nvfp4kv", NVFP4_KV_208K),
    ("1x1M-batch9216", FP8_KV_1X),
    ("1x1M-batch23040", FP8_KV_1X),
];
/// NVFP4 KV with prefix caching: a pool per group with spare states.
const POOL_CACHE_RUN: &str = "p10-paced-kv-manager";
const POOL_CACHE_ROUTES: [(&str, Route); 2] = [
    ("1x1M-nvfp4kv", NVFP4_KV_1X),
    ("2x524K-nvfp4kv", NVFP4_KV_2X),
];
const MUSE_RUN: &str = "p8-kv-manager";
const MUSE_TARGET_LAYERS: usize = 52;
/// Layers of the target; the draft's are numbered after them.
const TARGET_LAYERS: usize = 40;

fn int(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| panic!("not an integer: {v}"))
}

/// (layer, rest) of a cache's name; the draft's layers count from 0 and
/// have the kind `draft`.
fn layer_of(name: &str) -> (usize, &str) {
    let (target, rest) = match name.strip_prefix("language_model.model.layers.") {
        Some(rest) => (true, rest),
        None => (
            false,
            name.strip_prefix("model.layers.")
                .unwrap_or_else(|| panic!("layer name {name}")),
        ),
    };
    let (l, rest) = rest.split_once('.').unwrap();
    let l: usize = l.parse().unwrap();
    if target {
        return (l, rest);
    }
    assert_eq!(rest, "self_attn.attn", "{name}");
    (l - TARGET_LAYERS, "draft")
}

fn role_of(group: &Value) -> GroupRole {
    match layer_of(group["layers"][0].as_str().unwrap()).1 {
        "linear_attn" => GroupRole::Gdn,
        "ple" => GroupRole::Ple,
        "self_attn.indexer.raw_key_cache" => GroupRole::QsaRing,
        "self_attn.indexer.compressed_key_cache" | "self_attn.attn" => GroupRole::QsaMain,
        "draft" => GroupRole::Draft,
        other => panic!("layer kind {other}"),
    }
}

/// The route's KV settings with the draft the golden's config describes.
fn settings(route: &Route, cfg: &Value) -> KvSettings {
    let windows = |g: &&Value| g["manager"] == "SlidingWindowManager";
    let windows = cfg["groups"].as_array().unwrap().iter().filter(windows);
    settings_with(route, cfg, &windows.collect::<Vec<_>>())
}

/// The route's KV settings with a draft whose layers are in `drafts`.
fn settings_with(route: &Route, cfg: &Value, drafts: &[&Value]) -> KvSettings {
    let num_layers = |g: &&Value| g["layers"].as_array().unwrap().len();
    KvSettings {
        prefix_caching: cfg["prefix_caching"].as_bool().unwrap(),
        max_num_seqs: usize_of(&cfg["max_num_seqs"]),
        max_in_flight_tokens: int(&cfg["max_in_flight_tokens"]),
        spec: drafts.first().map(|g| &g["spec"]).map(|spec| SpecKv {
            num_tokens: int(&cfg["num_speculative_tokens"]),
            draft: DraftKv {
                num_layers: drafts.iter().map(num_layers).sum(),
                num_kv_heads: int(&spec["num_kv_heads"]),
                head_dim: int(&spec["head_size"]),
                sliding_window: int(&spec["sliding_window"]),
            },
        }),
        ..route.kv_settings()
    }
}

/// Every group's pages, counts and table width.
fn check_groups(name: &str, layout: &KvLayout, plan: &Value) {
    let groups = plan["groups"].as_array().unwrap();
    let roles: Vec<GroupRole> = groups.iter().map(role_of).collect();
    assert_eq!(layout.groups, roles, "{name}: groups");
    assert_eq!(roles.last(), Some(&GroupRole::Draft), "{name}");
    for (g, group) in groups.iter().enumerate() {
        let what = format!("{name}: group {g} ({:?})", roles[g]);
        assert_eq!(
            layout.group_bytes[g],
            int(&group["page_size_bytes"]),
            "{what}: page"
        );
        assert_eq!(
            layout.max_blocks_per_request(g),
            usize_of(&group["max_blocks"]),
            "{what}: blocks per request"
        );
        assert_eq!(
            layout.table_width_of(g),
            usize_of(&group["max_num_blocks_per_req"]),
            "{what}: blocks per row"
        );
        if roles[g] == GroupRole::QsaMain {
            let table_width = layout.qwen4().unwrap().table_width;
            assert_eq!(table_width, int(&group["table_width"]), "{what}");
        }
    }
}

/// Every tensor's pool, and every layer's place in it.
fn check_tensors(name: &str, layout: &KvLayout, plan: &Value, kv_plan: KvPlan) {
    let qwen4 = layout.qwen4().unwrap();
    let groups = plan["groups"].as_array().unwrap();
    let group_of = |layer: &Value| {
        groups
            .iter()
            .position(|g| g["layers"].as_array().unwrap().contains(layer))
            .unwrap_or_else(|| panic!("{name}: {layer} in no group"))
    };
    let pools = layout.pools(kv_plan).unwrap();
    let gdn_groups: Vec<usize> = (0..layout.groups.len())
        .filter(|&g| layout.groups[g] == GroupRole::Gdn)
        .collect();
    let mut seen = 0;
    for t in plan["tensors"].as_array().unwrap() {
        assert_eq!(
            KvLayout::pool_bytes(&pools).unwrap(),
            int(&t["size"]),
            "{name}: bytes of the buffer"
        );
        for (k, layer) in t["layers"].as_array().unwrap().iter().enumerate() {
            let what = format!("{name}: {layer}");
            let g = group_of(layer);
            let pool = pools[g];
            assert_eq!(pool.page_bytes, int(&t["block_stride"]), "{what}: page");
            if matches!(kv_plan, KvPlan::Compact { .. }) {
                assert_eq!(
                    pool.blocks,
                    usize_of(&t["group_num_blocks"]),
                    "{what}: blocks"
                );
            }
            let (l, kind) = layer_of(layer.as_str().unwrap());
            let offset = match kind {
                "draft" => {
                    assert_eq!(layout.draft_layers[l].group, g, "{what}: group");
                    layout.draft_layers[l].offset
                }
                "ple" => qwen4.layers[l].ple_offset.unwrap(),
                _ => match (kind, qwen4.layers[l].mixer) {
                    ("linear_attn", MixerPlacement::Gdn { group, offset }) => {
                        assert_eq!(gdn_groups[group], g, "{what}: group");
                        offset
                    }
                    ("self_attn.indexer.raw_key_cache", MixerPlacement::Qsa(q)) => q.ring_offset,
                    ("self_attn.indexer.compressed_key_cache", MixerPlacement::Qsa(q)) => {
                        q.compressed_offset
                    }
                    ("self_attn.attn", MixerPlacement::Qsa(q)) => q.kv_offset,
                    (_, mixer) => panic!("{what} on {mixer:?}"),
                },
            };
            assert_eq!(
                pool.base + offset,
                int(&t["offset"]) + k as i64 * int(&t["layer_stride"]),
                "{what}: offset"
            );
            seen += 1;
        }
    }
    assert_eq!(seen, 66, "{name}: 30 GDN, 1 PLE, 3 x 10 QSA and 5 draft");
}

/// The scheduler's config from the layout against the reference's.
fn check_scheduler_config(name: &str, layout: &KvLayout, cfg: &Value, kv_plan: KvPlan) {
    let (kv, settings) = kv_cache_config(layout, kv_plan).unwrap();
    let (ref_kv, ref_settings) = configs(cfg, usize_of(&cfg["num_blocks"]));
    assert_eq!(settings, ref_settings, "{name}: manager settings");
    assert_eq!(
        (kv.num_blocks, &kv.num_blocks_per_group),
        (ref_kv.num_blocks, &ref_kv.num_blocks_per_group),
        "{name}: blocks"
    );
    assert_eq!(kv.needs_kv_cache_zeroing, ref_kv.needs_kv_cache_zeroing);
    assert_eq!(kv.gpu_block_limit, ref_kv.gpu_block_limit);
    assert_eq!(kv.groups.len(), ref_kv.groups.len(), "{name}");
    for (i, (g, r)) in kv.groups.iter().zip(&ref_kv.groups).enumerate() {
        assert_eq!(
            (g.kind, g.block_size, g.prefix_cacheable),
            (r.kind, r.block_size, r.prefix_cacheable),
            "{name}: group {i}"
        );
        if settings.enable_caching {
            // The groups the coordinator looks up together, with pools of
            // their own each by itself.
            for (j, (g2, r2)) in kv.groups.iter().zip(&ref_kv.groups).enumerate() {
                let same_pool = i == j || kv.num_blocks_per_group.is_none();
                assert_eq!(
                    g.spec == g2.spec && same_pool,
                    r.spec == r2.spec,
                    "{name}: groups {i} and {j} looked up together"
                );
            }
        }
    }
    KvCacheManager::new(kv, &settings).unwrap();
}

#[test]
fn layout_with_a_draft_matches_the_reference_planner() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    assert_eq!(config.qwen4().unwrap().layer_types.len(), TARGET_LAYERS);
    let pool_cache = POOL_CACHE_ROUTES.map(|(name, route)| (POOL_CACHE_RUN, name, route));
    let routes = ROUTES.map(|(name, route)| (RUN, name, route));
    for (run, name, route) in routes.into_iter().chain(pool_cache) {
        let cfg = read_json(&golden_dir(run).join(name).join("config.json"));
        let plan = &cfg["plan"];
        let settings = settings(&route, &cfg);
        assert_eq!(settings.max_model_len, int(&cfg["max_model_len"]), "{name}");
        let layout = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap();
        assert_eq!(layout.block_size, int(&plan["block_size"]), "{name}: block");
        let qwen4 = layout.qwen4().unwrap();
        assert_eq!(
            qwen4.layer_page_bytes,
            int(&plan["mamba_page_size_padded"]),
            "{name}: Mamba page"
        );
        let ring = layout
            .groups
            .iter()
            .position(|&r| r == GroupRole::QsaRing)
            .unwrap();
        assert_eq!(
            qwen4.ring_size,
            int(&cfg["groups"][ring]["block_size"]),
            "{name}: ring"
        );
        check_groups(name, &layout, plan);
        let counts = group_counts(&cfg);
        let kv_plan = match &counts {
            Some(_) => route.kv_plan,
            None => KvPlan::Shared {
                num_blocks: usize_of(&cfg["num_blocks"]),
            },
        };
        assert_eq!(
            counts.is_some(),
            matches!(route.kv_plan, KvPlan::Compact { .. }),
            "{name}: plan"
        );
        if let Some(counts) = counts {
            let pools = layout.pools(kv_plan).unwrap();
            let ours: Vec<usize> = pools.iter().map(|p| p.blocks).collect();
            assert_eq!(ours, counts, "{name}: blocks of the pools");
            assert_eq!(ours, ids_of(&plan["num_blocks_per_group"]), "{name}");
        }
        check_tensors(name, &layout, plan, kv_plan);
        check_scheduler_config(name, &layout, &cfg, kv_plan);
    }
}

/// The layer of a Muse Glimmer cache: `model.layers.<n>.` for the target and,
/// counting on, the draft.
fn muse_layer_of(name: &Value) -> usize {
    let name = name.as_str().unwrap();
    let rest = name.strip_prefix("model.layers.").expect("a layer's name");
    rest.split_once('.').unwrap().0.parse().unwrap()
}

/// Muse Glimmer's groups: every layer's page and its place in the block, with
/// the draft's layers in groups of their own.
#[test]
fn layout_of_muse_matches_the_reference_planner() {
    let config = ModelConfig::from_checkpoint(&common::MUSE_NVFP4.model_dir()).unwrap();
    for (name, draft_layers) in [
        ("1x1M", 5),
        ("1x1M-nodraft", 0),
        ("1x32K", 5),
        ("1x32K-nodraft", 0),
        ("1x32K-nocache", 5),
    ] {
        let cfg = read_json(&golden_dir(MUSE_RUN).join(name).join("config.json"));
        // The draft's layers are numbered after the target's.
        let is_draft = |g: &Value| muse_layer_of(&g["layers"][0]) >= MUSE_TARGET_LAYERS;
        let plan = &cfg["plan"];
        let (specs, groups) = (cfg["groups"].as_array().unwrap(), plan["groups"].as_array());
        let groups = groups.unwrap();
        let drafts: Vec<&Value> = (specs.iter().zip(groups))
            .filter_map(|(spec, group)| is_draft(group).then_some(spec))
            .collect();
        let settings = KvSettings {
            max_model_len: int(&cfg["max_model_len"]),
            ..settings_with(&MUSE, &cfg, &drafts)
        };
        let layout = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap();
        assert_eq!(layout.block_size, int(&plan["block_size"]), "{name}: block");
        let roles: Vec<GroupRole> = (specs.iter().zip(groups))
            .map(|(spec, group)| match spec["manager"].as_str().unwrap() {
                "FullAttentionManager" => GroupRole::Full,
                "SlidingWindowManager" if is_draft(group) => GroupRole::Draft,
                "SlidingWindowManager" => GroupRole::Window,
                other => panic!("{name}: manager {other}"),
            })
            .collect();
        assert_eq!(layout.groups, roles, "{name}: groups");
        for (g, group) in groups.iter().enumerate() {
            let what = format!("{name}: group {g} ({:?})", roles[g]);
            let count = |key: &str| usize_of(&group[key]);
            // The page of one layer, and of all layers of the group. Without a
            // draft every layer has the same, and the plan names that one.
            let page = int(&specs[g]["spec"]["page_size_bytes"]);
            let pages = page * group["layers"].as_array().unwrap().len() as i64;
            assert_eq!(layout.group_bytes[g], pages, "{what}");
            let planned = if drafts.is_empty() { page } else { pages };
            assert_eq!(int(&group["page_size_bytes"]), planned, "{what}: plan");
            assert_eq!(
                layout.max_blocks_per_request(g),
                count("max_blocks"),
                "{what}"
            );
            assert_eq!(
                layout.table_width_of(g),
                count("max_num_blocks_per_req"),
                "{what}"
            );
        }
        let kv_plan = KvPlan::Shared {
            num_blocks: usize_of(&cfg["num_blocks"]),
        };
        let pools = layout.pools(kv_plan).unwrap();
        let muse = layout.muse().unwrap();
        let mut seen = 0;
        for t in plan["tensors"].as_array().unwrap() {
            assert_eq!(
                KvLayout::pool_bytes(&pools).unwrap(),
                int(&t["size"]),
                "{name}"
            );
            for (k, layer) in t["layers"].as_array().unwrap().iter().enumerate() {
                let g = (groups.iter())
                    .position(|g| g["layers"].as_array().unwrap().contains(layer))
                    .unwrap();
                let l = muse_layer_of(layer);
                let place = match is_draft(&groups[g]) {
                    true => layout.draft_layers[l - muse.layers.len()],
                    false => muse.layers[l],
                };
                assert_eq!(place.group, g, "{name}: {layer}");
                assert_eq!(
                    pools[g].page_bytes,
                    int(&t["block_stride"]),
                    "{name}: {layer}"
                );
                let offset = int(&t["offset"]) + k as i64 * int(&t["layer_stride"]);
                assert_eq!(pools[g].base + place.offset, offset, "{name}: {layer}");
                seen += 1;
            }
        }
        assert_eq!(seen, muse.layers.len() + draft_layers, "{name}: layers");
        check_scheduler_config(name, &layout, &cfg, kv_plan);
    }
}

/// "GPU KV cache size" in the reference's server logs of Phase 6 (runs
/// `p6-b1-*` and `p6-b8-tape*`), by the blocks of the pool; and from which
/// block count on the launcher's check lets a route with several requests
/// start.
#[test]
fn capacity_is_what_the_reference_logs() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let layout_of = |name: &str| {
        let route = ROUTES.iter().find(|(own, _)| *own == name).unwrap().1;
        let cfg = read_json(&golden_dir(RUN).join(name).join("config.json"));
        KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings(&route, &cfg)).unwrap()
    };
    for (name, num_blocks, tokens) in [
        ("1x1M", 510, 1_071_690),
        ("1x1M", 520, 1_092_704),
        ("1x1M", 527, 1_107_413),
        ("1x1M", 538, 1_130_528),
        ("2x524K", 399, 771_922),
        ("3x300K", 399, 687_931),
        ("3x300K", 536, 924_137),
        ("4x262K", 399, 666_213),
        ("4x262K", 400, 667_882),
        ("1x420K-int4", 676, 1_256_283),
    ] {
        let plan = KvPlan::Shared { num_blocks };
        let own = layout_of(name).capacity_tokens(plan).unwrap();
        assert_eq!(own, tokens, "{name}: {num_blocks} blocks");
    }
    let compact = layout_of("1x208K-nvfp4kv");
    let tokens = compact.capacity_tokens(NVFP4_KV_208K.kv_plan).unwrap();
    assert_eq!(tokens, 208_896);

    for (name, needed) in [("2x524K", 542), ("3x300K", 522), ("4x262K", 628)] {
        let layout = layout_of(name);
        let check = |num_blocks| layout.check_concurrency(KvPlan::Shared { num_blocks });
        check(needed).unwrap();
        let refused = check(needed - 1).unwrap_err().to_string();
        assert!(refused.contains("requests of full length"), "{refused}");
    }
    // One request at a time is not the check's business.
    let alone = layout_of("1x1M");
    alone
        .check_concurrency(KvPlan::Shared { num_blocks: 100 })
        .unwrap();
}

/// The bytes and tokens are those of weicj's v0.3.8 on 2 x 2080 Ti 22 GB
/// ("Compact QSA KV backing", "GPU KV cache size").
#[test]
fn spare_states_are_left_out_when_they_do_not_fit() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for ((name, route), bytes) in POOL_CACHE_ROUTES
        .into_iter()
        .zip([4_155_819_648, 4_520_364_480])
    {
        let cfg = read_json(&golden_dir(POOL_CACHE_RUN).join(name).join("config.json"));
        let settings = settings(&route, &cfg);
        let layout = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap();
        let (spare, tight) = (
            KvPlan::Compact { spare_states: true },
            KvPlan::Compact {
                spare_states: false,
            },
        );
        let of = |plan| KvLayout::pool_bytes(&layout.pools(plan).unwrap()).unwrap();
        assert_eq!(of(spare), bytes, "{name}");
        for plan in [spare, tight] {
            assert_eq!(layout.capacity_tokens(plan).unwrap(), 1_048_576, "{name}");
            layout.check_concurrency(plan).unwrap();
            assert_eq!(layout.compact_plan(of(plan)).unwrap(), plan, "{name}");
        }
        assert_eq!(layout.compact_plan(of(spare) - 1).unwrap(), tight, "{name}");
        let refused = layout.compact_plan(of(tight) - 1).unwrap_err().to_string();
        assert!(refused.contains("full sequences"), "{refused}");
        // Without prefix caching there is nothing to keep.
        let settings = KvSettings {
            prefix_caching: false,
            ..settings
        };
        let layout = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings).unwrap();
        assert_eq!(layout.compact_plan(i64::MAX).unwrap(), tight, "{name}");
    }
}

#[test]
fn new_blocks_are_zeroed_with_the_draft_pages() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let layout_of = |name: &str, route: &Route| {
        let cfg = read_json(&golden_dir(RUN).join(name).join("config.json"));
        KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &settings(route, &cfg)).unwrap()
    };
    // One pool: the draft's five pages (2 304 tokens, 1 KV head of 128,
    // float16) lie over the rings and the compressed keys at the start of a
    // block, so the segment at 0 grows to a page; the others are new.
    let page = 2304 * 512;
    let layout = layout_of("4x262K", &FP8_KV_4X);
    let segments = layout.zero_segments().unwrap();
    assert_eq!(segments[0], (0, page / 4));
    for k in 1..5 {
        assert!(segments.contains(&(k * page, page / 4)), "draft page {k}");
    }
    // The main pages follow the ten compressed ones.
    let compressed = 2304 / 4 * 256;
    for k in 0..10 {
        let main = 10 * compressed + k * page;
        assert!(segments.contains(&(main, page / 4)), "main page {k}");
    }
    // Ten rings, ten compressed and ten main pages, five of the draft; the
    // first ring, compressed and draft page share a segment, and so does
    // the draft's second page with the ninth compressed one.
    let offsets: std::collections::BTreeSet<i64> = segments.iter().map(|s| s.0).collect();
    assert_eq!(offsets.len(), segments.len(), "one segment per offset");
    assert_eq!(segments.len(), 10 + 10 + 10 + 5 - 3);
    // A pool per group: the draft's pages alone.
    let layout = layout_of("1x208K-nvfp4kv", &NVFP4_KV_208K);
    let segments = layout.group_zero_segments().unwrap();
    let draft: Vec<(i64, i64)> = (0..5).map(|k| (k * page, page / 4)).collect();
    assert_eq!(segments[layout.groups.len() - 1], draft);
}
