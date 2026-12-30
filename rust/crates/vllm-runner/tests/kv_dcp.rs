// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The KV layout and the main K/V slot mapping with decode context
//! parallelism against the reference (Phase 4, building block 6). The golden run
//! `kv-dcp` (`kernels-aot/golden/kv_dcp.py`) ran the reference's planner
//! for faked ranks of the fp8-KV route: rank 0 of TP2 without DCP (the
//! method check: it must give the TP2 tape's layout) and ranks 0 and 3 of
//! TP4 with DCP2. It wrote each group's layers, block sizes and table
//! width, the offsets of every layer in the pages, and the slot mappings
//! `_compute_slot_mappings_kernel` gave both ranks of the DCP pair for a
//! few steps of one request.
//!
//! The planner does not split the compressed keys into the indexer's
//! kernel pages; that happens when the runner builds its attention groups.
//! `compressed_pages_match_the_simulated_server` checks those pages against
//! the simulated TP4 server of building block 8 instead.
//!
//! Needs `RUSTPORT_GOLDEN_DIR` and the checkpoint's `config.json`; no GPU.

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;

use std::path::Path;

use serde_json::Value;
use vllm_model::qsa::{KvCacheDtype, QsaBuffers, QsaMetadata, QsaRequest};
use vllm_model::{ModelConfig, TpRank};
use vllm_runner::kv_cache::{GroupRole, KvLayout, KvPlan, KvSettings, MixerPlacement};
use vllm_runner::route::{FP8_KV, SIM_TP4};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::Device;

const RUN: &str = "kv-dcp";
/// (world, dcp, rank) of the golden plans.
const PLANS: [(usize, usize, usize); 3] = [(2, 1, 0), (4, 2, 0), (4, 2, 3)];

fn plan(world: usize, dcp: usize, rank: usize) -> Value {
    let path = common::golden_run_dir(RUN)
        .join(format!("w{world}d{dcp}r{rank}"))
        .join("plan.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap()
}

fn int(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| panic!("not an integer: {v}"))
}

/// `language_model.model.layers.<l>.<rest>` as (l, rest).
fn layer_of(name: &str) -> (usize, &str) {
    let rest = name
        .strip_prefix("language_model.model.layers.")
        .unwrap_or_else(|| panic!("layer name {name}"));
    let (l, rest) = rest.split_once('.').unwrap();
    (l.parse().unwrap(), rest)
}

/// The role of the group whose layers are `layers`.
fn role_of(layers: &[Value]) -> GroupRole {
    let (_, kind) = layer_of(layers[0].as_str().unwrap());
    match kind {
        "linear_attn" => GroupRole::Gdn,
        "ple" => GroupRole::Ple,
        "self_attn.indexer.raw_key_cache" => GroupRole::QsaRing,
        "self_attn.indexer.compressed_key_cache" | "self_attn.attn" => GroupRole::QsaMain,
        other => panic!("layer kind {other}"),
    }
}

fn layout(config: &ModelConfig, world: usize, dcp: usize, rank: usize) -> KvLayout {
    let tp = TpRank::new(rank, world).unwrap();
    let settings = KvSettings {
        dcp_size: dcp,
        ..FP8_KV.kv_settings()
    };
    KvLayout::new(config, tp, &settings).unwrap()
}

#[test]
fn layout_matches_the_reference_planner() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for (world, dcp, rank) in PLANS {
        let plan = plan(world, dcp, rank);
        let what = format!("TP{world} DCP{dcp} rank {rank}");
        let layout = layout(&config, world, dcp, rank);
        assert_eq!(int(&plan["max_model_len"]), FP8_KV.max_model_len, "{what}");
        assert_eq!(
            layout.block_size,
            int(&plan["block_size"]),
            "{what}: block size"
        );
        let qwen4 = layout.qwen4().unwrap();
        assert_eq!(layout.dcp_size, dcp as i64, "{what}");
        assert_eq!(layout.dcp_rank, int(&plan["dcp_rank"]), "{what}: DCP rank");
        assert_eq!(
            plan["cp_kv_cache_interleave_size"],
            vllm_model::dcp::CP_KV_CACHE_INTERLEAVE_SIZE,
            "{what}"
        );
        assert_eq!(
            qwen4.layer_page_bytes,
            int(&plan["mamba_page_size_padded"]),
            "{what}: Mamba page"
        );

        // The groups: roles, page bytes, how they grow, the table width.
        let groups = plan["groups"].as_array().unwrap();
        let roles: Vec<GroupRole> = groups
            .iter()
            .map(|g| role_of(g["layers"].as_array().unwrap()))
            .collect();
        assert_eq!(layout.groups, roles, "{what}: groups");
        let mut blocks_per_request = 0;
        for (g, group) in groups.iter().enumerate() {
            assert_eq!(
                layout.group_bytes[g],
                int(&group["page_size_bytes"]),
                "{what}: page of group {g}"
            );
            let per_request = int(&group["max_num_blocks_per_req"]);
            assert_eq!(
                layout.max_blocks_per_request(g) as i64,
                per_request,
                "{what}: blocks of group {g} for a full request"
            );
            blocks_per_request += per_request;
            if roles[g] == GroupRole::QsaMain {
                // The compressed keys share the main group, its table and
                // the scheduler's block of B * DCP tokens.
                assert_eq!(group["dcp_sharded"], true, "{what}");
                assert_eq!(group["uses_slot_mapping"], true, "{what}");
                assert_eq!(
                    layout.block_size * layout.dcp_size,
                    int(&group["scheduler_block_size"]),
                    "{what}: scheduler block"
                );
                assert_eq!(
                    qwen4.table_width,
                    int(&group["table_width"]),
                    "{what}: width"
                );
            }
        }
        assert_eq!(
            layout.blocks_per_request() as i64,
            blocks_per_request,
            "{what}"
        );

        // One pool of the widest page: the planner's block count for the
        // run's memory.
        let tensors = plan["tensors"].as_array().unwrap();
        for t in tensors {
            assert_eq!(layout.page_bytes, int(&t["block_stride"]), "{what}: page");
        }
        assert_eq!(
            int(&plan["available_memory"]) / layout.page_bytes,
            int(&plan["num_blocks"]),
            "{what}: blocks"
        );
        let num_blocks = usize::try_from(int(&plan["num_blocks"])).unwrap();
        let pools = layout.pools(KvPlan::Shared { num_blocks }).unwrap();
        assert_eq!(pools.len(), groups.len(), "{what}");
        for pool in pools {
            assert_eq!(
                (pool.base, pool.page_bytes, pool.blocks),
                (0, layout.page_bytes, num_blocks),
                "{what}: one pool for all groups"
            );
        }

        // Every layer's group and offset in the pages.
        let group_of = |name: &str| {
            groups
                .iter()
                .position(|g| g["layers"].as_array().unwrap().iter().any(|n| n == name))
                .unwrap()
        };
        let mut seen = 0;
        for t in tensors {
            let (offset, stride) = (int(&t["offset"]), int(&t["layer_stride"]));
            for (k, name) in t["layers"].as_array().unwrap().iter().enumerate() {
                let at = offset + k as i64 * stride;
                let (l, kind) = layer_of(name.as_str().unwrap());
                let placement = &qwen4.layers[l];
                let got = match (kind, placement.mixer) {
                    ("linear_attn", MixerPlacement::Gdn { group, offset }) => {
                        assert_eq!(group, group_of(name.as_str().unwrap()), "{what}: {name}");
                        offset
                    }
                    ("ple", _) => placement.ple_offset.unwrap(),
                    (_, MixerPlacement::Qsa(q)) => {
                        assert_eq!(
                            (q.block_size, q.dcp_size, q.dcp_rank),
                            (layout.block_size, layout.dcp_size, layout.dcp_rank),
                            "{what}: {name}"
                        );
                        match kind {
                            "self_attn.indexer.raw_key_cache" => q.ring_offset,
                            "self_attn.indexer.compressed_key_cache" => q.compressed_offset,
                            "self_attn.attn" => q.kv_offset,
                            other => panic!("{what}: {other}"),
                        }
                    }
                    _ => panic!("{what}: {name} on {:?}", placement.mixer),
                };
                assert_eq!(got, at, "{what}: offset of {name}");
                seen += 1;
            }
        }
        assert_eq!(seen, 61, "{what}: 30 GDN, 1 PLE and 3 x 10 QSA caches");
    }
}

#[test]
fn slot_mappings_match_the_reference_kernel() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let mut checked = 0;
    for (world, dcp, rank) in PLANS {
        let plan = plan(world, dcp, rank);
        let groups = plan["groups"].as_array().unwrap();
        let roles: Vec<GroupRole> = groups
            .iter()
            .map(|g| role_of(g["layers"].as_array().unwrap()))
            .collect();
        let main = roles.iter().position(|&r| r == GroupRole::QsaMain).unwrap();
        let ring = roles.iter().position(|&r| r == GroupRole::QsaRing).unwrap();
        let ids = |g: usize| -> Vec<i32> {
            plan["block_ids"][g]
                .as_array()
                .unwrap()
                .iter()
                .map(|b| i32::try_from(int(b)).unwrap())
                .collect()
        };
        let (blocks, ring_block) = (ids(main), ids(ring)[0]);
        for step in plan["steps"].as_array().unwrap() {
            // The rank of the DCP pair the step's mapping is for.
            let dcp_rank = usize::try_from(int(&step["dcp_rank"])).unwrap();
            let tp_rank = rank - rank % dcp + dcp_rank;
            let layout = layout(&config, world, dcp, tp_rank);
            let what = format!(
                "TP{world} DCP{dcp} rank {tp_rank}, {}",
                step["name"].as_str().unwrap()
            );
            let query_len = int(&step["query_len"]);
            let qwen4 = layout.qwen4().unwrap();
            let pages = qwen4.qsa_compressed_pages(layout.page_bytes).unwrap();
            let buffers =
                QsaBuffers::new(1, query_len, qwen4.table_width, &pages, Device::Cpu).unwrap();
            let meta = QsaMetadata::new(
                &[QsaRequest {
                    query_len,
                    num_computed_tokens: int(&step["num_computed_tokens"]),
                    blocks: &blocks,
                    ring_block,
                }],
                qwen4.qsa_layout().unwrap(),
                qwen4.qsa_dims(),
                &pages,
                &buffers,
            )
            .unwrap();
            assert_eq!(meta.dcp(), (layout.dcp_size, layout.dcp_rank), "{what}");
            let ours: Vec<i64> = meta.slot_mapping().to_vec().unwrap();
            let golden: Vec<i64> = step["slots"][main]
                .as_array()
                .unwrap()
                .iter()
                .map(int)
                .collect();
            assert_eq!(ours, golden, "{what}");
            // The rank keeps its share of the step's tokens.
            let local = ours.iter().filter(|&&s| s >= 0).count();
            let n = ours.len();
            assert!((n / dcp..=n.div_ceil(dcp)).contains(&local), "{what}");
            let table: Vec<i32> = meta.block_table().to_vec().unwrap();
            assert_eq!(table.len() as i64, qwen4.table_width, "{what}");
            assert_eq!(&table[..blocks.len()], &blocks[..], "{what}");
            assert!(table[blocks.len()..].iter().all(|&b| b == 0), "{what}");
            checked += 1;
        }
    }
    assert_eq!(checked, 7 + 14 + 14);
}

/// The indexer's pages of the compressed keys as the simulated TP4 server
/// of route `simtp4` used them (run `p4-simtp4-ref`, Phase 4, building block 8;
/// its Triton specializations are
/// `kernels-aot/golden/simtp4-parity/triton/specs.jsonl`):
/// `_build_qsa_metadata_kernel` with `storage_block_size` 272 and
/// `num_block_table_columns` 244, `_store_qsa_rows_kernel` and both
/// indexer kernels with `PAGE_SIZE` 272, `_qsa_mqa_paged_uniform_kernel`
/// with `PAGE_TABLE_WIDTH` 244. Without DCP a page is a block: the TP2
/// route's kernels run with `PAGE_SIZE` 528 (`kernels-aot/routes`).
#[test]
fn compressed_pages_match_the_simulated_server() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    for rank in 0..4 {
        let tp = TpRank::new(rank, 4).unwrap();
        let layout = KvLayout::new(&config, tp, &SIM_TP4.kv_settings()).unwrap();
        let qwen4 = layout.qwen4().unwrap();
        let pages = qwen4.qsa_compressed_pages(layout.page_bytes).unwrap();
        assert_eq!((pages.rows, pages.per_block), (272, 2), "rank {rank}");
        assert_eq!(qwen4.table_width * pages.per_block, 244, "rank {rank}");
        // kernel_block_stride: a block of the shared pool over a page of
        // 272 float16 keys of 128.
        assert_eq!(
            pages.stride,
            layout.page_bytes / (272 * 128 * 2),
            "rank {rank}"
        );
        assert_eq!(pages.stride, 100, "rank {rank}");
        assert_eq!(pages.table(&[5, 0]).unwrap(), [500, 501, 0, 1]);
        let num_blocks = match SIM_TP4.kv_plan {
            KvPlan::Shared { num_blocks } => num_blocks as i64,
            KvPlan::Compact { .. } => unreachable!("route simtp4 has one pool"),
        };
        assert_eq!(pages.num_pages(num_blocks), (num_blocks - 1) * 100 + 2);
    }
    let tp2 = KvLayout::new(&config, TpRank::new(0, 2).unwrap(), &FP8_KV.kv_settings()).unwrap();
    let pages = (tp2.qwen4().unwrap())
        .qsa_compressed_pages(tp2.page_bytes)
        .unwrap();
    assert_eq!((pages.rows, pages.per_block, pages.stride), (528, 1, 0));
    assert_eq!(pages.table(&[5, 0]).unwrap(), [5, 0]);
    assert_eq!(pages.num_pages(668), 668);
}

/// The reference's checks of `decode_context_parallel_size`
/// (`ParallelConfig`, `ModelConfig`, `Qwen4ExpQSAImpl`), and the compact
/// plan, which serves only a route without DCP.
#[test]
fn dcp_is_refused_where_the_reference_refuses_it() {
    let config = ModelConfig::from_checkpoint(&common::model_dir()).unwrap();
    let new = |world: usize, dcp: usize, dtype: KvCacheDtype| {
        let settings = KvSettings {
            dcp_size: dcp,
            kv_dtype: dtype,
            ..FP8_KV.kv_settings()
        };
        KvLayout::new(&config, TpRank::new(0, world).unwrap(), &settings)
    };
    assert_eq!(config.qwen4().unwrap().num_key_value_heads, 2);
    // TP not above the KV heads.
    assert!(new(2, 2, KvCacheDtype::Fp8).is_err());
    // DCP above TP over the KV heads.
    assert!(new(4, 4, KvCacheDtype::Fp8).is_err());
    // DCP not dividing TP.
    assert!(new(4, 3, KvCacheDtype::Fp8).is_err());
    assert!(new(4, 0, KvCacheDtype::Fp8).is_err());
    // NVFP4 KV needs DCP1.
    assert!(new(4, 2, KvCacheDtype::Nvfp4).is_err());
    assert!(new(4, 1, KvCacheDtype::Nvfp4).is_ok());
    // The compact plan without DCP only.
    let layout = new(4, 2, KvCacheDtype::Fp8).unwrap();
    let compact = KvPlan::Compact {
        spare_states: false,
    };
    assert!(layout.pools(compact).is_err());
    let needed = layout.blocks_per_request() + 1;
    assert!(layout.pools(KvPlan::Shared { num_blocks: needed }).is_ok());
}
