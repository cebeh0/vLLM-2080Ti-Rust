// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The runner against the parity reference's tape runs: the KV-cache
//! layouts the reference planned, and greedy generation of a run's four
//! prompts in the run's order on fresh pools. On the FP8-KV route
//! (`p2-tape`, one pool of 668 blocks, the run's count) the prompts cover a
//! short prompt, one of two attention blocks, three prefill chunks and
//! sixteen; on the NVFP4-KV route (`p3-tape-nvfp4kv`, compact pools,
//! chunks of 2048) two, five and thirty-two chunks. The tokens must equal
//! the server's, and so must the served top logprobs within the QSA
//! indexer budget (deviation A6).

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;
mod support;

use std::path::Path;

use serde_json::json;
use vllm_loader::Checkpoint;
use vllm_model::{TextConfig, TpRank};
use vllm_runner::kv_cache::{GroupPool, GroupRole, KvLayout, MixerPlacement};
use vllm_runner::parity::FinishReason;
use vllm_runner::rank::RankSetup;
use vllm_runner::route::{FP8_KV, NVFP4_KV};
use vllm_runner::runner::{GenerateRequest, Generation};
use vllm_sys::dist::{run_ranks, test_args};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};

use support::{
    route_files, served, Served, TapeRoute, DEVICES, FP8_TAPE, INT4_TAPE, NUM_LOGPROBS, NVFP4_TAPE,
    WORLD,
};

const PROMPTS: [&str; 4] = [
    "short-sky-blue",
    "medium-04",
    "raw-repeat-9k",
    "very-long-64k",
];

/// The tape's layout: see `vllm-model/tests/model.rs`, whose constants come
/// from the tape's cache arguments.
const PAGE_BYTES: i64 = 12_165_120;
const LAYER_PAGE_BYTES: i64 = 1_081_344;
const COMPRESSED_BYTES: i64 = 135_168;
const RING_BYTES: i64 = 1120;

#[test]
fn layout_matches_the_tape_run() {
    let config = TextConfig::from_checkpoint(&common::model_dir()).unwrap();
    for rank in 0..WORLD {
        let tp = TpRank::new(rank, WORLD).unwrap();
        let layout =
            KvLayout::new(&config, tp, 1, FP8_KV.max_model_len, FP8_KV.kv_cache_dtype).unwrap();
        assert_eq!(layout.block_size, 2112);
        assert_eq!(layout.page_bytes, PAGE_BYTES);
        assert_eq!(layout.layer_page_bytes, LAYER_PAGE_BYTES);
        assert_eq!(layout.ring_size, 4);
        assert_eq!(layout.table_width, 498);
        use GroupRole::*;
        assert_eq!(layout.groups, [Gdn, Gdn, Gdn, Ple, QsaRing, QsaMain]);
        assert_eq!(layout.layers.len(), 40);
        for (l, placement) in layout.layers.iter().enumerate() {
            let j = (l / 4) as i64;
            match placement.mixer {
                MixerPlacement::Gdn { group, offset } => {
                    assert_ne!(l % 4, 3, "layer {l}");
                    assert_eq!((group, offset), (l % 4, j * LAYER_PAGE_BYTES), "layer {l}");
                }
                MixerPlacement::Qsa(q) => {
                    assert_eq!(l % 4, 3, "layer {l}");
                    assert_eq!((q.block_size, q.ring_size), (2112, 4));
                    assert_eq!(q.kv_offset, 10 * COMPRESSED_BYTES + j * LAYER_PAGE_BYTES);
                    assert_eq!(q.compressed_offset, j * COMPRESSED_BYTES);
                    assert_eq!(q.ring_offset, j * RING_BYTES);
                }
            }
            assert_eq!(placement.ple_offset, (l == 1).then_some(0), "layer {l}");
        }
        // The capacity check: 3 GDN, PLE and ring blocks and 497 attention
        // blocks for a 1M request.
        assert_eq!(layout.blocks_per_request(FP8_KV.max_model_len), 502);
        // The tape's _zero_kv_blocks_kernel tables: 29 segments of int32
        // pages [33792, 280 x 9, 33792 x 9, 270336 x 10].
        let pages: Vec<i64> = layout
            .zero_segments()
            .unwrap()
            .iter()
            .map(|s| s.1)
            .collect();
        let expected: Vec<i64> = [33_792]
            .into_iter()
            .chain([280; 9])
            .chain([33_792; 9])
            .chain([270_336; 10])
            .collect();
        assert_eq!(pages, expected);
    }
}

/// The compact plan of the NVFP4-KV route, from the reference's server log
/// of capture `c5-nvfp4kv`: "Compact QSA KV backing: 810489728 bytes; page
/// bytes [6488064 x 5, 1081344, 11200, 7434240]; group block counts (2, 2,
/// 2, 2, 2, 2, 2, 100)".
#[test]
fn compact_layout_matches_the_nvfp4_server_log() {
    const MAIN_PAGE: i64 = 2112 * 288;
    let config = TextConfig::from_checkpoint(&common::model_dir()).unwrap();
    for rank in 0..WORLD {
        let tp = TpRank::new(rank, WORLD).unwrap();
        let layout = KvLayout::new(
            &config,
            tp,
            1,
            NVFP4_KV.max_model_len,
            NVFP4_KV.kv_cache_dtype,
        )
        .unwrap();
        // The block size still comes from the fp8 row of the platform.
        assert_eq!(layout.block_size, 2112);
        assert_eq!(layout.layer_page_bytes, LAYER_PAGE_BYTES);
        assert_eq!(layout.main_page_bytes, MAIN_PAGE);
        use GroupRole::*;
        assert_eq!(
            layout.groups,
            [Gdn, Gdn, Gdn, Gdn, Gdn, Ple, QsaRing, QsaMain]
        );
        assert_eq!(
            layout.group_bytes,
            [6_488_064, 6_488_064, 6_488_064, 6_488_064, 6_488_064, 1_081_344, 11_200, 7_434_240]
        );
        let pools = layout.pools(NVFP4_KV.kv_plan).unwrap();
        let blocks: Vec<usize> = pools.iter().map(|p| p.blocks).collect();
        assert_eq!(blocks, [2, 2, 2, 2, 2, 2, 2, 100]);
        let end = pools
            .iter()
            .map(|p: &GroupPool| p.base + p.blocks as i64 * p.page_bytes)
            .max()
            .unwrap();
        assert_eq!(end, 810_489_728);
        // The history group last, the others in group order before it.
        assert_eq!(pools[7].base, 810_489_728 - 100 * 7_434_240);
        assert_eq!(pools[0].base, 0);
        assert_eq!(pools[6].base + 2 * 11_200, pools[7].base);
        let mut gdn = 0;
        for (l, placement) in layout.layers.iter().enumerate() {
            match placement.mixer {
                MixerPlacement::Gdn { group, offset } => {
                    // The GDN layers in order, dealt round-robin over five
                    // groups of six.
                    assert_eq!(
                        (group, offset),
                        (gdn % 5, (gdn / 5) as i64 * LAYER_PAGE_BYTES)
                    );
                    gdn += 1;
                }
                MixerPlacement::Qsa(q) => {
                    let j = (l / 4) as i64;
                    assert_eq!(q.compressed_offset, j * COMPRESSED_BYTES, "layer {l}");
                    assert_eq!(
                        q.kv_offset,
                        10 * COMPRESSED_BYTES + j * MAIN_PAGE,
                        "layer {l}"
                    );
                    assert_eq!(q.ring_offset, j * RING_BYTES, "layer {l}");
                }
            }
        }
        assert_eq!(gdn, 30);
        // One zeroer per pool: the rings, and the compressed and main KV of
        // the history; the state groups have no attention layers.
        let segments: Vec<Vec<i64>> = layout
            .group_zero_segments()
            .unwrap()
            .iter()
            .map(|g| g.iter().map(|s| s.1).collect())
            .collect();
        assert!(segments[..6].iter().all(Vec::is_empty));
        assert_eq!(segments[6], [280; 10]);
        let history: Vec<i64> = [33_792; 10]
            .into_iter()
            .chain([MAIN_PAGE / 4; 10])
            .collect();
        assert_eq!(segments[7], history);
    }
}

/// The largest |Δlogprob| over the tokens both top-20 lists hold.
fn max_logprob_diff(ours: &[(i64, f64)], theirs: &[(i64, f64)]) -> f64 {
    ours.iter()
        .filter_map(|(t, a)| {
            theirs
                .iter()
                .find(|(u, _)| u == t)
                .map(|(_, b)| (a - b).abs())
        })
        .fold(0.0, f64::max)
}

#[test]
fn runner_reproduces_the_tape_run() {
    reproduce(
        "runner_reproduces_the_tape_run",
        FP8_TAPE,
        Reference::Deterministic,
    );
}

#[test]
fn runner_reproduces_the_nvfp4_tape_run() {
    reproduce(
        "runner_reproduces_the_nvfp4_tape_run",
        NVFP4_TAPE,
        Reference::Deterministic,
    );
}

#[test]
fn runner_reproduces_the_int4_tape_run() {
    reproduce(
        "runner_reproduces_the_int4_tape_run",
        INT4_TAPE,
        Reference::Nondeterministic,
    );
}

/// Whether the route's reference reproduces itself up to the QSA indexer
/// budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Reference {
    /// Bit for bit: tokens and served logprobs must equal the tape's.
    Deterministic,
    /// Not even there: the INT4 route's routed experts (Humming stream-K,
    /// `tests/modules.rs`). Two tape runs (`p3-tape-int4`,
    /// `p3-tape-int4-b`) served the same greedy tokens for all four prompts,
    /// with top-20 logprobs up to 1.33 apart; the tokens must equal the
    /// tape's, the logprob differences are reported.
    Nondeterministic,
}

/// Greedy generation of the tape run's prompts on `tape`'s route.
fn reproduce(name: &str, tape: TapeRoute, reference: Reference) {
    let _gpus = support::gpus();
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let files = route_files(&tape.route);
        let ckpt = Checkpoint::open(&files.model_dir)?;
        let config = TextConfig::from_checkpoint(&files.model_dir)?;
        let budget = config
            .indexer_budget
            .expect("the route's QSA indexer budget");
        let requests: Vec<Served> = PROMPTS.into_iter().map(|p| served(tape.tape, p)).collect();
        let setup = RankSetup {
            files: &files,
            ckpt: &ckpt,
            config: &config,
            group,
            devices: &DEVICES,
            route: tape.route,
            images: None,
        };
        let rank = group.rank();
        let route = setup.route_sampling()?;
        let generations: Vec<Generation> = setup.with_runner(|runner| {
            requests
                .iter()
                .map(|r| {
                    // The Phase-2 parity client's body: greedy, 20 logprobs.
                    let params = route.params(
                        &json!({
                            "max_tokens": r.tokens.len(),
                            "ignore_eos": true,
                            "temperature": 0.0,
                            "logprobs": NUM_LOGPROBS,
                        }),
                        r.prompt.len(),
                    )?;
                    let g = runner.generate(&GenerateRequest {
                        prompt_token_ids: &r.prompt,
                        params: &params,
                        forced_output: None,
                        record: false,
                    })?;
                    eprintln!(
                        "rank {rank} {}: {} + {} tokens in {:.1} s",
                        r.label,
                        r.prompt.len(),
                        g.output_token_ids.len(),
                        g.wall_s
                    );
                    Ok(g)
                })
                .collect()
        })?;
        let problems = check_generations(rank, budget, &requests, &generations, reference);
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// The problems of one rank's generations.
fn check_generations(
    rank: usize,
    budget: i64,
    requests: &[Served],
    generations: &[Generation],
    reference: Reference,
) -> Vec<String> {
    // Up to the QSA indexer budget every compressed block is visible and
    // the reference is bitwise deterministic: tokens and served logprobs
    // must be equal. Above it the reference's persistent_topk scatters on
    // SM75 and the reference differs from itself from output position 0
    // (deviation A6, BEFUND-PHASE2 §1); the replay test with the recorded
    // block selection checks those logprobs. The greedy tokens of these
    // prompts agreed in every reference run, so they must agree here.
    let mut problems = Vec::new();
    for (r, g) in requests.iter().zip(generations) {
        if g.output_token_ids != r.tokens {
            problems.push(format!(
                "rank {rank} {}: tokens {:?}, served {:?}",
                r.label, g.output_token_ids, r.tokens
            ));
        }
        if g.finish_reason != FinishReason::Length {
            problems.push(format!("rank {rank} {}: {:?}", r.label, g.finish_reason));
        }
        let within_budget = reference == Reference::Deterministic
            && (r.prompt.len() + r.tokens.len()) as i64 <= budget;
        for (i, (ours, theirs)) in g.top_logprobs.iter().zip(&r.top_logprobs).enumerate() {
            if within_budget && ours != theirs {
                problems.push(format!(
                    "rank {rank} {} token {i}: top logprobs\n  ours   {ours:?}\n  served {theirs:?}",
                    r.label
                ));
            }
            if !within_budget && rank == 0 {
                eprintln!(
                    "{} token {i}: max |Δlogprob| {:.4} over the common top 20 ({})",
                    r.label,
                    max_logprob_diff(ours, theirs),
                    match reference {
                        Reference::Deterministic => "above the indexer budget",
                        Reference::Nondeterministic => "nondeterministic reference",
                    }
                );
            }
        }
    }
    problems
}
