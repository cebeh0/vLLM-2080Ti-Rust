// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The runner against the parity reference's tape run (`p2-tape`): the
//! KV-cache layout the reference planned, and greedy generation of the
//! run's four prompts in the run's order on one fresh pool of 668 blocks,
//! the run's count. The prompts cover a short prompt, one of two
//! attention blocks, three prefill chunks and sixteen. The tokens must
//! equal the server's, and so must the served top logprobs within the QSA
//! indexer budget (deviation A6).

#[path = "../../vllm-model/tests/common/mod.rs"]
mod common;

use std::path::Path;

use vllm_loader::Checkpoint;
use vllm_model::{TextConfig, TpRank};
use vllm_runner::kv_cache::{GroupRole, KvLayout, MixerPlacement};
use vllm_runner::parity::FinishReason;
use vllm_runner::rank::{RankSetup, RouteFiles};
use vllm_runner::runner::{GenerateRequest, Generation};
use vllm_sys::dist::ThreadGroup;
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};

const WORLD: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1];
const PROMPTS: [&str; 4] = [
    "short-sky-blue",
    "medium-04",
    "raw-repeat-9k",
    "very-long-64k",
];
const NUM_BLOCKS: usize = 668;
const MAX_MODEL_LEN: i64 = 1_048_576;
const MAX_NUM_BATCHED_TOKENS: i64 = 4096;
const NUM_LOGPROBS: i64 = 20;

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
        let layout = KvLayout::new(&config, tp, MAX_MODEL_LEN).unwrap();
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
        assert_eq!(layout.blocks_per_request(MAX_MODEL_LEN), 502);
        // The tape's _zero_kv_blocks_kernel tables: 29 segments of int32
        // pages [33792, 280 x 9, 33792 x 9, 270336 x 10].
        let pages: Vec<i64> = layout.zero_segments().iter().map(|s| s.1).collect();
        let expected: Vec<i64> = [33_792]
            .into_iter()
            .chain([280; 9])
            .chain([33_792; 9])
            .chain([270_336; 10])
            .collect();
        assert_eq!(pages, expected);
    }
}

/// The served record of a prompt of the tape run.
struct Served {
    label: &'static str,
    prompt: Vec<i64>,
    tokens: Vec<i64>,
    top_logprobs: Vec<Vec<(i64, f64)>>,
}

fn served(label: &'static str) -> Served {
    let record = common::served_record(label);
    let ints = |v: &serde_json::Value| -> Vec<i64> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_i64().unwrap())
            .collect()
    };
    let top_logprobs = record["top_logprobs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|position| {
            position
                .as_array()
                .unwrap()
                .iter()
                .map(|e| (e[0].as_i64().unwrap(), e[1].as_f64().unwrap()))
                .collect()
        })
        .collect();
    assert_eq!(record["finish_reason"], "length", "{label}");
    Served {
        label,
        prompt: ints(&record["prompt_token_ids"]),
        tokens: ints(&record["output_token_ids"]),
        top_logprobs,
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
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let files = RouteFiles {
        model_dir: common::model_dir(),
        triton_aot: common::triton_aot_dir(),
        humming_aot: common::humming_aot_dir(),
    };
    let ckpt = Checkpoint::open(&files.model_dir).unwrap();
    let config = TextConfig::from_checkpoint(&files.model_dir).unwrap();
    let budget = config
        .indexer_budget
        .expect("the route's QSA indexer budget");
    let requests: Vec<Served> = PROMPTS.into_iter().map(served).collect();
    let group = ThreadGroup::new(WORLD).unwrap();
    let setup = RankSetup {
        files: &files,
        ckpt: &ckpt,
        config: &config,
        group: &group,
        devices: &DEVICES,
        num_blocks: NUM_BLOCKS,
        max_num_batched_tokens: MAX_NUM_BATCHED_TOKENS,
        max_model_len: MAX_MODEL_LEN,
        num_logprobs: NUM_LOGPROBS,
    };
    let results: Vec<Vec<Generation>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (setup, requests) = (&setup, &requests);
                s.spawn(move || {
                    setup
                        .with_runner(rank, |runner| {
                            requests
                                .iter()
                                .map(|r| {
                                    let g = runner.generate(&GenerateRequest {
                                        prompt_token_ids: &r.prompt,
                                        max_tokens: r.tokens.len(),
                                        ignore_eos: true,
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
                        })
                        .unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    // Up to the QSA indexer budget every compressed block is visible and
    // the reference is bitwise deterministic: tokens and served logprobs
    // must be equal. Above it the reference's persistent_topk scatters on
    // SM75 and the reference differs from itself from output position 0
    // (deviation A6, BEFUND-PHASE2 §1); the replay test with the recorded
    // block selection checks those logprobs. The greedy tokens of these
    // prompts agreed in every reference run, so they must agree here.
    let mut problems = Vec::new();
    for (rank, generations) in results.iter().enumerate() {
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
            let within_budget = (r.prompt.len() + r.tokens.len()) as i64 <= budget;
            for (i, (ours, theirs)) in g.top_logprobs.iter().zip(&r.top_logprobs).enumerate() {
                if within_budget && ours != theirs {
                    problems.push(format!(
                        "rank {rank} {} token {i}: top logprobs\n  ours   {ours:?}\n  served {theirs:?}",
                        r.label
                    ));
                }
                if !within_budget && rank == 0 {
                    eprintln!(
                        "{} token {i}: max |Δlogprob| {:.4} over the common top 20 (above the indexer budget)",
                        r.label,
                        max_logprob_diff(ours, theirs)
                    );
                }
            }
        }
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
