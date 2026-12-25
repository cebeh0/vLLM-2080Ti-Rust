// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The parts of the DFlash2 draft model that need no second rank (Phase 6,
//! Baustein 6): its weights on both ranks against the reference's manifest
//! (tape run `p6-b6-tape`, `weights-draft/rank<r>.jsonl`), and the inputs
//! kernel against a model of it on the host, in the cases a tape rarely or
//! never has: text at the length limit, blocks the window has left or that
//! do not exist yet, every number of rejected drafts, prompts of any
//! length. The passes themselves are compared in `vllm-runner/tests/dflash.rs`.

mod common;

use std::collections::BTreeSet;
use std::path::Path;

use sha2::{Digest, Sha256};
use vllm_loader::Checkpoint;
use vllm_model::dflash::{DraftConfig, DraftInputs, DraftLimits, DraftWeights, Mlp, TargetStep};
use vllm_model::weights::WeightLoader;
use vllm_model::{ops, Runtime, TextConfig, TpRank};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{DType, Device, Tensor};

const TAPE: &str = "p6-b6-tape";
const WORLD: usize = 2;
const DEVICE: i32 = 0;

fn torch_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "float16",
        DType::F32 => "float32",
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn sha256_hex(t: &Tensor) -> String {
    let bytes = ops::contiguous(t).unwrap().to_bytes().unwrap();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Every tensor and bound of the draft model as rank `rank` holds it. Not
/// loaded: the scales of the attention's quantized cache (1.0, made by the
/// model) and the mask embedding, zeros the reference allocates and never
/// reads, since the checkpoint has none.
fn weight_problems(rank: usize) -> Vec<String> {
    let dir = common::draft_model_dir();
    let config = DraftConfig::from_dir(&dir).unwrap();
    let weights = DraftWeights::load(
        &Checkpoint::open(&dir).unwrap(),
        &config,
        TpRank::new(rank, WORLD).unwrap(),
        Device::Cuda(DEVICE),
    )
    .unwrap();
    let manifest = common::weight_manifest_at(
        &common::tape_run_trace_dir(TAPE)
            .join("weights-draft")
            .join(format!("rank{rank}.jsonl")),
    );
    let mut problems = Vec::new();
    let mut held = BTreeSet::new();
    // Embedding and head are the target's, which the reference's draft model
    // refers to.
    let target_dir = common::model_dir();
    let target_ckpt = Checkpoint::open(&target_dir).unwrap();
    let target = TextConfig::from_checkpoint(&target_dir).unwrap();
    let loader = WeightLoader::new(
        &target_ckpt,
        &target,
        TpRank::new(rank, WORLD).unwrap(),
        Device::Cuda(DEVICE),
    )
    .unwrap();
    let (embed_tokens, lm_head) = (loader.embed_tokens().unwrap(), loader.lm_head().unwrap());
    let mut named = weights.named_tensors();
    named.push(("model.embed_tokens.weight".into(), &embed_tokens));
    named.push(("lm_head.weight".into(), &lm_head));
    for (name, t) in named {
        let Some(e) = manifest.get(&name) else {
            problems.push(format!("rank {rank}: {name} not in the manifest"));
            continue;
        };
        let ours = (
            t.sizes().unwrap(),
            t.strides().unwrap(),
            torch_dtype(t.dtype().unwrap()).to_owned(),
            sha256_hex(t),
        );
        let theirs = (
            e.shape.clone(),
            e.strides.clone(),
            e.dtype.clone(),
            e.sha256.clone(),
        );
        if ours != theirs {
            problems.push(format!(
                "rank {rank}: {name}: {ours:?}, reference {theirs:?}"
            ));
        }
        assert!(held.insert(name.clone()), "{name} named twice");
    }
    for (l, w) in weights.layers.iter().enumerate() {
        let mlp = Mlp::new(
            String::new(),
            &w.gate_up_proj,
            &w.down_proj,
            w.down_proj_l2_bound,
            WORLD,
        );
        let bounds = [
            ("down_projection_l2_bound", w.down_proj_l2_bound),
            ("accumulation_limit", mlp.accumulation_limit()),
        ];
        for (bound, ours) in bounds {
            let name = format!("layers.{l}.mlp.{bound}");
            let theirs = manifest.get(&name).and_then(|e| e.value);
            if theirs != Some(ours) {
                problems.push(format!("rank {rank}: {name}: {ours}, reference {theirs:?}"));
            }
            held.insert(name);
        }
    }
    const NOT_LOADED: [&str; 5] = [
        ".attn._k_scale",
        ".attn._v_scale",
        ".attn._q_scale",
        ".attn._prob_scale",
        ".mask_embedding",
    ];
    for (name, e) in &manifest {
        let skipped = e.alias || NOT_LOADED.iter().any(|s| name.ends_with(s));
        if !skipped && !held.contains(name) {
            problems.push(format!("rank {rank}: {name} not loaded"));
        }
    }
    println!("rank {rank}: {} tensors and bounds compared", held.len());
    problems
}

#[test]
fn draft_weights_match_the_reference() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let problems: Vec<String> = (0..WORLD).flat_map(weight_problems).collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

/// A small generator (xorshift64*): the cases are the same in every run.
struct Random(u64);

impl Random {
    fn below(&mut self, n: i64) -> i64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 33) as i64 % n
    }

    fn one_in(&mut self, n: i64) -> bool {
        self.below(n) == 0
    }
}

const BLOCK_SIZE: i64 = 2304;
const MASK_TOKEN: i64 = 248_077;
const QUERY: i64 = 8;

/// The route of four requests, with texts short enough to reach the limit
/// often: 16 blocks and a part of one. The kernels are specialized on
/// multiples of 16, which this limit is like the route's.
const LIMITS: DraftLimits = DraftLimits {
    max_num_reqs: 4,
    max_num_tokens: 4096,
    max_model_len: 38_400,
    num_drafts: 7,
};
/// Columns of the block table: those of the route.
const TABLE_WIDTH: i64 = 114;

/// One request of a made-up step.
#[derive(Debug)]
struct Request {
    row: i64,
    /// Tokens before the step and in it.
    start: i64,
    tokens: i64,
    sampled: i64,
    rejected: i64,
    blocks: Vec<i32>,
}

/// What the kernel must write, as `_prepare_dflash_inputs_kernel` and
/// `_pad_dflash_inputs` describe it.
#[derive(Debug, PartialEq)]
struct Expected {
    input_ids: Vec<i32>,
    positions: Vec<i64>,
    is_padding: Vec<bool>,
    query_start_loc: Vec<i32>,
    seq_lens: Vec<i32>,
    query_slots: Vec<i64>,
    context_positions: Vec<i64>,
    context_slots: Vec<i64>,
    sample_indices: Vec<i64>,
    sample_pos: Vec<i64>,
    sample_idx_mapping: Vec<i64>,
}

fn slot(blocks: &[i32], pos: i64) -> i64 {
    let column = (pos / BLOCK_SIZE).min(TABLE_WIDTH - 1);
    match blocks[column as usize] {
        0 => -1,
        block => i64::from(block) * BLOCK_SIZE + pos % BLOCK_SIZE,
    }
}

fn expected(requests: &[Request], last_sampled: &[i64], next_prefill: &[i32]) -> Expected {
    let (max_reqs, max_tokens) = (LIMITS.max_num_reqs, LIMITS.max_num_tokens);
    let samples = (max_reqs * LIMITS.num_drafts) as usize;
    let mut e = Expected {
        input_ids: vec![0; max_tokens as usize],
        positions: vec![0; max_tokens as usize],
        is_padding: vec![true; max_tokens as usize],
        query_start_loc: vec![(requests.len() as i64 * QUERY) as i32; max_reqs as usize + 1],
        seq_lens: vec![0; max_reqs as usize],
        query_slots: vec![-1; max_tokens as usize],
        context_positions: Vec::new(),
        context_slots: Vec::new(),
        sample_indices: vec![0; samples],
        sample_pos: vec![0; samples],
        sample_idx_mapping: vec![-1; samples],
    };
    for (i, r) in requests.iter().enumerate() {
        let kept = r.tokens - r.rejected;
        for j in 0..r.tokens {
            let held = j < kept;
            e.context_positions.push(if held { r.start + j } else { 0 });
            e.context_slots.push(if held {
                slot(&r.blocks, r.start + j)
            } else {
                -1
            });
        }
        let next = r.start + kept;
        let first = i * QUERY as usize;
        e.query_start_loc[i] = first as i32;
        e.seq_lens[i] = (next + QUERY).min(LIMITS.max_model_len) as i32;
        for q in 0..QUERY {
            let at = first + q as usize;
            e.input_ids[at] = match q {
                0 if r.sampled > 0 => last_sampled[r.row as usize] as i32,
                0 => next_prefill[r.row as usize],
                _ => MASK_TOKEN as i32,
            };
            e.is_padding[at] = false;
            e.positions[at] = (next + q).min(LIMITS.max_model_len - 1);
            e.query_slots[at] = slot(&r.blocks, next + q);
            if q > 0 {
                let s = i * LIMITS.num_drafts as usize + q as usize - 1;
                e.sample_indices[s] = at as i64;
                e.sample_pos[s] = next + q;
                e.sample_idx_mapping[s] = r.row;
            }
        }
    }
    e
}

/// A step of up to four requests that decode, start or continue a prompt.
fn random_requests(random: &mut Random) -> Vec<Request> {
    let mut rows: Vec<i64> = (0..LIMITS.max_num_reqs).collect();
    let mut budget = LIMITS.max_num_tokens;
    (0..=random.below(LIMITS.max_num_reqs))
        .map(|_| {
            let row = rows.remove(random.below(rows.len() as i64) as usize);
            let decodes = random.one_in(2);
            let tokens = if decodes {
                QUERY
            } else {
                1 + random.below((budget.min(2400) - 4 * QUERY).max(1))
            };
            budget -= tokens;
            let room = LIMITS.max_model_len - tokens;
            // At the limit, around a block boundary, or anywhere.
            let start = match random.below(4) {
                0 => room - random.below(12).min(room),
                1 => (random.below(room / BLOCK_SIZE) + 1) * BLOCK_SIZE - random.below(20),
                _ => random.below(room),
            };
            let in_prompt = !decodes && random.one_in(2);
            let (sampled, rejected) = match (decodes, in_prompt) {
                (true, _) => {
                    let rejected = random.below(QUERY);
                    (QUERY - rejected, rejected)
                }
                (false, true) => (0, 0),
                (false, false) => (1, 0),
            };
            // The blocks from the window's first on, up to one behind the
            // step's last or none for the drafts to come.
            let first = (start - 2047).max(0) / BLOCK_SIZE + i64::from(random.one_in(8));
            let last = (start + tokens - 1 + random.below(2) * QUERY) / BLOCK_SIZE;
            let blocks = (0..TABLE_WIDTH)
                .map(|c| {
                    if c < first || c > last {
                        0
                    } else {
                        1 + random.below(398) as i32
                    }
                })
                .collect();
            Request {
                row,
                start,
                tokens,
                sampled,
                rejected,
                blocks,
            }
        })
        .collect()
}

#[test]
fn inputs_kernel_matches_a_model_on_the_host() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let triton = common::multi_aot_dir("4x262K").join("triton");
    let rt = Runtime::new(DEVICE, &triton).unwrap();
    let device = rt.device();
    let inputs = DraftInputs::new(&rt, LIMITS, MASK_TOKEN, BLOCK_SIZE).unwrap();
    let mut random = Random(0x5eed_0b06);
    let (mut temperatures, mut seeds) = (vec![0f32; 4], vec![0i64; 4]);
    // Whether the cases met what they are for: limits of the text, missing
    // blocks for context and drafts, prompts, every number of rejections.
    let mut met = [0usize; 4];
    let mut rejections = BTreeSet::new();
    for case in 0..400 {
        let requests = random_requests(&mut random);
        let last_sampled: Vec<i64> = (0..4).map(|_| random.below(248_320)).collect();
        let next_prefill: Vec<i32> = (0..4).map(|_| random.below(248_320) as i32).collect();
        let temperature: Vec<f32> = (0..4).map(|_| random.below(200) as f32 / 100.0).collect();
        let seed: Vec<i64> = (0..4).map(|_| random.below(1 << 30)).collect();
        let e = expected(&requests, &last_sampled, &next_prefill);

        let positions: Vec<i64> = requests
            .iter()
            .flat_map(|r| r.start..r.start + r.tokens)
            .collect();
        let mut starts = vec![0i32];
        for r in &requests {
            temperatures[r.row as usize] = temperature[r.row as usize];
            seeds[r.row as usize] = seed[r.row as usize];
            starts.push(starts[starts.len() - 1] + r.tokens as i32);
            rejections.insert(r.rejected);
            met[2] += usize::from(r.sampled == 0);
        }
        met[0] += usize::from(e.seq_lens.contains(&(LIMITS.max_model_len as i32)));
        let context_misses = requests
            .iter()
            .filter(|r| slot(&r.blocks, r.start) == -1)
            .count();
        met[1] += context_misses;
        met[3] += e.query_slots[..requests.len() * QUERY as usize]
            .iter()
            .filter(|&&s| s == -1)
            .count();

        let n = requests.len() as i64;
        let of =
            |f: fn(&Request) -> i64| -> Vec<i32> { requests.iter().map(|r| f(r) as i32).collect() };
        let table: Vec<i32> = requests.iter().flat_map(|r| r.blocks.clone()).collect();
        let rows: Vec<i64> = requests.iter().map(|r| r.row).collect();
        let num_tokens: Vec<i64> = requests.iter().map(|r| r.tokens).collect();
        let step = TargetStep {
            num_tokens: &num_tokens,
            aux_hidden_states: &[],
            positions: &Tensor::from_slice(&positions, &[positions.len() as i64], device).unwrap(),
            query_start_loc: &Tensor::from_slice(&starts, &[n + 1], device).unwrap(),
            idx_mapping: &Tensor::from_slice(&rows, &[n], device).unwrap(),
            num_sampled: &Tensor::from_slice(&of(|r| r.sampled), &[n], device).unwrap(),
            num_rejected: &Tensor::from_slice(&of(|r| r.rejected), &[n], device).unwrap(),
            last_sampled: &Tensor::from_slice(&last_sampled, &[4, 1], device).unwrap(),
            next_prefill_tokens: &Tensor::from_slice(&next_prefill, &[1, 4], device).unwrap(),
            temperature: &Tensor::from_slice(&temperature, &[4], device).unwrap(),
            seeds: &Tensor::from_slice(&seed, &[4], device).unwrap(),
            block_table: &Tensor::from_slice(&table, &[n, TABLE_WIDTH], device).unwrap(),
        };
        inputs.prepare(&rt, &step).unwrap();

        let context = |t: &Tensor| -> Vec<i64> {
            let mut all = t.to_vec::<i64>().unwrap();
            all.truncate(positions.len());
            all
        };
        let actual = Expected {
            input_ids: inputs.input_ids.to_vec().unwrap(),
            positions: inputs.positions.to_vec().unwrap(),
            is_padding: inputs
                .is_padding
                .to_bytes()
                .unwrap()
                .iter()
                .map(|&b| b != 0)
                .collect(),
            query_start_loc: inputs.query_start_loc.to_vec().unwrap(),
            seq_lens: inputs.seq_lens.to_vec().unwrap(),
            query_slots: inputs.query_slots.to_vec().unwrap(),
            context_positions: context(&inputs.context_positions),
            context_slots: context(&inputs.context_slots),
            sample_indices: inputs.sample_indices.to_vec().unwrap(),
            sample_pos: inputs.sample_pos.to_vec().unwrap(),
            sample_idx_mapping: inputs.sample_idx_mapping.to_vec().unwrap(),
        };
        assert!(actual == e, "case {case}: {requests:?}");
        // Rows of requests that are not in the step stay.
        assert_eq!(inputs.temperature.to_vec::<f32>().unwrap(), temperatures);
        assert_eq!(inputs.seeds.to_vec::<i64>().unwrap(), seeds);

        if case == 0 {
            // More requests or tokens than the buffers hold, or counts that
            // do not fit the step, never reach the kernel.
            let too_many = [8i64; 5];
            let too_long = [LIMITS.max_num_tokens + 1];
            for num_tokens in [&too_many[..], &too_long[..], &[]] {
                let step = TargetStep { num_tokens, ..step };
                assert!(inputs.prepare(&rt, &step).is_err(), "{num_tokens:?}");
            }
            let short = Tensor::from_slice(&[0i64], &[1], device).unwrap();
            let step = TargetStep {
                positions: &short,
                ..step
            };
            assert!(inputs.prepare(&rt, &step).is_err());
        }
    }
    println!("limit, context without block, in prompt, drafts without block: {met:?}");
    assert!(met.iter().all(|&n| n > 20), "{met:?}");
    assert_eq!(rejections.len(), 8);
}
