// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The error of GPU kernels against the same computation in FP64, on recorded
//! hidden states (Phase 9, `docs/rust-port/FINDINGS-KERNELS.md`). A new kernel
//! may take the place of today's only if its error is not larger
//! ([`KernelError::may_replace`]).

#[path = "common/accuracy.rs"]
mod accuracy;
mod common;

use std::path::Path;

use accuracy::{exact, KernelError};
use half::f16;
use vllm_loader::Checkpoint;
use vllm_model::dflash::{
    unified_attention, AttentionBatch, AttentionShape, DraftCache, KvScales, SplitKScratch,
};
use vllm_model::hc::{grouped_gemma_rmsnorm, hc_silu, GatedResidual, GatedResidualWeights};
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::model::TEXT_MODEL;
use vllm_model::moe::MoeBlock;
use vllm_model::weights::MoeWeights;
use vllm_model::{ops, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

/// Rows of a decode step: one token, one with seven drafts, two of those.
const ROWS: [i64; 3] = [1, 8, 16];

/// Columns of the draft attention's block table.
const TABLE_WIDTH: usize = 96;

fn on_cpu(values: &[f64], dtype: DType) -> Tensor {
    let t = Tensor::from_slice(values, &[values.len() as i64], Device::Cpu).unwrap();
    ops::to_dtype(&t, dtype).unwrap()
}

#[test]
fn errors_are_relative_to_the_exact_output() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let truth = on_cpu(&[3.0, -4.0, 0.0, 0.0], DType::F64);
    let same = KernelError::of(&on_cpu(&[3.0, -4.0, 0.0, 0.0], DType::F16), &truth);
    assert_eq!(same, KernelError { rms: 0.0, max: 0.0 });
    // The errors are 1 and 0.5, the root mean square of the values is 2.5.
    let off = KernelError::of(&on_cpu(&[3.0, -3.0, 0.5, 0.0], DType::F16), &truth);
    assert!((off.rms - 1.25_f64.sqrt() / 5.0).abs() < 1e-15, "{off}");
    assert!((off.max - 0.4).abs() < 1e-15, "{off}");
    assert!(same.may_replace(&off) && off.may_replace(&off) && !off.may_replace(&same));
}

/// The products of the last hyperconnection, as cuBLAS computes them today:
/// adding up in FP32 leaves little more than the rounding of the result to
/// FP16, which is at most 2^-11 of a value.
#[test]
fn todays_products_against_fp64() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let loader = WeightLoader::new(&ckpt, &config, TpRank::new(0, 2).unwrap(), device).unwrap();
    let rt = Runtime::new(0, &common::triton_aot_dir()).unwrap();
    let mixer = loader.final_mixer().unwrap();
    let dumps = common::StepDumps::open("short-sky-blue", 0, "step1");
    let last = format!("{TEXT_MODEL}.layers.{}", config.num_hidden_layers - 1);
    let hidden = common::dump_tensor(&dumps.one(&last), "out.0", device);
    for rows in ROWS {
        let hidden = ops::narrow(&hidden, 0, 0, rows).unwrap();
        let (eps, count) = (config.rms_norm_eps, config.hc_count);
        let xn = grouped_gemma_rmsnorm(&rt, &hidden, &mixer.hc_norm, eps, count).unwrap();
        let down = ops::linear(&xn, &mixer.down).unwrap();
        let lowrank = hc_silu(&rt, &down, count).unwrap();
        for (what, x, w) in [("down", &xn, &mixer.down), ("up", &lowrank, &mixer.up)] {
            let today = ops::linear(x, w).unwrap();
            let error = KernelError::of(&today, &ops::linear(&exact(x), &exact(w)).unwrap());
            println!("{what}, {rows} rows: {error}");
            assert!(error.rms < 2_f64.powi(-11), "{what}, {rows} rows: {error}");
        }
    }
}

/// `x * sigmoid(x)`.
fn silu(x: &Tensor) -> Tensor {
    ops::mul(x, &ops::sigmoid(x).unwrap()).unwrap()
}

/// The mix of a hyperconnection in FP64: the hidden states in, the block's
/// input and the logits of the injection out.
fn exact_mix(config: &TextConfig, w: &GatedResidualWeights, hidden: &Tensor) -> [Tensor; 2] {
    let count = config.hc_count;
    let (rows, dim) = (hidden.sizes().unwrap()[0], config.hidden_size);
    let streams = |t: &Tensor| ops::view(t, &[-1, count, dim]).unwrap();
    let x = streams(&exact(hidden));
    let mean = ops::mean_keepdim(&ops::mul(&x, &x).unwrap(), -1).unwrap();
    let scale = ops::rsqrt(&ops::add_scalar(&mean, config.rms_norm_eps).unwrap()).unwrap();
    let affine = streams(&ops::add_scalar(&exact(&w.hc_norm), 1.0).unwrap());
    let x = ops::mul(&ops::mul(&x, &scale).unwrap(), &affine).unwrap();
    let flat = ops::view(&x, &[rows, count * dim]).unwrap();
    let down = ops::linear(&flat, &exact(&w.down)).unwrap();
    let lowrank = ops::narrow(&down, 1, 0, config.hc_lowrank).unwrap();
    let lowrank = silu(&ops::div_scalar(&lowrank, count as f64).unwrap());
    let gate = ops::sigmoid(&ops::linear(&lowrank, &exact(&w.up)).unwrap()).unwrap();
    let mixed = ops::sum(&ops::mul(&streams(&gate), &x).unwrap(), 1).unwrap();
    [
        ops::div_scalar(&mixed, count as f64).unwrap(),
        ops::narrow(&down, 1, config.hc_lowrank, count).unwrap(),
    ]
}

/// The shared expert with its gate in FP64, this rank's part.
fn exact_shared_expert(w: &MoeWeights, x: &Tensor) -> Tensor {
    let x = exact(x);
    let gate_up = ops::linear(&x, &exact(&w.shared_gate_up)).unwrap();
    let [gate, up] = <[Tensor; 2]>::try_from(ops::chunk(&gate_up, 2, -1).unwrap()).unwrap();
    let act = ops::mul(&silu(&gate), &up).unwrap();
    let down = ops::linear(&act, &exact(&w.shared_down)).unwrap();
    let gate = ops::linear(&x, &exact(&w.shared_expert_gate)).unwrap();
    ops::mul(&down, &ops::sigmoid(&gate).unwrap()).unwrap()
}

/// What a layer computes today in several kernels, with FP16 values between
/// them: the starting point for one kernel that does all of it.
#[test]
fn todays_chains_against_fp64() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let tp = TpRank::new(0, 2).unwrap();
    let humming = common::humming_aot_dir();
    let kernels = HummingKernels::open(&humming).unwrap();
    let repack = WeightRepack::for_checkpoint(&kernels, 0, ckpt.dir()).unwrap();
    let dispatch = HummingDispatch::open(&kernels, &humming).unwrap();
    let rt = Runtime::new(0, &common::triton_aot_dir()).unwrap();
    let loader = WeightLoader::new(&ckpt, &config, tp, device).unwrap();
    let dumps = common::StepDumps::open("short-sky-blue", 0, "step1");
    for l in [1, 16, 31] {
        let w = loader.layer(l, &repack).unwrap();
        let before = dumps.one(&format!("{TEXT_MODEL}.layers.{}", l - 1));
        let hidden = common::dump_tensor(&before, "out.0", device);
        let mixer = GatedResidual::new(
            "mlp_hyper_connection".to_owned(),
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            true,
            w.mlp_hc.shallow_clone().unwrap(),
        );
        let moe = MoeBlock::new("mlp".to_owned(), &config, tp, &w.mlp, &dispatch.moe, &rt).unwrap();
        for rows in ROWS {
            let hidden = ops::narrow(&hidden, 0, 0, rows).unwrap();
            let [input, injection] = exact_mix(&config, &w.mlp_hc, &hidden);
            let today = mixer.mix(&rt, hidden).unwrap();
            let shared = moe.shared_expert(&rt, &today.block_input).unwrap();
            let truth = exact_shared_expert(&w.mlp, &today.block_input);
            for (what, today, truth) in [
                ("mix", &today.block_input, &input),
                ("injection", &today.injection.unwrap(), &injection),
                ("shared expert", &shared, &truth),
            ] {
                let error = KernelError::of(today, truth);
                println!("layer {l}, {what}, {rows} rows: {error}");
                assert!(error.rms < 2_f64.powi(-9), "layer {l}, {what}, {rows} rows");
            }
        }
    }
}

/// Numbers with a normal distribution, always the same ones.
struct Normal(u64);

impl Normal {
    /// SplitMix64, as a number above 0 and up to 1.
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11).wrapping_add(1) as f64 / (1_u64 << 53) as f64
    }

    fn values(&mut self, count: i64) -> Vec<f16> {
        (0..count)
            .map(|_| {
                let radius = (-2.0 * self.uniform().ln()).sqrt();
                f16::from_f64(radius * (std::f64::consts::TAU * self.uniform()).cos())
            })
            .collect()
    }
}

/// The attention of a draft model that is not causal, computed in FP64:
/// `q` `[rows, heads, dim]` over `key` and `value` `[tokens, kv heads, dim]`,
/// whose last `rows` tokens are those of the queries.
fn exact_attention(shape: AttentionShape, q: &[f16], key: &[f16], value: &[f16]) -> Vec<f64> {
    let [heads, kv_heads, dim] =
        [shape.heads, shape.kv_heads, shape.head_dim].map(|n| usize::try_from(n).unwrap());
    let window = usize::try_from(shape.window).unwrap();
    let (rows, tokens) = (q.len() / (heads * dim), key.len() / (kv_heads * dim));
    let of = |t: &[f16], at: usize| -> Vec<f64> {
        t[at * dim..][..dim].iter().map(|v| v.to_f64()).collect()
    };
    let mut out = Vec::with_capacity(q.len());
    for row in 0..rows {
        let position = tokens - rows + row;
        let seen = (position + 1).saturating_sub(window)..tokens.min(position + window);
        for head in 0..heads {
            let query = of(q, row * heads + head);
            let kv_head = head / (heads / kv_heads);
            let score = |token: usize| -> f64 {
                let key = of(key, token * kv_heads + kv_head);
                let dot: f64 = query.iter().zip(&key).map(|(q, k)| q * k).sum();
                dot / (dim as f64).sqrt()
            };
            let scores: Vec<f64> = seen.clone().map(score).collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut sum, mut mean) = (0.0, vec![0.0; dim]);
            for (token, score) in seen.clone().zip(scores) {
                let weight = (score - top).exp();
                sum += weight;
                for (m, v) in mean.iter_mut().zip(of(value, token * kv_heads + kv_head)) {
                    *m += weight * v;
                }
            }
            out.extend(mean.iter().map(|m| m / sum));
        }
    }
    out
}

/// The attention of Muse's draft model in its two forms, over keys that match
/// the queries not at all or well: the split one must not be farther from
/// FP64 than the original's.
#[test]
fn split_draft_attention_is_as_exact_as_the_original() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let rt = Runtime::new(0, &common::muse_aot_dir().join("triton")).unwrap();
    let shape = AttentionShape {
        heads: 16,
        kv_heads: 4,
        head_dim: 128,
        window: 2048,
        causal: false,
    };
    let (rows, block_size) = (8, 64);
    let scratch = SplitKScratch::new(&rt, rows, shape.heads, shape.head_dim).unwrap();
    let scales = KvScales::unit(&rt).unwrap();
    let mut random = Normal(9);
    // Fewer tokens than segments, within the window, just over it, far more.
    for tokens in [9_i64, 300, 2047, 2049, 5000] {
        for alike in [0.0, 0.5, 2.0] {
            let blocks = (tokens + block_size - 1) / block_size;
            let kv_len = shape.kv_heads * shape.head_dim;
            let mut key = random.values(blocks * block_size * kv_len);
            let value = random.values(blocks * block_size * kv_len);
            let q = random.values(rows * shape.heads * shape.head_dim);
            // Every 97th token's key has something of a query of its head.
            let dim = shape.head_dim as usize;
            for token in (0..tokens as usize).step_by(97) {
                for kv_head in 0..shape.kv_heads as usize {
                    let row = token % rows as usize;
                    let query = (row * shape.heads as usize + kv_head * 4 + token % 4) * dim;
                    let at = (token * shape.kv_heads as usize + kv_head) * dim;
                    for d in 0..dim {
                        let sum = key[at + d].to_f64() + alike * q[query + d].to_f64();
                        key[at + d] = f16::from_f64(sum);
                    }
                }
            }
            let on_card =
                |values: &[f16], sizes: &[i64]| Tensor::from_slice(values, sizes, device).unwrap();
            let pages = [blocks, block_size, shape.kv_heads, shape.head_dim];
            let cache = DraftCache {
                key: on_card(&key, &pages),
                value: on_card(&value, &pages),
                block_size,
                group: 0,
            };
            let ints =
                |values: &[i32], sizes: &[i64]| Tensor::from_slice(values, sizes, device).unwrap();
            // As in the route, the table has room for more blocks.
            let mut table: Vec<i32> = (0..blocks as i32).collect();
            table.resize(TABLE_WIDTH, 0);
            let q_sizes = [rows, shape.heads, shape.head_dim];
            let q_card = on_card(&q, &q_sizes);
            let run = |scratch| {
                let batch = AttentionBatch {
                    num_reqs: 1,
                    positions: &q_card,
                    slots: &[],
                    block_tables: &[ints(&table, &[1, TABLE_WIDTH as i64])],
                    seq_lens: &ints(&[tokens as i32], &[1]),
                    query_start_loc: &ints(&[0, rows as i32], &[2]),
                    scales: &scales,
                    scratch,
                };
                let out = ops::full(&q_sizes, 9.0, DType::F16, device).unwrap();
                unified_attention(&rt, shape, &cache, &batch, &q_card, &out).unwrap();
                out
            };
            let used = (tokens * kv_len) as usize;
            let truth = exact_attention(shape, &q, &key[..used], &value[..used]);
            let truth = Tensor::from_slice(&truth, &q_sizes, device).unwrap();
            let today = KernelError::of(&run(None), &truth);
            let split = KernelError::of(&run(Some(&scratch)), &truth);
            println!("{tokens} tokens, {alike}: original {today}; split {split}");
            assert!(split.may_replace(&today), "{tokens} tokens, {alike}");
        }
    }
}
