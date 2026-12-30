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

use accuracy::{exact, from_e4m3, KernelError};
use half::f16;
use vllm_loader::Checkpoint;
use vllm_model::dflash::{
    unified_attention, AttentionBatch, AttentionShape, DraftCache, KvScales, SplitKScratch,
};
use vllm_model::drafts::DraftStep;
use vllm_model::gdn::{GdnDims, GdnLayer, GdnMetadata, GdnRequest, GdnState};
use vllm_model::hc::{grouped_gemma_rmsnorm, hc_silu, GatedResidual, GatedResidualWeights, Mixed};
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::model::TEXT_MODEL;
use vllm_model::moe::{MoeBlock, Routing};
use vllm_model::pages::Pages;
use vllm_model::qsa::{
    sparse_paged_attention_gated, KvCacheDtype, QsaBuffers, QsaCache, QsaCacheLayout, QsaDims,
    QsaDrafts, QsaLayer, QsaMetadata, QsaRequest, SparseAttention,
};
use vllm_model::weights::{GdnWeights, MixerWeights, MoeWeights};
use vllm_model::{ops, ModelFamily, NewKernels, Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

/// Rows of a decode step: one token, one with seven drafts, two, three and
/// four of those.
const ROWS: [i64; 5] = [1, 8, 16, 24, 32];
/// A page of Qwen4's KV cache; the kernels of the states are compiled for it.
const PAGE_BYTES: i64 = 13_271_040;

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
        let hidden = round_and_round(&hidden, 0, rows);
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

/// `count` rows of `x` from row `first` on, after the last one the first again:
/// the recorded text has fewer tokens than a step of four requests.
fn round_and_round(x: &Tensor, first: i64, count: i64) -> Tensor {
    let all = x.sizes().unwrap()[0];
    let rows: Vec<i64> = (first..first + count).map(|row| row % all).collect();
    let rows = Tensor::from_slice(&rows, &[count], x.device().unwrap()).unwrap();
    ops::index_select(x, 0, &rows).unwrap()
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

/// The state, the output and the injection logits that layer `layer` of the
/// tape left, the logits as the layer has them: the first columns of the
/// product they come from.
fn left_by(dumps: &common::StepDumps, layer: usize, down: &Tensor) -> [Tensor; 3] {
    let dump = dumps.one(&format!("{TEXT_MODEL}.layers.{layer}"));
    let device = down.device().unwrap();
    let [state, block, logits] = ["out.0", "out.1", "out.2"].map(|key| {
        let recorded = common::dump_tensor(&dump, key, device);
        round_and_round(&recorded, 0, ROWS[ROWS.len() - 1])
    });
    let [rows, count] = <[i64; 2]>::try_from(logits.sizes().unwrap()).unwrap();
    let wide = [rows, down.sizes().unwrap()[0]];
    let wide = ops::full(&wide, 0.0, DType::F16, device).unwrap();
    let columns = ops::narrow(&wide, 1, 0, count).unwrap();
    ops::copy_(&columns, &logits, false).unwrap();
    [state, block, columns]
}

/// The hidden state with the output of the block before, in FP64.
fn exact_combine(config: &TextConfig, state: &Tensor, block: &Tensor, logits: &Tensor) -> Tensor {
    let (rows, count) = (state.sizes().unwrap()[0], config.hc_count);
    let weight = ops::div_scalar(&exact(logits), count as f64).unwrap();
    let weight = ops::mul_scalar(&ops::sigmoid(&weight).unwrap(), 2.0).unwrap();
    let weight = ops::view(&ops::contiguous(&weight).unwrap(), &[rows, count, 1]).unwrap();
    let block = ops::view(&exact(block), &[rows, 1, config.hidden_size]).unwrap();
    let added = ops::mul(&weight, &block).unwrap();
    let state = ops::view(&exact(state), &[rows, count, config.hidden_size]).unwrap();
    ops::view(
        &ops::add(&state, &added).unwrap(),
        &[rows, count * config.hidden_size],
    )
    .unwrap()
}

/// The routing in FP64: per row the weight of every expert, 0 for those that
/// are not chosen.
fn exact_routing(config: &TextConfig, w: &MoeWeights, x: &Tensor) -> Vec<Vec<f64>> {
    let logits = ops::linear(&exact(x), &exact(&w.gate)).unwrap();
    let logits = logits.to_vec::<f64>().unwrap();
    let top_k = config.num_experts_per_tok as usize;
    (logits.chunks(config.num_experts as usize))
        .map(|row| {
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
            let share = |expert: usize| (row[expert] - row[order[0]]).exp();
            let of = &order[..if config.norm_topk_prob {
                top_k
            } else {
                row.len()
            }];
            let total: f64 = of.iter().map(|&e| share(e)).sum();
            let mut weights = vec![0.0; row.len()];
            order[..top_k]
                .iter()
                .for_each(|&e| weights[e] = share(e) / total);
            weights
        })
        .collect()
}

/// `routing` as [`exact_routing`] writes it, and the number of its experts
/// that the exact one does not choose. The likeliest expert must come first.
fn spread(routing: &Routing, truth: &[Vec<f64>]) -> (Tensor, usize) {
    let weights = routing.weights.to_vec::<f32>().unwrap();
    let ids = routing.ids.to_vec::<i32>().unwrap();
    let top_k = ids.len() / truth.len();
    let (mut all, mut others) = (Vec::new(), 0);
    for (row, truth) in truth.iter().enumerate() {
        let mut spread = vec![0.0; truth.len()];
        let chosen = &weights[row * top_k..][..top_k];
        assert!(chosen.windows(2).all(|w| w[0] >= w[1]), "{chosen:?}");
        for (weight, id) in chosen.iter().zip(&ids[row * top_k..]) {
            let expert = usize::try_from(*id).unwrap();
            assert_eq!(spread[expert], 0.0, "row {row} has expert {expert} twice");
            spread[expert] = f64::from(*weight);
            others += usize::from(truth[expert] == 0.0);
        }
        all.extend(spread);
    }
    let sizes = [truth.len() as i64, truth[0].len() as i64];
    (
        Tensor::from_slice(&all, &sizes, Device::Cpu).unwrap(),
        others,
    )
}

/// What a layer of Qwen4 computes around attention and routed experts: the
/// original does it in several kernels with FP16 values between them, this
/// port's kernels must not be farther from FP64.
#[test]
fn own_kernels_of_qwen4_are_as_exact_as_the_original() {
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
    let triton = common::triton_aot_dir();
    let original = Runtime::new(0, &triton).unwrap();
    let new = Runtime::new(0, &triton).unwrap();
    let new = new
        .with_new_kernels(
            NewKernels::ALL.of(ModelFamily::Qwen4),
            &triton.with_file_name("own"),
        )
        .unwrap();
    let loader = WeightLoader::new(&ckpt, &config, tp, device).unwrap();
    let dumps = common::StepDumps::open("short-sky-blue", 0, "step1");
    let mut worse = Vec::new();
    let mut judge = |what: String, original: &Tensor, new: &Tensor, truth: &Tensor| {
        let (original, new) = (
            KernelError::of(original, truth),
            KernelError::of(new, truth),
        );
        println!("{what}: original {original}; new {new}");
        assert!(original.rms < 2_f64.powi(-9), "{what}");
        if !new.may_replace(&original) {
            worse.push(what);
        }
    };
    for l in [1, 16, 31] {
        let w = loader.layer(l, &repack).unwrap();
        let [state, block, logits] = left_by(&dumps, l - 1, &w.attn_hc.down);
        let mixer = |name: &str, w: &GatedResidualWeights| {
            GatedResidual::new(
                name.to_owned(),
                config.hc_count,
                config.hc_lowrank,
                config.rms_norm_eps,
                true,
                w.shallow_clone().unwrap(),
            )
        };
        let attention = mixer("attn_hyper_connection", &w.attn_hc);
        let mlp = mixer("mlp_hyper_connection", &w.mlp_hc);
        let moe = MoeBlock::new(
            "mlp".to_owned(),
            &config,
            tp,
            &w.mlp,
            &dispatch.moe,
            &original,
        );
        let moe = moe.unwrap();
        for rows in ROWS {
            let [state, block, logits] =
                [&state, &block, &logits].map(|t| ops::narrow(t, 0, 0, rows).unwrap());
            let what = |part: &str| format!("layer {l}, {part}, {rows} rows");

            // The mix alone, and behind the sum with the block before.
            let mix = |rt| mlp.mix(rt, state.shallow_clone().unwrap()).unwrap();
            let (today, own) = (mix(&original), mix(&new));
            let [input, injection] = exact_mix(&config, &w.mlp_hc, &state);
            judge(what("mix"), &today.block_input, &own.block_input, &input);
            let logits_of =
                |mixed: &Mixed| mixed.injection.as_ref().unwrap().shallow_clone().unwrap();
            judge(
                what("injection"),
                &logits_of(&today),
                &logits_of(&own),
                &injection,
            );
            let combine = |rt| {
                attention
                    .combine_and_mix(rt, &state, &block, Some(&logits))
                    .unwrap()
            };
            let (both, own) = (combine(&original), combine(&new));
            let truth = exact_combine(&config, &state, &block, &logits);
            judge(what("sum"), &both.hidden_states, &own.hidden_states, &truth);
            let [input, injection] = exact_mix(&config, &w.attn_hc, &truth);
            judge(
                what("mix of the sum"),
                &both.block_input,
                &own.block_input,
                &input,
            );
            judge(
                what("its injection"),
                &logits_of(&both),
                &logits_of(&own),
                &injection,
            );
            // Behind the last layer the original's kernel adds the block's
            // output, with the logits of whichever kernel mixed.
            let last = |mixed: &Mixed| {
                let logits = logits_of(mixed);
                attention
                    .combine(&original, &mixed.hidden_states, &block, Some(&logits))
                    .unwrap()
            };
            let truth = exact_combine(&config, &both.hidden_states, &block, &injection);
            judge(what("sum with it"), &last(&both), &last(&own), &truth);

            // The expert block up to the routed experts.
            let x = &today.block_input;
            let around = |rt| moe.shared_expert_and_routing(rt, x, None).unwrap();
            let ((shared, routing), (own, own_routing)) = (around(&original), around(&new));
            judge(
                what("shared expert"),
                &shared,
                &own,
                &exact_shared_expert(&w.mlp, x),
            );
            let truth = exact_routing(&config, &w.mlp, x);
            let (routing, others) = spread(&routing, &truth);
            let (own_routing, own_others) = spread(&own_routing, &truth);
            println!(
                "{}: {others} other experts, new {own_others}",
                what("routing")
            );
            assert!(own_others <= others, "{}", what("routing"));
            if others == 0 {
                let sizes = routing.sizes().unwrap();
                let truth = Tensor::from_slice(&truth.concat(), &sizes, Device::Cpu).unwrap();
                judge(what("weights"), &routing, &own_routing, &truth);
            }
        }
    }
    assert!(
        worse.is_empty(),
        "farther from FP64 than the original: {worse:#?}"
    );
}

/// Rows that only pad the batch get no expert, and of experts that are equally
/// likely the one with the lower number comes first, as in the original.
#[test]
fn routing_of_padding_and_of_equal_experts() {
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
    let triton = common::triton_aot_dir();
    let original = Runtime::new(0, &triton).unwrap();
    let new = Runtime::new(0, &triton).unwrap();
    let new = new
        .with_new_kernels(
            NewKernels::ALL.of(ModelFamily::Qwen4),
            &triton.with_file_name("own"),
        )
        .unwrap();
    let loader = WeightLoader::new(&ckpt, &config, tp, device).unwrap();
    let mut w = loader.layer(1, &repack).unwrap().mlp;
    // The expert e reads input e / 3: always three have the same logit.
    let (experts, hidden) = (config.num_experts as usize, config.hidden_size as usize);
    let mut gate = vec![f16::ZERO; experts * hidden];
    (0..experts).for_each(|e| gate[e * hidden + e / 3] = f16::ONE);
    let sizes = [experts as i64, hidden as i64];
    w.gate = Tensor::from_slice(&gate, &sizes, device).unwrap();
    let moe = MoeBlock::new("mlp".to_owned(), &config, tp, &w, &dispatch.moe, &original).unwrap();
    for rows in [1, 8, 9, 16, 17, 24, 25, 32] {
        let x = Normal(rows).values(rows as i64 * config.hidden_size);
        let x = Tensor::from_slice(&x, &[rows as i64, config.hidden_size], device).unwrap();
        let padding: Vec<u8> = (0..rows).map(|row| u8::from(row % 3 == 1)).collect();
        let padding = Tensor::from_bytes(&padding, &[rows as i64], DType::Bool, device).unwrap();
        let ids = |rt| {
            let routing = moe
                .shared_expert_and_routing(rt, &x, Some(&padding))
                .unwrap()
                .1;
            routing.ids.to_vec::<i32>().unwrap()
        };
        let own = ids(&new);
        assert_eq!(own, ids(&original), "{rows} rows");
        let top_k = config.num_experts_per_tok as usize;
        for (row, ids) in own.chunks(top_k).enumerate() {
            assert_eq!(
                ids.iter().all(|&id| id == -1),
                row % 3 == 1,
                "row {row}: {ids:?}"
            );
        }
    }
}

/// Requests that verify drafts in the step of a gated delta net, 8 tokens each.
struct Verify<'a> {
    x: &'a Tensor,
    /// The state before the step.
    state: &'a GdnState,
    /// Per request the 8 slots of its state, and the tokens in it to keep.
    slots: &'a [[i32; 8]],
    accepted: &'a [i32],
}

/// The step of a gated delta net in FP64: this rank's part of the output and
/// the recurrence's state after every token, `[tokens, heads, V, K]`.
fn exact_gdn(w: &GdnWeights, d: &GdnDims, eps: f64, step: &Verify<'_>) -> [Tensor; 2] {
    let values = |t: &Tensor| exact(&ops::contiguous(t).unwrap()).to_vec::<f64>().unwrap();
    let product = |w: &Tensor| values(&ops::linear(&exact(step.x), &exact(w)).unwrap());
    let (qkvz, ba) = (
        product(w.in_proj_qkvz.half().unwrap()),
        product(&w.in_proj_ba),
    );
    let filter = values(&w.conv1d);
    let (a_log, dt_bias, norm) = (values(&w.a_log), values(&w.dt_bias), values(&w.norm));
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    let [heads, key_heads, dim, channels, key] = [
        d.num_v_heads,
        d.num_k_heads,
        d.head_v_dim,
        d.conv_dim(),
        d.key_dim(),
    ]
    .map(|n| n as usize);
    let (width, outputs) = (d.conv_kernel as usize, qkvz.len() / (8 * step.slots.len()));
    // [slots, tokens, channels]
    let conv = ops::transpose(&step.state.conv, -1, -2).unwrap();
    let (mut normed, mut states) = (Vec::new(), Vec::new());
    for (request, (slots, &accepted)) in step.slots.iter().zip(step.accepted).enumerate() {
        let slot = |t: &Tensor, slot: i32| values(&ops::select(t, 0, i64::from(slot)).unwrap());
        let first = (accepted as usize - 1) * channels;
        let mut history = slot(&conv, slots[0])[first..][..(width - 1) * channels].to_vec();
        let mut state = slot(&step.state.ssm, slots[accepted as usize - 1]);
        for token in 8 * request..8 * (request + 1) {
            let row = &qkvz[token * outputs..][..outputs];
            history.extend(&row[..channels]);
            let seen = &history[history.len() - width * channels..];
            let qkv: Vec<f64> = (0..channels)
                .map(|c| {
                    (0..width)
                        .map(|t| filter[c * width + t] * seen[t * channels + c])
                        .sum()
                })
                .map(|x: f64| x * sigmoid(x))
                .collect();
            for head in 0..heads {
                let unit = |start: usize| -> Vec<f64> {
                    let x = &qkv[start + head / (heads / key_heads) * dim..][..dim];
                    let scale = (x.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
                    x.iter().map(|x| x / scale).collect()
                };
                let (q, k) = (unit(0), unit(key));
                let [b, a] = [0, heads].map(|part| ba[token * 2 * heads + part + head]);
                let keep = (-a_log[head].exp() * (a + dt_bias[head]).exp().ln_1p()).exp();
                let at = head * dim;
                let out: Vec<f64> = (0..dim)
                    .map(|v| {
                        let state = &mut state[(at + v) * dim..][..dim];
                        state.iter_mut().for_each(|s| *s *= keep);
                        let known: f64 = state.iter().zip(&k).map(|(s, k)| s * k).sum();
                        let new = sigmoid(b) * (qkv[2 * key + at + v] - known);
                        state.iter_mut().zip(&k).for_each(|(s, k)| *s += new * k);
                        state.iter().zip(&q).map(|(s, q)| s * q).sum::<f64>() / (dim as f64).sqrt()
                    })
                    .collect();
                let mean = out.iter().map(|x| x * x).sum::<f64>() / dim as f64;
                let z = &row[channels + at..];
                normed.extend(
                    (0..dim).map(|v| out[v] / (mean + eps).sqrt() * norm[v] * sigmoid(z[v])),
                );
            }
            states.extend_from_slice(&state);
        }
    }
    let (tokens, device) = (8 * step.slots.len() as i64, step.x.device().unwrap());
    let normed = Tensor::from_slice(&normed, &[tokens, d.value_dim()], device).unwrap();
    let states_sizes = [tokens, d.num_v_heads, d.head_v_dim, d.head_k_dim];
    [
        ops::linear(&normed, &exact(w.out_proj.half().unwrap())).unwrap(),
        Tensor::from_slice(&states, &states_sizes, device).unwrap(),
    ]
}

/// A step of Qwen4's gated delta nets that verifies drafts, for one to four
/// requests: this port's kernels around the recurrence must not be farther
/// from FP64 than the original's, and must leave the same state behind.
#[test]
fn own_gated_delta_net_is_as_exact_as_the_original() {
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
    let triton = common::triton_aot_dir();
    let own = triton.with_file_name("own");
    // For one request, for two, three and four.
    let several = |size| common::multi_aot_dir(size).join("triton");
    let kernels = [
        triton,
        several("2x524K"),
        several("3x300K"),
        several("4x262K"),
    ];
    let runtimes = kernels.map(|triton| {
        let new = Runtime::new(0, &triton).unwrap();
        [
            Runtime::new(0, &triton).unwrap(),
            new.with_new_kernels(NewKernels::ALL.of(ModelFamily::Qwen4), &own)
                .unwrap(),
        ]
    });
    let original = &runtimes[0][0];
    let loader = WeightLoader::new(&ckpt, &config, tp, device).unwrap();
    let dumps = common::StepDumps::open("short-sky-blue", 0, "step1");
    let dims = GdnDims::new(&config, tp).unwrap().with_spec_tokens(7);
    let slots: [[i32; 8]; 4] =
        [1, 9, 17, 25].map(|first| std::array::from_fn(|n| first + n as i32));
    let ints = |v: &[i32], sizes: &[i64]| Tensor::from_slice(v, sizes, device).unwrap();
    let mut worse = Vec::new();
    for l in [1, 16, 30] {
        let w = loader.layer(l, &repack).unwrap();
        let MixerWeights::Gdn(gdn) = &w.mixer else {
            panic!("layer {l} is no gated delta net")
        };
        let layer = GdnLayer::new(
            "gdn".to_owned(),
            &config,
            tp,
            gdn,
            &dispatch.dense,
            original,
        );
        let layer = layer.unwrap();
        // The layer's input at this place of a real text, 28 tokens.
        let [state, block, logits] = left_by(&dumps, l - 1, &w.attn_hc.down);
        let mixer = GatedResidual::new(
            "attn_hyper_connection".to_owned(),
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            true,
            w.attn_hc.shallow_clone().unwrap(),
        );
        let x = mixer
            .combine_and_mix(original, &state, &block, Some(&logits))
            .unwrap()
            .block_input;
        let rows = |start: i64, len: i64| round_and_round(&x, start, len);

        for (requests, runtimes) in (1_usize..).zip(&runtimes) {
            let count = requests as i64;
            let memory = ops::full(&[33 * PAGE_BYTES], 0.0, DType::U8, device).unwrap();
            let state_in = |memory: &Tensor| {
                let pages = Pages::whole(memory, PAGE_BYTES).unwrap();
                GdnState::in_pages(&pages, 0, &dims).unwrap()
            };
            let state = state_in(&memory);
            // 8 tokens of each request from an empty state, then 8 more after
            // some or all of them.
            let request = GdnRequest {
                query_len: 8,
                num_computed_tokens: 6,
                is_prefilling: false,
            };
            let table = ints(&slots[..requests].concat(), &[count, 8]);
            let starts = ints(&[0, 8, 16, 24, 32][..=requests], &[count + 1]);
            let verify = |accepted: &[i32]| {
                let step = DraftStep {
                    state_slots: &table,
                    query_start_loc: &starts,
                    num_accepted: &ints(accepted, &[count]),
                    verifies: &vec![true; requests],
                };
                GdnMetadata::with_drafts(&vec![request; requests], &step, device).unwrap()
            };
            let first = verify(&[1; 4][..requests]);
            layer
                .partial_output(&runtimes[0], &rows(0, 8 * count), &state, &first)
                .unwrap();
            let input = rows(12, 8 * count);

            let accepted = &[3, 8, 1, 5][..requests];
            let copies = runtimes.each_ref().map(|rt| {
                let copy = ops::empty(&[33 * PAGE_BYTES], DType::U8, device).unwrap();
                ops::copy_(&copy, &memory, false).unwrap();
                let state = state_in(&copy);
                let out = layer
                    .partial_output(rt, &input, &state, &verify(accepted))
                    .unwrap();
                (out, state)
            });
            let step = Verify {
                x: &input,
                state: &state,
                slots: &slots[..requests],
                accepted,
            };
            let [truth, states] = exact_gdn(gdn, &dims, config.rms_norm_eps, &step);
            let [(today, state), (own, own_state)] = copies;
            let written = |state: &GdnState| {
                let slots = ops::to_dtype(&ops::view(&table, &[-1]).unwrap(), DType::I64).unwrap();
                ops::index_select(&state.ssm, 0, &slots).unwrap()
            };
            for (what, today, own, truth) in [
                ("output", &today, &own, &truth),
                ("state", &written(&state), &written(&own_state), &states),
            ] {
                let [today, own] = [today, own].map(|t| KernelError::of(t, truth));
                println!("layer {l}, {requests} requests, {what}: original {today}; new {own}");
                assert!(today.rms < 2_f64.powi(-8), "layer {l}, {what}: {today}");
                if !own.may_replace(&today) {
                    worse.push((l, requests, what));
                }
            }
            // What the next step's convolution starts with, and nothing
            // written elsewhere.
            for (what, original, own) in [
                ("conv", &state.conv, &own_state.conv),
                ("ssm", &state.ssm, &own_state.ssm),
            ] {
                let error = KernelError::of(own, &exact(original));
                println!("layer {l}, {requests} requests, {what} state: apart {error}");
                assert!(error.rms < 2_f64.powi(-8), "layer {l}, {what} state");
            }
        }
    }
    assert!(
        worse.is_empty(),
        "farther from FP64 than the original: {worse:?}"
    );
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

/// The FP8 number (e4m3) nearest to `x`.
fn e4m3(x: f64) -> u8 {
    let size = x.abs().min(448.0);
    let bits = if size < 2_f64.powi(-6) {
        (size * 512.0).round()
    } else {
        let exponent = size.log2().floor();
        8.0 * (exponent + 7.0) + 8.0 * (size / exponent.exp2() - 1.0)
    };
    (bits.round() as u8).min(0x7e) | if x < 0.0 { 0x80 } else { 0 }
}

#[test]
fn e4m3_keeps_its_own_numbers() {
    for bits in (0..=u8::MAX).filter(|bits| bits & 0x7f != 0x7f && *bits != 0x80) {
        assert_eq!(e4m3(from_e4m3(bits)), bits);
    }
}

/// Qwen4's attention to the selected tokens of a decode step, in FP8 pages laid
/// out like the route's: lists of all lengths, over keys that match the queries
/// not at all or well, without and with a page that the request does not have.
#[test]
fn own_sparse_attention_is_as_exact_as_the_original() {
    const HEADS: usize = 8;
    const DIM: usize = 256;
    const PAGE: usize = 2112;
    /// Pages of a request, and the longest list.
    const HELD: usize = 3;
    const WIDTH: usize = 2051;
    const COUNTS: [usize; 8] = [WIDTH, 2048, 700, 40, 5, 1, 0, 1999];
    let [k_scale, v_scale] = [0.03, 0.02];
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let one = common::triton_aot_dir();
    let own = one.with_file_name("own");
    let mut random = Normal(4);
    let mut worse = Vec::new();
    // The width of the block table goes with the route.
    let [two, three, four] =
        ["2x524K", "3x300K", "4x262K"].map(|size| common::multi_aot_dir(size).join("triton"));
    for (rows, requests, table_width, triton) in [
        (1, 1, 498, &one),
        (8, 1, 498, &one),
        (16, 2, 250, &two),
        (24, 3, 144, &three),
        (32, 4, 126, &four),
    ] {
        let runtimes = [NewKernels::NONE, NewKernels::ALL.of(ModelFamily::Qwen4)].map(|new| {
            let rt = Runtime::new(0, triton).unwrap();
            rt.with_new_kernels(new, &own).unwrap()
        });
        let ints = |v: &[i32], sizes: &[i64]| Tensor::from_slice(v, sizes, device).unwrap();
        let halves = |v: &[f16], sizes: &[i64]| Tensor::from_slice(v, sizes, device).unwrap();
        let (n, blocks) = (rows as i64, 1 + HELD * requests.max(2));
        let request_of = |row: usize| row * requests / rows;
        for (alike, hole) in [(0.0, false), (0.5, false), (2.0, false), (0.5, true)] {
            let q = random.values((rows * HEADS * DIM) as i64);
            let gate = random.values(q.len() as i64);
            // The pages of the first request are 2, 5, 1, of the second 3, 6, 4
            // and so on.
            let mut table = vec![0_i32; requests * table_width];
            for (row, held) in
                table
                    .chunks_mut(table_width)
                    .zip([[2, 5, 1], [3, 6, 4], [8, 7, 9], [12, 10, 11]])
            {
                row[..HELD].copy_from_slice(&held);
                if hole {
                    row[1] = -1;
                }
            }
            let place = |request: usize, token: usize| {
                let page = usize::try_from(table[request * table_width + token / PAGE]).ok()?;
                Some((page * PAGE + token % PAGE) * 2 * DIM)
            };
            let numbers = random.values((blocks * PAGE * 2 * DIM) as i64);
            let mut keys_values: Vec<f64> = numbers.iter().map(|v| v.to_f64()).collect();
            // Every 97th token's key has something of a query.
            for request in 0..requests {
                for token in (0..HELD * PAGE).step_by(97) {
                    let Some(at) = place(request, token) else {
                        continue;
                    };
                    let row = request * rows / requests + token % (rows / requests);
                    let query = &q[(row * HEADS + token % HEADS) * DIM..][..DIM];
                    for (key, query) in keys_values[at..].iter_mut().zip(query) {
                        *key += alike * query.to_f64();
                    }
                }
            }
            let bytes: Vec<u8> = (keys_values.chunks(DIM).enumerate())
                .flat_map(|(at, half)| {
                    let scale = if at % 2 == 0 { k_scale } else { v_scale };
                    half.iter().map(move |v| e4m3(v / scale))
                })
                .collect();
            let memory = ops::full(&[blocks as i64 * PAGE_BYTES], 0.0, DType::U8, device).unwrap();
            let view = |columns: i64, at: i64| {
                let row = 2 * DIM as i64;
                let sizes = [blocks as i64, PAGE as i64, 1, columns];
                ops::as_strided(&memory, &sizes, &[PAGE_BYTES, row, row, 1], at).unwrap()
            };
            let both = view(2 * DIM as i64, 0);
            let packed = Tensor::from_slice(&bytes, &both.sizes().unwrap(), device).unwrap();
            ops::copy_(&both, &packed, false).unwrap();

            // Every row its own tokens, spread over the request's pages.
            let list = |row: usize| {
                let count = COUNTS[(row + rows / 8) % COUNTS.len()];
                let first = row % (HELD * PAGE / WIDTH);
                (0..count).map(move |i| first + i * (HELD * PAGE - 3) / count.max(WIDTH))
            };
            let lists: Vec<i32> = (0..rows)
                .flat_map(|row| {
                    let mut line: Vec<i32> = list(row).map(|token| token as i32).collect();
                    let count = line.len() as i32;
                    line.resize(WIDTH, -1);
                    line.push(count);
                    line
                })
                .collect();
            let sizes = [n, HEADS as i64, DIM as i64];
            let on_card = halves(&q, &sizes);
            let requests_of: Vec<i32> = (0..rows).map(|row| request_of(row) as i32).collect();
            let attention = SparseAttention {
                q: &on_card,
                k_cache: &view(DIM as i64, 0),
                v_cache: &view(DIM as i64, DIM as i64),
                kv_dtype: KvCacheDtype::Fp8,
                logical_indices: &ints(&lists, &[n, WIDTH as i64 + 1]),
                block_table: &ints(&table, &[requests as i64, table_width as i64]),
                token_to_req: &ints(&requests_of, &[n]),
                use_prefill_config: false,
                k_scale,
                v_scale,
                fast: None,
            };
            let gates = halves(&gate, &[n, (HEADS * DIM) as i64]);
            let [today, own] = runtimes.each_ref().map(|rt| {
                let out = ops::full(&sizes, 7.0, DType::F16, device).unwrap();
                sparse_paged_attention_gated(rt, &attention, &out, &gates).unwrap();
                out
            });

            // The same in FP64, on the card because of its size.
            let numbers: Vec<f64> = bytes.iter().map(|&b| from_e4m3(b)).collect();
            let tokens = [(blocks * PAGE) as i64, 2, DIM as i64];
            let numbers = Tensor::from_slice(&numbers, &tokens, device).unwrap();
            let truth: Vec<Tensor> = (0..rows)
                .map(|row| {
                    let seen: Vec<i64> = (list(row))
                        .filter_map(|token| place(request_of(row), token))
                        .map(|at| (at / (2 * DIM)) as i64)
                        .collect();
                    if seen.is_empty() {
                        return ops::zeros(&sizes[1..], DType::F64, device).unwrap();
                    }
                    let seen = Tensor::from_slice(&seen, &[seen.len() as i64], device).unwrap();
                    let seen = ops::index_select(&numbers, 0, &seen).unwrap();
                    let [keys, values] = [0, 1].map(|half| ops::select(&seen, 1, half).unwrap());
                    let of_row = |t: &Tensor| ops::select(&exact(t), 0, row as i64).unwrap();
                    let scores = ops::linear(&of_row(&on_card), &keys).unwrap();
                    let scores = ops::mul_scalar(&scores, k_scale / (DIM as f64).sqrt()).unwrap();
                    let top = ops::unsqueeze(&ops::amax(&scores, &[-1]).unwrap(), -1).unwrap();
                    let below = ops::add(&scores, &ops::mul_scalar(&top, -1.0).unwrap()).unwrap();
                    let weights = ops::scalar_pow(std::f64::consts::E, &below).unwrap();
                    let sum = ops::unsqueeze(&ops::sum(&weights, -1).unwrap(), -1).unwrap();
                    let values = ops::transpose(&values, 0, 1).unwrap();
                    let mean = ops::div(&ops::linear(&weights, &values).unwrap(), &sum).unwrap();
                    let gate = ops::view(&of_row(&gates), &sizes[1..]).unwrap();
                    let gated = ops::mul(&mean, &ops::sigmoid(&gate).unwrap()).unwrap();
                    ops::mul_scalar(&gated, v_scale).unwrap()
                })
                .collect();
            let truth = ops::stack(&truth.iter().collect::<Vec<_>>(), 0).unwrap();
            let [today, own] = [today, own].map(|t| KernelError::of(&t, &truth));
            let what = format!("{rows} rows, alike {alike}, hole {hole}");
            println!("sparse attention, {what}: original {today}; new {own}");
            assert!(today.rms < 2_f64.powi(-8), "{what}: {today}");
            if !own.may_replace(&today) {
                worse.push(what);
            }
        }
    }
    assert!(
        worse.is_empty(),
        "farther from FP64 than the original: {worse:?}"
    );
}

/// Norm and rotary position of one head's `x` in FP64. `table` has the cosines
/// and then the sines of a position.
fn exact_norm_and_turn(
    d: &QsaDims,
    x: &[f64],
    weight: &[f64],
    table: impl Fn(i64) -> Vec<f64>,
    position: [i64; 3],
) -> Vec<f64> {
    let mean = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let scale = (mean + d.eps).sqrt().recip();
    let mut y: Vec<f64> = (x.iter().zip(weight))
        .map(|(x, w)| x * scale * (1.0 + w))
        .collect();
    let half = d.rotary_dim as usize / 2;
    let rows = position.map(table);
    let [_, height, width] = d.mrope_section.map(|n| n as usize);
    for angle in 0..half {
        let axis = match angle % 3 {
            1 if angle < 3 * height => 1,
            2 if angle < 3 * width => 2,
            _ => 0,
        };
        let (cos, sin) = (rows[axis][angle], rows[axis][half + angle]);
        let (a, b) = (y[angle], y[half + angle]);
        (y[angle], y[half + angle]) = (a * cos - b * sin, b * cos + a * sin);
    }
    y
}

/// What Qwen4's sparse attention makes of its projection before it chooses
/// tokens, in the second of two steps with drafts: the index's keys of the
/// first are in the ring, some of them of drafts that were not accepted.
#[test]
fn own_rows_of_the_sparse_attention_are_as_exact_as_the_original() {
    const DRAFTS: i64 = 7;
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
    let one = common::triton_aot_dir();
    let [two, three, four] =
        ["2x524K", "3x300K", "4x262K"].map(|size| common::multi_aot_dir(size).join("triton"));
    let own = one.with_file_name("own");
    let loader = WeightLoader::new(&ckpt, &config, tp, device).unwrap();
    let cos_sin = loader.rotary_cos_sin().unwrap();
    let dumps = common::StepDumps::open("short-sky-blue", 0, "step1");
    let d = QsaDims::new(&config, tp).unwrap();
    // The route's layout of layer 3, with the ring of a step with drafts.
    let layout = QsaCacheLayout {
        block_size: 2112,
        dcp_size: 1,
        dcp_rank: 0,
        ring_size: 12,
        kv_dtype: KvCacheDtype::Fp8,
        kv_offset: 1_351_680,
        compressed_offset: 0,
        ring_offset: 0,
    };
    let compressed_pages = layout.compressed_pages(&d, PAGE_BYTES).unwrap();
    let numbers =
        |t: &Tensor| -> Vec<f64> { ops::contiguous(&exact(t)).unwrap().to_vec::<f64>().unwrap() };
    let turns = numbers(&ops::narrow(&cos_sin, 0, 0, 64).unwrap());
    let mut worse = Vec::new();
    for l in [3, 19, 35] {
        let w = loader.layer(l, &repack).unwrap();
        let MixerWeights::Qsa(qsa) = &w.mixer else {
            panic!("layer {l} is no sparse attention")
        };
        let [state, block, logits] = left_by(&dumps, l - 1, &w.attn_hc.down);
        let mixer = GatedResidual::new(
            "attn_hyper_connection".to_owned(),
            config.hc_count,
            config.hc_lowrank,
            config.rms_norm_eps,
            true,
            w.attn_hc.shallow_clone().unwrap(),
        );
        for (requests, triton, table_width) in [
            (1_i64, &one, 498),
            (2, &two, 250),
            (3, &three, 144),
            (4, &four, 126),
        ] {
            let runtimes = [NewKernels::NONE, NewKernels::ALL.of(ModelFamily::Qwen4)].map(|new| {
                let rt = Runtime::new(0, triton).unwrap();
                rt.with_new_kernels(new, &own).unwrap()
            });
            let original = &runtimes[0];
            let name = "qsa".to_owned();
            let layer =
                QsaLayer::new(name, &config, tp, qsa, &cos_sin, &dispatch.dense, original).unwrap();
            let x = mixer
                .combine_and_mix(original, &state, &block, Some(&logits))
                .unwrap()
                .block_input;
            let vllm_model::linear::LinearWeight::Half(qkv_proj) = &qsa.qkv_proj else {
                panic!("layer {l}: the projection is quantized")
            };
            let qkv = ops::linear(&x, qkv_proj).unwrap();
            let count = (1 + DRAFTS) * requests;
            // An image's tokens differ in their three positions.
            let position = |place: i64| [place, place + 2, place / 2];
            let step = |computed: &[i64]| {
                let table: Vec<QsaRequest<'_>> = (computed.iter().zip([[2], [3], [4], [5]].iter()))
                    .zip(6..)
                    .map(|((&num_computed_tokens, blocks), ring_block)| QsaRequest {
                        query_len: 1 + DRAFTS,
                        num_computed_tokens,
                        blocks,
                        ring_block,
                    })
                    .collect();
                let buffers =
                    QsaBuffers::new(requests, 64, table_width, &compressed_pages, device).unwrap();
                let drafts = QsaDrafts {
                    num_spec_tokens: DRAFTS,
                    max_seq_len: 64,
                };
                let meta = QsaMetadata::with_drafts(
                    &table,
                    &layout,
                    &d,
                    &compressed_pages,
                    drafts,
                    &buffers,
                )
                .unwrap();
                let places: Vec<i64> = computed.iter().flat_map(|&c| c..c + 1 + DRAFTS).collect();
                let mut positions = vec![0_i64; 3 * 4097];
                for (row, &place) in places.iter().enumerate() {
                    for (axis, at) in position(place).into_iter().enumerate() {
                        positions[axis * 4097 + row] = at;
                    }
                }
                let positions = Tensor::from_slice(&positions, &[3, 4097], device).unwrap();
                (meta, ops::narrow(&positions, 1, 0, count).unwrap(), buffers)
            };
            // The requests accept three, five, eight and one of eight tokens.
            let (before, now) = ([6, 24, 17, 40], [9, 29, 25, 41]);
            let of_requests = requests as usize;
            let memory = ops::full(&[10 * PAGE_BYTES], 0.0, DType::U8, device).unwrap();
            let cache_in = |memory: &Tensor| {
                let pages = Pages::whole(memory, PAGE_BYTES).unwrap();
                QsaCache::in_pages(&pages, &pages, &layout, &d).unwrap()
            };
            let (meta, positions, _held) = step(&before[..of_requests]);
            let first = round_and_round(&qkv, 0, count);
            layer
                .prepare(original, &first, &positions, &cache_in(&memory), &meta)
                .unwrap();

            let second = round_and_round(&qkv, 28 - count % 28, count);
            let (meta, positions, _held) = step(&now[..of_requests]);
            let [(today, pages), (own, own_pages)] = runtimes.each_ref().map(|rt| {
                let copy = ops::clone(&memory).unwrap();
                let cache = cache_in(&copy);
                let prepared = layer.prepare(rt, &second, &positions, &cache, &meta);
                (prepared.unwrap(), copy)
            });

            // The same in FP64.
            let (heads, dim) = (d.heads as usize, d.head_dim as usize);
            let (index_heads, index_dim) = (d.index_heads as usize, d.index_head_dim as usize);
            let (rows_before, rows) = (numbers(&first), numbers(&second));
            let width = qkv.sizes().unwrap()[1] as usize;
            let (key_at, index_at) = (2 * heads * dim, 2 * (heads + 1) * dim);
            let index_key_at = index_at + index_heads * index_dim;
            let [q_norm, k_norm, index_q_norm, index_k_norm] = [
                &qsa.q_norm,
                &qsa.k_norm,
                &qsa.indexer_q_layernorm,
                &qsa.indexer_k_layernorm,
            ]
            .map(numbers);
            let table = |at: i64| {
                let columns = d.rotary_dim as usize;
                turns[at as usize * columns..][..columns].to_vec()
            };
            let turned = |x: &[f64], weight: &[f64], place: i64| {
                exact_norm_and_turn(&d, x, weight, table, position(place))
            };
            let (mut query, mut index_query, mut keys, mut pooled) =
                (vec![], vec![], vec![], vec![]);
            let mut compressed_at = Vec::new();
            for (row, x) in rows.chunks(width).enumerate() {
                let (request, at) = (row / 8, (row % 8) as i64);
                let place = now[request] + at;
                for head in 0..heads {
                    let x = &x[2 * head * dim..][..dim];
                    query.extend(turned(x, &q_norm, place));
                }
                for x in x[index_at..index_key_at].chunks(index_dim) {
                    index_query.extend(turned(x, &index_q_norm, place));
                }
                keys.extend(turned(&x[key_at..][..dim], &k_norm, place));
                if place % 4 != 3 {
                    continue;
                }
                let mut mean = vec![0.0; index_dim];
                for member in place - 3..=place {
                    let (rows, first) = if member < now[request] {
                        (&rows_before, before[request])
                    } else {
                        (&rows, now[request])
                    };
                    let row = 8 * request + (member - first) as usize;
                    let key = &rows[row * width + index_key_at..][..index_dim];
                    mean.iter_mut().zip(key).for_each(|(m, k)| *m += k / 4.0);
                }
                pooled.extend(turned(&mean, &index_k_norm, place - 3));
                compressed_at.push((request, place / 4));
            }
            let on_card = |v: &[f64], sizes: &[i64]| Tensor::from_slice(v, sizes, device).unwrap();
            // What the two have written: FP8 keys and values, compressed keys.
            let block_of = |request: usize| 2 + request as i64;
            let written = |memory: &Tensor| {
                let bytes = |request: usize, half: i64| {
                    let row = now[request] * 512;
                    let at = block_of(request) * PAGE_BYTES + layout.kv_offset + row + half;
                    let rows = ops::as_strided(memory, &[8, 256], &[512, 1], at).unwrap();
                    ops::contiguous(&rows).unwrap().to_vec::<u8>().unwrap()
                };
                let both =
                    |half| -> Vec<u8> { (0..of_requests).flat_map(|r| bytes(r, half)).collect() };
                let halves = ops::view_dtype(memory, DType::F16).unwrap();
                let compressed: Vec<f64> = compressed_at
                    .iter()
                    .flat_map(|&(request, group)| {
                        let at = block_of(request) * PAGE_BYTES / 2 + group * d.index_head_dim;
                        numbers(&ops::narrow(&halves, 0, at, d.index_head_dim).unwrap())
                    })
                    .collect();
                let keys: Vec<f64> = both(0).into_iter().map(from_e4m3).collect();
                (keys, both(256), compressed)
            };
            let (today_written, own_written) = (written(&pages), written(&own_pages));
            let scale = |t: &Tensor| f64::from(t.to_vec::<f32>().unwrap()[0]);
            assert_eq!([scale(&qsa.k_scale), scale(&qsa.v_scale)], [1.0; 2]);
            // The values come from the projection as they are, like the gates.
            assert_eq!(today_written.1, own_written.1, "layer {l}: values");
            assert_eq!(numbers(&today.gate), numbers(&own.gate), "layer {l}: gates");
            let flat = |v: &[f64]| on_card(v, &[v.len() as i64]);
            for (what, today, own, truth) in [
                (
                    "queries",
                    &ops::view(&today.query, &[-1]).unwrap(),
                    &ops::view(&own.query, &[-1]).unwrap(),
                    &query,
                ),
                (
                    "index queries",
                    &ops::reshape(&today.index_query, &[-1]).unwrap(),
                    &ops::view(&own.index_query, &[-1]).unwrap(),
                    &index_query,
                ),
                (
                    "keys",
                    &flat(&today_written.0),
                    &flat(&own_written.0),
                    &keys,
                ),
                (
                    "compressed keys",
                    &flat(&today_written.2),
                    &flat(&own_written.2),
                    &pooled,
                ),
            ] {
                let truth = flat(truth);
                let [today, own] = [today, own].map(|t| KernelError::of(t, &truth));
                println!("layer {l}, {requests} requests, {what}: original {today}; new {own}");
                assert!(today.rms < 0.04, "layer {l}, {what}: {today}");
                if !own.may_replace(&today) {
                    worse.push((l, requests, what));
                }
            }
            // Nothing else is written: the pages without those rows are equal.
            for memory in [&pages, &own_pages] {
                for (request, first) in now[..of_requests].iter().enumerate() {
                    let at = block_of(request) * PAGE_BYTES + layout.kv_offset + first * 512;
                    let rows = ops::narrow(memory, 0, at, 8 * 512).unwrap();
                    ops::fill_int_(&rows, 0).unwrap();
                }
                for &(request, group) in &compressed_at {
                    let at = block_of(request) * PAGE_BYTES + group * 2 * d.index_head_dim;
                    let row = ops::narrow(memory, 0, at, 2 * d.index_head_dim).unwrap();
                    ops::fill_int_(&row, 0).unwrap();
                }
            }
            for page in 0..10 {
                let [a, b] = [&pages, &own_pages].map(|memory| {
                    let bytes = ops::narrow(memory, 0, page * PAGE_BYTES, PAGE_BYTES).unwrap();
                    ops::to_dtype(&bytes, DType::F32).unwrap()
                });
                let apart = ops::add(&a, &ops::mul_scalar(&b, -1.0).unwrap()).unwrap();
                let apart = ops::sum(&ops::mul(&apart, &apart).unwrap(), 0).unwrap();
                let apart = apart.to_vec::<f32>().unwrap();
                assert_eq!(apart, [0.0], "layer {l}: page {page}");
            }
        }
    }
    assert!(
        worse.is_empty(),
        "farther from FP64 than the original: {worse:?}"
    );
}
