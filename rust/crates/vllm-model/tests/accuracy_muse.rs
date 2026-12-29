// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The error of the kernels for a decoder layer of Muse Glimmer
//! (`rust/kernels/muse.cu`) and of those of the original in their place
//! against the same computation in FP64, on recorded hidden states of
//! `p8-b5-tape` (Phase 9, `docs/rust-port/FINDINGS-KERNELS.md`).

#[path = "common/accuracy.rs"]
mod accuracy;
mod common;

use std::path::Path;

use accuracy::{exact, from_e4m3, KernelError};
use vllm_loader::Checkpoint;
use vllm_model::humming::{DenseDispatch, HummingKernels, WeightRepack};
use vllm_model::linear::{Nvfp4Linear, Nvfp4Weight};
use vllm_model::moe::silu_and_mul;
use vllm_model::muse::attention::{AttentionDims, AttentionPages};
use vllm_model::muse::model::{muse_norm, rms_norm, MUSE_TEXT_MODEL};
use vllm_model::muse::own::{FewRows, LayerSizes, Places};
use vllm_model::muse::{MuseConfig, MuseWeightLoader};
use vllm_model::qsa::reshape_and_cache_flash;
use vllm_model::rope::rotary_embedding;
use vllm_model::{ops, ModelFamily, NewKernels, Runtime, TpRank};
use vllm_sys::library::{load_reference_libraries, load_sm75_muse, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

/// Rows of a decode step: one token, one with seven drafts, two of those.
const ROWS: [i64; 3] = [1, 8, 16];
const PAGE_SIZE: i64 = 64;
const HEAD: i64 = 128;

/// The value of a 4-bit code (E2M1).
fn from_e2m1(code: u32) -> f64 {
    let size = match code & 7 {
        fraction @ 0..=1 => f64::from(fraction) / 2.0,
        bits => f64::from(2 + (bits & 1)) / 2.0 * f64::from(1_u32 << ((bits >> 1) - 1)),
    };
    if code & 8 == 0 {
        size
    } else {
        -size
    }
}

#[test]
fn e2m1_has_eight_sizes() {
    let sizes: Vec<f64> = (0..8).map(from_e2m1).collect();
    assert_eq!(sizes, [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]);
    assert_eq!(from_e2m1(15), -6.0);
}

/// An NVFP4 weight in the host's memory as Humming packs it
/// (`weight_repack_nk`, `permute_group_scales`).
struct Packed {
    codes: Vec<i32>,
    scales: Vec<u8>,
    scale: f64,
    outputs: usize,
    inputs: usize,
    device: Device,
}

impl Packed {
    fn new(w: &Nvfp4Weight) -> Self {
        let scales = ops::view_dtype(&w.scale, DType::U8).unwrap();
        Self {
            codes: w.weight.to_vec().unwrap(),
            scales: scales.to_vec().unwrap(),
            scale: f64::from(w.scale_2.to_vec::<f32>().unwrap()[0]),
            outputs: w.shape_n as usize,
            inputs: w.shape_k as usize,
            device: w.weight.device().unwrap(),
        }
    }

    /// The rows `outputs` in FP64, `[outputs, inputs]`.
    fn rows(&self, outputs: &[i64]) -> Tensor {
        let mut out = Vec::with_capacity(outputs.len() * self.inputs);
        for &n in outputs {
            let (block, n) = (n as usize / 64, n as usize % 64);
            let (word, half, line) = (n / 16, n % 16 / 8, n % 8);
            for group in 0..self.inputs / 16 {
                let scale = group * self.outputs + 64 * block + 8 * line + 2 * word + half;
                let scale = from_e4m3(self.scales[scale]) * self.scale;
                let codes = 2 * group * self.outputs + 128 * block + word;
                for k in 0..16 {
                    let lane = 4 * line + k % 8 / 2;
                    let at = 2 * half + k / 8 + 4 * (k % 2);
                    let code = self.codes[codes + 4 * lane] as u32 >> (4 * at) & 15;
                    out.push(from_e2m1(code) * scale);
                }
            }
        }
        let sizes = [outputs.len() as i64, self.inputs as i64];
        Tensor::from_slice(&out, &sizes, self.device).unwrap()
    }
}

/// `x / rms(x)` over the last dimension in FP64.
fn exact_norm(x: &Tensor, eps: f64) -> Tensor {
    let mean = ops::mean_keepdim(&ops::mul(x, x).unwrap(), -1).unwrap();
    ops::mul(
        x,
        &ops::rsqrt(&ops::add_scalar(&mean, eps).unwrap()).unwrap(),
    )
    .unwrap()
}

/// `(1 + weight) * x / rms(x)` in FP64.
fn exact_muse_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Tensor {
    let affine = ops::add_scalar(&exact(weight), 1.0).unwrap();
    ops::mul(&exact_norm(x, eps), &affine).unwrap()
}

/// The `columns` of `t`.
fn columns(t: &Tensor, columns: &[i64]) -> Tensor {
    let device = t.device().unwrap();
    let columns = Tensor::from_slice(columns, &[columns.len() as i64], device).unwrap();
    ops::index_select(t, 1, &columns).unwrap()
}

#[test]
fn a_layer_of_muse_is_as_exact_as_the_original() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    load_sm75_muse().unwrap();
    let dir = common::muse_model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = MuseConfig::from_checkpoint(&dir).unwrap();
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let tp = TpRank::new(0, 2).unwrap();
    let humming = common::muse_aot_dir().join("humming");
    let kernels = HummingKernels::open(&humming).unwrap();
    let repack = WeightRepack::load(&kernels, 0, 4).unwrap();
    let dense = DenseDispatch::open(&kernels, &humming).unwrap();
    let triton = common::muse_aot_dir().join("triton");
    let own = common::triton_aot_dir().with_file_name("own");
    let rt = Runtime::new(0, &triton)
        .unwrap()
        .with_new_kernels(NewKernels::ALL.of(ModelFamily::Muse), &own)
        .unwrap();
    let loader = MuseWeightLoader::new(&ckpt, &config, tp, device, &repack).unwrap();
    let cos_sin = loader.rotary_cos_sin().unwrap();
    let dumps = common::StepDumps::open_in(common::MUSE_TAPE, "short-sky-blue", 0, "step1");
    let dump = |module: &str, output: &str| common::dump_tensor(&dumps.one(module), output, device);
    let d = LayerSizes {
        hidden: config.hidden_size,
        heads: config.num_attention_heads / 2,
        kv_heads: config.num_key_value_heads / 2,
        head_dim: config.head_dim,
        rms_norm_eps: config.rms_norm_eps,
        post_norm_eps: config.post_norm_eps,
        qk_scale_factor: config.qk_scale_factor,
    };
    let dims = AttentionDims {
        heads: d.heads,
        kv_heads: d.kv_heads,
        head_dim: d.head_dim,
        page_size: PAGE_SIZE,
    };
    let queries = d.heads * HEAD;
    let without_rope = (config.use_rope.iter().rposition(|rope| !rope)).unwrap();
    let mut worse = Vec::new();
    for l in [1, 26, without_rope] {
        let name = format!("{MUSE_TEXT_MODEL}.layers.{l}");
        let w = loader.layer(l).unwrap();
        let linear = |w| Nvfp4Linear::new(w, &dense, &rt).unwrap();
        // Some outputs of every product stand for all.
        let some = |outputs: i64| -> Vec<i64> {
            let blocks = outputs / 64;
            (0..5)
                .map(|n| n * (blocks - 1) / 4)
                .flat_map(|block| 64 * block..64 * (block + 1))
                .collect()
        };
        let gate_all: Vec<i64> = (0..queries).collect();
        let gate_weight = Packed::new(&w.output_gate_proj).rows(&gate_all);
        let heads = [0, 7, d.heads - 1, d.heads, d.heads + 1];
        let qkv_some: Vec<i64> = (heads.iter())
            .flat_map(|h| h * HEAD..(h + 1) * HEAD)
            .collect();
        let qkv_weight = Packed::new(&w.qkv_proj).rows(&qkv_some);
        let hidden_some = some(d.hidden);
        let o_weight = Packed::new(&w.o_proj).rows(&hidden_some);
        let down_weight = Packed::new(&w.down_proj).rows(&hidden_some);
        let inner = w.gate_up_proj.outputs / 2;
        let act_some = some(inner);
        let up_some: Vec<i64> = act_some.iter().map(|n| n + inner).collect();
        let gate_up = Packed::new(&w.gate_up_proj);
        let (mlp_gate, mlp_up) = (gate_up.rows(&act_some), gate_up.rows(&up_some));
        let before = dump(&format!("{MUSE_TEXT_MODEL}.layers.{}", l - 1), "out.0");
        let [attn_out, attn] = ["self_attn", "self_attn.attn"]
            .map(|module| dump(&format!("{name}.{module}"), "out.0"));
        for rows in ROWS {
            let first = |t: &Tensor| ops::contiguous(&ops::narrow(t, 0, 0, rows).unwrap()).unwrap();
            let few = FewRows::new(&rt, d, &w, rows).unwrap().unwrap();
            let mut compare = |what: &str, today: &Tensor, own: &Tensor, truth: &Tensor| {
                let [today, own] = [today, own].map(|t| KernelError::of(t, truth));
                println!("layer {l}, {rows} rows, {what}: original {today}; new {own}");
                assert!(today.rms < 0.05, "layer {l}, {what}: {today}");
                if !own.may_replace(&today) {
                    worse.push((l, rows, what.to_owned()));
                }
            };

            // The norms behind the attention and in front of the MLP.
            let (hidden, attn_out) = (first(&before), first(&attn_out));
            let (behind, front) = (&w.post_attention_layernorm, &w.pre_feedforward_layernorm);
            let sum = muse_norm(&attn_out, behind, Some(&hidden), d.post_norm_eps).unwrap();
            let normed = muse_norm(&sum, front, None, d.rms_norm_eps).unwrap();
            let (own_sum, x_mlp) = few
                .norms(Some((&attn_out, behind)), &hidden, Some(front))
                .unwrap();
            let x_mlp = x_mlp.unwrap();
            let exact_out = exact_muse_norm(&exact(&attn_out), behind, d.post_norm_eps);
            let exact_sum = ops::add(&exact(&hidden), &exact_out).unwrap();
            compare("sum", &sum, &own_sum.unwrap(), &exact_sum);
            let truth = exact_muse_norm(&exact_sum, front, d.rms_norm_eps);
            compare("norm of it", &normed, &x_mlp.plain(rows).unwrap(), &truth);
            let (nothing, x) = few.norms(None, &hidden, Some(&w.input_layernorm)).unwrap();
            assert!(nothing.is_none());
            let x = x.unwrap();
            let x_plain = x.plain(rows).unwrap();
            let today = muse_norm(&hidden, &w.input_layernorm, None, d.rms_norm_eps).unwrap();
            let truth = exact_muse_norm(&exact(&hidden), &w.input_layernorm, d.rms_norm_eps);
            compare("first norm", &today, &x_plain, &truth);

            // The way into the attention.
            let slots: Vec<i64> = (0..rows)
                .map(|row| [3, 1][row as usize / 8] * PAGE_SIZE + 60 * (row / 8) + row % 8 % 4)
                .enumerate()
                .map(|(row, slot)| slot + if row % 8 < 4 { 0 } else { 4 * PAGE_SIZE })
                .collect();
            let slots = Tensor::from_slice(&slots, &[rows], device).unwrap();
            let positions: Vec<i64> = (0..rows)
                .map(|row| 700 * (row / 8) + 131 + row % 8)
                .collect();
            let positions = Tensor::from_slice(&positions, &[rows], device).unwrap();
            let rope = config.use_rope[l].then_some(&cos_sin);
            let memory = [0, 1].map(|_| {
                let sizes = [9, d.kv_heads, PAGE_SIZE, 2 * HEAD];
                ops::zeros(&sizes, DType::U8, device).unwrap()
            });
            let pages = memory
                .each_ref()
                .map(|m| AttentionPages::new(m, &dims).unwrap());
            let to = Places {
                pages: &pages[1],
                slots: &slots,
                positions: &positions,
                cos_sin: rope,
            };
            let own_in = few.attention_in(&w, &x, &to).unwrap();
            let qkv = linear(&w.qkv_proj).forward(&x_plain).unwrap();
            let parts = ops::split_with_sizes(&qkv, &[queries, HEAD, HEAD], -1).unwrap();
            let norm = |t: &Tensor, size: i64| {
                let heads = ops::reshape(t, &[-1, HEAD]).unwrap();
                ops::reshape(&rms_norm(&heads, d.rms_norm_eps).unwrap(), &[-1, size]).unwrap()
            };
            let q = ops::mul_scalar(&norm(&parts[0], queries), d.qk_scale_factor).unwrap();
            let k = norm(&parts[1], HEAD);
            if let Some(cos_sin) = rope {
                rotary_embedding(&positions, &q, Some(&k), HEAD, cos_sin).unwrap();
            }
            let one = ops::full(&[1], 1.0, DType::F32, device).unwrap();
            let [keys, values] = pages[0].stored();
            let heads_of = |t: &Tensor| ops::reshape(t, &[rows, 1, HEAD]).unwrap();
            let (k, v) = (heads_of(&k), heads_of(&parts[2]));
            reshape_and_cache_flash(&k, &v, keys, values, &slots, &one, &one).unwrap();

            let x64 = exact(&x_plain);
            let product = ops::linear(&x64, &qkv_weight).unwrap();
            let product = ops::view(&product, &[rows, -1, HEAD]).unwrap();
            let heads_from = |from: i64, n: i64| ops::narrow(&product, 1, from, n).unwrap();
            let turned = |t: &Tensor| {
                let normed = exact_norm(t, d.rms_norm_eps);
                let Some(cos_sin) = rope else {
                    return normed;
                };
                let table = exact(&ops::index_select(cos_sin, 0, &positions).unwrap());
                let table = ops::unsqueeze(&table, 1).unwrap();
                let half = |t: &Tensor, n: i64| ops::narrow(t, -1, n * HEAD / 2, HEAD / 2).unwrap();
                let (cos, sin) = (half(&table, 0), half(&table, 1));
                let (a, b) = (half(&normed, 0), half(&normed, 1));
                let mul = |a: &Tensor, b: &Tensor| ops::mul(a, b).unwrap();
                let minus = ops::mul_scalar(&mul(&b, &sin), -1.0).unwrap();
                let first = ops::add(&mul(&a, &cos), &minus).unwrap();
                let second = ops::add(&mul(&b, &cos), &mul(&a, &sin)).unwrap();
                ops::cat(&[&first, &second], -1).unwrap()
            };
            let truth = turned(&heads_from(0, 3));
            let truth = ops::mul_scalar(&truth, d.qk_scale_factor).unwrap();
            let picked = |t: &Tensor| {
                let t = ops::reshape(t, &[rows, queries]).unwrap();
                ops::view(
                    &columns(&t, &qkv_some[..3 * HEAD as usize]),
                    &[rows, 3, HEAD],
                )
                .unwrap()
            };
            compare("queries", &picked(&q), &picked(&own_in.query), &truth);
            // What lies in the cache: numbers on the host, one of 256 each.
            let stored = |pages: &AttentionPages, half: usize| {
                let bytes = ops::contiguous(pages.stored()[half]).unwrap();
                let bytes = ops::view(&bytes, &[-1, HEAD]).unwrap();
                let bytes = ops::index_select(&bytes, 0, &slots).unwrap();
                let numbers: Vec<f64> =
                    bytes.to_vec().unwrap().into_iter().map(from_e4m3).collect();
                Tensor::from_slice(&numbers, &[rows, 1, HEAD], device).unwrap()
            };
            let truth = turned(&heads_from(3, 1));
            compare("keys", &stored(&pages[0], 0), &stored(&pages[1], 0), &truth);
            let truth = heads_from(4, 1);
            compare(
                "values",
                &stored(&pages[0], 1),
                &stored(&pages[1], 1),
                &truth,
            );
            // No other row of the cache is written.
            for m in &memory {
                let m = ops::view(m, &[-1, 2 * HEAD]).unwrap();
                let m = m.to_vec::<u8>().unwrap();
                let used = m
                    .chunks(2 * HEAD as usize)
                    .filter(|r| r.iter().any(|&b| b != 0));
                assert_eq!(used.count() as i64, rows, "layer {l}: rows of the cache");
            }

            // The way out of it.
            let y = first(&attn);
            let y_heads = ops::view(&y, &[rows, d.heads, HEAD]).unwrap();
            let gate = linear(&w.output_gate_proj).forward(&x_plain).unwrap();
            let gate = ops::sigmoid(&gate).unwrap();
            let truth_gate = ops::sigmoid(&ops::linear(&x64, &gate_weight).unwrap()).unwrap();
            compare(
                "gate",
                &gate,
                &own_in.gate.plain(rows).unwrap(),
                &truth_gate,
            );
            let today = linear(&w.o_proj)
                .forward(&ops::mul(&gate, &y).unwrap())
                .unwrap();
            let own_out = few
                .attention_out(&w.o_proj, &y_heads, &own_in.gate)
                .unwrap();
            let gated = ops::mul(&truth_gate, &exact(&y)).unwrap();
            let truth = ops::linear(&gated, &o_weight).unwrap();
            let picked = |t: &Tensor| columns(t, &hidden_some);
            compare("attention out", &picked(&today), &picked(&own_out), &truth);

            // The MLP.
            let x_plain = x_mlp.plain(rows).unwrap();
            let act = silu_and_mul(&linear(&w.gate_up_proj).forward(&x_plain).unwrap()).unwrap();
            let own_act = few.mlp_in(&w.gate_up_proj, &x_mlp).unwrap();
            let own_plain = own_act.plain(rows).unwrap();
            let x64 = exact(&x_plain);
            let gate = ops::linear(&x64, &mlp_gate).unwrap();
            let gate = ops::mul(&gate, &ops::sigmoid(&gate).unwrap()).unwrap();
            let truth = ops::mul(&gate, &ops::linear(&x64, &mlp_up).unwrap()).unwrap();
            let some = |t: &Tensor| columns(t, &act_some);
            compare("MLP in", &some(&act), &some(&own_plain), &truth);
            let today = linear(&w.down_proj).forward(&own_plain).unwrap();
            let own_out = few.mlp_out(&w.down_proj, &own_act).unwrap();
            let truth = ops::linear(&exact(&own_plain), &down_weight).unwrap();
            compare("MLP out", &picked(&today), &picked(&own_out), &truth);
        }
    }
    assert!(
        worse.is_empty(),
        "farther from FP64 than the original: {worse:?}"
    );
}
