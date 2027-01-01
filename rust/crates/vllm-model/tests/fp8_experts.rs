// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The FP8 routed experts against golden data of the reference (Phase 3,
//! building block 11). Without an FP8 checkpoint, `kernels-aot/golden/fp8_moe.py`
//! runs the reference's FP8 MoE path (`Fp8MoEMethod` on the Humming backend)
//! on synthetic block-FP8 weights in the shapes of one TP4 rank (the FP8
//! checkpoint has routes only for 4 x T10, TP4 with DCP2) and records
//! the loaded parameters, the converted ones and the experts' output for
//! fixed inputs and routings (`RUSTPORT_GOLDEN_FP8`). Its Humming kernels and
//! dispatch tables are the kernels-aot output `RUSTPORT_AOT_FP8`.
//!
//! The conversion must be bit-exact. The output is compared like the INT4
//! experts of building block 10: the w13 GEMM keeps stream-K, whose FP16 partial
//! sums depend on the order of an expert's rows from `moe_align_block_size`,
//! so the reference need not reproduce itself bit for bit (the golden run
//! records a second run's difference); the port must stay within the
//! relative bound [`EXPERT_TOLERANCE`].
//!
//! The slices of the full per-expert tensors for each rank (Phase 4,
//! building block 2) are checked separately: `kernels-aot/golden/fp8_slices.py`
//! loads a synthetic FP8 checkpoint through the reference's
//! `RoutedExperts.load_weights` as each rank of TP2 and TP4
//! (`fp8-slices` under `RUSTPORT_GOLDEN_DIR`), and
//! [`fp8_expert_slices`] must give the same bytes.

mod common;

use std::path::{Path, PathBuf};

use serde_json::Value;
use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::moe::{MoeBlock, Routing};
use vllm_model::weights::{
    fp8_expert_slices, fp8_experts, Fp8ExpertBytes, Fp8ExpertShape, MoeWeights,
};
use vllm_model::{ops, Runtime, TextConfig, TpRank};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

/// The relative bound of building block 10 for expert outputs of a
/// nondeterministic reference: max |port - reference| / max |reference|.
const EXPERT_TOLERANCE: f32 = 1.0 / 256.0;

const DEVICE: i32 = 0;
/// The golden data are one rank of TP4.
const WORLD: usize = 4;

/// The golden run's output (`golden.safetensors`, `golden.json`).
fn golden_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_GOLDEN_FP8")
            .expect("RUSTPORT_GOLDEN_FP8 (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output of the golden run (`humming/`).
fn fp8_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_FP8")
            .expect("RUSTPORT_AOT_FP8 (run through scripts/cargo-in-reference.sh)"),
    )
}

fn usize_of(meta: &Value, key: &str) -> usize {
    usize::try_from(
        meta[key]
            .as_u64()
            .unwrap_or_else(|| panic!("golden.json: {key}")),
    )
    .unwrap()
}

/// max |actual - expected| / max |expected| of two tensors of one shape.
fn relative_difference(actual: &Tensor, expected: &Tensor) -> f32 {
    let as_f32 = |t: &Tensor| {
        ops::to_dtype(t, DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    let (a, e) = (as_f32(actual), as_f32(expected));
    let diff = a
        .iter()
        .zip(&e)
        .map(|(x, y)| (x - y).abs())
        .fold(0f32, f32::max);
    let scale = e.iter().map(|y| y.abs()).fold(0f32, f32::max);
    if scale == 0.0 {
        diff
    } else {
        diff / scale
    }
}

#[test]
fn fp8_experts_match_the_reference_golden_data() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    cuda::set_device(DEVICE).unwrap();
    let device = Device::Cuda(DEVICE);
    let dir = golden_dir();
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
    let golden = SafetensorsFile::open(&dir.join("golden.safetensors")).unwrap();
    assert!(
        meta["backend"].as_str().unwrap_or("").contains("HUMMING"),
        "the reference chose {} for the FP8 experts, the port implements Humming",
        meta["backend"]
    );

    let config = TextConfig::from_checkpoint(&common::model_dir()).unwrap();
    let tp = TpRank::new(0, WORLD).unwrap();
    let shape = Fp8ExpertShape {
        experts: usize_of(&meta, "experts"),
        intermediate: usize_of(&meta, "intermediate"),
        hidden: usize_of(&meta, "hidden"),
    };
    let dims = vllm_model::moe::MoeDims::new(&config, tp).unwrap();
    assert_eq!(
        (dims.num_experts, dims.intermediate, dims.hidden, dims.top_k),
        (
            shape.experts as i64,
            shape.intermediate as i64,
            shape.hidden as i64,
            usize_of(&meta, "top_k") as i64
        ),
        "golden shapes are not one TP4 rank of the model"
    );

    let aot = fp8_aot_dir().join("humming");
    let kernels = HummingKernels::open(&aot).unwrap();
    let repack = WeightRepack::load(&kernels, DEVICE, 8).unwrap();
    let bytes = Fp8ExpertBytes {
        w13: golden.read("w13").unwrap(),
        w13_scale: golden.read("w13_scale").unwrap(),
        w2: golden.read("w2").unwrap(),
        w2_scale: golden.read("w2_scale").unwrap(),
    };
    let experts = fp8_experts(device, &repack, shape, bytes).unwrap();

    let mut problems = Vec::new();
    for (name, tensor) in [
        ("w13_weight", &experts.w13),
        ("w2_weight", &experts.w2),
        ("w13_weight_scale", &experts.w13_scale),
        ("w2_weight_scale", &experts.w2_scale),
    ] {
        if let Some(problem) = common::compare_with_dump(name, tensor, &golden, name) {
            problems.push(problem);
        }
    }
    assert!(problems.is_empty(), "conversion:\n{}", problems.join("\n"));

    let rt = Runtime::new(DEVICE, &common::kernels("int4align").join("triton")).unwrap();
    let dispatch = HummingDispatch::open(&kernels, &aot).unwrap();
    let unused = || Tensor::empty(&[0], DType::F16, device).unwrap();
    let weights = MoeWeights {
        gate: unused(),
        shared_expert_gate: unused(),
        shared_gate_up: unused(),
        shared_down: unused(),
        experts,
    };
    let block = MoeBlock::new(
        "language_model.model.layers.0.mlp.experts".to_owned(),
        &config,
        tp,
        &weights,
        &dispatch.moe,
        &rt,
    )
    .unwrap();

    let cases = meta["cases"].as_object().expect("golden.json: cases");
    let mut exact = 0;
    let mut worst = 0f32;
    for (m, case) in cases {
        let x = common::dump_tensor(&golden, &format!("x.{m}"), device);
        let routing = Routing {
            ids: common::dump_tensor(&golden, &format!("ids.{m}"), device),
            weights: common::dump_tensor(&golden, &format!("weights.{m}"), device),
        };
        let out = block.routed_experts(&rt, &x, &routing).unwrap();
        let key = format!("out.{m}");
        match common::compare_with_dump(&key, &out, &golden, &key) {
            None => exact += 1,
            Some(problem) => {
                let expected = common::dump_tensor(&golden, &key, device);
                let relative = relative_difference(&out, &expected);
                worst = worst.max(relative);
                eprintln!(
                    "{problem}; relative {relative:.3e} (reference run 2: max |diff| {})",
                    case["max_abs_diff_run2"]
                );
                if relative > EXPERT_TOLERANCE {
                    problems.push(format!(
                        "{key}: relative {relative:.3e} > {EXPERT_TOLERANCE:.3e}"
                    ));
                }
            }
        }
    }
    eprintln!(
        "fp8 experts: {exact} of {} cases bit-exact, worst relative difference {worst:.3e}",
        cases.len()
    );
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

#[test]
fn fp8_expert_slices_match_the_reference_loader() {
    let dir = common::golden_run_dir("fp8-slices");
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("slices.json")).unwrap()).unwrap();
    let prefix = meta["prefix"].as_str().unwrap();
    let (experts, hidden, intermediate) = (
        usize_of(&meta, "experts"),
        usize_of(&meta, "hidden"),
        usize_of(&meta, "intermediate"),
    );
    let ckpt = Checkpoint::open(&dir.join("ckpt")).unwrap();
    let golden = SafetensorsFile::open(&dir.join("slices.safetensors")).unwrap();
    let worlds: Vec<usize> = meta["worlds"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| usize::try_from(w.as_u64().unwrap()).unwrap())
        .collect();
    assert!(worlds.contains(&4), "no TP4 slices in {worlds:?}");
    let mut problems = Vec::new();
    for &world in &worlds {
        for rank in 0..world {
            let (shape, bytes) = fp8_expert_slices(
                &ckpt,
                prefix,
                TpRank::new(rank, world).unwrap(),
                experts,
                hidden,
                intermediate,
            )
            .unwrap();
            assert_eq!(shape.intermediate, intermediate / world);
            for (key, port) in [
                ("w13", &bytes.w13),
                ("w13_scale", &bytes.w13_scale),
                ("w2", &bytes.w2),
                ("w2_scale", &bytes.w2_scale),
            ] {
                let name = format!("{key}.{world}.{rank}");
                let reference = golden.read(&name).unwrap();
                if *port != reference {
                    let first = port.iter().zip(&reference).position(|(a, b)| a != b);
                    problems.push(format!(
                        "{name}: {} bytes, reference {}, first difference at {first:?}",
                        port.len(),
                        reference.len()
                    ));
                }
            }
        }
        eprintln!("TP{world}: {world} ranks compared");
    }
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}
