// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weights of both TP2 ranks against the weight manifest of the
//! reference's tape run: every tensor the reference holds after loading,
//! with shape, strides, dtype and the SHA-256 of its bytes.
//!
//! Not compared: aliases (the manifest marks a second name for storage it
//! already listed), the vision tower (`visual.*`, not part of the text
//! model) and the routed experts' input scales, which `ModelOptNvFp4FusedMoE`
//! retires on the Humming backend (the forward reads neither).

mod common;

use std::collections::BTreeSet;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vllm_loader::Checkpoint;
use vllm_model::humming::{Fp4WeightRepack, HummingKernels};
use vllm_model::{ModelWeights, TextConfig, TpRank};
use vllm_sys::{DType, Device, Tensor};

const WORLD: usize = 2;
const RETIRED: [&str; 2] = [
    ".routed_experts.w13_input_scale",
    ".routed_experts.w2_input_scale",
];

fn torch_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F16 => "float16",
        DType::BF16 => "bfloat16",
        DType::F32 => "float32",
        DType::I32 => "int32",
        DType::I64 => "int64",
        DType::U8 => "uint8",
        DType::F8E4M3 => "float8_e4m3fn",
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn sha256_hex(t: &Tensor) -> String {
    let bytes = vllm_model::ops::contiguous(t).unwrap().to_bytes().unwrap();
    Sha256::digest(&bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

fn check_rank(ckpt: &Checkpoint, config: &TextConfig, rank: usize) -> Vec<String> {
    let manifest = common::weight_manifest(rank);
    let kernels = HummingKernels::open(&common::humming_aot_dir()).unwrap();
    let device = i32::try_from(rank).unwrap();
    let repack = Fp4WeightRepack::load(&kernels, device).unwrap();
    let started = Instant::now();
    let weights = ModelWeights::load(
        ckpt,
        config,
        TpRank::new(rank, WORLD).unwrap(),
        Device::Cuda(device),
        &repack,
    )
    .unwrap();
    eprintln!(
        "rank {rank}: loaded in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let mut problems = Vec::new();
    let named = weights.named_tensors();
    let mut held = BTreeSet::new();
    for (name, t) in &named {
        assert!(held.insert(name.as_str()), "{name} named twice");
        let Some(e) = manifest.get(name) else {
            problems.push(format!("rank {rank}: {name} not in the manifest"));
            continue;
        };
        if e.alias {
            problems.push(format!("rank {rank}: {name} is an alias in the manifest"));
        }
        let (sizes, strides, dtype) = (
            t.sizes().unwrap(),
            t.strides().unwrap(),
            torch_dtype(t.dtype().unwrap()),
        );
        if sizes != e.shape || strides != e.strides || dtype != e.dtype {
            problems.push(format!(
                "rank {rank}: {name}: {sizes:?} {strides:?} {dtype}, reference {:?} {:?} {}",
                e.shape, e.strides, e.dtype
            ));
            continue;
        }
        let sha = sha256_hex(t);
        if sha != e.sha256 {
            problems.push(format!(
                "rank {rank}: {name}: sha256 {sha}, reference {}",
                e.sha256
            ));
        }
    }
    for (name, e) in &manifest {
        let skipped =
            e.alias || name.starts_with("visual.") || RETIRED.iter().any(|r| name.ends_with(r));
        if !skipped && !held.contains(name.as_str()) {
            problems.push(format!("rank {rank}: {name} ({}) not loaded", e.dtype));
        }
    }
    eprintln!(
        "rank {rank}: {} tensors compared in {:.1} s, {} problems",
        named.len(),
        started.elapsed().as_secs_f64(),
        problems.len()
    );
    problems
}

#[test]
fn weights_match_reference() {
    let dir = common::model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = TextConfig::from_checkpoint(&dir).unwrap();
    let problems: Vec<String> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD)
            .map(|rank| {
                let (ckpt, config) = (&ckpt, &config);
                s.spawn(move || check_rank(ckpt, config, rank))
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}
