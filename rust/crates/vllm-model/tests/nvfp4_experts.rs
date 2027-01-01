// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The NVFP4 routed experts and the shared expert of one rank against the
//! reference. `kernels-aot/golden/nvfp4_moe.py` built the reference model from
//! the NVFP4 checkpoint as a faked rank of two and ran the MLP of decoder
//! layer 0 on fixed inputs and routings: the Humming NVFP4 experts
//! (`forward_modular`) and the FP16 shared expert over cuBLAS. The port runs
//! them with the route's kernels and tables (`RUSTPORT_HUMMING_AOT`, taken from
//! the server's tapes).
//!
//! The NVFP4 oracle turns stream-K off, so the reference reproduces itself
//! and the port must match bit for bit wherever the golden run's second
//! pass did.

mod common;

use std::path::Path;

use serde_json::Value;
use vllm_loader::{Checkpoint, SafetensorsFile};
use vllm_model::humming::{HummingDispatch, HummingKernels, WeightRepack};
use vllm_model::moe::{MoeBlock, Routing};
use vllm_model::{Runtime, TextConfig, TpRank, WeightLoader};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, Device};

const DEVICE: i32 = 0;

/// The golden run, and its ranks.
const RUN: &str = "nvfp4-moe-tp2";
const WORLD: usize = 2;

#[test]
fn nvfp4_experts_match_the_reference() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    cuda::set_device(DEVICE).unwrap();
    let (run, world) = (RUN, WORLD);
    let (humming, triton) = (common::humming_aot_dir(), common::triton_aot_dir());
    let device = Device::Cuda(DEVICE);
    let dir = common::golden_run_dir(run);
    let meta: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("golden.json")).unwrap()).unwrap();
    let golden = SafetensorsFile::open(&dir.join("golden.safetensors")).unwrap();
    let rank = usize::try_from(meta["rank"].as_u64().unwrap()).unwrap();
    let layer = usize::try_from(meta["layer"].as_u64().unwrap()).unwrap();
    assert_eq!(meta["world"].as_u64(), Some(world as u64), "{run}");
    let prefix = meta["prefix"].as_str().unwrap();

    let model_dir = common::model_dir();
    let config = TextConfig::from_checkpoint(&model_dir).unwrap();
    let ckpt = Checkpoint::open(&model_dir).unwrap();
    let tp = TpRank::new(rank, world).unwrap();
    let kernels = HummingKernels::open(&humming).unwrap();
    let repack = WeightRepack::load(&kernels, DEVICE).unwrap();
    let weights = WeightLoader::new(&ckpt, &config, tp, device)
        .unwrap()
        .layer(layer, &repack)
        .unwrap();
    let rt = Runtime::new(DEVICE, &triton).unwrap();
    let dispatch = HummingDispatch::open(&kernels, &humming).unwrap();
    let block = MoeBlock::new(
        format!("{prefix}.experts"),
        &config,
        tp,
        &weights.mlp,
        &dispatch.moe,
        &rt,
    )
    .unwrap();
    let dims = block.dims();
    assert_eq!(
        (dims.num_experts, dims.hidden, dims.top_k),
        (
            meta["experts"].as_i64().unwrap(),
            meta["hidden"].as_i64().unwrap(),
            meta["top_k"].as_i64().unwrap()
        ),
        "{run}: shapes"
    );

    let mut problems = Vec::new();
    let cases = meta["cases"].as_object().expect("golden.json: cases");
    let (mut routed_exact, mut shared_exact) = (0, 0);
    for (m, case) in cases {
        let x = common::dump_tensor(&golden, &format!("x.{m}"), device);
        let routing = Routing {
            ids: common::dump_tensor(&golden, &format!("ids.{m}"), device),
            weights: common::dump_tensor(&golden, &format!("weights.{m}"), device),
        };
        let out = block.routed_experts(&rt, &x, &routing).unwrap();
        let key = format!("out.{m}");
        match common::compare_with_dump(&key, &out, &golden, &key) {
            None => routed_exact += 1,
            Some(problem) => problems.push(format!(
                "{run}: {problem} (reference run 2 bitwise equal: {})",
                case["bitwise_equal"]
            )),
        }
        let shared = block.shared_expert(&rt, &x).unwrap();
        let key = format!("shared.{m}");
        match common::compare_with_dump(&key, &shared, &golden, &key) {
            None => shared_exact += 1,
            Some(problem) => problems.push(format!("{run}: {problem}")),
        }
    }
    eprintln!(
        "{run} (rank {rank} of {world}, {} SMs in the golden run): routed experts {routed_exact} \
         and shared expert {shared_exact} of {} cases bit-exact",
        meta["sm_count"],
        cases.len()
    );
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}
