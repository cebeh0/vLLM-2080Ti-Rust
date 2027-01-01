// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The weights of every tensor-parallel rank against a weight manifest of
//! the reference: every tensor the reference holds after loading, with
//! shape, strides, dtype and the SHA-256 of its bytes.
//!
//! Not compared: aliases (the manifest marks a second name for storage it
//! already listed), the routed experts' input scales, which
//! `ModelOptNvFp4FusedMoE` retires on the Humming backend, and the
//! `weight_shape` buffers of the INT4 checkpoint's layers
//! (compressed-tensors' shape record; the forward reads none of them).
//!
//! TP2: the NVFP4 checkpoint against the tape run `p2-tape`, the INT4 W4A16
//! checkpoint against `p3-tape-int4` (the reference served with two
//! processes on two GPUs).
//!
//! Muse Glimmer: its NVFP4 checkpoint against the tape run `p8-b5-tape` of
//! v0.3.8, its draft model's against `p8-b7-tape`; the two INT4 ones against
//! `p10-tape-text` and `p10-tape-draft`.
//!
//! TP4 (Phase 4, building block 2): both checkpoints against the golden runs
//! `tp4-nvfp4` and `tp4-int4` of `kernels-aot/golden/tp_weights.py`, which
//! loads the reference model as rank r of four with DCP 2 in one process on
//! one GPU (the method reproduces `p2-tape` for TP2; FINDINGS-PHASE4.md §2).
//! Here rank r loads on GPU r % 2, ranks 0 and 1 first, then 2 and 3.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::time::Instant;

use sha2::{Digest, Sha256};
use vllm_loader::Checkpoint;
use vllm_model::dflash::{DraftConfig, DraftWeights};
use vllm_model::humming::{HummingKernels, WeightRepack};
use vllm_model::muse::{MuseConfig, MuseVisionConfig, MuseVisionWeights, MuseWeights};
use vllm_model::{
    ops, KvScales, LayerType, ModelWeights, TextConfig, TpRank, VisionConfig, VisionWeights,
};
use vllm_sys::library::{load_reference_libraries, load_sm75_muse, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

use common::MuseFiles;

const RETIRED: [&str; 4] = [
    ".routed_experts.w13_input_scale",
    ".routed_experts.w2_input_scale",
    ".weight_shape",
    "_weight_shape",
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

/// Where a rank's reference manifest comes from.
#[derive(Clone, Copy)]
enum Reference<'a> {
    /// A tape run of the served reference (`weights/rank<r>.jsonl`).
    Tape(&'a str),
    /// A golden run of `kernels-aot/golden/tp_weights.py`.
    Golden(&'a str),
}

#[allow(clippy::too_many_arguments)]
fn check_rank(
    ckpt: &Checkpoint,
    config: &TextConfig,
    rank: usize,
    world: usize,
    device: i32,
    reference: Reference<'_>,
    humming_aot: &Path,
) -> Vec<String> {
    let manifest = match reference {
        Reference::Tape(run) => common::weight_manifest_of(run, rank),
        Reference::Golden(run) => common::golden_weight_manifest(run, rank),
    };
    let kernels = HummingKernels::open(humming_aot).unwrap();
    let repack = WeightRepack::for_checkpoint(&kernels, device, ckpt.dir()).unwrap();
    let started = Instant::now();
    let tp = TpRank::new(rank, world).unwrap();
    let device = Device::Cuda(device);
    let weights = ModelWeights::load(ckpt, config, tp, device, &repack).unwrap();
    let vision = VisionConfig::from_checkpoint(ckpt.dir(), config.rms_norm_eps).unwrap();
    let tower = VisionWeights::load(ckpt, &vision, tp, device).unwrap();
    eprintln!(
        "rank {rank}: loaded in {:.1} s",
        started.elapsed().as_secs_f64()
    );
    let mut named = weights.named_tensors();
    named.extend(tower.named_tensors());
    let problems = compare(rank, &named, &manifest, |name| {
        RETIRED.iter().any(|r| name.ends_with(r))
    });
    check_kv_scales(weights, config, rank);
    problems
}

/// The scales of a file end up in the QSA layers they are for; a file without
/// one of the layers is refused.
fn check_kv_scales(weights: ModelWeights, config: &TextConfig, rank: usize) {
    let layers: Vec<usize> = (0..config.layer_types.len())
        .filter(|&l| config.layer_types[l] == LayerType::IndexedAttention)
        .collect();
    let scales_of = |l: usize| (0.01 + l as f64 / 1e3, 0.1 + l as f64 / 1e2);
    let file = |layers: &[usize], tag: &str| {
        let entries: Vec<String> = layers
            .iter()
            .map(|&l| {
                let (k, v) = scales_of(l);
                let name = format!("language_model.model.layers.{l}.self_attn.attn");
                format!(r#""{name}": {{"k_scale": {k}, "v_scale": {v}}}"#)
            })
            .collect();
        let text = format!(
            r#"{{"schema": "qwen4_fp8_kv_scales_v1", "kv_cache_dtype": "fp8",
                "expected_layers": {}, "layers": {{{}}}}}"#,
            layers.len(),
            entries.join(", ")
        );
        let path = std::env::temp_dir().join(format!("kv-scales-{tag}-{rank}.json"));
        std::fs::write(&path, text).unwrap();
        let scales = KvScales::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        scales
    };
    let weights = weights.with_kv_scales(&file(&layers, "whole")).unwrap();
    let mut seen = 0;
    for (name, t) in weights.named_tensors() {
        let is_key = name.ends_with("._k_scale");
        if !is_key && !name.ends_with("._v_scale") {
            continue;
        }
        let layer: usize = name.split('.').nth(3).unwrap().parse().unwrap();
        let (k, v) = scales_of(layer);
        let expected = if is_key { k as f32 } else { v as f32 };
        assert_eq!(t.to_vec::<f32>().unwrap(), [expected], "{name}");
        seen += 1;
    }
    assert_eq!(seen, 2 * layers.len());
    let error = weights.with_kv_scales(&file(&layers[1..], "short"));
    assert!(error
        .unwrap_err()
        .to_string()
        .contains("has no language_model"));
}

/// The differences between the tensors `named` of a rank and the manifest;
/// `retired` names the reference's tensors the port does not hold.
fn compare(
    rank: usize,
    named: &[(String, &Tensor)],
    manifest: &BTreeMap<String, common::ManifestEntry>,
    retired: impl Fn(&str) -> bool,
) -> Vec<String> {
    let started = Instant::now();
    let mut problems = Vec::new();
    let mut held = BTreeSet::new();
    for (name, t) in named {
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
    for (name, e) in manifest {
        if !e.alias && !retired(name) && !held.contains(name.as_str()) {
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
    weights_match(
        &common::model_dir(),
        2,
        Reference::Tape(common::P2_TAPE),
        &common::humming_aot_dir(),
    );
}

#[test]
fn int4_weights_match_reference() {
    weights_match(
        &common::int4_model_dir(),
        2,
        Reference::Tape("p3-tape-int4"),
        &common::kernels("int4align").join("humming"),
    );
}

#[test]
fn tp4_weights_match_reference() {
    weights_match(
        &common::model_dir(),
        4,
        Reference::Golden("tp4-nvfp4"),
        &common::humming_aot_dir(),
    );
}

#[test]
fn tp4_int4_weights_match_reference() {
    weights_match(
        &common::int4_model_dir(),
        4,
        Reference::Golden("tp4-int4"),
        &common::kernels("int4align").join("humming"),
    );
}

/// GPUs of the test host; with more ranks than GPUs the ranks load in
/// waves, one rank per GPU at a time.
const GPUS: usize = 2;

fn weights_match(dir: &Path, world: usize, reference: Reference<'_>, humming_aot: &Path) {
    let ckpt = Checkpoint::open(dir).unwrap();
    let config = TextConfig::from_checkpoint(dir).unwrap();
    let mut problems = Vec::new();
    for wave in (0..world).collect::<Vec<_>>().chunks(GPUS) {
        problems.extend(std::thread::scope(|s| {
            let handles: Vec<_> = wave
                .iter()
                .map(|&rank| {
                    let (ckpt, config) = (&ckpt, &config);
                    let device = i32::try_from(rank % GPUS).unwrap();
                    s.spawn(move || {
                        check_rank(ckpt, config, rank, world, device, reference, humming_aot)
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().unwrap())
                .collect::<Vec<String>>()
        }));
    }
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// What the port does not hold of Muse Glimmer's NVFP4 layers: the scales of
/// 4-bit inputs, which SM75 has no kernels for, and the inverse of the global
/// scale the kernels take (`weight_scale_2`).
const MUSE_RETIRED: [&str; 5] = [
    ".input_scale",
    ".input_global_scale",
    ".input_global_scale_inv",
    ".alpha",
    ".weight_global_scale",
];

/// The scales of the fp8 K/V and the queries, constants of the kernel in the
/// port.
const MUSE_KV_SCALES: [&str; 4] = ["_k_scale", "_v_scale", "_q_scale", "_prob_scale"];

/// The problems `check` finds on each of the two ranks, given the rank, its
/// device and the kernel that repacks the weights of `files` there.
fn on_muse_ranks(
    files: &MuseFiles,
    check: impl Fn(TpRank, Device, Option<&WeightRepack>) -> Vec<String> + Sync,
) {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    load_sm75_muse().unwrap();
    let problems: Vec<String> = std::thread::scope(|s| {
        let ranks: Vec<_> = (0..GPUS)
            .map(|rank| {
                let check = &check;
                s.spawn(move || {
                    let device = i32::try_from(rank).unwrap();
                    cuda::set_device(device).unwrap();
                    let humming = files.humming(device).unwrap();
                    let repack = humming.as_ref().map(|h| &h.repack);
                    let tp = TpRank::new(rank, GPUS).unwrap();
                    check(tp, Device::Cuda(device), repack)
                })
            })
            .collect();
        ranks.into_iter().flat_map(|r| r.join().unwrap()).collect()
    });
    assert!(
        problems.is_empty(),
        "{} problems:\n{}",
        problems.len(),
        problems.join("\n")
    );
}

/// Whether `name` is a scale of an attention's K/V or queries that is 1.0, or
/// the parameter for one from the checkpoint that still has its first value,
/// -1.0: the checkpoint has none (`KVCacheScaleParameter`).
fn is_unit_kv_scale(name: &str, entry: &common::ManifestEntry) -> bool {
    const HALF_MINUS_ONE: u16 = 0xbc00;
    let Some((_, scale)) = name.split_once(".self_attn.attn.") else {
        return false;
    };
    let expected = if MUSE_KV_SCALES.contains(&scale) {
        Tensor::from_slice(&[1f32], &[1], Device::Cpu)
    } else if MUSE_KV_SCALES.contains(&format!("_{scale}").as_str()) {
        Tensor::from_bytes(&HALF_MINUS_ONE.to_le_bytes(), &[1], DType::F16, Device::Cpu)
    } else {
        return false;
    };
    entry.sha256 == sha256_hex(&expected.unwrap())
}

/// The parameters in which a repacked INT4 layer had its checkpoint's
/// tensors: the reference leaves them empty.
fn is_emptied(entry: &common::ManifestEntry) -> bool {
    entry.shape.contains(&0)
}

/// The reference's two matrices in the one that holds the queries, keys,
/// values and the output gate of a layer in fractional INT4: its tensors `name`
/// under the reference's names, None for another tensor. The kernels keep the
/// outputs of a matrix in the second dimension, the codes in tiles of 16.
fn qkv_and_gate(config: &MuseConfig, name: &str, both: &Tensor) -> Option<[(String, Tensor); 2]> {
    const TILE: i64 = 16;
    let (layer, buffer) = name.split_once("qkv_gate_proj.")?;
    let ranks = GPUS as i64;
    let queries = config.num_attention_heads * config.head_dim / ranks;
    let qkv = queries + 2 * config.num_key_value_heads * config.head_dim / ranks;
    // Neither of the two is padded, so nothing lies between them.
    assert_eq!((qkv % 128, queries % 128), (0, 0));
    let tile = if buffer == "_w4a8_codes" { TILE } else { 1 };
    // For 64 inputs a tile of codes has 512 bytes, a scale and offset is for
    // 256 inputs.
    let (groups, bytes) = match tile {
        TILE => (config.hidden_size / 64, 512),
        _ => (config.hidden_size / 256, 1),
    };
    let by_output = ops::view(both, &[groups, (qkv + queries) / tile, bytes]).unwrap();
    let part = |matrix: &str, start: i64, outputs: i64| {
        let part = ops::narrow(&by_output, 1, start / tile, outputs / tile).unwrap();
        let part = ops::reshape(&part, &[-1]).unwrap();
        (format!("{layer}{matrix}.{buffer}"), part)
    };
    Some([
        part("qkv_proj", 0, qkv),
        part("output_gate_proj", qkv, queries),
    ])
}

/// Text model and vision encoder of Muse Glimmer against the tape of its
/// route.
fn compare_muse(files: &MuseFiles) {
    let dir = files.model_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = MuseConfig::from_checkpoint(&dir).unwrap();
    let vision = MuseVisionConfig::from_checkpoint(&dir, &config).unwrap();
    on_muse_ranks(files, |tp, device, repack| {
        let weights = MuseWeights::load(&ckpt, &config, tp, device, repack).unwrap();
        let start = Instant::now();
        let encoder = MuseVisionWeights::load(&ckpt, &vision, tp, device).unwrap();
        println!("rank {}: vision encoder in {:?}", tp.rank, start.elapsed());
        let mut named = weights.named_tensors(&config);
        let apart: Vec<(String, Tensor)> = (named.iter())
            .filter_map(|(name, t)| qkv_and_gate(&config, name, t))
            .flatten()
            .collect();
        named.retain(|(name, _)| !name.contains(".qkv_gate_proj."));
        named.extend(apart.iter().map(|(name, t)| (name.clone(), t)));
        named.extend(encoder.named_tensors());
        let manifest = common::weight_manifest_of(files.tape, tp.rank);
        compare(tp.rank, &named, &manifest, |name| {
            MUSE_RETIRED.iter().any(|r| name.ends_with(r))
                || is_unit_kv_scale(name, &manifest[name])
                || is_emptied(&manifest[name])
        })
    });
}

#[test]
fn muse_weights_match_reference() {
    compare_muse(&common::MUSE_NVFP4);
}

#[test]
fn muse_int4_weights_match_reference() {
    compare_muse(&common::MUSE_INT4);
}

/// The draft model of Muse Glimmer against the tape of its route. Embedding
/// and head are the target's, and the mask embedding is zeros the reference
/// allocates and never reads, since the checkpoint has none.
fn compare_muse_draft(files: &MuseFiles) {
    const NOT_THE_DRAFTS: [&str; 3] = ["model.embed_tokens.", "lm_head.", "model.mask_embedding"];
    let dir = files.draft_dir();
    let ckpt = Checkpoint::open(&dir).unwrap();
    let config = DraftConfig::from_dir(&dir).unwrap();
    on_muse_ranks(files, |tp, device, repack| {
        let weights = DraftWeights::load(&ckpt, &config, tp, device, repack).unwrap();
        let path = common::tape_run_trace_dir(files.draft_tape)
            .join("weights-draft")
            .join(format!("rank{}.jsonl", tp.rank));
        let manifest = common::weight_manifest_at(&path);
        compare(tp.rank, &weights.named_tensors(), &manifest, |name| {
            NOT_THE_DRAFTS.iter().any(|n| name.starts_with(n))
                || MUSE_RETIRED.iter().any(|r| name.ends_with(r))
                || is_unit_kv_scale(name, &manifest[name])
                || is_emptied(&manifest[name])
        })
    });
}

#[test]
fn muse_draft_weights_match_reference() {
    compare_muse_draft(&common::MUSE_NVFP4);
}

#[test]
fn muse_int4_draft_weights_match_reference() {
    compare_muse_draft(&common::MUSE_INT4);
}
