// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Helpers shared by the model tests: the checkpoint of the route and the
//! tape runs of the parity reference (`rust/parity/run_tape.sh`; `p2-tape`
//! of the FP8-KV route unless a helper names the run), whose weight
//! manifest and module outputs the tests compare against.

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value as Json;
use vllm_loader::SafetensorsFile;
use vllm_model::humming::DenseKernels;
use vllm_model::ops;
use vllm_model::sampler::SamplingParams;
use vllm_sys::{DType, Device, Tensor};

/// The checkpoint of the route (`RUSTPORT_MODEL_DIR`, set by
/// `scripts/cargo-in-reference.sh`).
pub fn model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_MODEL_DIR")
            .expect("RUSTPORT_MODEL_DIR (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot Humming output of the route (`RUSTPORT_HUMMING_AOT`).
pub fn humming_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_HUMMING_AOT")
            .expect("RUSTPORT_HUMMING_AOT (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot Triton output of the route (`RUSTPORT_TRITON_AOT`).
pub fn triton_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_TRITON_AOT")
            .expect("RUSTPORT_TRITON_AOT (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output (`triton/`, `humming/`) of the NVFP4-KV route
/// (`RUSTPORT_AOT_NVFP4KV`).
pub fn nvfp4kv_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_NVFP4KV")
            .expect("RUSTPORT_AOT_NVFP4KV (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output (`triton/`, `humming/`) of a route with several
/// requests, `size` one of `4x262K`, `3x300K` and `2x524K`:
/// `$RUSTPORT_AOT_MULTI/route-<size>`.
pub fn multi_aot_dir(size: &str) -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_MULTI")
            .expect("RUSTPORT_AOT_MULTI (run through scripts/cargo-in-reference.sh)"),
    )
    .join(format!("route-{size}"))
}

/// The kernels-aot output of the INT4 route (`RUSTPORT_AOT_INT4`).
pub fn int4_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_INT4")
            .expect("RUSTPORT_AOT_INT4 (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output of the QSA-DCP golden run (`RUSTPORT_AOT_QSA_DCP`,
/// built by `kernels-aot/golden/triton.sh`).
pub fn qsa_dcp_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_QSA_DCP")
            .expect("RUSTPORT_AOT_QSA_DCP (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output of the QSA indexer golden run with DCP
/// (`RUSTPORT_AOT_QSA_INDEXER_DCP`, built by `kernels-aot/golden/triton.sh`).
pub fn qsa_indexer_dcp_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_QSA_INDEXER_DCP")
            .expect("RUSTPORT_AOT_QSA_INDEXER_DCP (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The kernels-aot output (`humming/`) of the NVFP4 expert golden run of a
/// TP4 rank (Phase 4, building block 7).
pub fn nvfp4_tp4_aot_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_AOT_NVFP4_TP4")
            .expect("RUSTPORT_AOT_NVFP4_TP4 (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The INT4 W4A16 checkpoint (`RUSTPORT_MODEL_DIR_INT4`).
pub fn int4_model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_MODEL_DIR_INT4")
            .expect("RUSTPORT_MODEL_DIR_INT4 (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The DFlash2 draft checkpoint (`RUSTPORT_MODEL_DIR_DRAFT`).
pub fn draft_model_dir() -> PathBuf {
    PathBuf::from(
        std::env::var("RUSTPORT_MODEL_DIR_DRAFT")
            .expect("RUSTPORT_MODEL_DIR_DRAFT (run through scripts/cargo-in-reference.sh)"),
    )
}

/// The files of a Muse route: its checkpoints, its kernels and what the
/// reference recorded, always with the image that orders partial sums.
#[derive(Debug, Clone, Copy)]
pub struct MuseFiles {
    /// The environment variable with the checkpoint; that of the draft model's
    /// has `_DRAFT` behind it.
    model: &'static str,
    /// `$RUSTPORT_AOT_MULTI/route-<aot>`
    aot: &'static str,
    /// Whether the linear layers are Humming's.
    humming: bool,
    /// The tape run without drafts.
    pub tape: &'static str,
    /// The one with the draft model.
    pub draft_tape: &'static str,
    /// The one with images.
    pub image_tape: &'static str,
}

/// The route with NVFP4 weights.
pub const MUSE_NVFP4: MuseFiles = MuseFiles {
    model: "RUSTPORT_MODEL_DIR_MUSE",
    aot: "muse",
    humming: true,
    tape: "p8-b5-tape",
    draft_tape: "p8-b7-tape",
    image_tape: "p8-b9-tape",
};

/// The route with fractional INT4 weights.
pub const MUSE_INT4: MuseFiles = MuseFiles {
    model: "RUSTPORT_MODEL_DIR_MUSE_INT4",
    aot: "museint4",
    humming: false,
    tape: "p10-tape-text",
    draft_tape: "p10-tape-draft",
    image_tape: "p10-tape-images",
};

impl MuseFiles {
    pub fn model_dir(&self) -> PathBuf {
        PathBuf::from(std::env::var(self.model).unwrap_or_else(|_| {
            panic!("{} (run through scripts/cargo-in-reference.sh)", self.model)
        }))
    }

    pub fn draft_dir(&self) -> PathBuf {
        let name = format!("{}_DRAFT", self.model);
        PathBuf::from(
            std::env::var(&name)
                .unwrap_or_else(|_| panic!("{name} (run through scripts/cargo-in-reference.sh)")),
        )
    }

    pub fn triton_aot(&self) -> PathBuf {
        multi_aot_dir(self.aot).join("triton")
    }

    /// The Humming kernels on device `device_index`, if the route has any.
    pub fn humming(&self, device_index: i32) -> vllm_sys::Result<Option<DenseKernels>> {
        let dir = multi_aot_dir(self.aot).join("humming");
        self.humming
            .then(|| DenseKernels::open(&dir, device_index, &self.model_dir()))
            .transpose()
    }
}

/// The tape run of the FP8-KV route.
pub const P2_TAPE: &str = "p2-tape";

/// The trace directory of tape run `run` under `RUSTPORT_PARITY_DIR`.
pub fn tape_run_trace_dir(run: &str) -> PathBuf {
    let parity = std::env::var("RUSTPORT_PARITY_DIR")
        .expect("RUSTPORT_PARITY_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&parity).join(run).join("trace")
}

/// The trace directory of `p2-tape`.
pub fn tape_trace_dir() -> PathBuf {
    tape_run_trace_dir(P2_TAPE)
}

/// One record of the tape's weight manifest (`weights/rank<r>.jsonl`): a
/// parameter or buffer of the reference model after loading.
#[derive(Debug, Clone)]
pub struct ManifestEntry {
    pub kind: String,
    pub name: String,
    pub shape: Vec<i64>,
    pub strides: Vec<i64>,
    pub dtype: String,
    pub alias: bool,
    pub sha256: String,
    /// The number of a record that is no tensor (a bound the draft model
    /// derives from its weights).
    pub value: Option<f64>,
}

/// The weight manifest of rank `rank` in tape run `run`, by name.
pub fn weight_manifest_of(run: &str, rank: usize) -> BTreeMap<String, ManifestEntry> {
    weight_manifest_at(
        &tape_run_trace_dir(run)
            .join("weights")
            .join(format!("rank{rank}.jsonl")),
    )
}

/// The output directory of golden run `run` of `kernels-aot/golden` under
/// `RUSTPORT_GOLDEN_DIR` (`golden/<run>/out`).
pub fn golden_run_dir(run: &str) -> PathBuf {
    let golden = std::env::var("RUSTPORT_GOLDEN_DIR")
        .expect("RUSTPORT_GOLDEN_DIR (run through scripts/cargo-in-reference.sh)");
    Path::new(&golden).join(run).join("out")
}

/// `manifest.json` of a golden run's output directory.
pub fn golden_manifest(dir: &Path) -> Json {
    serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap()
}

/// The weight manifest of rank `rank` written by `kernels-aot/golden/
/// tp_weights.py` in golden run `run` (same format as the tape's).
pub fn golden_weight_manifest(run: &str, rank: usize) -> BTreeMap<String, ManifestEntry> {
    weight_manifest_at(
        &golden_run_dir(run)
            .join("weights")
            .join(format!("rank{rank}.jsonl")),
    )
}

/// A weight manifest in the tape's format (`weights/rank<r>.jsonl`), by name.
pub fn weight_manifest_at(path: &Path) -> BTreeMap<String, ManifestEntry> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let ints = |v: &Json| -> Vec<i64> {
        v.as_array()
            .map(|a| a.iter().map(|x| x.as_i64().unwrap()).collect())
            .unwrap_or_default()
    };
    text.lines()
        .map(|line| {
            let r: Json = serde_json::from_str(line).unwrap();
            let e = ManifestEntry {
                kind: r["kind"].as_str().unwrap().to_owned(),
                name: r["name"].as_str().unwrap().to_owned(),
                shape: ints(&r["T"]),
                strides: ints(&r["s"]),
                dtype: r["dt"].as_str().unwrap_or_default().to_owned(),
                alias: r["alias"].as_bool().unwrap_or(false),
                sha256: r["sha256"].as_str().unwrap_or_default().to_owned(),
                value: r["value"].as_f64(),
            };
            (e.name.clone(), e)
        })
        .collect()
}

/// The module outputs dumped in one recorded step: module name to file, in
/// event order (`tape/<label>/rank<r>/step<k>/<event>-<module>.safetensors`).
#[derive(Debug)]
pub struct StepDumps {
    pub dir: PathBuf,
    pub files: Vec<(u64, String, PathBuf)>,
}

impl StepDumps {
    /// A step of `p2-tape`.
    pub fn open(label: &str, rank: usize, step: &str) -> Self {
        Self::open_in(P2_TAPE, label, rank, step)
    }

    /// A step of tape run `run`.
    pub fn open_in(run: &str, label: &str, rank: usize, step: &str) -> Self {
        let dir = tape_run_trace_dir(run)
            .join("tape")
            .join(label)
            .join(format!("rank{rank}"))
            .join(step);
        let mut files = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_string_lossy().into_owned();
            let Some(stem) = name.strip_suffix(".safetensors") else {
                continue;
            };
            let (event, module) = stem.split_once('-').unwrap();
            files.push((event.parse().unwrap(), module.to_owned(), path));
        }
        files.sort();
        Self { dir, files }
    }

    /// The dumps of `module`, in event order (a module that runs more than
    /// once per step has several).
    pub fn of(&self, module: &str) -> Vec<SafetensorsFile> {
        self.files
            .iter()
            .filter(|(_, m, _)| m == module)
            .map(|(_, _, p)| SafetensorsFile::open(p).unwrap())
            .collect()
    }

    /// The single dump of `module`.
    pub fn one(&self, module: &str) -> SafetensorsFile {
        let mut all = self.of(module);
        assert_eq!(
            all.len(),
            1,
            "{module}: {} dumps in {}",
            all.len(),
            self.dir.display()
        );
        all.remove(0)
    }
}

/// Tensor `key` of a dump, uploaded to `device`.
pub fn dump_tensor(
    file: &SafetensorsFile,
    key: &str,
    device: vllm_sys::Device,
) -> vllm_sys::Tensor {
    let info = file.info(key).unwrap();
    let sizes: Vec<i64> = info.shape.iter().map(|&d| d as i64).collect();
    vllm_sys::Tensor::from_bytes(&file.read(key).unwrap(), &sizes, info.dtype, device).unwrap()
}

/// Compares `actual` with tensor `key` of a dump bit for bit; on a mismatch
/// describes it (shape, number of differing elements, largest absolute
/// difference).
pub fn compare_with_dump(
    what: &str,
    actual: &vllm_sys::Tensor,
    file: &SafetensorsFile,
    key: &str,
) -> Option<String> {
    use vllm_sys::DType;
    let info = file.info(key).unwrap();
    let sizes: Vec<i64> = info.shape.iter().map(|&d| d as i64).collect();
    let (actual_sizes, actual_dtype) = (actual.sizes().unwrap(), actual.dtype().unwrap());
    if actual_sizes != sizes || actual_dtype != info.dtype {
        return Some(format!(
            "{what}: {actual_sizes:?} {actual_dtype:?}, reference {sizes:?} {:?}",
            info.dtype
        ));
    }
    let actual = vllm_model::ops::contiguous(actual).unwrap();
    let expected_bytes = file.read(key).unwrap();
    if actual.to_bytes().unwrap() == expected_bytes {
        return None;
    }
    let as_f32 = |t: &vllm_sys::Tensor| -> Vec<f32> {
        vllm_model::ops::to_dtype(t, DType::F32)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
    };
    let expected = vllm_sys::Tensor::from_bytes(
        &expected_bytes,
        &sizes,
        info.dtype,
        actual.device().unwrap(),
    )
    .unwrap();
    let (a, e) = (as_f32(&actual), as_f32(&expected));
    let mut differing = 0usize;
    let mut max_abs = 0f32;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(&e).enumerate() {
        if x.to_bits() != y.to_bits() {
            differing += 1;
            max_abs = max_abs.max((x - y).abs());
            first.get_or_insert((i, *x, *y));
        }
    }
    Some(format!(
        "{what}: {differing} of {} elements differ, max |diff| {max_abs}, first {first:?} (index, port, reference)",
        a.len()
    ))
}

/// The input ids of a recorded step: the ids argument of its
/// `_C::vocab_parallel_embedding` call in the op tape.
pub fn step_input_ids(label: &str, rank: usize, step: &str) -> Vec<i64> {
    let path = tape_trace_dir()
        .join("tape")
        .join(label)
        .join(format!("rank{rank}"))
        .join(format!("{step}.jsonl"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    for line in text.lines() {
        if !line.contains("\"_C::vocab_parallel_embedding.default\"") {
            continue;
        }
        let r: Json = serde_json::from_str(line).unwrap();
        if r["k"] != "op" {
            continue;
        }
        return r["args"][1]["v"]
            .as_array()
            .expect("ids recorded with values")
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
    }
    panic!("{}: no vocab_parallel_embedding call", path.display());
}

/// The served record of prompt `label` in `p2-tape`.
pub fn served_record(label: &str) -> Json {
    served_record_in(P2_TAPE, label)
}

/// The served record of prompt `label` in tape run `run` (`requests.jsonl`
/// next to the trace directory).
pub fn served_record_in(run: &str, label: &str) -> Json {
    let path = tape_run_trace_dir(run)
        .parent()
        .expect("tape run directory")
        .join("requests.jsonl");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.lines()
        .map(|line| serde_json::from_str::<Json>(line).unwrap())
        .find(|r| r["id"] == label)
        .unwrap_or_else(|| panic!("{label} not in {}", path.display()))
}

/// A tensor of a golden script's manifest (`{"file", "dtype", "shape"}`,
/// raw little-endian bytes next to the manifest).
pub fn golden_dtype(name: &str) -> DType {
    match name {
        "float16" => DType::F16,
        "float32" => DType::F32,
        "int32" => DType::I32,
        "int64" => DType::I64,
        "uint8" => DType::U8,
        other => panic!("dtype {other}"),
    }
}

pub fn golden_shape(desc: &Json) -> Vec<i64> {
    desc["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_i64().unwrap())
        .collect()
}

pub fn golden_bytes(dir: &Path, desc: &Json) -> Vec<u8> {
    fs::read(dir.join(desc["file"].as_str().unwrap())).unwrap()
}

pub fn golden_tensor(dir: &Path, desc: &Json, device: Device) -> Tensor {
    Tensor::from_bytes(
        &golden_bytes(dir, desc),
        &golden_shape(desc),
        golden_dtype(desc["dtype"].as_str().unwrap()),
        device,
    )
    .unwrap()
}

/// A tensor's sizes, dtype and bytes, for [`compare_golden`].
pub type Seen = (Vec<i64>, DType, Vec<u8>);

pub fn seen_of(t: &Tensor) -> Seen {
    let t = ops::contiguous(t).unwrap();
    (
        t.sizes().unwrap(),
        t.dtype().unwrap(),
        t.to_bytes().unwrap(),
    )
}

/// `None` when `actual` is the golden tensor `desc` bit for bit, else what
/// differs.
pub fn compare_golden(what: &str, actual: &Seen, dir: &Path, desc: &Json) -> Option<String> {
    let (sizes, dtype, bytes) = actual;
    let want_sizes = golden_shape(desc);
    let want_dtype = golden_dtype(desc["dtype"].as_str().unwrap());
    if *sizes != want_sizes || *dtype != want_dtype {
        return Some(format!(
            "{what}: {sizes:?} {dtype:?}, reference {want_sizes:?} {want_dtype:?}"
        ));
    }
    let want = golden_bytes(dir, desc);
    if *bytes == want {
        return None;
    }
    let width = dtype.size_in_bytes();
    let pairs = || bytes.chunks_exact(width).zip(want.chunks_exact(width));
    let differing = pairs().filter(|(a, b)| a != b).count();
    let first = pairs().position(|(a, b)| a != b);
    Some(format!(
        "{what}: {differing} of {} elements differ, first at element {first:?}",
        bytes.len() / width
    ))
}

/// A JSON list of token ids.
pub fn ids(v: &Json) -> Vec<i64> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_i64().unwrap())
        .collect()
}

/// The `SamplingParams` of a request in the sampler's golden runs
/// (`rust/parity/sampling_golden.py`, `rejection_golden.py`), as the script
/// built them.
pub fn sampling_params_of(case: &Json, golden: &Json) -> SamplingParams {
    let mut p = SamplingParams::default();
    for (key, value) in case["params"].as_object().unwrap() {
        let f = || value.as_f64().unwrap();
        let i = || value.as_i64().unwrap();
        match key.as_str() {
            "temperature" => p.temperature = f(),
            "top_k" => p.top_k = i(),
            "top_p" => p.top_p = f(),
            "min_p" => p.min_p = f(),
            "presence_penalty" => p.presence_penalty = f(),
            "frequency_penalty" => p.frequency_penalty = f(),
            "repetition_penalty" => p.repetition_penalty = f(),
            "seed" => p.seed = Some(i()),
            "logprobs" => p.logprobs = Some(i()),
            "min_tokens" => p.min_tokens = i(),
            "thinking_token_budget" => p.thinking_token_budget = Some(i()),
            "allowed_token_ids" => p.allowed_token_ids = Some(ids(value)),
            "logprob_token_ids" => p.logprob_token_ids = Some(ids(value)),
            "bad_words" => {
                p.bad_words = value
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|w| w.as_str().unwrap().to_owned())
                    .collect();
            }
            "logit_bias" => {
                p.logit_bias = value
                    .as_object()
                    .unwrap()
                    .iter()
                    .map(|(t, b)| (t.parse().unwrap(), b.as_f64().unwrap()))
                    .collect();
            }
            other => panic!("unknown sampling parameter {other}"),
        }
    }
    p.max_tokens = Some(case["max_tokens"].as_i64().unwrap());
    let mut p = p.finalize().unwrap();
    p.update_from_generation_config(&golden["generation_config"], golden["eos"].as_i64())
        .unwrap();
    p.set_bad_words_token_ids(
        case["bad_words_token_ids"]
            .as_array()
            .map(|w| w.iter().map(ids).collect())
            .unwrap_or_default(),
    );
    p
}
