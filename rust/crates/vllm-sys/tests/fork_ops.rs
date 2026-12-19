// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The fork's SM75 extensions: the self-built `libvllm_sm75_fork.so` (GDN,
//! QSA paged) against the pybind11 modules of the reference image, and the
//! Python-free fork libraries loaded from the image. Runs inside
//! `vllm-2080ti:0.3.5-post8-vllm0.34.0` with GPUs.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use half::f16;
use serde_json::Value as Json;
use vllm_sys::library::{
    self, DEFAULT_SITE_PACKAGES, FORK_IMAGE_LIBRARIES, FORK_PYBIND_LIBRARIES, SM75_FORK_LIBRARY,
};
use vllm_sys::{Arg, DType, Device, Operator, Tensor, Value};

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vllm-sys-{tag}-{}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

// --- Machine code ----------------------------------------------------------

/// Extracts the cubins embedded in `lib` with `cuobjdump -xelf all`.
fn extract_cubins(lib: &Path, dir: &Path) -> Vec<Vec<u8>> {
    let status = Command::new("cuobjdump")
        .arg("-xelf")
        .arg("all")
        .arg(lib)
        .current_dir(dir)
        .stdout(std::process::Stdio::null())
        .status()
        .expect("cuobjdump (CUDA toolkit of the reference image) must be on PATH");
    assert!(status.success(), "cuobjdump failed on {}", lib.display());
    let mut names: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "cubin"))
        .collect();
    names.sort();
    names.iter().map(|p| fs::read(p).unwrap()).collect()
}

/// nvcc names the anonymous namespace and internal-linkage symbols of a
/// translation unit `_GLOBAL__N__<id>_<len>_<file>_...` and
/// `_INTERNAL_<id>_<len>_<file>_...`, where the 8-hex-digit `<id>` depends on
/// the path of the source file. Replaces that id by `XXXXXXXX` in place (same
/// length, so all offsets stay valid) and returns the distinct ids found.
fn normalize_module_ids(cubin: &mut [u8]) -> Vec<Vec<u8>> {
    let mut ids = Vec::new();
    for prefix in [&b"_GLOBAL__N__"[..], &b"_INTERNAL_"[..]] {
        let mut i = 0;
        while i + prefix.len() + 10 <= cubin.len() {
            if &cubin[i..i + prefix.len()] != prefix {
                i += 1;
                continue;
            }
            let start = i + prefix.len();
            let id = &cubin[start..start + 8];
            let digits = cubin[start + 9..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            let is_id = id
                .iter()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(b))
                && cubin[start + 8] == b'_'
                && digits > 0
                && cubin.get(start + 9 + digits) == Some(&b'_');
            if is_id {
                if !ids.iter().any(|known: &Vec<u8>| known == id) {
                    ids.push(id.to_vec());
                }
                cubin[start..start + 8].fill(b'X');
            }
            i = start;
        }
    }
    ids
}

#[test]
fn fork_kernels_are_identical_to_the_image() {
    let site = Path::new(DEFAULT_SITE_PACKAGES);
    let ours = extract_cubins(Path::new(SM75_FORK_LIBRARY), &scratch_dir("cubins-ours"));
    assert_eq!(
        ours.len(),
        FORK_PYBIND_LIBRARIES.len(),
        "one cubin per extension"
    );
    let mut ours: Vec<Vec<u8>> = ours
        .into_iter()
        .map(|mut c| {
            assert_eq!(
                normalize_module_ids(&mut c).len(),
                1,
                "one module id per cubin"
            );
            c
        })
        .collect();

    for (n, lib) in FORK_PYBIND_LIBRARIES.iter().enumerate() {
        let path = site.join(lib.relative_path);
        assert_eq!(library::sha256_file(&path).unwrap(), lib.sha256);
        let image = extract_cubins(&path, &scratch_dir(&format!("cubins-image-{n}")));
        assert_eq!(image.len(), 1, "{}", lib.relative_path);
        let mut image = image.into_iter().next().unwrap();
        assert_eq!(normalize_module_ids(&mut image).len(), 1);
        let position = ours.iter().position(|c| *c == image).unwrap_or_else(|| {
            panic!(
                "no cubin of {SM75_FORK_LIBRARY} equals the cubin of {} (module ids normalized)",
                lib.relative_path
            )
        });
        ours.remove(position);
    }
    assert!(ours.is_empty());
}

// --- Registration ----------------------------------------------------------

const SM75_FORK_SCHEMAS: &[(&str, &str)] = &[
    ("sm75_fork::gdn_forward", "sm75_fork::gdn_forward(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale) -> Tensor[]"),
    ("sm75_fork::gdn_forward_varlen", "sm75_fork::gdn_forward_varlen(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale, Tensor cu_seqlens) -> Tensor[]"),
    ("sm75_fork::gdn_forward_varlen_checkpoints", "sm75_fork::gdn_forward_varlen_checkpoints(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) initial_state, float scale, Tensor cu_seqlens, Tensor(b!) checkpoints, Tensor checkpoint_starts, int checkpoint_interval) -> Tensor[]"),
    ("sm75_fork::qsa_attn_wmma_launch", "sm75_fork::qsa_attn_wmma_launch(Tensor q, Tensor k_cache, Tensor v_cache, Tensor indices, Tensor block_table, Tensor token_to_req, Tensor(a!) partial_output, Tensor(b!) partial_lse, Tensor(c!) output, Tensor output_gate, float softmax_scale, float output_scale, int num_splits, bool return_lse, Tensor lut) -> ()"),
];

/// As `str(torch.ops.<ns>.<op>.default._schema)` prints them in the reference
/// image after `torch.ops.load_library(<library>)`.
const FORK_IMAGE_SCHEMAS: &[(&str, &str)] = &[
    ("qwen4_sm75::qsa_wmma", "qwen4_sm75::qsa_wmma(Tensor q, Tensor k, Tensor v, Tensor indices, Tensor pages, float k_scale, float v_scale) -> (Tensor, Tensor)"),
    ("qwen4_sm75::direct_dcp_a2a_lse_reduce", "qwen4_sm75::direct_dcp_a2a_lse_reduce(Tensor partial_output, Tensor partial_lse, Tensor? seq_lens, Tensor? query_start_loc, Tensor peer_output_ptrs, Tensor peer_lse_ptrs, Tensor peer_signal_ptrs, Tensor($0! -> ) received_output, Tensor($1! -> ) received_lse, Tensor($2! -> ) received_signal, Tensor($3! -> ) epoch, Tensor($4! -> ) combined_output, int world_size, int rank, int max_num_tokens, bool is_lse_base_on_e) -> ()"),
    ("_sm75_marlin::moe_wna16_marlin_gemm", "_sm75_marlin::moe_wna16_marlin_gemm(Tensor($0! -> ) a, Tensor? c_or_none, Tensor($1! -> ) b_q_weight, Tensor? b_bias_or_none, Tensor($2! -> ) b_scales, Tensor? global_scale, Tensor? b_zeros_or_none, Tensor($3! -> ) workspace, Tensor sorted_token_ids, Tensor($4! -> ) expert_ids, Tensor($5! -> ) num_tokens_past_padded, Tensor($6! -> ) topk_weights, int moe_block_size, int top_k, bool mul_topk_weights, int b_type_id, int size_m, int size_n, int size_k, bool use_atomic_add, bool use_fp32_reduce, bool is_zp_float, int thread_k, int thread_n, int blocks_per_sm) -> Tensor"),
];

fn assert_schemas(expected: &[(&str, &str)]) {
    for &(name, schema) in expected {
        let op = Operator::find(name, "").unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(op.schema().unwrap(), schema);
    }
}

#[test]
fn sm75_fork_operators_are_registered() {
    library::load_sm75_fork().unwrap();
    assert_schemas(SM75_FORK_SCHEMAS);
}

#[test]
fn python_free_fork_libraries_load_from_the_image() {
    let paths = library::load_fork_image_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    assert_eq!(paths.len(), FORK_IMAGE_LIBRARIES.len());
    assert_schemas(FORK_IMAGE_SCHEMAS);
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    assert!(!maps.contains("libpython"), "libpython mapped");
}

// --- Bitwise parity with the image's pybind11 modules ------------------------

fn dtype_of(name: &str) -> DType {
    match name {
        "float16" => DType::F16,
        "float32" => DType::F32,
        "int32" => DType::I32,
        "int64" => DType::I64,
        "uint8" => DType::U8,
        other => panic!("dtype {other} not used by the golden cases"),
    }
}

fn tensor_from_file(dir: &Path, desc: &Json) -> Tensor {
    let bytes = fs::read(dir.join(desc["file"].as_str().unwrap())).unwrap();
    let shape: Vec<i64> = desc["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_i64().unwrap())
        .collect();
    let device = Device::Cuda(0);
    match dtype_of(desc["dtype"].as_str().unwrap()) {
        DType::F16 => {
            let v: Vec<f16> = bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]))
                .collect();
            Tensor::from_slice(&v, &shape, device)
        }
        DType::F32 => {
            let v: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&v, &shape, device)
        }
        DType::I32 => {
            let v: Vec<i32> = bytes
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&v, &shape, device)
        }
        DType::I64 => {
            let v: Vec<i64> = bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            Tensor::from_slice(&v, &shape, device)
        }
        DType::U8 => Tensor::from_slice(&bytes, &shape, device),
        other => panic!("{other:?}"),
    }
    .unwrap()
}

fn tensor_bytes(t: &Tensor) -> Vec<u8> {
    match t.dtype().unwrap() {
        DType::F16 => t
            .to_vec::<f16>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::F32 => t
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::I32 => t
            .to_vec::<i32>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::I64 => t
            .to_vec::<i64>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::U8 => t.to_vec::<u8>().unwrap(),
        other => panic!("{other:?}"),
    }
}

/// Golden data are only meaningful if the reference computed real values:
/// no NaN and no +Inf. -Inf is allowed; it is the log-sum-exp of an empty
/// split (QSA with NUM_SPLITS > 1 and fewer tiles than splits), which the
/// Triton merge kernel of the reference consumes as such.
fn assert_finite(case: &str, what: &str, t: &Tensor) {
    let ok = match t.dtype().unwrap() {
        DType::F16 => t
            .to_vec::<f16>()
            .unwrap()
            .iter()
            .all(|v| !v.is_nan() && *v != f16::INFINITY),
        DType::F32 => t
            .to_vec::<f32>()
            .unwrap()
            .iter()
            .all(|v| !v.is_nan() && *v != f32::INFINITY),
        _ => true,
    };
    assert!(ok, "{case}: {what} contains NaN or +Inf");
}

fn assert_tensor_matches(case: &str, what: &str, dir: &Path, actual: &Tensor, expected: &Json) {
    let shape: Vec<i64> = expected["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_i64().unwrap())
        .collect();
    assert_eq!(actual.sizes().unwrap(), shape, "{case}: {what} shape");
    assert_eq!(
        actual.dtype().unwrap(),
        dtype_of(expected["dtype"].as_str().unwrap()),
        "{case}: {what} dtype"
    );
    let want = fs::read(dir.join(expected["file"].as_str().unwrap())).unwrap();
    let got = tensor_bytes(actual);
    let first = got.iter().zip(&want).position(|(a, b)| a != b);
    assert!(
        got.len() == want.len() && first.is_none(),
        "{case}: {what} differs from the image's pybind11 module (first differing byte {first:?})"
    );
}

#[test]
fn fork_ops_match_the_image_pybind_modules_bitwise() {
    library::load_sm75_fork().unwrap();
    let dir = scratch_dir("golden");
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/golden/fork_ops_reference.py");
    let output = Command::new("python3")
        .arg(&script)
        .arg(&dir)
        .output()
        .expect("python3 of the reference image");
    assert!(
        output.status.success(),
        "{} failed:\n{}",
        script.display(),
        String::from_utf8_lossy(&output.stderr)
    );
    let manifest: Json =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 8);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let specs = case["args"].as_array().unwrap();
        let tensors: Vec<Option<Tensor>> = specs
            .iter()
            .map(|a| a.get("tensor").map(|t| tensor_from_file(&dir, t)))
            .collect();
        let args: Vec<Arg<'_>> = specs
            .iter()
            .zip(&tensors)
            .map(|(spec, tensor)| match tensor {
                Some(t) => Arg::Tensor(t),
                None if spec.get("none").is_some() => Arg::None,
                None if spec.get("bool").is_some() => Arg::Bool(spec["bool"].as_bool().unwrap()),
                None if spec.get("int").is_some() => Arg::Int(spec["int"].as_i64().unwrap()),
                None => Arg::Double(spec["float"].as_f64().unwrap()),
            })
            .collect();
        let op =
            Operator::find(&format!("sm75_fork::{}", case["op"].as_str().unwrap()), "").unwrap();
        let returned = op.call(&args).unwrap();

        let expected_returns = case["returns"].as_array().unwrap();
        // The reference call must have had an effect: a return value or a
        // tensor argument that changed.
        let mut effect = !expected_returns.is_empty();
        for (n, ((spec, after), tensor)) in specs
            .iter()
            .zip(case["after"].as_array().unwrap())
            .zip(&tensors)
            .enumerate()
        {
            if let Some(t) = tensor {
                let what = format!("argument {n} after the call");
                assert_tensor_matches(name, &what, &dir, t, after);
                assert_finite(name, &what, t);
                let file = |d: &Json| fs::read(dir.join(d["file"].as_str().unwrap())).unwrap();
                effect |= file(&spec["tensor"]) != file(after);
            }
        }
        assert!(effect, "{name}: the reference call changed nothing");
        let returned: Vec<Tensor> = match returned.into_iter().next() {
            None => Vec::new(),
            Some(Value::TensorList(list)) => list,
            Some(other) => panic!("{name}: unexpected return {other:?}"),
        };
        assert_eq!(
            returned.len(),
            expected_returns.len(),
            "{name}: return count"
        );
        for (n, (t, expected)) in returned.iter().zip(expected_returns).enumerate() {
            let what = format!("return value {n}");
            assert_tensor_matches(name, &what, &dir, t, expected);
            assert_finite(name, &what, t);
        }
    }
    fs::remove_dir_all(&dir).unwrap();
}
