// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The kernels of Muse Glimmer that this crate builds against those of the
//! reference v0.3.8: `libvllm_sm75_muse.so` (packed embedding, norm, INT4
//! products) against `norm.so`, `embed.so` and `libw4a8.so` of its image, the
//! two FlashInfer attention modules against the ones it JIT-compiled. All of them lie in
//! `$RUSTPORT_GOLDEN_DIR/p8-kernels` (`cached_ops/` is FlashInfer's directory
//! of that name). The INT4 products are those of v0.3.9: their values are
//! compared with v0.3.8, their machine code with what the fork's recipe makes
//! of `w4a8.cu`. Runs inside `vllm-2080ti:0.3.5-post8-vllm0.34.0` with a GPU.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use common::{
    assert_finite, assert_same_kernels, assert_tensor_matches, extract_cubins,
    humming_kernel_names, kernel_sections, read_manifest, run_golden_script, scratch_dir,
    tensor_bytes, tensor_from_file, Sections,
};
use serde_json::Value as Json;
use vllm_sys::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use vllm_sys::library::{self, sha256_file, SM75_MUSE_LIBRARY};
use vllm_sys::tvm::{TvmArg, TvmValue};
use vllm_sys::w4a8::{PackedWeight, QuantizedRows};
use vllm_sys::{cuda, Arg, DType, Device, Operator, Tensor, Value};

const DEVICE: Device = Device::Cuda(0);

/// Libraries of the reference v0.3.8.
fn reference_kernels() -> PathBuf {
    let root = std::env::var_os("RUSTPORT_GOLDEN_DIR").expect(
        "RUSTPORT_GOLDEN_DIR is not set (rust/scripts/cargo-in-reference.sh mounts and sets it)",
    );
    PathBuf::from(root).join("p8-kernels")
}

/// SHA-256 of `vllm_sm75_muse/{norm,embed,libw4a8}.so` in the image v0.3.8.
const REFERENCE_MUSE: [(&str, &str); 3] = [
    (
        "norm.so",
        "b9cbc6ab0cbdeaff6499a65f4fec4583ecebf80985e0c959f88b19dc96e7a0bc",
    ),
    (
        "embed.so",
        "200494f5c2b090aee2092cfecb28b9496a628187c6d17246df1c0eb9506fcfc4",
    ),
    (
        "libw4a8.so",
        "dd259a096e1a079ed7bc6658e34c347e8585776c70d4276761b81675d36a65f7",
    ),
];

/// SHA-256 of the attention modules that the reference run JIT-compiled.
const REFERENCE_ATTENTION: [(FlashInferModule, &str); 2] = [
    (
        FlashInferModule::BatchPrefillFp8,
        "fc1062bfafa02e5bf758e61778caa5dfe7a621c189681873045001fbb03549c6",
    ),
    (
        FlashInferModule::BatchPrefillFp8Window,
        "d6ace12dae34ed062004c8f06788568cdb6cffa6c62f137aad1511412196a083",
    ),
];

// --- Machine code ----------------------------------------------------------

#[test]
fn the_muse_kernels_are_identical_to_the_image() {
    let ours = kernel_sections(Path::new(SM75_MUSE_LIBRARY), "muse-ours");
    let mut theirs = Sections::new();
    for (file, sha256) in REFERENCE_MUSE {
        let path = reference_kernels().join(file);
        assert_eq!(sha256_file(&path).unwrap(), sha256, "{file}");
        if file != "libw4a8.so" {
            theirs.extend(kernel_sections(&path, &format!("muse-{file}")));
        }
    }
    let dir = scratch_dir("muse-recipe");
    let w4a8 = build_w4a8(&dir);
    theirs.extend(kernel_sections(&w4a8, "muse-recipe-w4a8"));
    fs::remove_dir_all(&dir).unwrap();
    assert_same_kernels("sm75_muse", &ours, &theirs, 17);
}

/// `libw4a8.so` by the command of the fork's `docker/sm75/runtime/muse/build.sh`.
fn build_w4a8(dir: &Path) -> PathBuf {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docker/sm75/runtime/muse/vllm_sm75_muse/w4a8.cu");
    let library = dir.join("libw4a8.so");
    let output = Command::new("/usr/local/cuda/bin/nvcc")
        .args(["-O3", "-std=c++17", "-arch=sm_75", "--shared"])
        .args(["-Xcompiler", "-fPIC"])
        .arg(&source)
        .arg("-o")
        .arg(&library)
        .output()
        .expect("nvcc of the reference image");
    assert!(
        output.status.success(),
        "nvcc failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    library
}

#[test]
fn the_attention_is_identical_to_the_reference_jit_build() {
    let cached_ops = reference_kernels().join("cached_ops");
    for (n, (module, sha256)) in REFERENCE_ATTENTION.into_iter().enumerate() {
        let reference = module.reference_library(&cached_ops);
        assert_eq!(
            sha256_file(&reference).unwrap(),
            sha256,
            "{}",
            module.name()
        );
        let ours = kernel_sections(&module.library(), &format!("fi-attention-ours-{n}"));
        let theirs = kernel_sections(&reference, &format!("fi-attention-ref-{n}"));
        assert_same_kernels(module.name(), &ours, &theirs, 76);
    }
}

#[test]
fn kernel_names_match_humming_for_the_muse_cubins() {
    let dir = scratch_dir("muse-names");
    for (file, bytes) in extract_cubins(Path::new(SM75_MUSE_LIBRARY), &dir) {
        let names = vllm_sys::cubin::kernel_names(&bytes).unwrap();
        assert!(!names.is_empty(), "{file}: no kernels");
        assert_eq!(names, humming_kernel_names(&dir.join(&file)), "{file}");
    }
}

// --- Registration ----------------------------------------------------------

#[test]
fn operators_are_registered_and_check_their_arguments() {
    library::load_sm75_muse().unwrap();
    for (name, schema) in [
        ("sm75_muse::norm", "sm75_muse::norm(Tensor x, Tensor weight, Tensor? residual, Tensor(a!) out, float eps) -> ()"),
        ("sm75_muse::gather_fp4", "sm75_muse::gather_fp4(Tensor ids, Tensor weight, Tensor weight_scale, Tensor weight_scale_2, Tensor(a!) out) -> ()"),
    ] {
        assert_eq!(Operator::find(name, "").unwrap().schema().unwrap(), schema);
    }
    let norm = Operator::find("sm75_muse::norm", "").unwrap();
    let rows = |rows, width| Tensor::empty(&[rows, width], DType::F16, DEVICE).unwrap();
    let weight = Tensor::empty(&[6656], DType::F16, DEVICE).unwrap();
    let fails = |x: &Tensor, residual: Arg<'_>, out: &Tensor, message: &str| {
        let err = norm
            .call(&[
                Arg::Tensor(x),
                Arg::Tensor(&weight),
                residual,
                Arg::Tensor(out),
                Arg::Double(1e-5),
            ])
            .unwrap_err();
        assert!(err.message().contains(message), "{err}");
    };
    fails(&rows(2, 6655), Arg::None, &rows(2, 6655), "x must be");
    fails(&rows(2, 6656), Arg::None, &rows(3, 6656), "out must be");
    let short = rows(1, 6656);
    fails(
        &rows(2, 6656),
        Arg::Tensor(&short),
        &rows(2, 6656),
        "residual must be",
    );
}

#[test]
fn the_attention_modules_load_without_python() {
    for (module, _) in REFERENCE_ATTENTION {
        let loaded = flashinfer::load(module).unwrap();
        for name in ["plan", "workspace_size", "ragged_run", "paged_run"] {
            assert_eq!(loaded.function(name).unwrap().name(), name);
        }
    }
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    assert!(!maps.contains("libpython"), "libpython mapped");
    // The CUDA runtime knows the kernels by their addresses, which no other
    // library may take: a module that nothing uses any more stays mapped.
    for (module, _) in REFERENCE_ATTENTION {
        let library = module.library();
        let name = library.file_name().unwrap().to_str().unwrap();
        assert!(maps.contains(name), "{name} is unmapped");
    }
}

// --- Bitwise parity with the reference's libraries ---------------------------

fn tensor(dir: &Path, desc: &Json) -> Tensor {
    tensor_from_file(dir, desc, DEVICE)
}

fn view(t: &Tensor, dtype: i64) -> Tensor {
    single("aten::view", "dtype", &[Arg::Tensor(t), Arg::Int(dtype)])
}

fn single(name: &str, overload: &str, args: &[Arg<'_>]) -> Tensor {
    match Operator::find(name, overload)
        .unwrap()
        .call(args)
        .unwrap()
        .pop()
    {
        Some(Value::Tensor(t)) => t,
        other => panic!("{name} returned {other:?}"),
    }
}

/// `c10::ScalarType::Float8_e4m3fn`.
const SCALAR_TYPE_F8_E4M3: i64 = 24;

fn norms_match(dir: &Path, cases: &[Json]) {
    let op = Operator::find("sm75_muse::norm", "").unwrap();
    for (n, case) in cases.iter().enumerate() {
        let (x, weight) = (tensor(dir, &case["x"]), tensor(dir, &case["weight"]));
        let residual = case["residual"]
            .is_object()
            .then(|| tensor(dir, &case["residual"]));
        let out = Tensor::empty(&x.sizes().unwrap(), DType::F16, DEVICE).unwrap();
        op.call(&[
            Arg::Tensor(&x),
            Arg::Tensor(&weight),
            residual.as_ref().map_or(Arg::None, Arg::Tensor),
            Arg::Tensor(&out),
            Arg::Double(case["eps"].as_f64().unwrap()),
        ])
        .unwrap();
        let name = format!("norm {n}");
        assert_tensor_matches(&name, "output", dir, &out, &case["out"]);
        assert_finite(&name, "output", &out);
    }
}

fn embedding_matches(dir: &Path, case: &Json) {
    let ids = tensor(dir, &case["ids"]);
    let scale = view(&tensor(dir, &case["weight_scale"]), SCALAR_TYPE_F8_E4M3);
    let out = Tensor::empty(&[ids.sizes().unwrap()[0], 6656], DType::F16, DEVICE).unwrap();
    let (weight, scale_2) = (
        tensor(dir, &case["weight"]),
        tensor(dir, &case["weight_scale_2"]),
    );
    Operator::find("sm75_muse::gather_fp4", "")
        .unwrap()
        .call(&[
            Arg::Tensor(&ids),
            Arg::Tensor(&weight),
            Arg::Tensor(&scale),
            Arg::Tensor(&scale_2),
            Arg::Tensor(&out),
        ])
        .unwrap();
    assert_tensor_matches("embedding", "output", dir, &out, &case["out"]);
    assert_finite("embedding", "output", &out);
    assert!(tensor_bytes(&out).iter().any(|&b| b != 0));
}

/// The kernels for INT4 weights. The codes of the activations lie in buffers
/// with room for more rows, so their product is compared.
fn int4_matches(dir: &Path, manifest: &Json) {
    let list = |name: &str| manifest[name].as_array().unwrap().iter().enumerate();
    let weight = |desc: &Json| {
        let [packed, scale, offset] =
            ["packed", "scale", "offset"].map(|part| tensor(dir, &desc[part]));
        PackedWeight::repack(&packed, &scale, &offset).unwrap()
    };
    let check = |name: &str, case: &Json, x: &QuantizedRows, w: &PackedWeight| {
        assert_tensor_matches(name, "scales", dir, &x.scales, &case["scales"]);
        let out = w.product(x).unwrap();
        assert_tensor_matches(name, "output", dir, &out, &case["out"]);
        assert_finite(name, "output", &out);
    };
    for (n, case) in list("quantized") {
        let x = QuantizedRows::of(&tensor(dir, &case["x"])).unwrap();
        let name = format!("INT4 product {n}");
        check(&name, case, &x, &weight(&case["weight"]));
    }
    let (to_hidden, from_inner) = (
        weight(&manifest["to_hidden"]),
        weight(&manifest["from_inner"]),
    );
    let eps = |case: &Json, name: &str| case[name].as_f64().unwrap();
    for (n, case) in list("normed") {
        let (x, w) = (tensor(dir, &case["x"]), tensor(dir, &case["weight"]));
        let x = QuantizedRows::normed(&x, &w, eps(case, "eps")).unwrap();
        check(&format!("quantizing norm {n}"), case, &x, &to_hidden);
    }
    for (n, case) in list("activated") {
        let x = QuantizedRows::activated(&tensor(dir, &case["gate_up"])).unwrap();
        check(&format!("quantizing SiLU {n}"), case, &x, &from_inner);
    }
    let address = |t: &Tensor| Arg::Int(i64::try_from(t.data_ptr().unwrap()).unwrap());
    let int = |case: &Json, name: &str| Arg::Int(case[name].as_i64().unwrap());
    for (n, case) in list("sums") {
        let [own, peer, hidden, w, next, flags] =
            ["own", "peer", "hidden", "weight", "next_weight", "flags"]
                .map(|part| tensor(dir, &case[part]));
        let empty = || Tensor::empty(&own.sizes().unwrap(), DType::F16, DEVICE).unwrap();
        let (residual, out) = (empty(), empty());
        let values = Operator::find("sm75_muse::w4a8_sum_norm_quantize", "")
            .unwrap()
            .call(&[
                Arg::Tensor(&own),
                address(&peer),
                Arg::Tensor(&hidden),
                Arg::Tensor(&w),
                Arg::Tensor(&next),
                Arg::Tensor(&residual),
                address(&flags),
                int(case, "seq"),
                int(case, "chunk_rows"),
                Arg::Double(eps(case, "eps")),
                Arg::Double(eps(case, "next_eps")),
            ])
            .unwrap();
        let [Value::Tensor(codes), Value::Tensor(sums), Value::Tensor(scales)] =
            <[Value; 3]>::try_from(values).unwrap()
        else {
            panic!("w4a8_sum_norm_quantize returns three tensors");
        };
        let [rows, inputs] = own.sizes().unwrap()[..] else {
            panic!("two dimensions");
        };
        let x = QuantizedRows {
            codes,
            sums,
            scales,
            rows,
            inputs,
        };
        let name = format!("norm of both parts {n}");
        check(&name, case, &x, &to_hidden);
        assert_tensor_matches(&name, "residual", dir, &residual, &case["residual"]);
        Operator::find("sm75_muse::w4a8_sum_norm", "")
            .unwrap()
            .call(&[
                Arg::Tensor(&own),
                address(&peer),
                Arg::Tensor(&hidden),
                Arg::Tensor(&w),
                Arg::Tensor(&out),
                address(&flags),
                int(case, "seq"),
                int(case, "chunk_rows"),
                Arg::Double(eps(case, "eps")),
            ])
            .unwrap();
        assert_tensor_matches(&name, "sum alone", dir, &out, &case["residual"]);

        // v0.3.9 adds the parts first and has the norms of a single tensor follow.
        let parts = [Arg::Tensor(&own), Arg::Tensor(&peer), Arg::Int(1)];
        let whole = single("aten::add", "Tensor", &parts);
        let out = empty();
        Operator::find("sm75_muse::norm", "")
            .unwrap()
            .call(&[
                Arg::Tensor(&whole),
                Arg::Tensor(&w),
                Arg::Tensor(&hidden),
                Arg::Tensor(&out),
                Arg::Double(eps(case, "eps")),
            ])
            .unwrap();
        assert_tensor_matches(&name, "norm of the sum", dir, &out, &case["residual"]);
        let x = QuantizedRows::normed(&out, &next, eps(case, "next_eps")).unwrap();
        check(&format!("{name}, added before"), case, &x, &to_hidden);
    }
}

fn attention_matches(dir: &Path, manifest: &Json) {
    let cache = view(&tensor(dir, &manifest["kv"]["cache"]), SCALAR_TYPE_F8_E4M3);
    let layer = single(
        "aten::select",
        "int",
        &[
            Arg::Tensor(&cache),
            Arg::Int(1),
            Arg::Int(manifest["kv"]["layer"].as_i64().unwrap()),
        ],
    );
    let half = |start| {
        single(
            "aten::narrow",
            "",
            &[
                Arg::Tensor(&layer),
                Arg::Int(-1),
                Arg::Int(start),
                Arg::Int(128),
            ],
        )
    };
    let (keys, values) = (half(0), half(128));
    let cases = manifest["attention"].as_array().unwrap();
    assert_eq!(cases.len(), 14);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let window = case["window"].as_i64().unwrap();
        let module = flashinfer::load(if window >= 0 {
            FlashInferModule::BatchPrefillFp8Window
        } else {
            FlashInferModule::BatchPrefillFp8
        })
        .unwrap();
        let host = |key: &str| tensor_from_file(dir, &case[key], Device::Cpu);
        let (qo, indptr, lens) = (host("qo_indptr"), host("kv_indptr"), host("kv_lens_host"));
        let q = tensor(dir, &case["q"]);
        let q_lens = case["q_lens"].as_array().unwrap();
        let uniform = case["uniform"].as_bool().unwrap();
        let causal = case["causal"].as_bool().unwrap();
        let bytes = |mib: i64, device| Tensor::empty(&[mib << 20], DType::U8, device).unwrap();
        let (float_ws, int_ws) = (bytes(64, DEVICE), bytes(8, DEVICE));
        let host_ws = bytes(8, Device::Cpu);
        let plan = module
            .function("plan")
            .unwrap()
            .call_ints(&[
                TvmArg::Tensor(&float_ws),
                TvmArg::Tensor(&int_ws),
                TvmArg::Tensor(&host_ws),
                TvmArg::Tensor(&qo),
                TvmArg::Tensor(&indptr),
                TvmArg::Tensor(&lens),
                TvmArg::Int(q.sizes().unwrap()[0]),
                TvmArg::Int(q_lens.len() as i64),
                TvmArg::Int(16),
                TvmArg::Int(1),
                TvmArg::Int(64),
                TvmArg::Bool(false),
                TvmArg::Int(128),
                TvmArg::Int(128),
                TvmArg::Bool(causal),
                TvmArg::Int(window),
                TvmArg::Int(-1),
                TvmArg::Bool(false),
                TvmArg::Int(0),
                TvmArg::Int(if uniform {
                    q_lens[0].as_i64().unwrap()
                } else {
                    0
                }),
                TvmArg::Bool(uniform),
            ])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        let expected: Vec<i64> = case["plan"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect();
        assert_eq!(plan, expected, "{name}: plan");

        let out = Tensor::empty(&q.sizes().unwrap(), DType::F16, DEVICE).unwrap();
        let gpu = |key: &str| tensor(dir, &case[key]);
        let (qo, indptr) = (gpu("qo_indptr"), gpu("kv_indptr"));
        let (indices, last) = (gpu("indices"), gpu("last_page_len"));
        let returned = module
            .function("paged_run")
            .unwrap()
            .call(&[
                TvmArg::Tensor(&float_ws),
                TvmArg::Tensor(&int_ws),
                TvmArg::IntArray(&plan),
                TvmArg::Tensor(&q),
                TvmArg::Tensor(&keys),
                TvmArg::Tensor(&values),
                TvmArg::Tensor(&qo),
                TvmArg::Tensor(&indptr),
                TvmArg::Tensor(&indices),
                TvmArg::Tensor(&last),
                TvmArg::Tensor(&out),
                TvmArg::None,
                TvmArg::Int(i64::from(causal)),
                TvmArg::Int(1),
                TvmArg::Int(window),
                TvmArg::Bool(SM75_ENABLE_PDL),
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::None,
                TvmArg::Float(0.0),
                TvmArg::Float(128_f64.powf(-0.5)),
                TvmArg::Float(1.0),
                TvmArg::Float(1.0 / 1e4),
                TvmArg::Int(0),
            ])
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        assert_eq!(returned, TvmValue::None);
        cuda::synchronize(0).unwrap();
        assert_tensor_matches(name, "output", dir, &out, &case["out"]);
        assert_finite(name, "output", &out);
    }
}

#[test]
fn the_kernels_match_the_reference_libraries_bitwise() {
    library::load_sm75_muse().unwrap();
    let dir = scratch_dir("muse-golden");
    run_golden_script("muse_reference.py", &[&reference_kernels(), &dir]);
    let manifest = read_manifest(&dir);
    norms_match(&dir, manifest["norm"].as_array().unwrap());
    embedding_matches(&dir, &manifest["embedding"]);
    int4_matches(&dir, &manifest["int4"]);
    attention_matches(&dir, &manifest);
    fs::remove_dir_all(&dir).unwrap();
}
