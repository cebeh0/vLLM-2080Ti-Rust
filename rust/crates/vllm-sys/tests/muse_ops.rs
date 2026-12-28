// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The kernels of Muse Glimmer that this crate builds against those of the
//! reference v0.3.8: `libvllm_sm75_muse.so` (packed embedding, norm) against
//! `norm.so` and `embed.so` of its image, the two FlashInfer attention modules
//! against the ones it JIT-compiled. All of them lie in
//! `$RUSTPORT_GOLDEN_DIR/p8-kernels` (`cached_ops/` is FlashInfer's directory
//! of that name). Runs inside `vllm-2080ti:0.3.5-post8-vllm0.34.0` with a GPU.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::{
    assert_finite, assert_tensor_matches, extract_cubins, humming_kernel_names, read_manifest,
    run_golden_script, scratch_dir, tensor_bytes, tensor_from_file,
};
use serde_json::Value as Json;
use vllm_sys::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use vllm_sys::library::{self, sha256_file, SM75_MUSE_LIBRARY};
use vllm_sys::tvm::{TvmArg, TvmValue};
use vllm_sys::{cuda, Arg, DType, Device, Operator, Tensor, Value};

const DEVICE: Device = Device::Cuda(0);

/// Libraries of the reference v0.3.8.
fn reference_kernels() -> PathBuf {
    let root = std::env::var_os("RUSTPORT_GOLDEN_DIR").expect(
        "RUSTPORT_GOLDEN_DIR is not set (rust/scripts/cargo-in-reference.sh mounts and sets it)",
    );
    PathBuf::from(root).join("p8-kernels")
}

/// SHA-256 of `vllm_sm75_muse/{norm,embed}.so` in the image v0.3.8.
const REFERENCE_MUSE: [(&str, &str); 2] = [
    (
        "norm.so",
        "b9cbc6ab0cbdeaff6499a65f4fec4583ecebf80985e0c959f88b19dc96e7a0bc",
    ),
    (
        "embed.so",
        "200494f5c2b090aee2092cfecb28b9496a628187c6d17246df1c0eb9506fcfc4",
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

/// Contents of the sections of a name, one per copy of the kernel.
type Sections = BTreeMap<String, Vec<Vec<u8>>>;

/// What the driver runs of the kernels in `library`: of every kernel the
/// machine code, the constants and the attributes (parameters, registers).
///
/// The files themselves cannot be equal. nvcc names internal symbols after
/// the path of the source file and its own process id, and libraries that
/// nvcc links itself (the image's `norm.so`, `embed.so`) carry one more cubin
/// without a kernel. A kernel that several source files instantiate is in the
/// library as often.
fn kernel_sections(library: &Path, tag: &str) -> Sections {
    let mut sections = Sections::new();
    for (_, cubin) in extract_cubins(library, &scratch_dir(tag)) {
        let kernels = vllm_sys::cubin::kernel_names(&cubin).unwrap();
        for (name, data) in elf_sections(&cubin) {
            let of_kernel = [".text.", ".nv.info.", ".nv.constant0.", ".nv.constant2."]
                .iter()
                .filter_map(|prefix| name.strip_prefix(prefix))
                .any(|kernel| kernels.iter().any(|k| k == kernel));
            if of_kernel {
                sections.entry(name).or_default().push(data.to_vec());
            }
        }
    }
    sections.values_mut().for_each(|copies| copies.sort());
    sections
}

/// Name and contents of the sections of a little-endian 64-bit ELF file.
fn elf_sections(elf: &[u8]) -> Vec<(String, &[u8])> {
    let int = |at: usize, len: usize| -> usize {
        elf[at..at + len]
            .iter()
            .rev()
            .fold(0, |value, &byte| value << 8 | usize::from(byte))
    };
    let (table, size, count) = (int(40, 8), int(58, 2), int(60, 2));
    let header = |n: usize| table + n * size;
    let contents = |n: usize| &elf[int(header(n) + 24, 8)..][..int(header(n) + 32, 8)];
    let names = contents(int(62, 2));
    const SHT_NOBITS: usize = 8;
    (0..count)
        .filter(|&n| int(header(n) + 4, 4) != SHT_NOBITS)
        .map(|n| {
            let name = &names[int(header(n), 4)..];
            let end = name.iter().position(|&b| b == 0).unwrap();
            (
                String::from_utf8(name[..end].to_vec()).unwrap(),
                contents(n),
            )
        })
        .collect()
}

fn assert_same_kernels(what: &str, ours: &Sections, theirs: &Sections, kernels: usize) {
    let code = theirs.keys().filter(|name| name.starts_with(".text."));
    assert_eq!(code.count(), kernels, "{what}: kernels of the reference");
    assert!(
        ours.keys().eq(theirs.keys()),
        "{what}: other kernels than in the reference"
    );
    for (name, data) in theirs {
        assert!(ours[name] == *data, "{what}: {name} differs");
    }
}

#[test]
fn the_norm_and_the_embedding_are_identical_to_the_image() {
    let ours = kernel_sections(Path::new(SM75_MUSE_LIBRARY), "muse-ours");
    let mut theirs = Sections::new();
    for (file, sha256) in REFERENCE_MUSE {
        let path = reference_kernels().join(file);
        assert_eq!(sha256_file(&path).unwrap(), sha256, "{file}");
        theirs.extend(kernel_sections(&path, &format!("muse-{file}")));
    }
    assert_same_kernels("sm75_muse", &ours, &theirs, 3);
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
    attention_matches(&dir, &manifest);
    fs::remove_dir_all(&dir).unwrap();
}
