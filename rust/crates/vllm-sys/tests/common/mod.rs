// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Helpers shared by the integration tests that compare against the
//! reference image: scratch directories, cubin extraction, and the golden
//! file format of `tests/golden/*_reference.py` (raw little-endian tensor
//! files described by `{"file", "dtype", "shape"}`).

// Each test binary uses a subset of these helpers.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use half::{bf16, f16};
use serde_json::Value as Json;
use vllm_sys::{Arg, DType, Device, Operator, Tensor, Value};

pub fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("vllm-sys-{tag}-{}", std::process::id()));
    if dir.exists() {
        fs::remove_dir_all(&dir).unwrap();
    }
    fs::create_dir_all(&dir).unwrap();
    dir
}

// --- Machine code ----------------------------------------------------------

/// Extracts the cubins embedded in `lib` with `cuobjdump -xelf all`. Returns
/// (file name, contents), sorted by file name.
pub fn extract_cubins(lib: &Path, dir: &Path) -> Vec<(String, Vec<u8>)> {
    let status = Command::new("cuobjdump")
        .arg("-xelf")
        .arg("all")
        .arg(lib)
        .current_dir(dir)
        .stdout(Stdio::null())
        .status()
        .expect("cuobjdump (CUDA toolkit of the reference image) must be on PATH");
    assert!(status.success(), "cuobjdump failed on {}", lib.display());
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "cubin"))
        .collect();
    paths.sort();
    paths
        .iter()
        .map(|p| {
            let name = p.file_name().unwrap().to_string_lossy().into_owned();
            (name, fs::read(p).unwrap())
        })
        .collect()
}

/// The kernel names Humming's own parser (`humming.utils.cubin.
/// get_cubin_kernel_names`, reference image) reads from the cubin at `path`.
pub fn humming_kernel_names(path: &Path) -> Vec<String> {
    let output = Command::new("python3")
        .arg("-c")
        .arg(
            "import json, sys\n\
             from humming.utils.cubin import get_cubin_kernel_names\n\
             print(json.dumps(get_cubin_kernel_names(sys.argv[1])))",
        )
        .arg(path)
        .output()
        .expect("python3 of the reference image");
    assert!(
        output.status.success(),
        "get_cubin_kernel_names failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

/// nvcc names the anonymous namespace and internal-linkage symbols of a
/// translation unit `_GLOBAL__N__<id>_<len>_<file>_...` and
/// `_INTERNAL_<id>_<len>_<file>_...`, where the 8-hex-digit `<id>` depends on
/// the path of the source file. Replaces that id by `XXXXXXXX` in place (same
/// length, so all offsets stay valid) and returns the distinct ids found.
pub fn normalize_module_ids(cubin: &mut [u8]) -> Vec<Vec<u8>> {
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

// --- Machine code of kernels -------------------------------------------------

/// Contents of the sections of a name, one per copy of the kernel.
pub type Sections = BTreeMap<String, Vec<Vec<u8>>>;

/// What the driver runs of the kernels in `library`: of every kernel the
/// machine code, the constants and the attributes (parameters, registers).
///
/// The files themselves cannot be equal. nvcc names internal symbols after
/// the path of the source file (left out here, see [`without_path`]) and its
/// own process id, and libraries that
/// nvcc links itself (the image's `norm.so`, `embed.so`) carry one more cubin
/// without a kernel. A kernel that several source files instantiate is in the
/// library as often.
pub fn kernel_sections(library: &Path, tag: &str) -> Sections {
    let mut sections = Sections::new();
    for (_, cubin) in extract_cubins(library, &scratch_dir(tag)) {
        let kernels = vllm_sys::cubin::kernel_names(&cubin).unwrap();
        for (name, data) in elf_sections(&cubin) {
            let of_kernel = [".text.", ".nv.info.", ".nv.constant0.", ".nv.constant2."]
                .iter()
                .filter_map(|prefix| name.strip_prefix(prefix))
                .any(|kernel| kernels.iter().any(|k| k == kernel));
            if of_kernel {
                let name = without_path(&name);
                sections.entry(name).or_default().push(data.to_vec());
            }
        }
    }
    sections.values_mut().for_each(|copies| copies.sort());
    sections
}

/// The name of a kernel in an anonymous namespace without the eight digits
/// that nvcc computes from the path of the source file.
fn without_path(name: &str) -> String {
    const NAMESPACE: &str = "_GLOBAL__N__";
    match name.split_once(NAMESPACE) {
        Some((before, after)) => format!("{before}{NAMESPACE}{}", &after[8..]),
        None => name.to_owned(),
    }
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

pub fn assert_same_kernels(what: &str, ours: &Sections, theirs: &Sections, kernels: usize) {
    let code = theirs.keys().filter(|name| name.starts_with(".text."));
    assert_eq!(code.count(), kernels, "{what}: kernels of the reference");
    let only_in = |a: &Sections, b: &Sections| -> Vec<String> {
        let names = a.keys().filter(|name| !b.contains_key(*name));
        names.cloned().collect()
    };
    let other = (only_in(ours, theirs), only_in(theirs, ours));
    assert!(
        other.0.is_empty() && other.1.is_empty(),
        "{what}: only in the port, only in the reference: {other:#?}"
    );
    for (name, data) in theirs {
        assert!(ours[name] == *data, "{what}: {name} differs");
    }
}

// --- Golden files ----------------------------------------------------------

/// Runs `tests/golden/<script>` with python3 of the reference image.
pub fn run_golden_script(script: &str, args: &[&Path]) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/golden")
        .join(script);
    let output = Command::new("python3")
        .arg(&path)
        .args(args)
        .output()
        .expect("python3 of the reference image");
    assert!(
        output.status.success(),
        "{} failed:\n{}",
        path.display(),
        String::from_utf8_lossy(&output.stderr)
    );
}

pub fn read_manifest(dir: &Path) -> Json {
    serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap()
}

pub fn dtype_of(name: &str) -> DType {
    match name {
        "float16" => DType::F16,
        "float32" => DType::F32,
        "bfloat16" => DType::BF16,
        "int32" => DType::I32,
        "int64" => DType::I64,
        "uint8" => DType::U8,
        "bool" => DType::Bool,
        other => panic!("dtype {other} not used by the golden cases"),
    }
}

/// `c10::ScalarType` codes, as `aten::view.dtype` takes them.
const SCALAR_TYPE_U8: i64 = 0;
const SCALAR_TYPE_BOOL: i64 = 11;

fn view_dtype(t: &Tensor, scalar_type: i64) -> Tensor {
    let op = Operator::find("aten::view", "dtype").unwrap();
    match op
        .call(&[Arg::Tensor(t), Arg::Int(scalar_type)])
        .unwrap()
        .pop()
    {
        Some(Value::Tensor(v)) => v,
        other => panic!("aten::view.dtype returned {other:?}"),
    }
}

fn shape_of(desc: &Json) -> Vec<i64> {
    desc["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_i64().unwrap())
        .collect()
}

/// Tensor on `device` with the contents of the golden file `desc`.
pub fn tensor_from_file(dir: &Path, desc: &Json, device: Device) -> Tensor {
    let bytes = fs::read(dir.join(desc["file"].as_str().unwrap())).unwrap();
    let shape = shape_of(desc);
    match dtype_of(desc["dtype"].as_str().unwrap()) {
        DType::F16 => {
            let v: Vec<f16> = bytes
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes([c[0], c[1]]))
                .collect();
            Tensor::from_slice(&v, &shape, device)
        }
        DType::BF16 => {
            let v: Vec<bf16> = bytes
                .chunks_exact(2)
                .map(|c| bf16::from_le_bytes([c[0], c[1]]))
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
        DType::Bool => {
            assert!(
                bytes.iter().all(|&b| b <= 1),
                "bool golden file holds bytes other than 0 and 1"
            );
            let raw = Tensor::from_slice(&bytes, &shape, device).unwrap();
            Ok(view_dtype(&raw, SCALAR_TYPE_BOOL))
        }
        other => panic!("{other:?}"),
    }
    .unwrap()
}

/// Little-endian bytes of `t` in row-major order.
pub fn tensor_bytes(t: &Tensor) -> Vec<u8> {
    match t.dtype().unwrap() {
        DType::F16 => t
            .to_vec::<f16>()
            .unwrap()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        DType::BF16 => t
            .to_vec::<bf16>()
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
        DType::Bool => view_dtype(t, SCALAR_TYPE_U8).to_vec::<u8>().unwrap(),
        other => panic!("{other:?}"),
    }
}

/// `input` with one zero row below it.
pub fn with_zero_row(input: &Tensor) -> Tensor {
    let mut sizes = input.sizes().unwrap();
    let row = tensor_bytes(input).len() / sizes[0] as usize;
    let mut bytes = tensor_bytes(input);
    bytes.resize(bytes.len() + row, 0);
    sizes[0] += 1;
    let (dtype, device) = (input.dtype().unwrap(), input.device().unwrap());
    Tensor::from_bytes(&bytes, &sizes, dtype, device).unwrap()
}

/// Golden data are only meaningful if the reference computed real values:
/// no NaN and no +Inf. -Inf is allowed: it is the log-sum-exp of an empty
/// split (QSA with NUM_SPLITS > 1 and fewer tiles than splits) and the value
/// of masked logits (FlashInfer `top_k_mask_logits`).
pub fn assert_finite(case: &str, what: &str, t: &Tensor) {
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

pub fn assert_tensor_matches(case: &str, what: &str, dir: &Path, actual: &Tensor, expected: &Json) {
    assert_eq!(
        actual.sizes().unwrap(),
        shape_of(expected),
        "{case}: {what} shape"
    );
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
        "{case}: {what} differs from the reference (first differing byte {first:?})"
    );
}

/// Whether the golden file of an argument changed during the reference call.
pub fn file_changed(dir: &Path, before: &Json, after: &Json) -> bool {
    let read = |d: &Json| fs::read(dir.join(d["file"].as_str().unwrap())).unwrap();
    read(before) != read(after)
}
