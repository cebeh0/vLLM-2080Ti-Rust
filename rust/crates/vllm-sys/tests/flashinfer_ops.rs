// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! FlashInfer 0.7.3 modules built ahead of time (`vllm_sys::flashinfer`)
//! against the modules that FlashInfer JIT-compiled in the reference run.
//! Runs inside `vllm-2080ti:0.3.5-post8-vllm0.34.0` with GPUs and the cache
//! directory of the reference run mounted at `$VLLM_REFERENCE_CACHE`
//! (`rust/scripts/cargo-in-reference.sh` mounts it read-only).

mod common;

use std::fs;
use std::path::PathBuf;

use common::{
    assert_finite, assert_tensor_matches, extract_cubins, file_changed, read_manifest,
    run_golden_script, scratch_dir, tensor_bytes, tensor_from_file,
};
use half::f16;
use serde_json::Value as Json;
use vllm_sys::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use vllm_sys::library::sha256_file;
use vllm_sys::tvm::{TvmArg, TvmValue};
use vllm_sys::{cuda, Device, Stream, Tensor};

/// `cached_ops` directory of the reference run.
fn reference_cached_ops() -> PathBuf {
    let root = std::env::var_os("VLLM_REFERENCE_CACHE").expect(
        "VLLM_REFERENCE_CACHE is not set: mount the cache directory of the reference run \
         (RUSTPORT_REFERENCE_CACHE of rust/scripts/cargo-in-reference.sh)",
    );
    PathBuf::from(root).join(".cache/flashinfer/0.7.3/75/cached_ops")
}

/// SHA-256 of the modules the reference run JIT-compiled and loaded
/// (`/proc/<pid>/maps` of both workers, run r6-baseline-fast-rss).
const REFERENCE_SHA256: [(FlashInferModule, &str); 4] = [
    (
        FlashInferModule::Norm,
        "9346db57c20e5969c78418e9190f356e9931e23c489a92f1dbd155dcf2b9dfa2",
    ),
    (
        FlashInferModule::Sampling,
        "7a81d760f0d77fa8b881df0111fa0cf12f17166a5df347de310ca496c1284de6",
    ),
    (
        FlashInferModule::Topk,
        "fa0be91a695aa97400f97caba3545d9df10fdfb96e65fd5686e32526abbea52b",
    ),
    (
        FlashInferModule::PcieIpcComm,
        "ba7aceaa26f29f3517bb30cf9e4a6c6053919374e5327ccd0cb6099f076ef9e6",
    ),
];

// --- Machine code ----------------------------------------------------------

/// cuobjdump names an extracted cubin `<source>.sm_75.cubin` or, when it has no
/// source name, `<library>.<n>.sm_75.cubin`. Drops the library name of the
/// second form, which differs between the two builds.
fn cubin_key<'a>(file: &'a str, library: &str) -> &'a str {
    file.strip_prefix(library)
        .and_then(|rest| rest.strip_prefix('.'))
        .filter(|rest| rest.starts_with(|c: char| c.is_ascii_digit()))
        .unwrap_or(file)
}

#[test]
fn flashinfer_kernels_are_identical_to_the_reference_jit_build() {
    let cached_ops = reference_cached_ops();
    for (module, sha256) in REFERENCE_SHA256 {
        let name = module.name();
        let reference = module.reference_library(&cached_ops);
        assert_eq!(
            sha256_file(&reference).unwrap(),
            sha256,
            "{name}: reference module"
        );
        let ours = extract_cubins(&module.library(), &scratch_dir(&format!("fi-ours-{name}")));
        let theirs = extract_cubins(&reference, &scratch_dir(&format!("fi-ref-{name}")));
        assert!(
            !theirs.is_empty(),
            "{name}: no cubins in the reference module"
        );
        assert_eq!(ours.len(), theirs.len(), "{name}: cubin count");
        let ours_library = format!("libflashinfer_{name}");
        for ((our_name, our_cubin), (their_name, their_cubin)) in ours.iter().zip(&theirs) {
            assert_eq!(
                cubin_key(our_name, &ours_library),
                cubin_key(their_name, name),
                "{name}: cubin names"
            );
            assert!(
                our_cubin == their_cubin,
                "{name}: {our_name} differs from the reference {their_name}"
            );
        }
    }
}

// --- Loading ---------------------------------------------------------------

/// Functions exported by the reference modules (`nm -D`, `__tvm_ffi_<name>`).
const EXPORTS: [(FlashInferModule, &[&str]); 4] = [
    (
        FlashInferModule::Norm,
        &[
            "fused_add_rmsnorm",
            "fused_add_rmsnorm_fp8_block_quant",
            "fused_add_rmsnorm_quant",
            "fused_dit_layernorm",
            "fused_qk_rmsnorm_rope",
            "gemma_fused_add_rmsnorm",
            "gemma_rmsnorm",
            "layernorm",
            "layernorm_quant",
            "rmsnorm",
            "rmsnorm_quant",
        ],
    ),
    (
        FlashInferModule::Sampling,
        &[
            "chain_speculative_sampling",
            "min_p_sampling_from_probs",
            "sampling_from_logits",
            "sampling_from_probs",
            "softmax",
            "top_k_mask_logits",
            "top_k_renorm_probs",
            "top_k_sampling_from_probs",
            "top_k_top_p_sampling_from_probs",
            "top_p_renorm_probs",
            "top_p_sampling_from_probs",
        ],
    ),
    (
        FlashInferModule::Topk,
        &[
            "can_implement_filtered_topk",
            "cub_topk",
            "cub_topk_page_table_transform",
            "cub_topk_page_table_transform_workspace_size",
            "cub_topk_ragged_transform",
            "cub_topk_ragged_transform_workspace_size",
            "cub_topk_workspace_size",
            "fast_topk_clusters_exact",
            "fast_topk_clusters_exact_page_table_transform",
            "fast_topk_clusters_exact_ragged_transform",
            "radix_topk",
            "radix_topk_page_table_transform",
            "radix_topk_ragged_transform",
        ],
    ),
    (
        FlashInferModule::PcieIpcComm,
        &[
            "pcie_ipc_all_reduce",
            "pcie_ipc_dispose",
            "pcie_ipc_init",
            "pcie_ipc_memop_supported",
            "pcie_ipc_set_ce_slow_hops",
            "pcie_ipc_set_memop_enabled",
            "pcie_ipc_workspace_size",
        ],
    ),
];

#[test]
fn modules_load_without_python_and_export_the_reference_functions() {
    for (module, names) in EXPORTS {
        let loaded = flashinfer::load(module).unwrap();
        for name in names {
            let f = loaded
                .function(name)
                .unwrap_or_else(|e| panic!("{}.{name}: {e}", module.name()));
            assert_eq!(f.name(), *name);
        }
        let err = loaded.function("no_such_function").unwrap_err();
        assert!(
            err.message()
                .contains("module has no function no_such_function"),
            "{err}"
        );
    }
    let maps = fs::read_to_string("/proc/self/maps").unwrap();
    assert!(!maps.contains("libpython"), "libpython mapped");
    assert!(maps.contains("libtvm_ffi.so"), "libtvm_ffi not mapped");
}

// --- Calls -----------------------------------------------------------------

fn gemma_inputs(rows: i64, dim: i64) -> (Tensor, Tensor, Tensor) {
    let device = Device::Cuda(0);
    let x: Vec<f16> = (0..rows * dim)
        .map(|i| f16::from_f32(((i % 97) as f32 - 48.0) / 16.0))
        .collect();
    let w: Vec<f16> = (0..dim)
        .map(|i| f16::from_f32((i % 7) as f32 / 10.0))
        .collect();
    (
        Tensor::from_slice(
            &vec![f16::ZERO; (rows * dim) as usize],
            &[rows, dim],
            device,
        )
        .unwrap(),
        Tensor::from_slice(&x, &[rows, dim], device).unwrap(),
        Tensor::from_slice(&w, &[dim], device).unwrap(),
    )
}

#[test]
fn errors_of_module_functions_are_returned() {
    let norm = flashinfer::load(FlashInferModule::Norm).unwrap();
    let gemma = norm.function("gemma_rmsnorm").unwrap();
    let (out, x, w) = gemma_inputs(4, 128);

    // Argument count and type are checked by the typed TVM-FFI function.
    let err = gemma.call(&[TvmArg::Tensor(&out)]).unwrap_err();
    assert!(err.message().starts_with("gemma_rmsnorm: "), "{err}");
    assert!(
        err.message().contains("Mismatched number of arguments"),
        "{err}"
    );
    let err = gemma
        .call(&[
            TvmArg::Tensor(&out),
            TvmArg::Tensor(&x),
            TvmArg::Tensor(&w),
            TvmArg::Tensor(&w),
            TvmArg::Bool(SM75_ENABLE_PDL),
        ])
        .unwrap_err();
    assert!(
        err.message().contains("Mismatched type on argument #3"),
        "{err}"
    );

    // Checks inside the function (TVM_FFI_ICHECK) as well.
    let err = gemma
        .call(&[
            TvmArg::Tensor(&out),
            TvmArg::Tensor(&x),
            TvmArg::Tensor(&x),
            TvmArg::Float(1e-6),
            TvmArg::Bool(SM75_ENABLE_PDL),
        ])
        .unwrap_err();
    assert!(err.message().contains("gemma_rmsnorm"), "{err}");

    // A failed call leaves the module usable.
    let ok = gemma
        .call(&[
            TvmArg::Tensor(&out),
            TvmArg::Tensor(&x),
            TvmArg::Tensor(&w),
            TvmArg::Float(1e-6),
            TvmArg::Bool(SM75_ENABLE_PDL),
        ])
        .unwrap();
    assert_eq!(ok, TvmValue::None);
}

#[test]
fn calls_run_on_the_current_stream() {
    /// About 0.1 s on a 2080 Ti.
    const BUSY_CYCLES: i64 = 200_000_000;
    let norm = flashinfer::load(FlashInferModule::Norm).unwrap();
    let gemma = norm.function("gemma_rmsnorm").unwrap();
    let (out, x, w) = gemma_inputs(64, 128);
    let args = [
        TvmArg::Tensor(&out),
        TvmArg::Tensor(&x),
        TvmArg::Tensor(&w),
        TvmArg::Float(1e-6),
        TvmArg::Bool(SM75_ENABLE_PDL),
    ];
    // Warm-up of the norm kernel and the sleep kernel: with lazy module
    // loading, a first launch can wait for all work on the device.
    gemma.call(&args).unwrap();
    cuda::sleep(1).unwrap();
    cuda::synchronize(0).unwrap();
    let result = tensor_bytes(&out);
    assert!(result.iter().any(|&b| b != 0), "warm-up call wrote nothing");
    let zeros =
        Tensor::from_slice(&vec![f16::ZERO; 64 * 128], &[64, 128], Device::Cuda(0)).unwrap();
    let (out, ..) = gemma_inputs(64, 128);
    let args = [
        TvmArg::Tensor(&out),
        TvmArg::Tensor(&x),
        TvmArg::Tensor(&w),
        TvmArg::Float(1e-6),
        TvmArg::Bool(SM75_ENABLE_PDL),
    ];

    let side = Stream::from_pool(0, 0).unwrap();
    {
        let _guard = side.guard().unwrap();
        cuda::sleep(BUSY_CYCLES).unwrap();
        gemma.call(&args).unwrap();
    }
    // Read on the default stream: the call is queued behind the sleep on the
    // side stream and has not written yet.
    assert_eq!(tensor_bytes(&out), tensor_bytes(&zeros));
    side.synchronize().unwrap();
    assert_eq!(tensor_bytes(&out), result);
}

// --- Bitwise parity with the reference modules -----------------------------

fn scalar(spec: &Json) -> TvmValue {
    if spec.get("none").is_some() {
        TvmValue::None
    } else if let Some(v) = spec.get("bool") {
        TvmValue::Bool(v.as_bool().unwrap())
    } else if let Some(v) = spec.get("int") {
        TvmValue::Int(v.as_i64().unwrap())
    } else {
        TvmValue::Float(spec["float"].as_f64().unwrap())
    }
}

#[test]
fn flashinfer_ops_match_the_reference_modules_bitwise() {
    let dir = scratch_dir("fi-golden");
    run_golden_script("flashinfer_reference.py", &[&reference_cached_ops(), &dir]);
    let manifest = read_manifest(&dir);
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 13);

    // The attention modules of Muse Glimmer have their own test, muse_ops.rs.
    let modules: Vec<_> = REFERENCE_SHA256
        .iter()
        .map(|&(m, _)| (m.name(), flashinfer::load(m).unwrap()))
        .collect();
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let module = &modules
            .iter()
            .find(|(n, _)| *n == case["module"].as_str().unwrap())
            .unwrap()
            .1;
        let function = module.function(case["function"].as_str().unwrap()).unwrap();
        let specs = case["args"].as_array().unwrap();
        let tensors: Vec<Option<Tensor>> = specs
            .iter()
            .map(|a| {
                a.get("tensor")
                    .map(|t| tensor_from_file(&dir, t, Device::Cuda(0)))
            })
            .collect();
        let args: Vec<TvmArg<'_>> = specs
            .iter()
            .zip(&tensors)
            .map(|(spec, tensor)| match tensor {
                Some(t) => TvmArg::Tensor(t),
                None => match scalar(spec) {
                    TvmValue::None => TvmArg::None,
                    TvmValue::Bool(v) => TvmArg::Bool(v),
                    TvmValue::Int(v) => TvmArg::Int(v),
                    TvmValue::Float(v) => TvmArg::Float(v),
                },
            })
            .collect();
        let returned = function
            .call(&args)
            .unwrap_or_else(|e| panic!("{name}: {e}"));
        cuda::synchronize(0).unwrap();

        let expected = scalar(&case["returns"]);
        assert_eq!(returned, expected, "{name}: return value");
        // The reference call must have had an effect: a return value or a
        // tensor argument that changed.
        let mut effect = expected != TvmValue::None;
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
                effect |= file_changed(&dir, &spec["tensor"], after);
            }
        }
        assert!(effect, "{name}: the reference call changed nothing");
    }
    fs::remove_dir_all(&dir).unwrap();
}
