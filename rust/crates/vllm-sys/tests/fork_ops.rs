// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The fork's SM75 extensions: the self-built `libvllm_sm75_fork.so` (GDN,
//! QSA paged) and `libvllm_sm75_flashqla.so` (legacy FlashQLA GDN) against the
//! pybind11 modules of the reference image, and the Python-free fork libraries
//! loaded from the image. Runs inside
//! `vllm-2080ti:0.3.10-vllm0.34.0` with GPUs.

mod common;

use std::fs;
use std::path::Path;

use common::{
    assert_finite, assert_tensor_matches, extract_cubins, file_changed, humming_kernel_names,
    normalize_module_ids, read_manifest, run_golden_script, scratch_dir, tensor_from_file,
};
use vllm_sys::library::{
    self, DEFAULT_SITE_PACKAGES, FORK_IMAGE_LIBRARIES, FORK_PYBIND_LIBRARIES,
    SM75_FLASHQLA_LIBRARY, SM75_FORK_LIBRARY,
};
use vllm_sys::{Arg, Device, Operator, Tensor, Value};

// --- Machine code ----------------------------------------------------------

/// The libraries this crate builds from the fork's pybind11 extensions.
const OUR_FORK_LIBRARIES: [&str; 2] = [SM75_FORK_LIBRARY, SM75_FLASHQLA_LIBRARY];

#[test]
fn fork_kernels_are_identical_to_the_image() {
    let site = Path::new(DEFAULT_SITE_PACKAGES);
    let ours: Vec<(String, Vec<u8>)> = OUR_FORK_LIBRARIES
        .iter()
        .enumerate()
        .flat_map(|(n, lib)| {
            extract_cubins(Path::new(lib), &scratch_dir(&format!("cubins-ours-{n}")))
        })
        .collect();
    // det_topk.rs compares the one of qsa_det_topk.cu: its kernel's name holds
    // a number that depends on the whole source file.
    assert_eq!(
        ours.len(),
        FORK_PYBIND_LIBRARIES.len() + 1,
        "one cubin per extension"
    );
    let mut ours: Vec<Vec<u8>> = ours
        .into_iter()
        .map(|(_, mut c)| {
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
        let mut image = image.into_iter().next().unwrap().1;
        assert_eq!(normalize_module_ids(&mut image).len(), 1);
        let position = ours.iter().position(|c| *c == image).unwrap_or_else(|| {
            panic!(
                "no cubin of {OUR_FORK_LIBRARIES:?} equals the cubin of {} (module ids normalized)",
                lib.relative_path
            )
        });
        ours.remove(position);
    }
    assert_eq!(ours.len(), 1);
}

#[test]
fn kernel_names_match_humming_for_fork_cubins() {
    for (n, lib) in OUR_FORK_LIBRARIES.iter().enumerate() {
        let dir = scratch_dir(&format!("cubins-names-{n}"));
        let cubins = extract_cubins(Path::new(lib), &dir);
        assert!(!cubins.is_empty(), "{lib}");
        for (file, bytes) in &cubins {
            let names = vllm_sys::cubin::kernel_names(bytes).unwrap();
            assert!(!names.is_empty(), "{file}: no kernels");
            assert_eq!(names, humming_kernel_names(&dir.join(file)), "{file}");
        }
    }
}

// --- Registration ----------------------------------------------------------

const SM75_FORK_SCHEMAS: &[(&str, &str)] = &[
    ("sm75_fork::gdn_forward", "sm75_fork::gdn_forward(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale) -> Tensor[]"),
    ("sm75_fork::gdn_forward_varlen", "sm75_fork::gdn_forward_varlen(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale, Tensor cu_seqlens) -> Tensor[]"),
    ("sm75_fork::gdn_forward_varlen_checkpoints", "sm75_fork::gdn_forward_varlen_checkpoints(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!) initial_state, float scale, Tensor cu_seqlens, Tensor(b!) checkpoints, Tensor checkpoint_starts, int checkpoint_interval) -> Tensor[]"),
    ("sm75_fork::qsa_attn_wmma_launch", "sm75_fork::qsa_attn_wmma_launch(Tensor q, Tensor k_cache, Tensor v_cache, Tensor indices, Tensor block_table, Tensor token_to_req, Tensor(a!) partial_output, Tensor(b!) partial_lse, Tensor(c!) output, Tensor output_gate, float softmax_scale, float output_scale, int num_splits, bool return_lse, Tensor lut) -> ()"),
    ("sm75_fork::canonicalize_topk", "sm75_fork::canonicalize_topk(Tensor logits, Tensor visible, Tensor(a!) indices, int block_topk) -> ()"),
];

const SM75_FLASHQLA_SCHEMAS: &[(&str, &str)] = &[
    ("sm75_flashqla::gdn_forward", "sm75_flashqla::gdn_forward(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale) -> Tensor[]"),
    ("sm75_flashqla::gdn_forward_varlen", "sm75_flashqla::gdn_forward_varlen(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, Tensor(a!)? initial_state, float scale, Tensor cu_seqlens) -> Tensor[]"),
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
fn sm75_flashqla_operators_are_registered() {
    library::load_sm75_flashqla().unwrap();
    assert_schemas(SM75_FLASHQLA_SCHEMAS);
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

#[test]
fn fork_ops_match_the_image_pybind_modules_bitwise() {
    library::load_sm75_fork().unwrap();
    library::load_sm75_flashqla().unwrap();
    let dir = scratch_dir("golden");
    run_golden_script("fork_ops_reference.py", &[&dir]);
    let manifest = read_manifest(&dir);
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 11);

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let specs = case["args"].as_array().unwrap();
        let tensors: Vec<Option<Tensor>> = specs
            .iter()
            .map(|a| {
                a.get("tensor")
                    .map(|t| tensor_from_file(&dir, t, Device::Cuda(0)))
            })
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
        let op = Operator::find(case["op"].as_str().unwrap(), "").unwrap();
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
                effect |= file_changed(&dir, &spec["tensor"], after);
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
