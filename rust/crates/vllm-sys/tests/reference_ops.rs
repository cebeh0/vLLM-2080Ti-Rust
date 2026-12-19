// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Kernel libraries of the reference image, loaded without Python.
//! Runs inside `vllm-2080ti:0.3.5-post8-vllm0.34.0` with GPUs.

use std::path::Path;

use half::f16;
use vllm_sys::library::{self, DEFAULT_SITE_PACKAGES, REFERENCE_LIBRARIES};
use vllm_sys::{Arg, DType, Device, Operator, Tensor};

fn load_reference() {
    let paths = library::load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    assert_eq!(paths.len(), REFERENCE_LIBRARIES.len());
}

/// Schemas as `str(torch.ops.<ns>.<op>.<overload>._schema)` prints them in the
/// reference image after importing `vllm._C_stable_libtorch`,
/// `vllm._moe_C_stable_libtorch` and calling `init_humming_launcher()`.
const EXPECTED_SCHEMAS: &[(&str, &str, &str)] = &[
    ("_C::rms_norm", "", "_C::rms_norm(Tensor($0! -> ) result, Tensor input, Tensor? weight, float epsilon) -> ()"),
    ("_C::fused_add_rms_norm", "", "_C::fused_add_rms_norm(Tensor($0! -> ) input, Tensor($1! -> ) residual, Tensor? weight, float epsilon) -> ()"),
    ("_C::silu_and_mul", "", "_C::silu_and_mul(Tensor($0! -> ) result, Tensor input) -> ()"),
    ("_C::persistent_topk", "", "_C::persistent_topk(Tensor logits, Tensor lengths, Tensor($0! -> ) output, Tensor workspace, int k, int max_seq_len) -> ()"),
    ("_C::vocab_parallel_embedding", "", "_C::vocab_parallel_embedding(Tensor($0! -> ) out, Tensor input_ids, Tensor weight, int org_vocab_start_index, int org_vocab_end_index, int num_org_vocab_padding, int added_vocab_start_index, int added_vocab_end_index) -> ()"),
    ("_C::rotary_embedding", "", "_C::rotary_embedding(Tensor positions, Tensor($0! -> ) query, Tensor($1! -> )? key, int head_size, Tensor cos_sin_cache, bool is_neox, int rope_dim_offset=0, bool inverse=False) -> ()"),
    ("_C_cache_ops::reshape_and_cache_flash", "", "_C_cache_ops::reshape_and_cache_flash(Tensor key, Tensor value, Tensor($0! -> ) key_cache, Tensor($1! -> ) value_cache, Tensor slot_mapping, str kv_cache_dtype, Tensor k_scale, Tensor v_scale) -> ()"),
    ("_C_custom_ar::all_reduce", "", "_C_custom_ar::all_reduce(int fa, Tensor inp, Tensor($0! -> ) out, int reg_buffer, int reg_buffer_sz_bytes) -> ()"),
    ("_C_custom_ar::custom_all_gather", "", "_C_custom_ar::custom_all_gather(int fa, Tensor inp, Tensor($0! -> ) out, int reg_buffer, int reg_buffer_sz_bytes) -> ()"),
    ("_C_custom_ar::custom_reduce_scatter", "", "_C_custom_ar::custom_reduce_scatter(int fa, Tensor inp, Tensor($0! -> ) out, int reg_buffer, int reg_buffer_sz_bytes) -> ()"),
    ("_C_custom_ar::init_custom_ar", "", "_C_custom_ar::init_custom_ar(int[] ipc_tensors, Tensor rank_data, int rank, bool fully_connected) -> int"),
    ("_moe_C::topk_softmax", "", "_moe_C::topk_softmax(Tensor($0! -> ) topk_weights, Tensor($1! -> ) topk_indices, Tensor($2! -> ) token_expert_indices, Tensor gating_output, bool renormalize, Tensor? bias, Tensor? is_padding) -> ()"),
    ("_moe_C::moe_align_block_size", "", "_moe_C::moe_align_block_size(Tensor topk_ids, int num_experts, int block_size, Tensor($0! -> ) sorted_token_ids, Tensor($1! -> ) experts_ids, Tensor($2! -> ) num_tokens_post_pad, Tensor? maybe_expert_map, Tensor(a!)? scatter_idx=None) -> ()"),
    ("humming::register_kernel", "", "humming::register_kernel(str cubin_path) -> (int, str)"),
    ("humming::register_process_input_kernel", "", "humming::register_process_input_kernel(str cubin_path) -> (int, str)"),
    ("humming::get_kernel_smem_size", "", "humming::get_kernel_smem_size(int kernel_id) -> int"),
    ("humming::launch_kernel", "", "humming::launch_kernel(Tensor configs, Tensor a, Tensor b, Tensor bs, Tensor? bs2, Tensor? as_, Tensor? as2, Tensor? bzp, Tensor? bias, Tensor? c, Tensor? sorted_ids, Tensor? expert_ids, Tensor? num_tokens_padded, Tensor? expert_layout, Tensor? locks, SymInt top_k, SymInt valid_shape_m, bool should_check_tensor=True) -> Tensor"),
    ("humming::launch_kernel", "out", "humming::launch_kernel.out(Tensor configs, Tensor a, Tensor b, Tensor bs, Tensor? bs2, Tensor? as_, Tensor? as2, Tensor? bzp, Tensor? bias, Tensor(a!) c, Tensor? sorted_ids, Tensor? expert_ids, Tensor? num_tokens_padded, Tensor? expert_layout, Tensor(b!) locks, SymInt top_k, SymInt valid_shape_m, bool should_check_tensor=True) -> ()"),
    ("humming::launch_process_input", "", "humming::launch_process_input(Tensor configs, Tensor inputs, Tensor(a!) outputs, Tensor(b!)? group_scales, Tensor(c!)? token_scales, Tensor? expert_tokens, Tensor? scatter_idx, Tensor? num_valid_tokens) -> ()"),
    ("humming::launch_process_input", "inplace", "humming::launch_process_input.inplace(Tensor configs, Tensor(a!) inputs, Tensor? expert_tokens, Tensor? scatter_idx, Tensor? num_valid_tokens) -> ()"),
];

#[test]
fn reference_operator_schemas_match_python() {
    load_reference();
    for &(name, overload, expected) in EXPECTED_SCHEMAS {
        let op = Operator::find(name, overload)
            .unwrap_or_else(|e| panic!("{name}.{overload} not found: {e}"));
        assert_eq!(op.schema().unwrap(), expected);
    }
}

#[test]
fn reference_libraries_load_without_python() {
    load_reference();
    let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
    let python: Vec<&str> = maps
        .lines()
        .filter(|l| l.contains("libpython") || l.contains("libtorch_python"))
        .collect();
    assert!(python.is_empty(), "Python libraries mapped: {python:?}");
    for lib in &REFERENCE_LIBRARIES {
        assert!(
            maps.contains(lib.relative_path),
            "{} is not mapped",
            lib.relative_path
        );
    }
}

#[test]
fn hash_mismatch_refuses_to_load() {
    let lib = &REFERENCE_LIBRARIES[0];
    let path = Path::new(DEFAULT_SITE_PACKAGES).join(lib.relative_path);
    let wrong = "0".repeat(64);
    let err = library::load_verified(&path, &wrong).unwrap_err();
    assert!(err.message().contains("SHA-256"), "{err}");
    assert_eq!(library::sha256_file(&path).unwrap(), lib.sha256);
}

/// Deterministic values in [-1, 1) (xorshift64*).
fn pseudo_random(seed: u64, n: usize) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            let bits = state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 40;
            (bits as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

#[test]
fn rms_norm_matches_host_reference() {
    load_reference();
    const TOKENS: usize = 7;
    const HIDDEN: usize = 2048;
    const EPS: f64 = 1e-6;
    let x: Vec<f16> = pseudo_random(1, TOKENS * HIDDEN)
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let w: Vec<f16> = pseudo_random(2, HIDDEN)
        .into_iter()
        .map(|v| f16::from_f32(1.0 + 0.25 * v))
        .collect();

    let device = Device::Cuda(0);
    let gx = Tensor::from_slice(&x, &[TOKENS as i64, HIDDEN as i64], device).unwrap();
    let gw = Tensor::from_slice(&w, &[HIDDEN as i64], device).unwrap();
    let out = Tensor::empty(&[TOKENS as i64, HIDDEN as i64], DType::F16, device).unwrap();
    let rms_norm = Operator::find("_C::rms_norm", "").unwrap();
    let returns = rms_norm
        .call(&[
            Arg::Tensor(&out),
            Arg::Tensor(&gx),
            Arg::Tensor(&gw),
            Arg::Double(EPS),
        ])
        .unwrap();
    assert!(returns.is_empty());
    let got = out.to_vec::<f16>().unwrap();

    // Reference in f64 with the kernel's rounding steps: normalize in float,
    // round to the activation dtype, multiply by the weight, round again.
    let (atol, rtol) = (1e-2, 1e-2);
    let mut max_abs = 0.0f64;
    let rows = x.chunks_exact(HIDDEN).zip(got.chunks_exact(HIDDEN));
    for (t, (row, got_row)) in rows.enumerate() {
        let mean_sq = row.iter().map(|v| v.to_f64().powi(2)).sum::<f64>() / HIDDEN as f64;
        let scale = 1.0 / (mean_sq + EPS).sqrt();
        for (h, ((xv, wv), gv)) in row.iter().zip(&w).zip(got_row).enumerate() {
            let normed = f16::from_f64(xv.to_f64() * scale).to_f64();
            let expected = f16::from_f64(normed * wv.to_f64()).to_f64();
            let actual = gv.to_f64();
            let diff = (actual - expected).abs();
            max_abs = max_abs.max(diff);
            assert!(
                diff <= atol + rtol * expected.abs(),
                "token {t}, channel {h}: expected {expected}, got {actual}"
            );
        }
    }
    println!("rms_norm max abs diff vs host reference: {max_abs:e}");
}
