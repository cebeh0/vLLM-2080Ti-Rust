// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! `sm75_fork::canonicalize_topk`, the fork's `qsa_det_topk.cu` of v0.3.9: the
//! same machine code as the extension the fork's own recipe builds, the same
//! results, and the order they promise. Runs inside
//! `vllm-2080ti:0.3.5-post8-vllm0.34.0` with GPUs.

mod common;

use std::fs;
use std::path::Path;

use common::{
    assert_same_kernels, kernel_sections, read_manifest, run_golden_script, scratch_dir,
    tensor_bytes, tensor_from_file, Sections,
};
use vllm_sys::library::{self, DEFAULT_SITE_PACKAGES, SM75_FORK_LIBRARY};
use vllm_sys::{Arg, DType, Device, Operator, Tensor};

/// The sections of the one kernel of `qsa_det_topk.cu` in `library`. Its name
/// holds a number that nvcc computes from the whole source file, whose end the
/// port replaces.
fn sections(library: &Path, tag: &str) -> Sections {
    const KERNEL: &str = "canonicalize_topk_kernel";
    kernel_sections(library, tag)
        .into_iter()
        .filter_map(|(name, data)| {
            let (section, mangled) = name.split_once("._ZN")?;
            let kernel = mangled.split_once(KERNEL)?;
            Some((format!("{section}.{KERNEL}{}", kernel.1), data))
        })
        .collect()
}

fn canonicalize(logits: &Tensor, visible: &Tensor, indices: &Tensor, k: i64) {
    Operator::find("sm75_fork::canonicalize_topk", "")
        .unwrap()
        .call(&[
            Arg::Tensor(logits),
            Arg::Tensor(visible),
            Arg::Tensor(indices),
            Arg::Int(k),
        ])
        .unwrap();
}

/// What a row must hold: its `k` best blocks, among equal scores those with the
/// lowest numbers, in ascending order.
fn best(scores: &[f32], k: usize) -> Vec<i32> {
    let mut blocks: Vec<usize> = (0..scores.len()).collect();
    // Not total_cmp: -0 is as good as 0.
    let by_score = |a: usize, b: usize| scores[b].partial_cmp(&scores[a]).unwrap();
    blocks.sort_by(|&a, &b| by_score(a, b).then(a.cmp(&b)));
    blocks.truncate(k);
    blocks.sort_unstable();
    blocks
        .into_iter()
        .map(|b| i32::try_from(b).unwrap())
        .collect()
}

#[test]
fn canonicalize_topk_matches_the_forks_extension_and_the_definition() {
    library::load_sm75_fork().unwrap();
    let dir = scratch_dir("det-topk");
    run_golden_script("det_topk_reference.py", &[&dir]);

    let theirs = sections(&dir.join("build/qsa_det_topk.so"), "det-topk-theirs");
    let ours = sections(Path::new(SM75_FORK_LIBRARY), "det-topk-ours");
    assert_same_kernels("qsa_det_topk.cu", &ours, &theirs, 1);

    let manifest = read_manifest(&dir);
    let cases = manifest["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 15);
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let load = |what: &str| tensor_from_file(&dir, &case[what], Device::Cuda(0));
        let (logits, visible) = (load("logits"), load("visible"));
        let (indices, ordered) = (load("raw"), load("ordered"));
        let k = case["k"].as_i64().unwrap();
        let before = indices.to_vec::<i32>().unwrap();
        canonicalize(&logits, &visible, &indices, k);
        assert!(
            tensor_bytes(&indices) == tensor_bytes(&ordered),
            "{name}: not the fork's result"
        );

        let after = indices.to_vec::<i32>().unwrap();
        let scores = logits.to_vec::<f32>().unwrap();
        let width = scores.len() / visible.to_vec::<i32>().unwrap().len();
        let k = usize::try_from(k).unwrap();
        let spoiled = case["spoiled"].as_bool().unwrap();
        for (row, seen) in visible.to_vec::<i32>().unwrap().into_iter().enumerate() {
            let seen = usize::try_from(seen).unwrap();
            let row_after = &after[row * k..(row + 1) * k];
            if seen <= k {
                assert_eq!(
                    row_after,
                    &before[row * k..(row + 1) * k],
                    "{name}, row {row}"
                );
            } else if spoiled && row == 0 {
                // A block twice leaves K valid entries, so the row is still whole.
                if name == "a_block_missing" {
                    assert!(row_after.iter().all(|&b| b == -1), "{name}, row {row}");
                }
            } else {
                let expected = best(&scores[row * width..row * width + seen], k);
                assert_eq!(row_after, expected, "{name}, row {row}");
            }
        }
    }
    fs::remove_dir_all(&dir).unwrap();
}

/// Most of the scores are 0, as after the indexer's ReLU: `persistent_topk`
/// alone gives another selection nearly every time.
#[test]
fn the_selection_repeats_itself() {
    library::load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    library::load_sm75_fork().unwrap();
    let device = Device::Cuda(0);
    let (rows, width, k) = (64i64, 4096i64, 512i64);
    let scores: Vec<f32> = (0..rows * width)
        .scan(20_270_101u64, |state, _| {
            *state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            Some(((*state >> 40) as f32 / (1u64 << 24) as f32 - 0.95).max(0.0))
        })
        .collect();
    let logits = Tensor::from_slice(&scores, &[rows, width], device).unwrap();
    let visible = Tensor::from_slice(&vec![4096i32; 64], &[rows], device).unwrap();
    let select = Operator::find("_C::persistent_topk", "").unwrap();
    let (mut raw, mut ordered) = (Vec::new(), Vec::new());
    for _ in 0..50 {
        let indices = Tensor::empty(&[rows, k], DType::I32, device).unwrap();
        let workspace = Tensor::empty(&[1024 * 1024], DType::U8, device).unwrap();
        select
            .call(&[
                Arg::Tensor(&logits),
                Arg::Tensor(&visible),
                Arg::Tensor(&indices),
                Arg::Tensor(&workspace),
                Arg::Int(k),
                Arg::Int(width),
            ])
            .unwrap();
        raw.push(indices.to_vec::<i32>().unwrap());
        canonicalize(&logits, &visible, &indices, k);
        ordered.push(indices.to_vec::<i32>().unwrap());
    }
    assert!(
        raw.iter().any(|r| *r != raw[0]),
        "persistent_topk repeated itself 50 times: this test shows nothing"
    );
    assert!(ordered.iter().all(|r| *r == ordered[0]));
}
