// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The QSA prefill ways of mode `fast` (Phase 6, building block 12) against the
//! reference's functions on synthetic data in the shapes of a TP2 rank
//! (`kernels-aot/golden/fast_prefill.py`, golden run `p11-fast-prefill`), bit
//! for bit, with the kernels the routes ship:
//!
//! - the short prefill of one request ([`short_prefill`]) and the fork's
//!   CUDA attention kernel with 1 to 64 splits, for both KV formats;
//! - the indexer's scores from cuBLAS ([`prefill_logits_cublas`]), whole and
//!   in the shares and chunks of a rank, with the columns it leaves alone;
//! - the table of the cache's byte values.

mod common;

use std::cell::Cell;
use std::collections::BTreeSet;
use std::path::Path;
use std::rc::Rc;

use common::{compare_golden, golden_shape, golden_tensor, seen_of};
use serde_json::Value as Json;
use vllm_model::qsa::{
    prefill_logits_cublas, sparse_paged_attention_gated, IndexerKeys, KvCacheDtype, PrefillTiles,
    SparseAttention,
};
use vllm_model::qsa_prefill::{
    byte_values, is_short_prefill, short_prefill, FastPrefill, PAGED_WMMA,
};
use vllm_model::{ops, Runtime};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const RUN: &str = "p11-fast-prefill";

fn int(v: &Json) -> i64 {
    v.as_i64().unwrap()
}

fn i32s(v: &Json) -> Vec<i32> {
    (v.as_array().unwrap().iter())
        .map(|x| i32::try_from(int(x)).unwrap())
        .collect()
}

/// A runtime over the kernels of a route with this KV format.
fn runtime(kv_dtype: KvCacheDtype) -> Runtime {
    let triton = match kv_dtype {
        KvCacheDtype::Fp8 => common::triton_aot_dir(),
        KvCacheDtype::Nvfp4 => common::kernels("nvfp4kv1x").join("triton"),
    };
    Runtime::new(0, &triton).unwrap()
}

/// One attention case: what differs from the reference.
fn check_attention(
    rt: &Runtime,
    fast: &FastPrefill,
    kv_dtype: KvCacheDtype,
    manifest: &Json,
    case: &Json,
    dir: &Path,
) -> Vec<String> {
    let name = case["name"].as_str().unwrap();
    let device = Device::Cuda(0);
    let get = |key: &str| golden_tensor(dir, &case["tensors"][key], device);
    let mut pages = get("pages");
    let short = case["short"].as_bool().unwrap();
    if short {
        // A block of NaNs behind the others. An invalid page of the table is
        // clamped to it, and nothing of it may reach the output.
        let mut sizes = pages.sizes().unwrap();
        sizes[0] = 1;
        let nans = ops::full(&sizes, 255.0, DType::U8, device).unwrap();
        pages = ops::cat(&[&pages, &nans], 0).unwrap();
    }
    let half = pages.sizes().unwrap()[3] / 2;
    let (k_cache, v_cache) = (
        ops::narrow(&pages, 3, 0, half).unwrap(),
        ops::narrow(&pages, 3, half, half).unwrap(),
    );
    let (q, selected, table, token_to_req) = (
        get("query"),
        get("logical_indices"),
        get("block_table"),
        get("token_to_req"),
    );
    let a = SparseAttention {
        q: &q,
        k_cache: &k_cache,
        v_cache: &v_cache,
        kv_dtype,
        logical_indices: &selected,
        block_table: &table,
        token_to_req: &token_to_req,
        use_prefill_config: true,
        k_scale: manifest["k_scale"].as_f64().unwrap(),
        v_scale: manifest["v_scale"].as_f64().unwrap(),
        fast: Some(fast),
    };
    let launches = Rc::new(Cell::new(0));
    let seen = Rc::clone(&launches);
    rt.set_observer(Some(Box::new(move |module, _| {
        if module == PAGED_WMMA {
            seen.set(seen.get() + 1);
        }
        Ok(())
    })));
    let output = ops::zeros(&q.sizes().unwrap(), DType::F16, device).unwrap();
    let gate = get("output_gate");
    let context = int(&case["context_length"]);
    let mut problems = Vec::new();
    if short {
        if !is_short_prefill(&a, context).unwrap() {
            problems.push(format!("{name}: not taken for a short prefill"));
        }
        short_prefill(rt, &a, context, &output, &gate).unwrap();
    } else {
        sparse_paged_attention_gated(rt, &a, &output, &gate).unwrap();
    }
    rt.set_observer(None);
    if launches.get() != usize::from(!short) {
        problems.push(format!(
            "{name}: the CUDA kernel ran {} times",
            launches.get()
        ));
    }
    problems.extend(compare_golden(
        &format!("{name}: output"),
        &seen_of(&output),
        dir,
        &case["tensors"]["output"],
    ));
    problems
}

/// The cases of one KV format.
fn attention_matches(kv_dtype: KvCacheDtype) {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::golden_run_dir(RUN);
    let manifest = common::golden_manifest(&dir);
    cuda::set_device(0).unwrap();
    let rt = runtime(kv_dtype);
    let fast = FastPrefill::new(kv_dtype, Device::Cuda(0)).unwrap();
    let kind = match kv_dtype {
        KvCacheDtype::Fp8 => "fp8",
        KvCacheDtype::Nvfp4 => "nvfp4",
    };
    let table = byte_values(kv_dtype, Device::Cuda(0)).unwrap();
    let mut problems: Vec<String> = compare_golden(
        "byte values",
        &seen_of(&table),
        &dir,
        &manifest["luts"][kind],
    )
    .into_iter()
    .collect();
    let (mut short, mut splits) = (0, BTreeSet::new());
    for case in manifest["cases"].as_array().unwrap() {
        if case["nvfp4"].as_bool().unwrap() != (kv_dtype == KvCacheDtype::Nvfp4) {
            continue;
        }
        match case["num_splits"].as_i64() {
            None => short += 1,
            Some(n) => {
                splits.insert(n);
            }
        }
        problems.extend(check_attention(&rt, &fast, kv_dtype, &manifest, case, &dir));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    assert!(short >= 3, "{short} short prefills");
    assert!(
        splits.contains(&1) && splits.contains(&64),
        "splits {splits:?}"
    );
}

#[test]
fn fp8_prefill_attention_matches_the_reference_bitwise() {
    attention_matches(KvCacheDtype::Fp8);
}

#[test]
fn nvfp4_prefill_attention_matches_the_reference_bitwise() {
    attention_matches(KvCacheDtype::Nvfp4);
}

#[test]
fn cublas_index_scores_match_the_reference_bitwise() {
    load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = common::golden_run_dir(RUN);
    let index = &common::golden_manifest(&dir)["index"];
    cuda::set_device(0).unwrap();
    let device = Device::Cuda(0);
    let rt = runtime(KvCacheDtype::Fp8);
    let get = |key: &str| golden_tensor(&dir, &index["tensors"][key], device);
    let (q, k_cache, page_table) = (get("q"), get("k_cache"), get("page_table"));
    let (query_starts, visible) = (i32s(&index["query_starts"]), i32s(&index["visible"]));
    let on_device = Tensor::from_slice(&visible, &[visible.len() as i64], device).unwrap();
    let keys = IndexerKeys {
        q: &q,
        k_cache: &k_cache,
        page_table: &page_table,
        visible_blocks: &on_device,
    };
    let tiles = PrefillTiles {
        query_starts: &query_starts,
        visible: &visible,
    };
    let fill = index["fill"].as_f64().unwrap() as f32;
    let mut problems = Vec::new();
    let calls = index["calls"].as_array().unwrap();
    assert!(calls.len() >= 4, "{} calls", calls.len());
    for call in calls {
        let shape = golden_shape(&call["logits"]);
        let numel = (shape[0] * shape[1]) as usize;
        let logits = Tensor::from_slice(&vec![fill; numel], &shape, device).unwrap();
        let start = int(&call["start"]);
        prefill_logits_cublas(&rt, &keys, &tiles, start, &logits).unwrap();
        problems.extend(compare_golden(
            &format!("scores of rows {start}..{}", int(&call["end"])),
            &seen_of(&logits),
            &dir,
            &call["logits"],
        ));
    }
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
