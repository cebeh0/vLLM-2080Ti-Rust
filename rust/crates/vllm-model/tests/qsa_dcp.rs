// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The QSA attention with DCP2 in mode `safe` (Phase 4, Baustein 4) against
//! the reference's `_forward_qsa_dcp` on synthetic TP4/DCP2 data
//! (`kernels-aot/golden/qsa_dcp.py`, golden run `qsa-dcp`; its Triton
//! variants built by `kernels-aot/golden/triton.sh`).
//!
//! Four rank processes run on two GPUs, rank `r` on GPU `r % 2`, so the DCP
//! groups {0, 1} and {2, 3} of TP4/DCP2 each span both GPUs. Each group gets
//! the golden pair's inputs (DCP rank `r % 2`) and must give, bit for bit:
//!
//! - the KV pages after `reshape_and_cache_flash` with the DCP slot mapping;
//!   the golden pages also show that the reference skips slot -1 (every row
//!   no slot of the rank addresses stays zero);
//! - the local indices, the attention's fp32 output and log2 LSE, the
//!   gathered LSE, the corrected output and LSE, the merged output after the
//!   reduce-scatter and the gated fp16 output.

mod common;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use serde_json::Value as Json;
use vllm_model::qsa::{forward_qsa_dcp, reshape_and_cache_flash, KvCacheDtype, SparseAttention};
use vllm_model::{ops, Runtime};
use vllm_sys::dist::{dcp_group_ranks, run_ranks, test_args, GroupCommunicator, ProcessGroup};
use vllm_sys::library::{load_reference_libraries, DEFAULT_SITE_PACKAGES};
use vllm_sys::{cuda, DType, Device, Tensor};

const WORLD: usize = 4;
const DCP: usize = 2;
const DEVICES: [i32; WORLD] = [0, 1, 0, 1];
const RUN: &str = "qsa-dcp";
/// `cp_kv_cache_interleave_size`, the default.
const INTERLEAVE: i64 = 1;

/// One observed intermediate: sizes, dtype and bytes.
type Seen = (Vec<i64>, DType, Vec<u8>);

fn dtype_of(name: &str) -> DType {
    match name {
        "float16" => DType::F16,
        "float32" => DType::F32,
        "int32" => DType::I32,
        "int64" => DType::I64,
        "uint8" => DType::U8,
        other => panic!("dtype {other}"),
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

fn load(dir: &Path, desc: &Json, device: Device) -> Tensor {
    let bytes = fs::read(dir.join(desc["file"].as_str().unwrap())).unwrap();
    Tensor::from_bytes(
        &bytes,
        &shape_of(desc),
        dtype_of(desc["dtype"].as_str().unwrap()),
        device,
    )
    .unwrap()
}

fn seen_of(t: &Tensor) -> Seen {
    let t = ops::contiguous(t).unwrap();
    (
        t.sizes().unwrap(),
        t.dtype().unwrap(),
        t.to_bytes().unwrap(),
    )
}

/// `None` when `actual` is the golden tensor `desc` bit for bit, else what
/// differs.
fn compare(what: &str, actual: &Seen, dir: &Path, desc: &Json) -> Option<String> {
    let (sizes, dtype, bytes) = actual;
    let (want_sizes, want_dtype) = (shape_of(desc), dtype_of(desc["dtype"].as_str().unwrap()));
    if *sizes != want_sizes || *dtype != want_dtype {
        return Some(format!(
            "{what}: {sizes:?} {dtype:?}, reference {want_sizes:?} {want_dtype:?}"
        ));
    }
    let want = fs::read(dir.join(desc["file"].as_str().unwrap())).unwrap();
    if *bytes == want {
        return None;
    }
    let width = dtype.size_in_bytes();
    let differing = bytes
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .filter(|(a, b)| a != b)
        .count();
    let first = bytes
        .chunks_exact(width)
        .zip(want.chunks_exact(width))
        .position(|(a, b)| a != b);
    Some(format!(
        "{what}: {differing} of {} elements differ, first at element {first:?}",
        bytes.len() / width
    ))
}

/// The golden pages leave every row no slot of the rank names at zero: the
/// reference skips slot -1.
fn untouched_rows_are_zero(dir: &Path, case: &Json, rank: usize, row: usize) -> Option<String> {
    let t = &case["tensors"][rank];
    let slots: BTreeSet<i64> = fs::read(dir.join(t["slot_mapping"]["file"].as_str().unwrap()))
        .unwrap()
        .chunks_exact(8)
        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
        .filter(|&s| s >= 0)
        .collect();
    let pages = fs::read(dir.join(t["pages"]["file"].as_str().unwrap())).unwrap();
    let written = pages
        .chunks_exact(row)
        .enumerate()
        .filter(|(i, r)| !slots.contains(&(*i as i64)) && r.iter().any(|&b| b != 0))
        .count();
    let name = case["name"].as_str().unwrap();
    (written > 0).then(|| {
        format!("{name}: {written} rows without a slot of rank {rank} are written in the reference")
    })
}

fn run_rank(group: &ProcessGroup, manifest: &Json, dir: &Path) -> Vec<String> {
    let rank = group.rank();
    let dcp_rank = rank % DCP;
    let device_index = DEVICES[rank];
    let device = Device::Cuda(device_index);
    cuda::set_device(device_index).unwrap();
    let rt = Runtime::new(device_index, &common::qsa_dcp_aot_dir().join("triton")).unwrap();
    let dcp = GroupCommunicator::new(
        group,
        &DEVICES,
        &dcp_group_ranks(WORLD, DCP).unwrap(),
        "dcp",
    )
    .unwrap();
    assert_eq!(dcp.rank(), dcp_rank);

    let seen: Rc<RefCell<BTreeMap<String, Vec<Seen>>>> = Rc::default();
    let sink = Rc::clone(&seen);
    rt.set_observer(Some(Box::new(move |name, outputs| {
        sink.borrow_mut().insert(
            name.to_owned(),
            outputs.iter().map(|t| seen_of(t)).collect(),
        );
        Ok(())
    })));

    let page_size = manifest["page_size"].as_i64().unwrap();
    let head_dim = manifest["head_dim"].as_i64().unwrap();
    let row = 2 * head_dim;
    let k_scale = manifest["k_scale"].as_f64().unwrap();
    let v_scale = manifest["v_scale"].as_f64().unwrap();
    // layer._k_scale / _v_scale: fp32 scalars holding the same values.
    let k_scale_t = Tensor::from_slice(&[k_scale as f32], &[], device).unwrap();
    let v_scale_t = Tensor::from_slice(&[v_scale as f32], &[], device).unwrap();

    let mut problems = Vec::new();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let t = &case["tensors"][dcp_rank];
        let get = |key: &str| load(dir, &t[key], device);
        let num_blocks = case["num_blocks"].as_i64().unwrap();

        // The pages of one layer in BLNHC with one head: [blocks, H, N, C]
        // with token and head stride one row, then K and V halves.
        let pages = ops::empty(&[num_blocks, page_size * row], DType::U8, device).unwrap();
        ops::zero_(&pages).unwrap();
        let half = |offset: i64| {
            ops::as_strided(
                &pages,
                &[num_blocks, page_size, 1, head_dim],
                &[page_size * row, row, row, 1],
                offset,
            )
            .unwrap()
        };
        let (key_cache, value_cache) = (half(0), half(head_dim));
        reshape_and_cache_flash(
            &get("key"),
            &get("value"),
            &key_cache,
            &value_cache,
            &get("slot_mapping"),
            &k_scale_t,
            &v_scale_t,
        )
        .unwrap();
        problems.extend(compare(
            &format!("{name}: pages"),
            &seen_of(&pages),
            dir,
            &t["pages"],
        ));
        problems.extend(untouched_rows_are_zero(dir, case, dcp_rank, row as usize));

        let query = get("query");
        let output = ops::empty(&query.sizes().unwrap(), DType::F16, device).unwrap();
        ops::zero_(&output).unwrap();
        let (logical_indices, block_table, token_to_req) = (
            get("logical_indices"),
            get("block_table"),
            get("token_to_req"),
        );
        seen.borrow_mut().clear();
        forward_qsa_dcp(
            &rt,
            &dcp,
            INTERLEAVE,
            &SparseAttention {
                q: &query,
                k_cache: &key_cache,
                v_cache: &value_cache,
                kv_dtype: KvCacheDtype::Fp8,
                logical_indices: &logical_indices,
                block_table: &block_table,
                token_to_req: &token_to_req,
                use_prefill_config: case["use_prefill_config"].as_bool().unwrap(),
                k_scale,
                v_scale,
            },
            &output,
            &get("output_gate"),
        )
        .unwrap();
        cuda::synchronize(device_index).unwrap();

        let seen = seen.borrow();
        let observed = |module: &str, index: usize| -> &Seen {
            seen.get(module)
                .and_then(|o| o.get(index))
                .unwrap_or_else(|| panic!("{name}: nothing observed for {module}"))
        };
        for (what, module, index) in [
            ("local_indices", "dcp.local_indices", 0),
            ("attn_out", "dcp.attention", 0),
            ("attn_lse", "dcp.attention", 1),
            ("lses", "dcp.lses", 0),
            ("corrected_out", "dcp.corrected", 0),
            ("corrected_lse", "dcp.corrected", 1),
            ("merged", "dcp.merged", 0),
        ] {
            problems.extend(compare(
                &format!("{name}: {what}"),
                observed(module, index),
                dir,
                &t[what],
            ));
        }
        problems.extend(compare(
            &format!("{name}: output"),
            &seen_of(&output),
            dir,
            &t["output"],
        ));
    }
    rt.set_observer(None);
    problems
        .into_iter()
        .map(|p| format!("rank {rank}: {p}"))
        .collect()
}

#[test]
fn qsa_dcp_matches_the_reference_bitwise() {
    let name = "qsa_dcp_matches_the_reference_bitwise";
    let dir: PathBuf = common::golden_run_dir(RUN);
    let manifest: Json =
        serde_json::from_str(&fs::read_to_string(dir.join("manifest.json")).unwrap()).unwrap();
    assert_eq!(manifest["dcp_size"].as_u64().unwrap(), DCP as u64);
    // The reference reuses a layer's first CorrectAttnCPOutKernel variant;
    // the golden run found that bitwise equal to the variant of the call.
    assert!(manifest["ctx_reuse_identical"]
        .as_array()
        .unwrap()
        .iter()
        .all(|v| v.as_bool() == Some(true)));
    let problems = run_ranks(WORLD, &test_args(name), |group| {
        assert!(cuda::device_count()? >= 2, "needs two GPUs");
        load_reference_libraries(Path::new(DEFAULT_SITE_PACKAGES))?;
        let problems = run_rank(group, &manifest, &dir);
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}
