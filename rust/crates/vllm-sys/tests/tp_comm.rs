// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! TP communication with one process per GPU (`vllm_sys::dist`) compared
//! with the TP group of the reference image, which also runs one worker
//! process per GPU (`tests/golden/tp_comm_reference.py`). The two must use the
//! same backends, send each input to the same backend and produce bitwise
//! equal results, also for the all-gather and the reduce-scatter of a long
//! prefill in mode `fast` (`sp_all_gather`, `sp_reduce_scatter`). Needs two
//! GPUs with peer access, like the parity reference.

mod common;

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use common::{read_manifest, run_golden_script, scratch_dir, tensor_bytes, tensor_from_file};
use serde_json::Value as Json;
use vllm_sys::dist::{self, run_ranks, test_args, ProcessGroup, TpCommunicator};
use vllm_sys::{cuda, library, Device, Stream, Tensor};

const WORLD_SIZE: usize = 2;
const DEVICES: [i32; WORLD_SIZE] = [0, 1];

#[test]
fn nccl_is_the_version_of_the_image() {
    assert_eq!(dist::nccl_version().unwrap(), 23102);
}

/// Runs every case of the reference's manifest on this process's rank and
/// returns what differs from the reference's outputs for this rank, and how
/// many all-reduce cases went to the custom all-reduce and to NCCL.
fn run_rank(group: &ProcessGroup, manifest: &Json, dir: &Path) -> (Vec<String>, usize, usize) {
    let rank = group.rank();
    let device = DEVICES[rank];
    let _current = Stream::current(device).unwrap().guard().unwrap();
    let comm = TpCommunicator::new(group, &DEVICES).unwrap();
    let ca = comm
        .custom_all_reduce()
        .expect("the reference has a custom all-reduce on these GPUs");
    let mut problems = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            problems.push(format!("rank {rank}: {what}"));
        }
    };
    let backends: Vec<&str> = manifest["backends"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_str().unwrap())
        .collect();
    check(
        comm.all_reduce_backends() == backends,
        format!("all-reduce backends {:?}", comm.all_reduce_backends()),
    );
    check(
        ca.fully_connected() == manifest["fully_connected"].as_bool().unwrap(),
        format!("fully_connected {}", ca.fully_connected()),
    );
    check(
        ca.max_size() == manifest["max_size"].as_i64().unwrap(),
        format!("max_size {}", ca.max_size()),
    );
    let (mut custom_cases, mut nccl_cases) = (0, 0);
    let mut sp_cases: BTreeMap<(String, bool), usize> = BTreeMap::new();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let input = tensor_from_file(dir, &case["inputs"][rank], Device::Cuda(device));
        let output = match case["kind"].as_str().unwrap() {
            "all_reduce" => {
                let custom = ca.should_custom_ar(&input).unwrap();
                check(
                    custom == case["custom"].as_bool().unwrap(),
                    format!("{name}: chose another all-reduce backend"),
                );
                if custom {
                    custom_cases += 1;
                } else {
                    nccl_cases += 1;
                }
                comm.all_reduce(&input).unwrap()
            }
            "all_gather" => comm
                .all_gather(&input, case["dim"].as_i64().unwrap())
                .unwrap(),
            kind @ ("sp_all_gather" | "sp_reduce_scatter") => {
                // `sp_reduce_scatter` pads the rows with zeros; the port's
                // caller does (`vllm_model::sequence_parallel`).
                let missing = input.sizes().unwrap()[0] % WORLD_SIZE as i64;
                let input = match (kind, missing) {
                    ("sp_all_gather", _) | (_, 0) => input,
                    _ => with_zero_row(&input),
                };
                let (custom, output) = if kind == "sp_all_gather" {
                    (ca.all_gather(&input), comm.sp_all_gather(&input))
                } else {
                    (ca.reduce_scatter(&input), comm.sp_reduce_scatter(&input))
                };
                let custom = custom.unwrap().is_some();
                check(
                    custom == case["custom"].as_bool().unwrap(),
                    format!("{name}: chose another backend"),
                );
                *sp_cases.entry((kind.to_owned(), custom)).or_insert(0) += 1;
                output.unwrap()
            }
            other => panic!("{name}: unknown kind {other}"),
        };
        cuda::synchronize(device).unwrap();
        let expected = &case["outputs"][rank];
        let want_sizes: Vec<i64> = expected["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_i64().unwrap())
            .collect();
        let sizes = output.sizes().unwrap();
        check(
            sizes == want_sizes,
            format!("{name}: output shape {sizes:?}"),
        );
        let dtype = output.dtype().unwrap();
        check(
            dtype == common::dtype_of(expected["dtype"].as_str().unwrap()),
            format!("{name}: output dtype {dtype:?}"),
        );
        let bytes = tensor_bytes(&output);
        let want = fs::read(dir.join(expected["file"].as_str().unwrap())).unwrap();
        let first = bytes.iter().zip(&want).position(|(a, b)| a != b);
        check(
            bytes.len() == want.len() && first.is_none(),
            format!("{name}: output differs from the reference (first differing byte {first:?})"),
        );
    }
    for kind in ["sp_all_gather", "sp_reduce_scatter"] {
        for custom in [true, false] {
            if !sp_cases.contains_key(&(kind.to_owned(), custom)) {
                problems.push(format!("rank {rank}: no {kind} with custom {custom}"));
            }
        }
    }
    (problems, custom_cases, nccl_cases)
}

/// `input` with one zero row below it.
fn with_zero_row(input: &Tensor) -> Tensor {
    let mut sizes = input.sizes().unwrap();
    let row = tensor_bytes(input).len() / sizes[0] as usize;
    let mut bytes = tensor_bytes(input);
    bytes.resize(bytes.len() + row, 0);
    sizes[0] += 1;
    let (dtype, device) = (input.dtype().unwrap(), input.device().unwrap());
    Tensor::from_bytes(&bytes, &sizes, dtype, device).unwrap()
}

#[test]
fn tp_collectives_match_the_reference_bitwise() {
    let name = "tp_collectives_match_the_reference_bitwise";
    let (problems, dir) = run_ranks(WORLD_SIZE, &test_args(name), |group| {
        assert!(
            cuda::device_count()? >= 2,
            "needs two GPUs, like the parity reference"
        );
        library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
        // Rank 0 runs the reference group once; the others wait for its
        // directory.
        let dir = if group.rank() == 0 {
            let dir = scratch_dir("tp_comm");
            run_golden_script("tp_comm_reference.py", &[&dir]);
            dir.to_str().unwrap().to_owned()
        } else {
            String::new()
        };
        let dir = PathBuf::from(String::from_utf8(group.broadcast(0, dir.as_bytes())?).unwrap());
        let manifest = read_manifest(&dir);
        assert_eq!(manifest["world_size"].as_u64().unwrap(), WORLD_SIZE as u64);
        assert_eq!(
            manifest["nccl_version"].as_i64().unwrap(),
            i64::from(dist::nccl_version()?)
        );
        let (mut problems, custom_cases, nccl_cases) = run_rank(group, &manifest, &dir);
        // Both all-reduce backends must have been exercised on every rank.
        if custom_cases == 0 || nccl_cases == 0 {
            problems.push(format!(
                "rank {}: custom {custom_cases}, NCCL {nccl_cases}",
                group.rank()
            ));
        }
        Ok((group.all_gather_strings(&problems)?, dir))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    fs::remove_dir_all(&dir).unwrap();
}
