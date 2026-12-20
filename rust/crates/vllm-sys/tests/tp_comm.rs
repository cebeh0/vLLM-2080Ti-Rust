// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! TP communication with one thread per GPU (`vllm_sys::dist`) compared with
//! the TP group of the reference image, which runs one worker process per GPU
//! (`tests/golden/tp_comm_reference.py`). The two must use the same backends,
//! send each input to the same backend and produce bitwise equal results.
//! Needs two GPUs with peer access, like the parity reference.

mod common;

use std::fs;
use std::path::Path;

use common::{read_manifest, run_golden_script, scratch_dir, tensor_bytes, tensor_from_file};
use serde_json::Value as Json;
use vllm_sys::dist::{self, ThreadGroup, TpCommunicator};
use vllm_sys::{cuda, library, Device, Stream};

const WORLD_SIZE: usize = 2;
const DEVICES: [i32; WORLD_SIZE] = [0, 1];

#[test]
fn nccl_is_the_version_of_the_image() {
    assert_eq!(dist::nccl_version().unwrap(), 23102);
}

/// What one rank thread observed. Comparisons happen on the main thread
/// after both ranks are done: a rank that stopped early would leave the
/// other waiting in a collective.
struct RankReport {
    backends: Vec<&'static str>,
    fully_connected: bool,
    max_size: i64,
    outputs: Vec<CaseOutput>,
}

struct CaseOutput {
    name: String,
    /// For an all-reduce: whether the custom all-reduce took the input.
    custom: Option<bool>,
    sizes: Vec<i64>,
    dtype: String,
    bytes: Vec<u8>,
}

fn run_rank(group: &ThreadGroup, rank: usize, manifest: &Json, dir: &Path) -> RankReport {
    let device = DEVICES[rank];
    let _current = Stream::current(device).unwrap().guard().unwrap();
    let comm = TpCommunicator::new(group, rank, &DEVICES).unwrap();
    let ca = comm
        .custom_all_reduce()
        .expect("the reference has a custom all-reduce on these GPUs");
    let mut outputs = Vec::new();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap().to_owned();
        let input = tensor_from_file(dir, &case["inputs"][rank], Device::Cuda(device));
        let (custom, output) = match case["kind"].as_str().unwrap() {
            "all_reduce" => (
                Some(ca.should_custom_ar(&input).unwrap()),
                comm.all_reduce(&input).unwrap(),
            ),
            "all_gather" => (
                None,
                comm.all_gather(&input, case["dim"].as_i64().unwrap())
                    .unwrap(),
            ),
            other => panic!("{name}: unknown kind {other}"),
        };
        cuda::synchronize(device).unwrap();
        let dtype = format!("{:?}", output.dtype().unwrap());
        outputs.push(CaseOutput {
            name,
            custom,
            sizes: output.sizes().unwrap(),
            dtype,
            bytes: tensor_bytes(&output),
        });
    }
    RankReport {
        backends: comm.all_reduce_backends(),
        fully_connected: ca.fully_connected(),
        max_size: ca.max_size(),
        outputs,
    }
}

#[test]
fn tp_collectives_match_the_reference_bitwise() {
    assert!(
        cuda::device_count().unwrap() >= 2,
        "needs two GPUs, like the parity reference"
    );
    library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES)).unwrap();
    let dir = scratch_dir("tp_comm");
    run_golden_script("tp_comm_reference.py", &[&dir]);
    let manifest = read_manifest(&dir);
    assert_eq!(manifest["world_size"].as_u64().unwrap(), WORLD_SIZE as u64);
    assert_eq!(
        manifest["nccl_version"].as_i64().unwrap(),
        i64::from(dist::nccl_version().unwrap())
    );

    let group = ThreadGroup::new(WORLD_SIZE).unwrap();
    let reports: Vec<RankReport> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..WORLD_SIZE)
            .map(|rank| {
                let (group, manifest, dir) = (&group, &manifest, &dir);
                s.spawn(move || run_rank(group, rank, manifest, dir))
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let backends: Vec<&str> = manifest["backends"]
        .as_array()
        .unwrap()
        .iter()
        .map(|b| b.as_str().unwrap())
        .collect();
    let cases = manifest["cases"].as_array().unwrap();
    let mut custom_cases = 0;
    let mut nccl_cases = 0;
    for (rank, report) in reports.iter().enumerate() {
        assert_eq!(
            report.backends, backends,
            "rank {rank}: all-reduce backends"
        );
        assert_eq!(
            report.fully_connected,
            manifest["fully_connected"].as_bool().unwrap(),
            "rank {rank}: fully_connected"
        );
        assert_eq!(
            report.max_size,
            manifest["max_size"].as_i64().unwrap(),
            "rank {rank}: max_size"
        );
        assert_eq!(report.outputs.len(), cases.len());
        for (out, case) in report.outputs.iter().zip(cases) {
            let name = &out.name;
            assert_eq!(name, case["name"].as_str().unwrap());
            if let Some(custom) = out.custom {
                assert_eq!(
                    custom,
                    case["custom"].as_bool().unwrap(),
                    "{name}: rank {rank} chose another all-reduce backend"
                );
                if custom {
                    custom_cases += 1;
                } else {
                    nccl_cases += 1;
                }
            }
            let expected = &case["outputs"][rank];
            let want_sizes: Vec<i64> = expected["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_i64().unwrap())
                .collect();
            assert_eq!(out.sizes, want_sizes, "{name}: rank {rank} output shape");
            let want_dtype = format!(
                "{:?}",
                common::dtype_of(expected["dtype"].as_str().unwrap())
            );
            assert_eq!(out.dtype, want_dtype, "{name}: rank {rank} output dtype");
            let want = fs::read(dir.join(expected["file"].as_str().unwrap())).unwrap();
            let first = out.bytes.iter().zip(&want).position(|(a, b)| a != b);
            assert!(
                out.bytes.len() == want.len() && first.is_none(),
                "{name}: rank {rank} output differs from the reference (first differing byte {first:?})"
            );
        }
    }
    // Both all-reduce backends must have been exercised on both ranks.
    assert!(
        custom_cases > 0 && nccl_cases > 0,
        "custom {custom_cases}, NCCL {nccl_cases}"
    );
    fs::remove_dir_all(&dir).unwrap();
}
