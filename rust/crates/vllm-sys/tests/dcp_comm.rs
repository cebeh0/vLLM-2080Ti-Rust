// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The DCP groups of TP4 with DCP2 (Phase 4, building block 3) against the DCP group
//! of the reference image (`tests/golden/dcp_comm_reference.py`: TP2 with DCP2
//! on two GPUs, one group {0, 1}).
//!
//! Four rank processes run on two GPUs, rank `r` on GPU `r % 2`, so each of
//! the DCP groups {0, 1} and {2, 3} spans both GPUs, as NCCL requires. The TP
//! group of four cannot run here: it would put two ranks of one NCCL
//! communicator on one GPU. Each DCP group gets the reference's inputs of its
//! group ranks and must give the reference's outputs bit for bit.

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{read_manifest, run_golden_script, scratch_dir, tensor_bytes, tensor_from_file};
use serde_json::Value as Json;
use vllm_sys::dist::{
    self, dcp_group_ranks, run_ranks, test_args, GroupCommunicator, ProcessGroup,
};
use vllm_sys::{cuda, library, Device, Stream};

const WORLD_SIZE: usize = 4;
const DCP_SIZE: usize = 2;
const DEVICES: [i32; WORLD_SIZE] = [0, 1, 0, 1];

/// Runs every case of the reference's manifest on this process's rank and
/// returns what differs from the reference.
fn run_rank(group: &ProcessGroup, manifest: &Json, dir: &Path) -> Vec<String> {
    let rank = group.rank();
    let device = DEVICES[rank];
    let _current = Stream::current(device).unwrap().guard().unwrap();
    let groups = dcp_group_ranks(WORLD_SIZE, DCP_SIZE).unwrap();
    let dcp = GroupCommunicator::new(group, &DEVICES, &groups, "dcp").unwrap();
    let mut problems = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            problems.push(format!("rank {rank}: {what}"));
        }
    };
    let first = rank - rank % DCP_SIZE;
    check(
        dcp.ranks() == [first, first + 1],
        format!("DCP ranks {:?}", dcp.ranks()),
    );
    check(
        dcp.rank() == rank % DCP_SIZE && dcp.world_size() == DCP_SIZE,
        format!("DCP rank {} of {}", dcp.rank(), dcp.world_size()),
    );
    // The reference's group: one DCP group {0, 1} with PyNccl only.
    check(
        !manifest["custom_all_reduce"].as_bool().unwrap() && manifest["pynccl"].as_bool().unwrap(),
        "the reference's DCP group has other backends".into(),
    );
    let me = rank % DCP_SIZE;
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let dim = case["dim"].as_i64().unwrap();
        let input = tensor_from_file(dir, &case["inputs"][me], Device::Cuda(device));
        let output = match case["kind"].as_str().unwrap() {
            "all_gather" => dcp.all_gather(&input, dim).unwrap(),
            "reduce_scatter" => dcp.reduce_scatter(&input, dim).unwrap(),
            other => panic!("{name}: unknown kind {other}"),
        };
        cuda::synchronize(device).unwrap();
        let expected = &case["outputs"][me];
        let want_sizes: Vec<i64> = expected["shape"]
            .as_array()
            .unwrap()
            .iter()
            .map(|d| d.as_i64().unwrap())
            .collect();
        let sizes = output.sizes().unwrap();
        check(
            sizes == want_sizes,
            format!("{name}: output shape {sizes:?}, reference {want_sizes:?}"),
        );
        let dtype = output.dtype().unwrap();
        check(
            dtype == common::dtype_of(expected["dtype"].as_str().unwrap()),
            format!("{name}: output dtype {dtype:?}"),
        );
        // `is_contiguous` of torch: the stride of a dimension of size 1 is
        // free (movedim keeps it, `.contiguous()` then copies nothing).
        let strides = output.strides().unwrap();
        let mut step = 1;
        let mut contiguous = true;
        for (&size, &stride) in sizes.iter().zip(&strides).rev() {
            if size != 1 {
                contiguous &= stride == step;
                step *= size;
            }
        }
        check(
            contiguous,
            format!("{name}: output not contiguous, strides {strides:?}"),
        );
        let bytes = tensor_bytes(&output);
        let want = fs::read(dir.join(expected["file"].as_str().unwrap())).unwrap();
        let first = bytes.iter().zip(&want).position(|(a, b)| a != b);
        check(
            bytes.len() == want.len() && first.is_none(),
            format!("{name}: output differs from the reference (first differing byte {first:?})"),
        );
    }
    problems
}

#[test]
fn dcp_collectives_match_the_reference_bitwise() {
    let name = "dcp_collectives_match_the_reference_bitwise";
    let (problems, dir) = run_ranks(WORLD_SIZE, &test_args(name), |group| {
        assert!(
            cuda::device_count()? >= 2,
            "needs two GPUs, like the parity reference"
        );
        library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
        // Rank 0 runs the reference group once; the others wait for its
        // directory.
        let dir = if group.rank() == 0 {
            let dir = scratch_dir("dcp_comm");
            run_golden_script("dcp_comm_reference.py", &[&dir]);
            dir.to_str().unwrap().to_owned()
        } else {
            String::new()
        };
        let dir = PathBuf::from(String::from_utf8(group.broadcast(0, dir.as_bytes())?).unwrap());
        let manifest = read_manifest(&dir);
        assert_eq!(manifest["dcp_size"].as_u64().unwrap(), DCP_SIZE as u64);
        assert_eq!(
            manifest["nccl_version"].as_i64().unwrap(),
            i64::from(dist::nccl_version()?)
        );
        let problems = run_rank(group, &manifest, &dir);
        Ok((group.all_gather_strings(&problems)?, dir))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    fs::remove_dir_all(&dir).unwrap();
}
