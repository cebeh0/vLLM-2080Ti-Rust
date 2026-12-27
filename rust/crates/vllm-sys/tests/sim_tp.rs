// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The simulated TP communicator (feature `sim-tp`, test builds only; Phase 4,
//! building block 3, decision 3 of PLAN-PHASE4).
//!
//! - TP2 on two GPUs against the reference's TP group
//!   (`tests/golden/tp_comm_reference.py`, as `tp_comm.rs`): with two ranks
//!   the host sum rounds the exact sum once, as the custom all-reduce and
//!   NCCL do, so every case must match bit for bit.
//! - TP4 on two GPUs, two ranks per GPU: the all-gather must give every
//!   rank's bytes in rank order, the all-reduce the sum in rank order
//!   (computed here on the host the same way), and all ranks the same
//!   result. The DCP groups of TP4 with DCP2 run over NCCL next to it.
//!
//! Run with `--features sim-tp`.

#![cfg(feature = "sim-tp")]

mod common;

use std::fs;
use std::path::{Path, PathBuf};

use common::{
    read_manifest, run_golden_script, scratch_dir, tensor_bytes, tensor_from_file, with_zero_row,
};
use half::f16;
use serde_json::Value as Json;
use vllm_sys::dist::{
    dcp_group_ranks, run_ranks, test_args, GroupCommunicator, ProcessGroup, TpCommunicator,
};
use vllm_sys::{cuda, library, Device, Stream, Tensor};

#[test]
fn simulated_tp2_matches_the_reference_bitwise() {
    const DEVICES: [i32; 2] = [0, 1];
    let name = "simulated_tp2_matches_the_reference_bitwise";
    let (problems, dir) = run_ranks(2, &test_args(name), |group| {
        assert!(cuda::device_count()? >= 2, "needs two GPUs");
        library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
        let dir = if group.rank() == 0 {
            let dir = scratch_dir("sim_tp2");
            run_golden_script("tp_comm_reference.py", &[&dir]);
            dir.to_str().unwrap().to_owned()
        } else {
            String::new()
        };
        let dir = PathBuf::from(String::from_utf8(group.broadcast(0, dir.as_bytes())?).unwrap());
        let manifest = read_manifest(&dir);
        let problems = tp2_rank(group, &DEVICES, &manifest, &dir);
        Ok((group.all_gather_strings(&problems)?, dir))
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
    fs::remove_dir_all(&dir).unwrap();
}

fn tp2_rank(group: &ProcessGroup, devices: &[i32], manifest: &Json, dir: &Path) -> Vec<String> {
    let rank = group.rank();
    let device = devices[rank];
    let _current = Stream::current(device).unwrap().guard().unwrap();
    let comm = TpCommunicator::new_simulated(group, devices).unwrap();
    assert_eq!(comm.all_reduce_backends(), ["SIMULATED"]);
    assert!(comm.custom_all_reduce().is_none());
    let mut problems = Vec::new();
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let input = tensor_from_file(dir, &case["inputs"][rank], Device::Cuda(device));
        let output = match case["kind"].as_str().unwrap() {
            "all_reduce" => comm.all_reduce(&input).unwrap(),
            "all_gather" => comm
                .all_gather(&input, case["dim"].as_i64().unwrap())
                .unwrap(),
            "sp_all_gather" => comm.sp_all_gather(&input).unwrap(),
            // The reference pads the rows with zeros, the port's caller does.
            "sp_reduce_scatter" => match input.sizes().unwrap()[0] % devices.len() as i64 {
                0 => comm.sp_reduce_scatter(&input).unwrap(),
                _ => comm.sp_reduce_scatter(&with_zero_row(&input)).unwrap(),
            },
            other => panic!("{name}: unknown kind {other}"),
        };
        cuda::synchronize(device).unwrap();
        let bytes = tensor_bytes(&output);
        let want = fs::read(dir.join(case["outputs"][rank]["file"].as_str().unwrap())).unwrap();
        let first = bytes.iter().zip(&want).position(|(a, b)| a != b);
        if bytes.len() != want.len() || first.is_some() {
            problems.push(format!(
                "rank {rank}: {name}: differs from the reference (first differing byte {first:?})"
            ));
        }
    }
    problems
}

const TP4: usize = 4;
const TP4_DEVICES: [i32; TP4] = [0, 1, 0, 1];

/// Rank `rank`'s input of case `case`: values of both signs and different
/// magnitudes, the same on every process.
fn input_values(case: usize, rank: usize, numel: usize) -> Vec<f32> {
    (0..numel)
        .map(|i| {
            let x = (i as f32) * 0.618_034 + (rank as f32) * 1.7 + (case as f32) * 0.31;
            x.sin() * (1.0 + (i % 7) as f32 * 0.25)
        })
        .collect()
}

fn f16_input(case: usize, rank: usize, numel: usize) -> Vec<f16> {
    input_values(case, rank, numel)
        .into_iter()
        .map(f16::from_f32)
        .collect()
}

fn f16_values(bytes: &[u8]) -> Vec<f16> {
    bytes
        .chunks_exact(2)
        .map(|c| f16::from_le_bytes([c[0], c[1]]))
        .collect()
}

fn f16_bytes(values: &[f16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

#[test]
fn simulated_tp4_runs_two_ranks_per_gpu() {
    let name = "simulated_tp4_runs_two_ranks_per_gpu";
    let problems = run_ranks(TP4, &test_args(name), |group| {
        assert!(cuda::device_count()? >= 2, "needs two GPUs");
        library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
        let problems = tp4_rank(group);
        group.all_gather_strings(&problems)
    })
    .unwrap();
    let problems: Vec<String> = problems.into_iter().flatten().collect();
    assert!(problems.is_empty(), "{}", problems.join("\n"));
}

fn tp4_rank(group: &ProcessGroup) -> Vec<String> {
    let rank = group.rank();
    let device = TP4_DEVICES[rank];
    let dev = Device::Cuda(device);
    let _current = Stream::current(device).unwrap().guard().unwrap();
    let tp = TpCommunicator::new_simulated(group, &TP4_DEVICES).unwrap();
    let dcp = GroupCommunicator::new(
        group,
        &TP4_DEVICES,
        &dcp_group_ranks(TP4, 2).unwrap(),
        "dcp",
    )
    .unwrap();
    let mut problems = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            problems.push(format!("rank {rank}: {what}"));
        }
    };
    // Every rank's result must be the same bytes.
    let same_everywhere = |bytes: &[u8]| -> bool {
        let all = group.all_gather(bytes).unwrap();
        all.iter().all(|b| b.as_slice() == bytes)
    };

    // The ranks' inputs as they were sent. The expected sums start from the
    // exchanged bytes: in the release profile the other ranks' inputs,
    // recomputed here, differed from the sent ones in the last bit
    // (presumably `sin` folded at compile time).
    let inputs_of = |input: &Tensor| group.all_gather(&tensor_bytes(input)).unwrap();

    // All-reduce of [T, 2048] fp16: the rank-order sum, rounded to fp16 after
    // every add like aten::add.
    for (case, tokens) in [(0usize, 1i64), (1, 7), (2, 2048)] {
        let shape = [tokens, 2048];
        let numel = usize::try_from(tokens * 2048).unwrap();
        let mine = f16_input(case, rank, numel);
        let input = Tensor::from_slice(&mine, &shape, dev).unwrap();
        let output = tp.all_reduce(&input).unwrap();
        cuda::synchronize(device).unwrap();
        let parts: Vec<Vec<f16>> = inputs_of(&input).iter().map(|b| f16_values(b)).collect();
        let mut want = parts[0].clone();
        for part in &parts[1..] {
            for (acc, x) in want.iter_mut().zip(part) {
                *acc = f16::from_f32(acc.to_f32() + x.to_f32());
            }
        }
        let bytes = tensor_bytes(&output);
        check(
            output.sizes().unwrap() == shape,
            format!("all_reduce t{tokens}: shape {:?}", output.sizes().unwrap()),
        );
        check(
            bytes == f16_bytes(&want),
            format!("all_reduce t{tokens}: not the rank-order sum"),
        );
        check(
            same_everywhere(&bytes),
            format!("all_reduce t{tokens}: ranks differ"),
        );
    }
    // All-reduce of fp32: same rule in fp32.
    {
        let numel = 15;
        let mine = input_values(3, rank, numel);
        let input = Tensor::from_slice(&mine, &[3, 5], dev).unwrap();
        let output = tp.all_reduce(&input).unwrap();
        cuda::synchronize(device).unwrap();
        let parts: Vec<Vec<f32>> = inputs_of(&input)
            .iter()
            .map(|b| {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            })
            .collect();
        let mut want = parts[0].clone();
        for part in &parts[1..] {
            for (acc, x) in want.iter_mut().zip(part) {
                *acc += x;
            }
        }
        check(
            tensor_bytes(&output) == f32_bytes(&want),
            "all_reduce f32: not the rank-order sum".into(),
        );
    }
    // All-gather of logits along the last dimension: [2, 1000] per rank to
    // [2, 4000], rank r's columns at [1000 r, 1000 (r + 1)).
    {
        let (rows, cols) = (2usize, 1000usize);
        let mine = f16_input(4, rank, rows * cols);
        let input = Tensor::from_slice(&mine, &[2, 1000], dev).unwrap();
        let output = tp.all_gather(&input, -1).unwrap();
        cuda::synchronize(device).unwrap();
        let parts: Vec<Vec<f16>> = inputs_of(&input).iter().map(|b| f16_values(b)).collect();
        let mut want = Vec::with_capacity(TP4 * rows * cols);
        for row in 0..rows {
            for part in &parts {
                want.extend_from_slice(&part[row * cols..(row + 1) * cols]);
            }
        }
        check(
            output.sizes().unwrap() == [2, 4000],
            format!("all_gather: shape {:?}", output.sizes().unwrap()),
        );
        check(
            tensor_bytes(&output) == f16_bytes(&want),
            "all_gather dim -1: not the ranks' columns in rank order".into(),
        );
    }
    // The DCP pairs over NCCL next to the simulated TP group: the query
    // gathered along the head axis, [3, 4, 8] per rank to [3, 8, 8].
    {
        let mine = f16_input(5, rank, 3 * 4 * 8);
        let input = Tensor::from_slice(&mine, &[3, 4, 8], dev).unwrap();
        let output = dcp.all_gather(&input, 1).unwrap();
        cuda::synchronize(device).unwrap();
        let first = rank - rank % 2;
        let parts: Vec<Vec<f16>> = inputs_of(&input)[first..first + 2]
            .iter()
            .map(|b| f16_values(b))
            .collect();
        let mut want = Vec::new();
        for t in 0..3 {
            for part in &parts {
                want.extend_from_slice(&part[t * 32..(t + 1) * 32]);
            }
        }
        check(
            tensor_bytes(&output) == f16_bytes(&want),
            "dcp all_gather dim 1: not the pair's heads in rank order".into(),
        );
    }
    problems
}
