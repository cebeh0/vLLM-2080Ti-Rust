// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! FlashInfer's all-reduce over PCIe IPC (`vllm_sys::pcie_ipc`) on two GPUs:
//! the same inputs go to it as in the reference image, with bitwise the same
//! sums from both of its kernels, and a graph that holds it gives the bits of
//! an eager run. Phase 6, building block 13.

mod common;

use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use common::{
    assert_tensor_matches, read_manifest, run_golden_script, scratch_dir, tensor_bytes,
    tensor_from_file,
};
use half::f16;
use serde_json::Value as Json;
use vllm_sys::dist::{run_ranks, test_args, GraphInputs, ProcessGroup, TpCommunicator};
use vllm_sys::pcie_ipc::{LaunchConfig, Variant};
use vllm_sys::{cuda, library, Device, Error, GraphPool, Result, Stream, Tensor};

const WORLD_SIZE: usize = 2;
const DEVICES: [i32; WORLD_SIZE] = [0, 1];
const HIDDEN: i64 = 2048;
/// Clock cycles to keep a stream busy: more than 0.1 s at up to 2 GHz.
const BUSY_CYCLES: i64 = 200_000_000;

fn ints(list: &Json) -> Vec<i64> {
    let list = list.as_array().unwrap();
    list.iter().map(|v| v.as_i64().unwrap()).collect()
}

/// This rank's communicator without the backend under test.
fn communicator(group: &ProcessGroup) -> Result<TpCommunicator> {
    library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
    cuda::set_device(DEVICES[group.rank()])?;
    TpCommunicator::new(group, &DEVICES)
}

#[test]
fn sums_match_the_reference_bitwise() {
    let name = "sums_match_the_reference_bitwise";
    let dir = run_ranks(WORLD_SIZE, &test_args(name), |group| {
        // Rank 0 runs the reference's group once.
        let dir = if group.rank() == 0 {
            let dir = scratch_dir("pcie_ipc");
            run_golden_script("tp_comm_reference.py", &[&dir, Path::new("pcie")]);
            dir.to_str().unwrap().to_owned()
        } else {
            String::new()
        };
        let dir = PathBuf::from(String::from_utf8(group.broadcast(0, dir.as_bytes())?).unwrap());
        compare_with_reference(group, &read_manifest(&dir), &dir)?;
        Ok(dir)
    })
    .unwrap();
    fs::remove_dir_all(&dir).unwrap();
}

fn compare_with_reference(group: &ProcessGroup, manifest: &Json, dir: &Path) -> Result<()> {
    let rank = group.rank();
    let device = Device::Cuda(DEVICES[rank]);
    let comm = communicator(group)?;
    let rows = ints(&manifest["pcie_rows"]);
    let started = Instant::now();
    comm.set_up_pcie_ipc(group, HIDDEN, &rows)?;
    let took = started.elapsed();
    let pcie = comm.pcie_ipc_all_reduce().unwrap();
    println!("rank {rank}: tuned in {took:?}: {:?}", pcie.tuned());
    let measured: Vec<i64> = pcie.tuned().iter().map(|&(rows, _)| rows).collect();
    assert_eq!(measured, rows);
    let backends = manifest["backends"].as_array().unwrap();
    assert_eq!(comm.all_reduce_backends(), backends[..]);

    let configs: Vec<LaunchConfig> = (manifest["pcie_configs"].as_array().unwrap().iter())
        .map(|config| match ints(config)[..] {
            [variant, blocks, threads] => LaunchConfig {
                variant: [Variant::Unstaged, Variant::Staged][variant as usize],
                blocks,
                threads,
            },
            _ => panic!("{config}"),
        })
        .collect();
    let (mut taken, mut left) = (0, 0);
    for case in manifest["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let input = tensor_from_file(dir, &case["inputs"][rank], device);
        let takes = pcie.takes(&input)?;
        assert_eq!(Json::Bool(takes), case["takes"], "{name}: backend");
        let output = comm.all_reduce(&input)?;
        assert_tensor_matches(name, "sum", dir, &output, &case["outputs"][rank]);
        let kernels = case["kernels"][rank].as_array().unwrap();
        assert_eq!(kernels.len(), if takes { configs.len() } else { 0 });
        for (&config, expected) in configs.iter().zip(kernels) {
            let output = pcie.all_reduce_with(&input, config)?;
            assert_tensor_matches(name, &format!("{config:?}"), dir, &output, expected);
        }
        *(if takes { &mut taken } else { &mut left }) += 1;
    }
    assert!(taken >= 8 && left >= 5, "{taken} taken, {left} left");
    Ok(())
}

/// `rows` rows that differ between the ranks and with `seed`, without zeros.
fn input(rank: usize, rows: i64, seed: i64) -> Result<Tensor> {
    let values: Vec<f16> = (0..rows * HIDDEN)
        .map(|i| {
            let mixed = (i * 7919 + seed * 104_729 + rank as i64 * 1_299_709) % 4001;
            f16::from_f32((mixed as f32 - 2000.5) / 97.0)
        })
        .collect();
    Tensor::from_slice(&values, &[rows, HIDDEN], Device::Cuda(DEVICES[rank]))
}

/// Four all-reduces in a row, of what the last one gave.
fn chain(comm: &TpCommunicator, input: &Tensor) -> Result<Tensor> {
    let mut sum = comm.all_reduce(input)?;
    for _ in 0..3 {
        sum = comm.all_reduce(&sum)?;
    }
    Ok(sum)
}

#[test]
fn graphs_give_the_bits_of_an_eager_run() {
    let name = "graphs_give_the_bits_of_an_eager_run";
    run_ranks(WORLD_SIZE, &test_args(name), |group| {
        let rank = group.rank();
        let device = DEVICES[rank];
        let comm = communicator(group)?;
        let rows = [8, 16];
        let mut runs = Vec::new();
        for seed in 0..4 {
            for (i, rows) in rows.into_iter().enumerate() {
                let input = input(rank, rows, seed)?;
                // The custom all-reduce: the backend under test is not there.
                let expected = tensor_bytes(&chain(&comm, &input)?);
                runs.push((i, input, expected));
            }
        }
        for a in 0..runs.len() {
            assert!((0..a).all(|b| runs[a].2 != runs[b].2), "run {a}");
        }

        comm.set_up_pcie_ipc(group, HIDDEN, &rows)?;
        for (n, (_, input, expected)) in runs.iter().enumerate() {
            assert!(comm.pcie_ipc_all_reduce().unwrap().takes(input)?);
            assert!(tensor_bytes(&chain(&comm, input)?) == *expected, "run {n}");
        }
        // From another stream an all-reduce waits for the one before it.
        let side = Stream::from_pool(device, 0)?;
        let held = {
            let _current = side.guard()?;
            cuda::sleep(BUSY_CYCLES)?;
            comm.all_reduce(&runs[0].1)?
        };
        let next = comm.all_reduce(&runs[2].1)?;
        thread::sleep(Duration::from_millis(20));
        assert!(!side.query()?, "the device was not busy for long enough");
        assert!(!Stream::current(device)?.query()?, "overtook the last one");
        cuda::synchronize(device)?;
        for (sum, run) in [(&held, &runs[0]), (&next, &runs[2])] {
            let expected = comm.all_reduce(&run.1)?;
            assert!(tensor_bytes(sum) == tensor_bytes(&expected), "two streams");
        }

        let pool = GraphPool::new(Stream::from_pool(device, 0)?)?;
        let graphs = comm.graph_capture(group, GraphInputs::Registered, &pool, || {
            rows.iter()
                .map(|&rows| {
                    let input = input(rank, rows, 9)?;
                    let warm = {
                        let _current = pool.stream().guard()?;
                        chain(&comm, &input)?
                    };
                    let (graph, output) = pool.capture(&[&input], || chain(&comm, &input))?;
                    drop(warm);
                    // Another stream in between, as a step's preparation.
                    comm.all_reduce(&input)?;
                    Ok((graph, input, output))
                })
                .collect::<Result<Vec<_>>>()
        })?;
        for round in 0..20 {
            for (n, (i, input, expected)) in runs.iter().enumerate() {
                let (graph, place, output) = &graphs[*i];
                place.write(&input.to_vec::<f16>()?)?;
                graph.replay()?;
                // Without a wait between the graph and eager calls.
                let eager = chain(&comm, input)?;
                assert!(
                    tensor_bytes(output) == *expected,
                    "round {round}, run {n}: replay"
                );
                assert!(
                    tensor_bytes(&eager) == *expected,
                    "round {round}, run {n}: eager after a replay"
                );
            }
        }
        // The pool keeps the backend for its graphs.
        drop(comm);
        let (graph, place, output) = &graphs[0];
        place.write(&runs[0].1.to_vec::<f16>()?)?;
        graph.replay()?;
        assert!(tensor_bytes(output) == runs[0].2, "after the communicator");
        Ok(())
    })
    .unwrap();
}

#[test]
fn a_wrong_setup_is_an_error() {
    let name = "a_wrong_setup_is_an_error";
    run_ranks(WORLD_SIZE, &test_args(name), |group| {
        let comm = communicator(group)?;
        let error = |result: Result<()>, part: &str| {
            let error: Error = result.expect_err(part);
            assert!(error.to_string().contains(part), "{error}");
        };
        error(comm.set_up_pcie_ipc(group, HIDDEN, &[]), "no numbers");
        error(comm.set_up_pcie_ipc(group, HIDDEN, &[0]), "does not take");
        error(comm.set_up_pcie_ipc(group, 3, &[1, 8]), "does not take");
        let differs = [8, 16][group.rank()];
        error(comm.set_up_pcie_ipc(group, HIDDEN, &[differs]), "different");
        assert!(comm.pcie_ipc_all_reduce().is_none());
        assert_eq!(comm.all_reduce_backends(), ["CUSTOM", "PYNCCL"]);

        let started = Instant::now();
        comm.set_up_pcie_ipc(group, HIDDEN, &[8])?;
        // The reference takes 0.15 s for each number of rows.
        assert!(started.elapsed() < Duration::from_secs(5));
        error(comm.set_up_pcie_ipc(group, HIDDEN, &[8]), "already");
        Ok(())
    })
    .unwrap();
}
