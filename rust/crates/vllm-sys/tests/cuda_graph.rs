// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA graphs (`vllm_sys::Graph`): a replay gives the bits of the same work
//! run eagerly, on one GPU with Triton and cuBLAS and on two ranks with the
//! custom all-reduce and NCCL as well, with expandable segments and without.
//! Phase 6, building block 2.
//!
//! Every case runs in a process of its own: the allocator's settings belong to
//! the process, and while a graph is recorded no other thread may use CUDA.

#[path = "common/again.rs"]
mod again;
mod common;
#[path = "common/graph_model.rs"]
mod graph_model;

use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;

use again::{case, run_case};
use common::{run_golden_script, scratch_dir, tensor_bytes};
use graph_model::{add, load_kernel, GraphModel, ROWS, WIDTH};
use vllm_sys::dist::{run_ranks, test_args, GraphInputs, ProcessGroup, TpCommunicator};
use vllm_sys::triton::TritonKernel;
use vllm_sys::{cuda, library, DType, Device, Error, Graph, GraphPool, Result, Stream, Tensor};

/// Runs each case of the test `name` in its own process, all at once. The case
/// string also carries the directory of the Triton kernel.
fn run_cases(name: &str, cases: &[&str]) {
    let dir = scratch_dir(name);
    run_golden_script("triton_reference.py", &[&dir]);
    let failures: Vec<String> = thread::scope(|s| {
        let running: Vec<_> = cases
            .iter()
            .map(|case| {
                let case = format!("{case} {}", dir.display());
                s.spawn(move || (run_case(name, &case, Duration::from_secs(120)), case))
            })
            .collect();
        running
            .into_iter()
            .map(|r| r.join().unwrap())
            .filter(|(ended, _)| !ended.status.is_some_and(|s| s.success()))
            .map(|(ended, case)| {
                format!(
                    "{case}: {:?} after {:?}\n{}",
                    ended.status, ended.took, ended.stderr
                )
            })
            .collect()
    });
    std::fs::remove_dir_all(&dir).unwrap();
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The case of this process and the directory of the Triton kernel.
fn this_case() -> Option<(String, PathBuf)> {
    let case = case()?;
    let (name, dir) = case.split_once(' ').unwrap();
    Some((name.to_owned(), PathBuf::from(dir)))
}

/// A graph of the model's forward with fixed input and output buffers, as the
/// reference captures its full graphs.
struct Step {
    graph: Graph,
    input: Tensor,
    output: Tensor,
}

impl Step {
    fn capture(
        model: &GraphModel,
        comm: Option<&TpCommunicator>,
        rows: i64,
        pool: &GraphPool,
    ) -> Result<Self> {
        let input = model.input(rows, 0)?;
        let output = {
            // Warm-up: every kernel is loaded and has run once.
            let _current = pool.stream().guard()?;
            let warm = model.forward(comm, &input)?;
            Tensor::from_slice(
                &vec![half::f16::from_f32(7.0); usize::try_from(warm.numel()?).unwrap()],
                &warm.sizes()?,
                Device::Cuda(pool.stream().device()),
            )?
        };
        let (graph, ()) = pool.capture(&[&input, &output], || {
            model.copy(&output, &model.forward(comm, &input)?)
        })?;
        Ok(Self {
            graph,
            input,
            output,
        })
    }

    fn run(&self, model: &GraphModel, input: &Tensor) -> Result<Vec<u8>> {
        model.copy(&self.input, input)?;
        self.graph.replay()?;
        Ok(tensor_bytes(&self.output))
    }
}

fn new_pool(device: i32) -> Result<GraphPool> {
    GraphPool::new(Stream::from_pool(device, 0)?)
}

/// Replays graphs of two sizes in one pool against eager runs, in an order
/// that mixes sizes, inputs and eager work.
fn compare(
    model: &GraphModel,
    comm: Option<&TpCommunicator>,
    capture: impl FnOnce(&GraphPool) -> Result<[Step; 2]>,
    device: i32,
) -> Result<()> {
    let rows = [2 * ROWS, ROWS];
    let mut runs = Vec::new();
    for seed in 1..=3 {
        for (i, &rows) in rows.iter().enumerate() {
            let input = model.input(rows, seed)?;
            let output = model.forward(comm, &input)?;
            common::assert_finite("eager", "output", &output);
            runs.push((i, input, tensor_bytes(&output)));
        }
    }
    // The inputs matter, or a stale replay would pass.
    for a in 0..runs.len() {
        for b in 0..a {
            assert_ne!(runs[a].2, runs[b].2, "runs {a} and {b}");
        }
    }

    let steps = capture(&new_pool(device)?)?;
    cuda::synchronize(device)?;
    // A capture records and runs nothing.
    for step in &steps {
        let output = step.output.to_vec::<half::f16>()?;
        assert!(output.iter().all(|v| v.to_f32() == 7.0));
    }
    for round in 0..3 {
        for (n, (i, input, expected)) in runs.iter().enumerate() {
            let actual = steps[*i].run(model, input)?;
            assert!(
                actual == *expected,
                "round {round}, run {n}: replay differs from eager"
            );
            if n % 2 == 0 {
                assert!(
                    tensor_bytes(&model.forward(comm, input)?) == *expected,
                    "round {round}, run {n}: eager run after a replay"
                );
            }
        }
    }
    cuda::synchronize(device)
}

// --- One GPU -----------------------------------------------------------------

const ONE_GPU: &str = "graphs_on_one_gpu";

#[test]
fn graphs_on_one_gpu() {
    let Some((case, dir)) = this_case() else {
        return run_cases(
            ONE_GPU,
            &["equal", "expandable", "failures", "cold", "memory"],
        );
    };
    match case.as_str() {
        "equal" => replay_equals_eager(&dir).unwrap(),
        "expandable" => {
            cuda::set_allocator_settings("expandable_segments:True").unwrap();
            replay_equals_eager(&dir).unwrap();
        }
        "failures" => failed_captures_leave_nothing_behind(&dir).unwrap(),
        "cold" => kernel_loaded_during_a_capture(&dir).unwrap(),
        "memory" => pool_memory_comes_back(&dir).unwrap(),
        other => panic!("unknown case {other}"),
    }
}

fn replay_equals_eager(dir: &Path) -> Result<()> {
    let model = GraphModel::new(0, 0, 6, dir)?;
    compare(
        &model,
        None,
        |pool| {
            Ok([
                Step::capture(&model, None, 2 * ROWS, pool)?,
                Step::capture(&model, None, ROWS, pool)?,
            ])
        },
        0,
    )
}

/// The error of a capture that must fail.
fn capture_error(what: &str, pool: &GraphPool, record: impl FnOnce() -> Result<()>) -> String {
    match pool.capture(&[], record) {
        Ok(_) => panic!("{what}: the capture succeeded"),
        Err(e) => e.to_string(),
    }
}

fn failed_captures_leave_nothing_behind(dir: &Path) -> Result<()> {
    let model = GraphModel::new(0, 0, 2, dir)?;
    let input = model.input(ROWS, 1)?;
    let expected = tensor_bytes(&model.forward(None, &input)?);
    let pool = new_pool(0)?;
    let stream = pool.stream();
    let first = Step::capture(&model, None, ROWS, &pool)?;
    let usable = |what: &str| -> Result<()> {
        assert!(!stream.is_capturing()?, "{what}: still recording");
        assert_eq!(Stream::current(0)?, Stream::default_for(0)?, "{what}");
        assert!(first.run(&model, &input)? == expected, "{what}: old graph");
        let step = Step::capture(&model, None, ROWS, &pool)?;
        assert!(step.run(&model, &input)? == expected, "{what}: new graph");
        Ok(())
    };
    usable("before")?;

    // An error of the recorded work comes back as it is.
    let error = capture_error("failed work", &pool, || {
        assert!(stream.is_capturing()?);
        assert_eq!(Stream::current(0)?, stream);
        model.forward(None, &input)?;
        Err(Error::new("no such layer"))
    });
    assert_eq!(error, "no such layer");
    usable("failed work")?;

    // Reading a result on the host would wait for work that does not run.
    let error = capture_error("host read", &pool, || {
        model.forward(None, &input)?.to_bytes().map(|_| ())
    });
    assert!(error.contains("captur"), "{error}");
    usable("host read")?;

    // Every replay would copy from host memory that is long in other use.
    let bytes = tensor_bytes(&input);
    let error = capture_error("host write", &pool, || {
        model.forward(None, &input)?;
        input.write_bytes(&bytes)
    });
    assert!(error.contains("captur"), "{error}");
    usable("host write")?;

    // The default stream cannot record.
    capture_error(
        "default stream",
        &GraphPool::new(Stream::default_for(0)?)?,
        || model.forward(None, &input).map(|_| ()),
    );
    usable("default stream")
}

/// A module that is loaded, and a kernel that runs for the first time, while a
/// graph is recorded. The reference avoids both with a warm-up.
fn kernel_loaded_during_a_capture(dir: &Path) -> Result<()> {
    let model = GraphModel::new(0, 0, 1, dir)?;
    let (x, y) = (model.input(ROWS, 1)?, {
        let values: Vec<half::f16> = (0..ROWS * WIDTH)
            .map(|i| half::f16::from_f32((i % 97) as f32))
            .collect();
        Tensor::from_slice(&values, &[ROWS, WIDTH], Device::Cuda(0))?
    });
    let output = Tensor::empty(&[ROWS, WIDTH], DType::F32, Device::Cuda(0))?;
    let (graph, kernel) = new_pool(0)?.capture(&[&x, &y, &output], || {
        let kernel = load_kernel(0, dir)?;
        model.copy(&output, &add(&kernel, &x, &y)?)?;
        Ok(kernel)
    })?;
    graph.replay()?;
    let replayed = tensor_bytes(&output);
    assert!(replayed == tensor_bytes(&add(&kernel, &x, &y)?));
    Ok(())
}

/// Graphs of one pool share its memory and the stream's cuBLAS workspace. Both
/// stay until the last of them is gone, whatever happens to the others.
fn pool_memory_comes_back(dir: &Path) -> Result<()> {
    let model = GraphModel::new(0, 0, 6, dir)?;
    let memory = || -> Result<(i64, i64)> {
        cuda::synchronize(0)?;
        cuda::empty_cache()?;
        let stats = cuda::memory_stats(0)?;
        Ok((stats.allocated_bytes, stats.reserved_bytes))
    };
    let input = model.input(ROWS, 2)?;
    let expected = tensor_bytes(&model.forward(None, &input)?);
    let before = memory()?;

    let pool = new_pool(0)?;
    let first = Step::capture(&model, None, 2 * ROWS, &pool)?;
    let with_one = memory()?;
    // libtorch's cuBLAS workspace of the stream (8 MiB and 128 KiB).
    let workspace = 8 * 1024 * 1024;
    assert!(
        with_one.0 > before.0 + workspace,
        "{with_one:?}, {before:?}"
    );
    assert!(with_one.1 > before.1, "{with_one:?}, {before:?}");
    let second = Step::capture(&model, None, ROWS, &pool)?;
    assert_eq!(memory()?.1, with_one.1, "the smaller graph needs no more");

    drop(first);
    capture_error("failed work", &pool, || {
        model.forward(None, &input)?;
        Err(Error::new("no such layer"))
    });
    drop(pool);
    let with_second = memory()?;
    assert!(
        with_second.0 > before.0 + workspace,
        "the workspace is gone: {with_second:?}, {before:?}"
    );
    assert!(second.run(&model, &input)? == expected);
    drop(second);
    assert_eq!(memory()?, before);
    Ok(())
}

// --- Two ranks ---------------------------------------------------------------

const TWO_RANKS: &str = "graphs_on_two_ranks";
const DEVICES: [i32; 2] = [0, 1];

/// Expandable segments in the process, expandable segments for the graphs, and
/// how the graphs read the inputs of the all-reduce.
fn two_rank_case(case: &str) -> (bool, bool, GraphInputs) {
    match case {
        "plain-registered" => (false, false, GraphInputs::Registered),
        "plain-copied" => (false, false, GraphInputs::Copied),
        "expandable-copied" => (true, true, GraphInputs::Copied),
        "plain-pool-registered" => (true, false, GraphInputs::Registered),
        "expandable-registered" => (true, true, GraphInputs::Registered),
        other => panic!("unknown case {other}"),
    }
}

#[test]
fn graphs_on_two_ranks() {
    let Some((case, dir)) = this_case() else {
        return run_cases(
            TWO_RANKS,
            &[
                "plain-registered",
                "plain-copied",
                "expandable-copied",
                "plain-pool-registered",
                "expandable-registered",
            ],
        );
    };
    let (expandable, expandable_pool, inputs) = two_rank_case(&case);
    run_ranks(2, &test_args(TWO_RANKS), |group| {
        cuda::set_allocator_settings(&format!(
            "expandable_segments:{}",
            if expandable { "True" } else { "False" }
        ))?;
        library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
        let device = DEVICES[group.rank()];
        cuda::set_device(device)?;
        let comm = TpCommunicator::new(group, &DEVICES)?;
        let model = GraphModel::new(device, group.rank(), 6, &dir)?;
        let capture = |inputs: GraphInputs, pool: &GraphPool| {
            let steps = || {
                comm.graph_capture(group, inputs, pool, || {
                    Ok([
                        Step::capture(&model, Some(&comm), 2 * ROWS, pool)?,
                        Step::capture(&model, Some(&comm), ROWS, pool)?,
                    ])
                })
            };
            let steps = if expandable_pool {
                steps()
            } else {
                cuda::without_expandable_segments(steps)
            };
            assert_eq!(cuda::expandable_segments()?, expandable);
            steps
        };
        if (expandable_pool, inputs) == (true, GraphInputs::Registered) {
            return refused_then_copied(group, &comm, &model, &capture);
        }
        compare(&model, Some(&comm), |pool| capture(inputs, pool), device)?;
        kernel_loaded_by_one_rank(group, &comm, &model, inputs, &dir)?;
        graphs_outlive_the_communicator(group, comm, &model, inputs)
    })
    .unwrap();
}

/// CUDA IPC cannot share expandable segments. The capture says so, instead of
/// the operator ending the process, and copying the inputs still works.
fn refused_then_copied(
    group: &ProcessGroup,
    comm: &TpCommunicator,
    model: &GraphModel,
    capture: &dyn Fn(GraphInputs, &GraphPool) -> Result<[Step; 2]>,
) -> Result<()> {
    let device = comm.device();
    let pool = new_pool(device)?;
    for _ in 0..2 {
        match capture(GraphInputs::Registered, &pool) {
            Ok(_) => panic!("rank {}: the capture succeeded", group.rank()),
            Err(e) => assert!(e.to_string().contains("expandable segment"), "{e}"),
        }
    }
    compare(
        model,
        Some(comm),
        |pool| capture(GraphInputs::Copied, pool),
        device,
    )
}

/// One rank loads a module between two all-reduces while both record. Run
/// eagerly, the driver would load it next to an all-reduce that waits for the
/// other rank.
fn kernel_loaded_by_one_rank(
    group: &ProcessGroup,
    comm: &TpCommunicator,
    model: &GraphModel,
    inputs: GraphInputs,
    dir: &Path,
) -> Result<()> {
    let device = comm.device();
    let input = model.input(ROWS, 5)?;
    let output = Tensor::empty(&[ROWS, WIDTH], DType::F32, Device::Cuda(device))?;
    let loaded = load_kernel(device, dir)?;
    let work = |load: bool| -> Result<Option<TritonKernel>> {
        let sum = comm.all_reduce(&model.forward(None, &input)?)?;
        let late = load.then(|| load_kernel(device, dir)).transpose()?;
        let sum = add(late.as_ref().unwrap_or(&loaded), &input, &sum)?;
        let sum = comm.all_reduce(&sum)?;
        model.copy(&output, &sum)?;
        Ok(late)
    };
    let pool = new_pool(device)?;
    {
        let _current = pool.stream().guard()?;
        work(false)?;
    }
    // It ran on the pool's stream; the copy to the host runs on another.
    cuda::synchronize(device)?;
    let expected = tensor_bytes(&output);
    let (graph, _late) = cuda::without_expandable_segments(|| {
        comm.graph_capture(group, inputs, &pool, || {
            pool.capture(&[&input, &output], || work(group.rank() == 1))
        })
    })?;
    model.copy(&output, &input)?;
    graph.replay()?;
    assert!(tensor_bytes(&output) == expected, "rank {}", group.rank());
    Ok(())
}

/// The order in which a caller drops communicator and graphs does not matter.
/// NCCL would wait forever for the graphs that use what it is to destroy.
fn graphs_outlive_the_communicator(
    group: &ProcessGroup,
    comm: TpCommunicator,
    model: &GraphModel,
    inputs: GraphInputs,
) -> Result<()> {
    let input = model.input(ROWS, 6)?;
    let expected = tensor_bytes(&model.forward(Some(&comm), &input)?);
    let pool = new_pool(comm.device())?;
    let step = cuda::without_expandable_segments(|| {
        comm.graph_capture(group, inputs, &pool, || {
            Step::capture(model, Some(&comm), ROWS, &pool)
        })
    })?;
    drop((comm, pool));
    assert!(
        step.run(model, &input)? == expected,
        "rank {}",
        group.rank()
    );
    Ok(())
}
