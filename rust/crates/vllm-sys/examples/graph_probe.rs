// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the two ways to read the inputs of a captured all-reduce cost, on two
//! ranks: time per replay and device memory of the graph pool. The work is the
//! stand-in of the graph tests with as many all-reduces as a decode step of
//! the 40-layer route (`tests/common/graph_model.rs`), not the model, so the
//! times say how the ways compare and nothing about tokens per second.
//!
//! In a process with expandable segments the registered graphs get a pool in
//! plain segments, since CUDA IPC cannot share the others, and the copying
//! graphs one in expandable segments.
//!
//! Usage: graph_probe <kernel-dir> <plain|expandable> <requests>
//! <kernel-dir> is filled by tests/golden/triton_reference.py.

#[path = "../tests/common/graph_model.rs"]
mod graph_model;

use std::collections::VecDeque;
use std::ffi::OsString;
use std::path::Path;
use std::process::ExitCode;
use std::time::{Duration, Instant};

use graph_model::{GraphModel, ROWS, WIDTH};
use vllm_sys::dist::{run_ranks, GraphInputs, ProcessGroup, TpCommunicator};
use vllm_sys::{cuda, library, DType, Device, Error, Graph, GraphPool, Result, Stream, Tensor};

const DEVICES: [i32; 2] = [0, 1];
/// One all-reduce after the attention or GDN and one after the MoE.
const LAYERS: usize = 80;
/// Bytes one KV block of the FP8-KV routes with DFlash2 takes per rank.
const KV_BLOCK: f64 = 13_271_040.0;
const WARM_UP: usize = 30;
const STEPS: usize = 300;
/// Short-lived tensors per graph for the memory figures, in KiB. The stand-in
/// alone allocates less than 1 MiB at a time, which only uses the allocator's
/// 2 MiB segments.
const SCRATCH: [i64; 5] = [1_500, 26_000, 3_100, 13_000, 7_300];

struct Settings {
    kernel_dir: OsString,
    expandable: bool,
    requests: i64,
}

fn settings() -> Option<Settings> {
    let mut args = std::env::args_os().skip(1);
    let kernel_dir = args.next()?;
    let expandable = match args.next()?.to_str()? {
        "plain" => false,
        "expandable" => true,
        _ => return None,
    };
    let requests = args.next()?.to_str()?.parse().ok()?;
    Some(Settings {
        kernel_dir,
        expandable,
        requests,
    })
}

/// A graph per size, largest first, all in one pool; the timed one is that
/// with [`ROWS`] rows per request.
struct Graphs {
    timed: Graph,
    /// Hold their share of the pool while it is measured.
    _others: Vec<Graph>,
    capture: Duration,
    /// Device memory the captures took: segments of the pool, and what the
    /// driver keeps for the graphs themselves.
    pool_bytes: i64,
    driver_bytes: i64,
}

struct Probe<'a> {
    group: &'a ProcessGroup,
    comm: TpCommunicator,
    model: GraphModel,
    settings: &'a Settings,
    /// Captures run on it, and the warm-up before them.
    stream: Stream,
    input: Tensor,
    output: Tensor,
}

impl Probe<'_> {
    fn device(&self) -> i32 {
        self.comm.device()
    }

    /// Bytes the allocator has reserved, and bytes in use on the device beyond
    /// them.
    fn used_bytes(&self) -> Result<(i64, i64)> {
        cuda::synchronize(self.device())?;
        cuda::empty_cache()?;
        cuda::host_empty_cache()?;
        let info = cuda::mem_get_info(self.device())?;
        let reserved = cuda::memory_stats(self.device())?.reserved_bytes;
        Ok((reserved, info.total_bytes - info.free_bytes - reserved))
    }

    fn step(&self) -> Result<()> {
        let output = self.model.forward(Some(&self.comm), &self.input)?;
        self.model.copy(&self.output, &output)
    }

    /// Allocates [`SCRATCH`] in turn, two alive at a time.
    fn scratch(&self) -> Result<()> {
        let mut alive = VecDeque::new();
        for kib in SCRATCH {
            let bytes = kib * 1024 * self.settings.requests;
            alive.push_back(Tensor::empty(
                &[bytes],
                DType::I8,
                Device::Cuda(self.device()),
            )?);
            if alive.len() == 2 {
                alive.pop_front();
            }
        }
        Ok(())
    }

    fn capture(&self, inputs: GraphInputs, scratch: bool, warm_up: bool) -> Result<Graphs> {
        let timed_rows = ROWS * self.settings.requests;
        let mut sizes: Vec<i64> = (1..=2 * self.settings.requests).map(|i| i * ROWS).collect();
        sizes.reverse();
        sizes.extend([4, 2, 1]);
        let pool = GraphPool::new(self.stream)?;
        if warm_up {
            let _current = pool.stream().guard()?;
            self.step()?;
        }
        let before = self.used_bytes()?;
        let start = Instant::now();
        let captures = || {
            self.comm.graph_capture(self.group, inputs, &pool, || {
                let mut timed = None;
                let mut others = Vec::new();
                for &rows in &sizes {
                    let is_timed = rows == timed_rows;
                    let input = if is_timed {
                        self.input.shallow_clone()?
                    } else {
                        self.model.input(rows, 0)?
                    };
                    let (graph, ()) = pool.capture(&[&input, &self.output], || {
                        if scratch {
                            self.scratch()?;
                        }
                        let output = self.model.forward(Some(&self.comm), &input)?;
                        if is_timed {
                            self.model.copy(&self.output, &output)?;
                        }
                        Ok(())
                    })?;
                    if is_timed {
                        timed = Some(graph);
                    } else {
                        others.push(graph);
                    }
                }
                let timed = timed.ok_or_else(|| Error::new("no graph to time"))?;
                Ok((timed, others))
            })
        };
        let (timed, others) = match inputs {
            GraphInputs::Registered => cuda::without_expandable_segments(captures)?,
            GraphInputs::Copied => captures()?,
        };
        let capture = start.elapsed();
        let after = self.used_bytes()?;
        Ok(Graphs {
            timed,
            _others: others,
            capture,
            pool_bytes: after.0 - before.0,
            driver_bytes: after.1 - before.1,
        })
    }

    /// Milliseconds until the device has finished `work`, of [`STEPS`] rounds
    /// in which the ways take turns.
    fn time(&self, ways: &[(&str, &dyn Fn() -> Result<()>)]) -> Result<Vec<Vec<f64>>> {
        let mut times = vec![Vec::with_capacity(STEPS); ways.len()];
        for round in 0..WARM_UP + STEPS {
            for (i, (_, work)) in ways.iter().enumerate() {
                cuda::synchronize(self.device())?;
                let start = Instant::now();
                work()?;
                cuda::synchronize(self.device())?;
                if round >= WARM_UP {
                    times[i].push(start.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        for t in &mut times {
            t.sort_by(f64::total_cmp);
        }
        Ok(times)
    }
}

fn run(settings: &Settings, group: &ProcessGroup) -> Result<()> {
    let segments = if settings.expandable { "True" } else { "False" };
    cuda::set_allocator_settings(&format!("expandable_segments:{segments}"))?;
    library::load_reference_libraries(Path::new(library::DEFAULT_SITE_PACKAGES))?;
    let device = DEVICES[group.rank()];
    cuda::set_device(device)?;
    let rows = ROWS * settings.requests;
    let model = GraphModel::new(
        device,
        group.rank(),
        LAYERS,
        Path::new(&settings.kernel_dir),
    )?;
    let probe = Probe {
        group,
        comm: TpCommunicator::new(group, &DEVICES)?,
        input: model.input(rows, 1)?,
        output: Tensor::empty(&[rows, 2 * WIDTH], DType::F16, Device::Cuda(device))?,
        model,
        settings,
        stream: Stream::from_pool(device, 0)?,
    };
    probe.step()?;
    let cold = probe.capture(GraphInputs::Copied, false, false)?.pool_bytes;

    let report = |line: String| {
        if group.rank() == 0 {
            println!(
                "expandable={segments}\trequests={}\t{line}",
                settings.requests
            );
        }
    };
    report(format!(
        "memory\tcopied, no warm-up\tpool {:.1} MiB",
        cold as f64 / 1048576.0
    ));
    let ways = [
        ("registered", GraphInputs::Registered),
        ("copied", GraphInputs::Copied),
    ];
    for scratch in [true, false] {
        // What the driver sets up once in a process is not a graph's cost.
        for (_, inputs) in ways {
            probe.capture(inputs, scratch, true)?;
        }
        for order in [[0, 1], [1, 0]] {
            for (name, inputs) in order.map(|i| ways[i]) {
                let graphs = probe.capture(inputs, scratch, true)?;
                let mib = |bytes: i64| bytes as f64 / 1048576.0;
                report(format!(
                    "memory\t{name}\tscratch={scratch}\tpool {:.1} MiB\tdriver {:.1} MiB\t\
                     together {:.2} KV blocks\tcaptured in {:.0} ms",
                    mib(graphs.pool_bytes),
                    mib(graphs.driver_bytes),
                    (graphs.pool_bytes + graphs.driver_bytes) as f64 / KV_BLOCK,
                    graphs.capture.as_secs_f64() * 1e3
                ));
            }
        }
    }

    // Two pools need a stream each.
    let registered = probe.capture(GraphInputs::Registered, false, true)?;
    let probe = Probe {
        stream: Stream::from_pool(device, 0)?,
        ..probe
    };
    let copied = probe.capture(GraphInputs::Copied, false, true)?;
    let ways: [(&str, &dyn Fn() -> Result<()>); 3] = [
        ("eager", &|| probe.step()),
        ("registered", &|| registered.timed.replay()),
        ("copied", &|| copied.timed.replay()),
    ];
    let times = probe.time(&ways)?;
    for ((name, _), t) in ways.iter().zip(&times) {
        let at = |q: usize| t[(t.len() - 1) * q / 100];
        report(format!(
            "time\t{name}\tmedian {:.3} ms\tp10 {:.3}\tp90 {:.3}",
            at(50),
            at(10),
            at(90)
        ));
    }
    cuda::synchronize(device)
}

fn main() -> ExitCode {
    let Some(settings) = settings() else {
        eprintln!("usage: graph_probe <kernel-dir> <plain|expandable> <requests>");
        return ExitCode::from(2);
    };
    let args: Vec<OsString> = std::env::args_os().skip(1).collect();
    match run_ranks(2, &args, |group| run(&settings, group)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
