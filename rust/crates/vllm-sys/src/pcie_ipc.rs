// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).
//
// The workspace, the choice of a launch configuration and its tuning are ported
// from FlashInfer 0.7.3 (github.com/flashinfer-ai/flashinfer,
// flashinfer/comm/pcie_ipc_ar.py, pcie_ipc_policy.py and pcie_ipc_tuning.py),
// Copyright (c) 2026 by FlashInfer team, Apache-2.0.

//! FlashInfer's all-reduce over PCIe and CUDA IPC, the first backend of the TP
//! group in mode `fast` (`VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=1`,
//! `flashinfer_pcie_ipc_all_reduce.py`).
//!
//! Every rank holds a slab of device memory that its peer has mapped. A call
//! writes the input into the peer's slab, waits until the peer's input has
//! come into the own one and adds the two. The kernels wait for each other
//! without a time limit: all ranks make the same calls in the same order with
//! the same [`LaunchConfig`].
//!
//! The kernel's grid and block size do not change the result, only the time.
//! [`PcieIpcAllReduce::new`] measures the best one for each number of rows the
//! CUDA graphs run with, as the reference does. That takes a fraction of a
//! second, so the port does it at every start and has no file for the result.
//!
//! A process sets this up once. The mapping of a peer's slab stays until the
//! process ends, as in the reference: `_C_custom_ar` has no call that closes
//! it, and a second set-up fails with "resource already mapped".
//!
//! Only two ranks are ported. The reference's further variants and its look at
//! the PCIe topology are for four and eight.

use std::cell::{Cell, RefCell};
use std::fmt;

use half::f16;

use crate::cuda;
use crate::dist::{create_shared_buffer, free_shared_buffer, ProcessGroup};
use crate::error::{Error, Result};
use crate::flashinfer::{self, FlashInferModule, SM75_ENABLE_PDL};
use crate::graph::GraphPool;
use crate::stream::{EventOptions, Stream};
use crate::tensor::{DType, Device, Tensor};
use crate::tvm::{TvmArg, TvmFunction, TvmValue};

/// The ranks this backend is ported for.
const WORLD_SIZE: usize = 2;
/// `PACK_BYTES`: the kernels address whole packs of 16 bytes.
const PACK_BYTES: i64 = 16;
/// `AR_MAX_BLOCKS`: the blocks the workspace has room for.
const MAX_BLOCKS: i64 = 128;

/// `TUNE_BLOCKS` and `TUNE_THREADS`: the grids and block sizes to measure.
const TUNE_BLOCKS: [i64; 10] = [1, 2, 4, 8, 12, 16, 32, 64, 96, 128];
const TUNE_THREADS: [i64; 5] = [64, 128, 256, 512, 1024];
/// `TUNE_RANK_ROUNDS`: how often the first pass times each configuration.
const TUNE_ROUNDS: usize = 3;
/// `TUNE_SURVIVORS`: how many configurations the second pass measures.
const TUNE_SURVIVORS: usize = 48;
/// `TUNE_WARMUP` and `TUNE_REPEAT`: the calls of the second pass for each.
const TUNE_WARMUP: usize = 10;
const TUNE_REPEAT: usize = 50;
/// `INIT_MAX_VALUE`: the inputs of the tuning are whole numbers below this, so
/// that their sum is exact.
const TUNE_VALUES: u32 = 16;
/// Keeps the device busy until the host has launched a graph to be timed
/// (`_CUDA_GRAPH_DELAY_MICRO_SECS`), in cycles of a clock below 2 GHz.
const DELAY_CYCLES: i64 = 200_000;

/// `IpcVariant` for two ranks: the kernel to run.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Variant {
    /// Writes the input into the peer's slab as it is.
    Unstaged = 0,
    /// Copies it within the own memory first.
    Staged = 1,
}

/// `IpcLaunchConfig`: the kernel with its grid. The order is that of the
/// reference's tactics.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct LaunchConfig {
    pub variant: Variant,
    pub blocks: i64,
    pub threads: i64,
}

/// `get_pcie_ipc_launch_config` for two ranks: the configuration of a shape
/// that nobody measured. The tuning keeps it unless another one is faster.
const SEED: LaunchConfig = LaunchConfig {
    variant: Variant::Unstaged,
    blocks: 16,
    threads: 128,
};

/// `candidate_tactics` for two ranks.
fn candidates() -> Vec<LaunchConfig> {
    let mut all = Vec::with_capacity(2 * TUNE_BLOCKS.len() * TUNE_THREADS.len());
    for variant in [Variant::Unstaged, Variant::Staged] {
        for blocks in TUNE_BLOCKS {
            for threads in TUNE_THREADS {
                all.push(LaunchConfig {
                    variant,
                    blocks,
                    threads,
                });
            }
        }
    }
    all
}

/// The configurations the second pass measures: the seed, then the fastest of
/// `timed` by the first pass.
fn survivors(mut timed: Vec<(f32, LaunchConfig)>) -> Vec<LaunchConfig> {
    timed.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    std::iter::once(SEED)
        .chain(timed.into_iter().take(TUNE_SURVIVORS).map(|(_, c)| c))
        .collect()
}

/// The first of the fastest configurations.
fn fastest(timed: &[(f32, LaunchConfig)]) -> Option<LaunchConfig> {
    let mut best: Option<(f32, LaunchConfig)> = None;
    for &(time, config) in timed {
        match best {
            Some((least, _)) if time >= least => {}
            _ => best = Some((time, config)),
        }
    }
    best.map(|(_, config)| config)
}

/// `round_to_nearest_bucket`: the entry of `tuned`, whose rows ascend, that a
/// call with `rows` rows uses. The largest up to `rows`, else the first.
fn bucket(tuned: &[(i64, LaunchConfig)], rows: i64) -> Option<LaunchConfig> {
    (tuned.iter().rev())
        .find(|&&(measured, _)| measured <= rows)
        .or_else(|| tuned.first())
        .map(|&(_, config)| config)
}

/// The whole number at place `i` of the tuning input of `rank`. Zeros are
/// among them on purpose: the kernels treat a zero in the payload specially.
fn tune_value(rank: usize, i: usize) -> u32 {
    let mixed = (i as u32)
        .wrapping_add((rank as u32 + 1).wrapping_mul(0x9E37_79B9))
        .wrapping_mul(0x85EB_CA6B);
    (mixed ^ (mixed >> 15)) % TUNE_VALUES
}

/// `numel` halves, given by the whole number `value` at every place.
fn halves(numel: usize, value: impl Fn(usize) -> u32) -> Vec<f16> {
    (0..numel).map(|i| f16::from_f32(value(i) as f32)).collect()
}

/// `PcieIpcAllReduceWorkspace` of one rank for tensors of `hidden` columns,
/// with the conditions of `FlashInferPcieIpcAllReduce` on what it takes.
pub struct PcieIpcAllReduce {
    handle: i64,
    /// This rank's slab, which the kernels of both ranks write.
    slab: u64,
    rank: usize,
    device: i32,
    hidden: i64,
    max_numel: i64,
    launch: TvmFunction,
    dispose: TvmFunction,
    /// The measured configuration for each number of rows, ascending.
    tuned: RefCell<Vec<(i64, LaunchConfig)>>,
    /// The stream of the last call; see [`PcieIpcAllReduce::order`].
    stream: Cell<Option<Stream>>,
}

impl PcieIpcAllReduce {
    /// `FlashInferPcieIpcAllReduce.setup`: the workspace for FP16 tensors of
    /// `hidden` columns and up to the largest of `rows` rows, with the launch
    /// configuration for each of them measured. All ranks of `group` call it
    /// together, each on its current device.
    pub fn new(group: &ProcessGroup, device: i32, hidden: i64, rows: &[i64]) -> Result<Self> {
        let world_size = group.world_size();
        if world_size != WORLD_SIZE {
            return Err(Error::new(format!(
                "the all-reduce over PCIe IPC is ported for {WORLD_SIZE} ranks, not {world_size}"
            )));
        }
        cuda::require_current_device(device, "PCIe IPC all-reduce")?;
        let mut rows = rows.to_vec();
        rows.sort_unstable();
        rows.dedup();
        let (Some(&least), Some(&most)) = (rows.first(), rows.last()) else {
            return Err(Error::new("no numbers of rows for the PCIe IPC all-reduce"));
        };
        let max_numel = most
            .checked_mul(hidden)
            .ok_or_else(|| Error::new("PCIe IPC all-reduce: too many elements"))?;
        if least < 1 || !admits(least * hidden) || rows.iter().any(|r| !admits(r * hidden)) {
            return Err(Error::new(format!(
                "the all-reduce over PCIe IPC does not take {rows:?} rows of {hidden}"
            )));
        }
        // A different layout on a peer would put its input in the wrong place.
        let agreed = [hidden, max_numel, rows.len() as i64];
        for value in agreed {
            let all = group.all_gather_u64(value.unsigned_abs())?;
            if all.iter().any(|&other| other != value.unsigned_abs()) {
                return Err(Error::new(format!(
                    "the ranks set up different PCIe IPC all-reduces: {all:?}"
                )));
            }
        }

        let module = flashinfer::load(FlashInferModule::PcieIpcComm)?;
        let elem_size = DType::F16.size_in_bytes() as i64;
        let size = int(
            module.function("pcie_ipc_workspace_size")?.call(&[
                TvmArg::Int(WORLD_SIZE as i64),
                TvmArg::Int(max_numel),
                TvmArg::Int(elem_size),
                TvmArg::Int(MAX_BLOCKS),
            ])?,
            "pcie_ipc_workspace_size",
        )?;
        let init = module.function("pcie_ipc_init")?;
        let launch = module.function("pcie_ipc_all_reduce")?;
        let dispose = module.function("pcie_ipc_dispose")?;
        let rank = group.rank();
        let slabs = create_shared_buffer(group, size)?;
        let pointers = slabs
            .iter()
            .map(|&p| i64::try_from(p).map_err(|_| Error::new("device pointer does not fit int")))
            .collect::<Result<Vec<i64>>>()?;
        let handle = int(
            init.call(&[
                TvmArg::IntArray(&pointers),
                TvmArg::Int(rank as i64),
                TvmArg::Int(max_numel),
                TvmArg::Int(elem_size),
                TvmArg::Int(MAX_BLOCKS),
            ])?,
            "pcie_ipc_init",
        )?;
        let this = Self {
            handle,
            slab: slabs[rank],
            rank,
            device,
            hidden,
            max_numel,
            launch,
            dispose,
            tuned: RefCell::new(Vec::with_capacity(rows.len())),
            stream: Cell::new(None),
        };
        // Every rank zeroes its slab in pcie_ipc_init, and none may write into
        // a peer's before that.
        cuda::synchronize(device)?;
        group.all_gather(&[])?;

        let mut tuned = Vec::with_capacity(rows.len());
        for &rows in &rows {
            tuned.push((rows, this.tune(group, rows)?));
        }
        *this.tuned.borrow_mut() = tuned;
        cuda::synchronize(device)?;
        this.rebind();
        Ok(this)
    }

    /// The measured launch configurations, by their number of rows.
    pub fn tuned(&self) -> Vec<(i64, LaunchConfig)> {
        self.tuned.borrow().clone()
    }

    /// `should_use`: whether this backend takes `input`. The answer hangs on
    /// the shape alone, so that all ranks give the same.
    pub fn takes(&self, input: &Tensor) -> Result<bool> {
        if input.dtype()? != DType::F16 || input.device()? != Device::Cuda(self.device) {
            return Ok(false);
        }
        let sizes = input.sizes()?;
        let [rows, hidden] = sizes[..] else {
            return Ok(false);
        };
        let numel = rows * hidden;
        Ok(hidden == self.hidden
            && numel <= self.max_numel
            && admits(numel)
            && input.is_contiguous()?)
    }

    /// The sum of the ranks' `input`, which [`PcieIpcAllReduce::takes`], in a
    /// new tensor. Runs on the current stream.
    pub fn all_reduce(&self, input: &Tensor) -> Result<Tensor> {
        let rows = input.sizes()?.first().copied().unwrap_or(0);
        let config = bucket(&self.tuned.borrow(), rows)
            .ok_or_else(|| Error::new("the PCIe IPC all-reduce is not tuned yet"))?;
        self.all_reduce_with(input, config)
    }

    /// [`PcieIpcAllReduce::all_reduce`] with a launch configuration of the
    /// caller's, the same on all ranks.
    pub fn all_reduce_with(&self, input: &Tensor, config: LaunchConfig) -> Result<Tensor> {
        self.order()?;
        let output = Tensor::empty(&input.sizes()?, DType::F16, Device::Cuda(self.device))?;
        self.launch(input, &output, config)?;
        Ok(output)
    }

    /// `capture()`: runs `work`, which captures CUDA graphs, with what ran
    /// before and after it done. The kernels in a graph keep to no stream that
    /// this object could know.
    pub(crate) fn capture<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        cuda::synchronize(self.device)?;
        self.rebind();
        let result = work();
        cuda::synchronize(self.device)?;
        self.rebind();
        result
    }

    /// `rebind_stream()`: the next call may come from any stream, for the
    /// device is done with the calls so far.
    fn rebind(&self) {
        self.stream.set(None);
    }

    /// `_check_stream()`: the kernels count their calls in the slabs, so one
    /// must end before the next begins. The reference refuses a call from
    /// another stream than the last; here it waits for the last one.
    fn order(&self) -> Result<()> {
        let current = Stream::current(self.device)?;
        // Recorded, not run.
        if current.is_capturing()? {
            return Ok(());
        }
        if let Some(last) = self.stream.replace(Some(current)) {
            if last != current {
                current.wait_stream(last)?;
            }
        }
        Ok(())
    }

    fn launch(&self, input: &Tensor, output: &Tensor, config: LaunchConfig) -> Result<()> {
        self.launch.call(&[
            TvmArg::Int(self.handle),
            TvmArg::Tensor(input),
            TvmArg::Tensor(output),
            TvmArg::Int(config.blocks),
            TvmArg::Int(config.threads),
            TvmArg::Int(config.variant as i64),
            TvmArg::Bool(SM75_ENABLE_PDL),
        ])?;
        Ok(())
    }

    /// `tune()` for one shape: the fastest configuration among those that add
    /// up right. All ranks come to the same one.
    fn tune(&self, group: &ProcessGroup, rows: i64) -> Result<LaunchConfig> {
        let sizes = [rows, self.hidden];
        let device = Device::Cuda(self.device);
        let numel = usize::try_from(rows * self.hidden).map_err(|_| Error::new("tuning shape"))?;
        let input =
            Tensor::from_slice(&halves(numel, |i| tune_value(self.rank, i)), &sizes, device)?;
        let expected = halves(numel, |i| {
            (0..WORLD_SIZE).map(|rank| tune_value(rank, i)).sum()
        });
        let output = Tensor::empty(&sizes, DType::F16, device)?;

        let configs: Vec<LaunchConfig> = std::iter::once(SEED).chain(candidates()).collect();
        let right = self.verify(group, &configs, &input, &output, &expected)?;
        if !right[0] {
            return Err(Error::new(format!(
                "the all-reduce over PCIe IPC gives a wrong sum for {rows} rows of {}",
                self.hidden
            )));
        }
        let times = self.rank_by_time(group, &configs, &input, &output)?;
        // The seed is among the candidates as well.
        let timed = (configs.iter().zip(times).zip(right).skip(1))
            .filter(|&(_, right)| right)
            .map(|((&config, time), _)| (time, config))
            .collect();
        self.measure(group, &survivors(timed), &input, &output)
    }

    /// Which of `configs` give the `expected` sum on every rank. The fastest
    /// wrong kernel would win otherwise: one that does not wait for its peer.
    fn verify(
        &self,
        group: &ProcessGroup,
        configs: &[LaunchConfig],
        input: &Tensor,
        output: &Tensor,
        expected: &[f16],
    ) -> Result<Vec<bool>> {
        // What a kernel leaves out must not look like the sum before it.
        let nan = vec![f16::NAN; expected.len()];
        let mut right = Vec::with_capacity(configs.len());
        for &config in configs {
            output.write(&nan)?;
            self.order()?;
            self.launch(input, output, config)?;
            right.push(u8::from(output.to_vec::<f16>()? == expected));
        }
        let all = group.all_gather(&right)?;
        Ok((0..configs.len())
            .map(|i| all.iter().all(|rank| rank.get(i) == Some(&1)))
            .collect())
    }

    /// The first pass: the least time of a call with each of `configs` in
    /// milliseconds, on the rank where it takes longest. Every other round
    /// runs backwards, so that none always follows the same one.
    fn rank_by_time(
        &self,
        group: &ProcessGroup,
        configs: &[LaunchConfig],
        input: &Tensor,
        output: &Tensor,
    ) -> Result<Vec<f32>> {
        let stream = Stream::current(self.device)?;
        self.order()?;
        let mut spans = Vec::with_capacity(TUNE_ROUNDS * configs.len());
        for round in 0..TUNE_ROUNDS {
            for i in 0..configs.len() {
                let i = if round % 2 == 0 {
                    i
                } else {
                    configs.len() - 1 - i
                };
                let start = stream.record_event(TIMED)?;
                self.launch(input, output, configs[i])?;
                spans.push((i, start, stream.record_event(TIMED)?));
            }
        }
        cuda::synchronize(self.device)?;
        let mut times = vec![f32::INFINITY; configs.len()];
        for (i, start, end) in &spans {
            times[*i] = times[*i].min(start.elapsed_ms(end)?);
        }
        slowest_rank(group, &times)
    }

    /// The second pass (`AutoTuner.choose_one`): a graph of many calls for
    /// each of `configs`, for the graphs are what the configuration is for.
    fn measure(
        &self,
        group: &ProcessGroup,
        configs: &[LaunchConfig],
        input: &Tensor,
        output: &Tensor,
    ) -> Result<LaunchConfig> {
        let pool = GraphPool::new(Stream::from_pool(self.device, 0)?)?;
        let stream = pool.stream();
        cuda::synchronize(self.device)?;
        self.rebind();
        let mut times = Vec::with_capacity(configs.len());
        for &config in configs {
            let run = |calls: usize| -> Result<()> {
                (0..calls).try_for_each(|_| self.launch(input, output, config))
            };
            {
                let _current = stream.guard()?;
                run(TUNE_WARMUP)?;
            }
            let (graph, ()) = pool.capture(&[input, output], || run(TUNE_REPEAT))?;
            let _current = stream.guard()?;
            stream.synchronize()?;
            cuda::sleep(DELAY_CYCLES)?;
            let start = stream.record_event(TIMED)?;
            graph.replay()?;
            let end = stream.record_event(TIMED)?;
            stream.synchronize()?;
            times.push(start.elapsed_ms(&end)? / TUNE_REPEAT as f32);
        }
        let times = mean_over_ranks(group, &times)?;
        let timed: Vec<_> = times.into_iter().zip(configs.iter().copied()).collect();
        fastest(&timed).ok_or_else(|| Error::new("nothing to tune the PCIe IPC all-reduce with"))
    }
}

/// `torch.cuda.Event(enable_timing=True)`.
const TIMED: EventOptions = EventOptions {
    enable_timing: true,
    blocking: false,
};

/// `_admits` for two ranks: whole packs, at least one for each rank.
fn admits(numel: i64) -> bool {
    let pack = PACK_BYTES / DType::F16.size_in_bytes() as i64;
    numel % pack == 0 && numel >= pack * WORLD_SIZE as i64
}

/// Every rank's `times`, in rank order.
fn gather_times(group: &ProcessGroup, times: &[f32]) -> Result<Vec<Vec<f32>>> {
    let bytes: Vec<u8> = times.iter().flat_map(|t| t.to_le_bytes()).collect();
    (group.all_gather(&bytes)?.iter())
        .map(|bytes| {
            if bytes.len() != 4 * times.len() {
                return Err(Error::new("the ranks measured different configurations"));
            }
            Ok((bytes.chunks_exact(4))
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect())
        })
        .collect()
}

/// `reduce_timings`: a call lasts as long as on its slowest rank.
fn slowest_rank(group: &ProcessGroup, times: &[f32]) -> Result<Vec<f32>> {
    let all = gather_times(group, times)?;
    Ok((0..times.len())
        .map(|i| all.iter().fold(0.0, |most: f32, rank| most.max(rank[i])))
        .collect())
}

/// The mean over the ranks, as the reference's autotuner takes it.
fn mean_over_ranks(group: &ProcessGroup, times: &[f32]) -> Result<Vec<f32>> {
    let all = gather_times(group, times)?;
    Ok((0..times.len())
        .map(|i| all.iter().map(|rank| rank[i]).sum::<f32>() / all.len() as f32)
        .collect())
}

fn int(value: TvmValue, name: &str) -> Result<i64> {
    match value {
        TvmValue::Int(v) => Ok(v),
        other => Err(Error::new(format!("{name} returned {other:?}"))),
    }
}

impl Drop for PcieIpcAllReduce {
    /// `destroy()` without its barriers, which a rank that fails would leave
    /// the others waiting in: like [`crate::dist::CustomAllReduce`], this
    /// frees its slab while the peer may still have it mapped. The peer does
    /// not use it any more. Errors cannot be reported from drop.
    fn drop(&mut self) {
        let _ = cuda::synchronize(self.device);
        let _ = self.dispose.call(&[TvmArg::Int(self.handle)]);
        let _ = free_shared_buffer(self.slab);
    }
}

impl fmt::Debug for PcieIpcAllReduce {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PcieIpcAllReduce")
            .field("rank", &self.rank)
            .field("device", &self.device)
            .field("hidden", &self.hidden)
            .field("max_numel", &self.max_numel)
            .field("tuned", &self.tuned.borrow())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(variant: Variant, blocks: i64, threads: i64) -> LaunchConfig {
        LaunchConfig {
            variant,
            blocks,
            threads,
        }
    }

    #[test]
    fn tuning_inputs_hold_every_value_and_differ_between_the_ranks() {
        let of = |rank| (0..16_384).map(move |i| tune_value(rank, i));
        for rank in 0..WORLD_SIZE {
            let mut seen = [0_u32; TUNE_VALUES as usize];
            of(rank).for_each(|v| seen[v as usize] += 1);
            assert!(seen.iter().all(|&n| n > 500), "{seen:?}");
        }
        assert!(of(0).zip(of(1)).filter(|(a, b)| a != b).count() > 10_000);
    }

    #[test]
    fn candidates_are_the_references_for_two_ranks() {
        let all = candidates();
        assert_eq!(all.len(), 100);
        assert_eq!(all[0], config(Variant::Unstaged, 1, 64));
        assert_eq!(all[1], config(Variant::Unstaged, 1, 128));
        assert_eq!(all[99], config(Variant::Staged, 128, 1024));
        assert!(all.windows(2).all(|w| w[0] < w[1]));
        assert!(all.contains(&SEED));
    }

    #[test]
    fn the_seed_and_the_fastest_go_into_the_second_pass() {
        let timed: Vec<_> = (candidates().into_iter().enumerate())
            .map(|(i, c)| (((i * 37) % 100 / 2) as f32, c))
            .collect();
        let kept = survivors(timed.clone());
        assert_eq!(kept.len(), 1 + TUNE_SURVIVORS);
        assert_eq!(kept[0], SEED);
        let time = |c: LaunchConfig| timed.iter().find(|t| t.1 == c).unwrap().0;
        for pair in kept[1..].windows(2) {
            assert!((time(pair[0]), pair[0]) < (time(pair[1]), pair[1]));
        }
        let slowest = time(kept[TUNE_SURVIVORS]);
        assert!(timed
            .iter()
            .all(|t| kept[1..].contains(&t.1) || t.0 >= slowest));
    }

    #[test]
    fn a_tie_goes_to_the_earlier_configuration() {
        let [a, b, c] = [1, 2, 4].map(|n| config(Variant::Staged, n, 64));
        assert_eq!(fastest(&[(2.0, a), (1.0, b), (1.0, c)]), Some(b));
        assert_eq!(fastest(&[(1.0, SEED), (1.0, b)]), Some(SEED));
        assert_eq!(fastest(&[]), None);
    }

    #[test]
    fn rows_without_a_measurement_take_the_next_one_below() {
        let [a, b] = [8, 32].map(|n| config(Variant::Staged, n, 64));
        let tuned = [(8, a), (16, b)];
        for (rows, expected) in [(1, a), (7, a), (8, a), (15, a), (16, b), (40, b)] {
            assert_eq!(bucket(&tuned, rows), Some(expected), "{rows} rows");
        }
        assert_eq!(bucket(&[], 8), None);
    }

    #[test]
    fn payloads_are_whole_packs_with_one_for_each_rank() {
        assert!(admits(16) && admits(24) && admits(2048));
        assert!(!admits(8) && !admits(0) && !admits(20));
    }
}
