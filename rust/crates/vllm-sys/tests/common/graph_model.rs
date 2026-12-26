// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! A small stand-in for a decode step, for the CUDA graph tests and
//! `examples/graph_probe.rs`: per layer a cuBLAS product in FP16, the TP
//! all-reduce of its result and a Triton kernel that adds it to the FP32
//! residual; at the end an NCCL all-gather. Sizes are those of a decode step
//! of the route: 8 rows per request, width 2048.

use std::path::Path;

use half::f16;
use vllm_sys::cubin::KernelArg;
use vllm_sys::dist::TpCommunicator;
use vllm_sys::triton::{TritonKernel, TritonMetadata};
use vllm_sys::{Arg, DType, Device, Operator, Result, Tensor, Value};

/// `num_speculative_tokens` + 1.
pub const ROWS: i64 = 8;
pub const WIDTH: i64 = 2048;
/// Elements per program of the kernel in `golden/triton_reference.py`.
const BLOCK: i64 = 256;
/// The kernel adds `shift - 2**40`.
const NO_SHIFT: i64 = 1 << 40;

pub struct GraphModel {
    device: i32,
    layers: usize,
    pub add: TritonKernel,
    weights: Vec<Tensor>,
    mm: Operator,
    to: Operator,
    copy: Operator,
}

fn tensor(mut values: Vec<Value>) -> Tensor {
    match values.pop() {
        Some(Value::Tensor(t)) if values.is_empty() => t,
        other => panic!("expected one tensor, got {other:?}"),
    }
}

/// Reproducible values in (-1, 1) (SplitMix64).
fn noise(seed: u64, n: i64) -> impl Iterator<Item = f32> {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (0..n).map(move |_| {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    })
}

/// The kernel that `golden/triton_reference.py` wrote to `dir`:
/// `out = x * alpha + y * beta + (shift - 2**40)`.
pub fn load_kernel(device: i32, dir: &Path) -> Result<TritonKernel> {
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
    let metadata = String::from_utf8(read("k.json")).unwrap();
    TritonKernel::load(
        device,
        &read("k.cubin"),
        TritonMetadata::from_json(&metadata)?,
    )
}

/// `x * 0.5 + y * 1.25` into a new tensor.
pub fn add(kernel: &TritonKernel, x: &Tensor, y: &Tensor) -> Result<Tensor> {
    let n = x.numel()?;
    let out = Tensor::empty(&x.sizes()?, DType::F32, x.device()?)?;
    kernel.launch(
        [u32::try_from((n + BLOCK - 1) / BLOCK).unwrap(), 1, 1],
        &[
            KernelArg::Tensor(x),
            KernelArg::Tensor(y),
            KernelArg::Tensor(&out),
            KernelArg::I32(i32::try_from(n).unwrap()),
            KernelArg::F32(0.5),
            KernelArg::F16(f16::from_f32(1.25)),
            KernelArg::I64(NO_SHIFT),
        ],
    )?;
    Ok(out)
}

impl GraphModel {
    pub fn new(device: i32, rank: usize, layers: usize, kernel_dir: &Path) -> Result<Self> {
        let weights = (0..4)
            .map(|i| {
                let values: Vec<f16> = noise(1000 * rank as u64 + i, WIDTH * WIDTH)
                    .map(|v| f16::from_f32(v * 0.02))
                    .collect();
                Tensor::from_slice(&values, &[WIDTH, WIDTH], Device::Cuda(device))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            device,
            layers,
            add: load_kernel(device, kernel_dir)?,
            weights,
            mm: Operator::find("aten::mm", "")?,
            to: Operator::find("aten::to", "dtype")?,
            copy: Operator::find("aten::copy_", "")?,
        })
    }

    /// The same input on every rank, as after the embedding's all-reduce.
    pub fn input(&self, rows: i64, seed: u64) -> Result<Tensor> {
        let values: Vec<f32> = noise(seed, rows * WIDTH).collect();
        Tensor::from_slice(&values, &[rows, WIDTH], Device::Cuda(self.device))
    }

    /// `dst.copy_(src)`.
    pub fn copy(&self, dst: &Tensor, src: &Tensor) -> Result<()> {
        self.copy
            .call(&[Arg::Tensor(dst), Arg::Tensor(src), Arg::Bool(false)])?;
        Ok(())
    }

    pub fn half(&self, x: &Tensor) -> Result<Tensor> {
        Ok(tensor(self.to.call(&[
            Arg::Tensor(x),
            Arg::ScalarType(DType::F16),
            Arg::Bool(false),
            Arg::Bool(false),
            Arg::None,
        ])?))
    }

    /// FP16, `[rows, ranks * WIDTH]`. Without a communicator there is no
    /// collective.
    pub fn forward(&self, comm: Option<&TpCommunicator>, x: &Tensor) -> Result<Tensor> {
        self.forward_with_gaps(comm, x, &mut |_| Ok(None))
    }

    /// The forward with something else after every layer: `gap` takes the
    /// layer's result and returns what the next one works on, if it is not
    /// that.
    pub fn forward_with_gaps(
        &self,
        comm: Option<&TpCommunicator>,
        x: &Tensor,
        gap: &mut dyn FnMut(&Tensor) -> Result<Option<Tensor>>,
    ) -> Result<Tensor> {
        let mut x = x.shallow_clone()?;
        for layer in 0..self.layers {
            let weight = &self.weights[layer % self.weights.len()];
            let y = tensor(
                self.mm
                    .call(&[Arg::Tensor(&self.half(&x)?), Arg::Tensor(weight)])?,
            );
            let y = match comm {
                Some(comm) => comm.all_reduce(&y)?,
                None => y,
            };
            x = add(&self.add, &x, &y)?;
            if let Some(next) = gap(&x)? {
                x = next;
            }
        }
        let x = self.half(&x)?;
        match comm {
            Some(comm) => comm.all_gather(&x, -1),
            None => Ok(x),
        }
    }
}
