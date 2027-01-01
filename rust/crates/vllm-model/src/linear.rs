// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The projections of a model as the checkpoint's quantization makes them:
//! FP16 weights through `F.linear` (`UnquantizedLinearMethod`), NVFP4 ones with
//! FP16 activations through the Humming dense GEMM (`HummingNvFp4LinearKernel`,
//! [`Nvfp4Linear`]: `apply_humming_linear`, which calls `humming_forward`
//! without input processing), and fractional INT4 ones through the fork's own
//! kernels with INT8 activations (`MuseW4A8LinearMethod`).

use vllm_sys::w4a8::{PackedWeight, QuantizedRows};
use vllm_sys::{Arg, DType, Error, Result, Tensor};

use crate::humming::DenseDispatch;
use crate::ops;
use crate::runtime::Runtime;

/// The parameters `HummingNvFp4LinearKernel.process_weights_after_loading`
/// leaves of an NVFP4 layer: the repacked codes, the transposed, permuted
/// group scales and the global scale.
#[derive(Debug)]
pub struct Nvfp4Weight {
    /// int32 `[K / 16, 2 * N]` (`weight_repack_nk` of the packed codes).
    pub weight: Tensor,
    /// float8_e4m3fn `[K / 16, N]`, permuted per 64 channels.
    pub scale: Tensor,
    /// float32 `[1]`.
    pub scale_2: Tensor,
    /// The outputs, padded with zero rows to a multiple of 256.
    pub shape_n: i64,
    pub shape_k: i64,
    /// The outputs without the padding: what the GEMM returns.
    pub outputs: i64,
}

/// The weight of one linear layer on one rank.
#[derive(Debug)]
pub enum LinearWeight {
    /// float16 `[N, K]`.
    Half(Tensor),
    Nvfp4(Nvfp4Weight),
    W4a8(PackedWeight),
}

impl LinearWeight {
    /// The FP16 weight; an error for quantized layers.
    pub fn half(&self) -> Result<&Tensor> {
        match self {
            Self::Half(w) => Ok(w),
            Self::Nvfp4(w) => Err(Error::new(format!(
                "NVFP4 layer [{}, {}] has no FP16 weight",
                w.outputs, w.shape_k
            ))),
            Self::W4a8(w) => Err(Error::new(format!(
                "fractional INT4 layer [{}, {}] has no FP16 weight",
                w.outputs, w.inputs
            ))),
        }
    }
}

/// `create_humming_locks`: int32 zeros, eight per SM, one tensor per layer
/// for the life of the model (stream-K kernels count partial tiles in it).
pub fn humming_locks(rt: &Runtime) -> Result<Tensor> {
    ops::full(
        &[rt.num_compute_units() * HUMMING_LOCKS_PER_SM],
        0.0,
        DType::I32,
        rt.device(),
    )
}

/// `num_compute_units(device_index) * 8` of `create_humming_locks`.
pub const HUMMING_LOCKS_PER_SM: i64 = 8;

/// A linear layer ready to run.
#[derive(Debug)]
pub enum Linear<'w> {
    Half(&'w Tensor),
    Nvfp4(Nvfp4Linear<'w>),
    W4a8(&'w PackedWeight),
}

impl<'w> Linear<'w> {
    /// The layer of `w`; an NVFP4 one needs the GEMMs of `dense`.
    pub fn new(
        w: &'w LinearWeight,
        dense: Option<&'w DenseDispatch>,
        rt: &Runtime,
    ) -> Result<Self> {
        let dense = || dense.ok_or_else(|| Error::new("a quantized layer without Humming kernels"));
        Ok(match w {
            LinearWeight::Half(t) => Self::Half(t),
            LinearWeight::W4a8(w) => Self::W4a8(w),
            LinearWeight::Nvfp4(w) => Self::Nvfp4(Nvfp4Linear::new(w, dense()?, rt)?),
        })
    }

    /// `x @ W.T` for `x` `[M, K]` float16: `[M, N]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Half(w) => ops::linear(x, w),
            Self::Nvfp4(layer) => layer.forward(x),
            Self::W4a8(w) => {
                let (rows, mut shape) = as_rows(x)?;
                shape.push(w.outputs);
                ops::view(&w.product(&QuantizedRows::of(&rows)?)?, &shape)
            }
        }
    }
}

/// An NVFP4 layer ready to run.
#[derive(Debug)]
pub struct Nvfp4Linear<'w> {
    w: &'w Nvfp4Weight,
    configs: &'w Tensor,
    locks: Tensor,
}

impl<'w> Nvfp4Linear<'w> {
    pub fn new(w: &'w Nvfp4Weight, dense: &'w DenseDispatch, rt: &Runtime) -> Result<Self> {
        Ok(Self {
            w,
            configs: dense.configs(w.shape_n, w.shape_k)?,
            locks: humming_locks(rt)?,
        })
    }

    /// `x @ W.T` for `x` `[.., K]` float16: `[.., N]` without the padding. No
    /// bias (skip_bias_add without a zero_bias buffer).
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let w = self.w;
        let (inputs, mut shape) = as_rows(x)?;
        shape.push(w.outputs);
        let out = ops::call_tensor(
            "humming::launch_kernel",
            "",
            &[
                Arg::Tensor(self.configs),
                Arg::Tensor(&inputs),
                Arg::Tensor(&w.weight),
                Arg::Tensor(&w.scale),
                Arg::Tensor(&w.scale_2),
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::None,
                Arg::Tensor(&self.locks),
                Arg::Int(1),
                Arg::Int(0),
                Arg::Bool(true),
            ],
        )?;
        ops::view(&out, &shape)
    }
}

/// `x` `[.., K]` as contiguous rows, and the dimensions in front of the last.
fn as_rows(x: &Tensor) -> Result<(Tensor, Vec<i64>)> {
    let mut shape = x.sizes()?;
    let Some(inputs) = shape.pop() else {
        return Err(Error::new("a linear layer needs an input dimension"));
    };
    let rows = ops::reshape(x, &[-1, inputs])?;
    Ok((ops::contiguous(&rows)?, shape))
}
