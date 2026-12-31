// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The projections of the token mixers as the checkpoint's quantization
//! makes them: FP16 weights through `F.linear` (`UnquantizedLinearMethod`),
//! or INT4 W4A16 weights through the Humming dense GEMM
//! (`CompressedTensorsWNA16` with `HummingLinearKernel`:
//! `apply_humming_linear`, which calls `humming_forward` without input
//! processing, since the activations stay FP16). NVFP4 weights with FP16
//! activations go through the same GEMM (`HummingNvFp4LinearKernel`,
//! [`Nvfp4Linear`]), and fractional INT4 weights through the fork's own kernels
//! with INT8 activations (`MuseW4A8LinearMethod`).

use vllm_sys::w4a8::{PackedWeight, QuantizedRows};
use vllm_sys::{Arg, DType, Error, Result, Tensor};

use crate::humming::DenseDispatch;
use crate::ops;
use crate::runtime::Runtime;

/// The parameters `HummingLinearKernel.process_weights_after_loading`
/// leaves: the repacked weight and the transposed, permuted group scales.
#[derive(Debug)]
pub struct Int4Weight {
    /// int32 `[K / 16, 2 * N]` (`weight_repack_nk` of the packed codes).
    pub weight: Tensor,
    /// float16 `[K / 128, N]`, permuted per 64 channels.
    pub scale: Tensor,
    pub shape_n: i64,
    pub shape_k: i64,
}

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
    Int4(Int4Weight),
    Nvfp4(Nvfp4Weight),
    W4a8(PackedWeight),
}

impl LinearWeight {
    /// The FP16 weight; an error for quantized layers.
    pub fn half(&self) -> Result<&Tensor> {
        match self {
            Self::Half(w) => Ok(w),
            Self::Int4(w) => Err(Error::new(format!(
                "INT4 layer [{}, {}] has no FP16 weight",
                w.shape_n, w.shape_k
            ))),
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
    Int4 {
        w: &'w Int4Weight,
        /// The layer's dispatch table (`HummingKernel.prepare_kernels`).
        configs: &'w Tensor,
        locks: Tensor,
    },
    Nvfp4(Nvfp4Linear<'w>),
    W4a8(&'w PackedWeight),
}

impl<'w> Linear<'w> {
    /// The layer of `w`; INT4 and NVFP4 ones need the GEMMs of `dense`.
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
            LinearWeight::Int4(w) => Self::Int4 {
                w,
                configs: dense()?.configs(w.shape_n, w.shape_k)?,
                locks: humming_locks(rt)?,
            },
        })
    }

    /// `x @ W.T` for `x` `[M, K]` float16: `[M, N]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Half(w) => ops::linear(x, w),
            Self::Nvfp4(layer) => layer.forward(x),
            Self::Int4 { w, configs, locks } => {
                dense_gemm(configs, x, [&w.weight, &w.scale], None, locks, w.shape_n)
            }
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

    /// `x @ W.T` for `x` `[M, K]` float16: `[M, N]` without the padding.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let w = self.w;
        dense_gemm(
            self.configs,
            x,
            [&w.weight, &w.scale],
            Some(&w.scale_2),
            &self.locks,
            w.outputs,
        )
    }
}

/// `apply_humming_linear` without input processing: the dense GEMM over the
/// rows of `x` `[.., K]`, `[.., outputs]`. No bias (skip_bias_add without a
/// zero_bias buffer).
fn dense_gemm(
    configs: &Tensor,
    x: &Tensor,
    weight: [&Tensor; 2],
    scale_2: Option<&Tensor>,
    locks: &Tensor,
    outputs: i64,
) -> Result<Tensor> {
    let (inputs, mut shape) = as_rows(x)?;
    shape.push(outputs);
    let [codes, scale] = weight;
    let out = ops::call_tensor(
        "humming::launch_kernel",
        "",
        &[
            Arg::Tensor(configs),
            Arg::Tensor(&inputs),
            Arg::Tensor(codes),
            Arg::Tensor(scale),
            scale_2.map_or(Arg::None, Arg::Tensor),
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::None,
            Arg::Tensor(locks),
            Arg::Int(1),
            Arg::Int(0),
            Arg::Bool(true),
        ],
    )?;
    ops::view(&out, &shape)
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
