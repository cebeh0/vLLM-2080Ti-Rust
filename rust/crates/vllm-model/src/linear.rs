// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The projections of the token mixers as the checkpoint's quantization
//! makes them: FP16 weights through `F.linear` (`UnquantizedLinearMethod`),
//! or INT4 W4A16 weights through the Humming dense GEMM
//! (`CompressedTensorsWNA16` with `HummingLinearKernel`:
//! `apply_humming_linear`, which calls `humming_forward` without input
//! processing, since the activations stay FP16).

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

/// The weight of one linear layer on one rank.
#[derive(Debug)]
pub enum LinearWeight {
    /// float16 `[N, K]`.
    Half(Tensor),
    Int4(Int4Weight),
}

impl LinearWeight {
    /// The FP16 weight; an error for INT4 layers.
    pub fn half(&self) -> Result<&Tensor> {
        match self {
            Self::Half(w) => Ok(w),
            Self::Int4(w) => Err(Error::new(format!(
                "INT4 layer [{}, {}] has no FP16 weight",
                w.shape_n, w.shape_k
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
}

impl<'w> Linear<'w> {
    pub fn new(w: &'w LinearWeight, dense: &'w DenseDispatch, rt: &Runtime) -> Result<Self> {
        Ok(match w {
            LinearWeight::Half(t) => Self::Half(t),
            LinearWeight::Int4(w) => Self::Int4 {
                w,
                configs: dense.configs(w.shape_n, w.shape_k)?,
                locks: humming_locks(rt)?,
            },
        })
    }

    /// `x @ W.T` for `x` `[M, K]` float16: `[M, N]`.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Half(w) => ops::linear(x, w),
            Self::Int4 { w, configs, locks } => {
                // apply_humming_linear: x.reshape(-1, x.size(-1)); no bias
                // (skip_bias_add without a zero_bias buffer).
                let inputs = ops::reshape(x, &[-1, w.shape_k])?;
                let out = ops::call_tensor(
                    "humming::launch_kernel",
                    "",
                    &[
                        Arg::Tensor(configs),
                        Arg::Tensor(&inputs),
                        Arg::Tensor(&w.weight),
                        Arg::Tensor(&w.scale),
                        Arg::None,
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
                let sizes = x.sizes()?;
                let mut shape = sizes[..sizes.len() - 1].to_vec();
                shape.push(w.shape_n);
                ops::view(&out, &shape)
            }
        }
    }
}
