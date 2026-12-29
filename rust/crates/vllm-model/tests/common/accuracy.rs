// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! The first of the three quality tests for new GPU kernels (Phase 9): how far
//! a kernel's output is from the same computation in FP64, and whether that is
//! farther than today's kernel is on the same inputs.

use std::fmt;

use vllm_model::ops;
use vllm_sys::{DType, Tensor};

/// How much larger than today's the mean error of a new kernel may be. Two
/// kernels that add the same numbers up in another order do not have the same
/// error to the last digit.
const RMS_SLACK: f64 = 1.02;
/// The same for the largest error, a single value and so less steady.
const MAX_SLACK: f64 = 1.25;

/// The distance of an output from the exact one, in units of the exact one's
/// root mean square.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelError {
    /// Root mean square of the errors.
    pub rms: f64,
    /// The largest error.
    pub max: f64,
}

impl KernelError {
    /// The error of `output` against `exact` (float64).
    pub fn of(output: &Tensor, exact: &Tensor) -> Self {
        assert_eq!(output.sizes().unwrap(), exact.sizes().unwrap());
        assert_eq!(exact.dtype().unwrap(), DType::F64);
        let values = |t: &Tensor| {
            let t = ops::contiguous(&ops::to_dtype(t, DType::F64).unwrap()).unwrap();
            t.to_vec::<f64>().unwrap()
        };
        let (output, exact) = (values(output), values(exact));
        let (mut squares, mut errors, mut max) = (0.0, 0.0, 0.0_f64);
        for (o, e) in output.iter().zip(&exact) {
            // A NaN or infinity must not pass as "no error".
            assert!(o.is_finite() && e.is_finite(), "output {o}, exact {e}");
            squares += e * e;
            errors += (o - e) * (o - e);
            max = max.max((o - e).abs());
        }
        assert!(squares > 0.0, "the exact output is zero");
        Self {
            rms: (errors / squares).sqrt(),
            max: max / (squares / exact.len() as f64).sqrt(),
        }
    }

    /// Whether a new kernel with this error may take the place of one with the
    /// error `today`.
    pub fn may_replace(&self, today: &Self) -> bool {
        self.rms <= RMS_SLACK * today.rms && self.max <= MAX_SLACK * today.max
    }
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "rms {:.3e}, max {:.3e}", self.rms, self.max)
    }
}

/// `x` in float64, for the exact computation.
pub fn exact(x: &Tensor) -> Tensor {
    ops::to_dtype(x, DType::F64).unwrap()
}

/// The number that an FP8 value (e4m3) stands for.
pub fn from_e4m3(bits: u8) -> f64 {
    let (exponent, mantissa) = (i32::from(bits >> 3 & 15), f64::from(bits & 7));
    let size = match exponent {
        0 => mantissa / 512.0,
        _ => (1.0 + mantissa / 8.0) * 2_f64.powi(exponent - 7),
    };
    size * if bits & 0x80 == 0 { 1.0 } else { -1.0 }
}
