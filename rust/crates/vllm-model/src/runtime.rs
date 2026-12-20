// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the forward of one tensor-parallel rank runs on: its device and the
//! precompiled Triton kernels of the route.

use std::cell::RefCell;
use std::fmt;
use std::path::Path;

use vllm_sys::triton::{TritonArg, TritonCache, TritonOptions};
use vllm_sys::{cuda, Device, Result, Tensor};

/// Receives module outputs as the forward produces them, under the
/// reference's module path (`language_model.model.layers.0.linear_attn`, as
/// in the tape's module dumps): what parity tests and diagnosis compare.
pub type Observer = Box<dyn FnMut(&str, &[&Tensor]) -> Result<()>>;

/// The kernels of one rank. A rank's thread owns it: the Triton cache keeps
/// per-device modules and is not shared between threads.
pub struct Runtime {
    device: i32,
    multi_processor_count: i64,
    triton: TritonCache,
    observer: RefCell<Option<Observer>>,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("device", &self.device)
            .field("multi_processor_count", &self.multi_processor_count)
            .field("triton", &self.triton)
            .field("observing", &self.observing())
            .finish()
    }
}

impl Runtime {
    /// The runtime of `device` with the kernels-aot Triton output in
    /// `triton_dir`. `device` must be the calling thread's current device:
    /// some operators of the forward launch there.
    pub fn new(device: i32, triton_dir: &Path) -> Result<Self> {
        cuda::require_current_device(device, "the runtime")?;
        Ok(Self {
            device,
            multi_processor_count: i64::from(cuda::multi_processor_count(device)?),
            triton: TritonCache::open(triton_dir)?,
            observer: RefCell::new(None),
        })
    }

    /// Installs (or with `None` removes) the observer of module outputs.
    pub fn set_observer(&self, observer: Option<Observer>) {
        *self.observer.borrow_mut() = observer;
    }

    /// Whether an observer is installed (modules skip building names and
    /// views for it otherwise).
    pub fn observing(&self) -> bool {
        self.observer.try_borrow().map_or(true, |o| o.is_some())
    }

    /// Passes the outputs of `module` to the observer, if any. The observer
    /// must not run the forward itself.
    pub fn observe(&self, module: &str, outputs: &[&Tensor]) -> Result<()> {
        let mut slot = self
            .observer
            .try_borrow_mut()
            .map_err(|_| vllm_sys::Error::new("the observer ran the forward"))?;
        match slot.as_mut() {
            Some(observer) => observer(module, outputs),
            None => Ok(()),
        }
    }

    pub fn device_index(&self) -> i32 {
        self.device
    }

    pub fn device(&self) -> Device {
        Device::Cuda(self.device)
    }

    /// `current_platform.num_compute_units(device)`: the SM count, which
    /// some wrappers size their grids from.
    pub fn num_compute_units(&self) -> i64 {
        self.multi_processor_count
    }

    /// `function[grid](*args)` with Triton's default launch options, on the
    /// current stream of this rank's device.
    pub fn triton(&self, function: &str, grid: [u32; 3], args: &[TritonArg<'_>]) -> Result<()> {
        self.triton_with(function, grid, args, TritonOptions::default())
    }

    /// `function[grid](*args, num_warps=, num_stages=)`.
    pub fn triton_with(
        &self,
        function: &str,
        grid: [u32; 3],
        args: &[TritonArg<'_>],
        options: TritonOptions,
    ) -> Result<()> {
        self.triton
            .launch(self.device, function, grid, args, options)
    }
}

/// A grid dimension from a Python int; launch dimensions are 32-bit.
pub fn grid_dim(n: i64) -> Result<u32> {
    u32::try_from(n).map_err(|_| vllm_sys::Error::new(format!("grid dimension {n} out of range")))
}

/// `triton.cdiv(a, b)`.
pub fn cdiv(a: i64, b: i64) -> i64 {
    (a + b - 1) / b
}

/// `triton.next_power_of_2(n)`: the smallest power of two of at least `n`
/// (`n` itself for 0 and powers of two), by the same bit smearing.
pub fn next_power_of_2(n: i64) -> i64 {
    let mut n = n - 1;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n |= n >> 32;
    n + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_power_of_2_follows_triton() {
        let cases = [
            (0, 0),
            (1, 1),
            (2, 2),
            (3, 4),
            (128, 128),
            (129, 256),
            (262144, 262144),
        ];
        for (n, expected) in cases {
            assert_eq!(next_power_of_2(n), expected, "next_power_of_2({n})");
        }
        assert_eq!(cdiv(28, 8), 4);
        assert_eq!(cdiv(448, 136), 4);
    }
}
