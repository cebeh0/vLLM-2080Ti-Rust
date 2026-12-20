// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the forward of one tensor-parallel rank runs on: its device and the
//! precompiled Triton kernels of the route.

use std::cell::RefCell;
use std::fmt;
use std::path::Path;

use vllm_sys::triton::{TritonArg, TritonCache, TritonOptions};
use vllm_sys::{Device, Result, Tensor};

/// Receives module outputs as the forward produces them, under the
/// reference's module path (`language_model.model.layers.0.linear_attn`, as
/// in the tape's module dumps): what parity tests and diagnosis compare.
pub type Observer = Box<dyn FnMut(&str, &[&Tensor]) -> Result<()>>;

/// The kernels of one rank. A rank's thread owns it: the Triton cache keeps
/// per-device modules and is not shared between threads.
pub struct Runtime {
    device: i32,
    triton: TritonCache,
    observer: RefCell<Option<Observer>>,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("device", &self.device)
            .field("triton", &self.triton)
            .field("observing", &self.observing())
            .finish()
    }
}

impl Runtime {
    /// The runtime of `device` with the kernels-aot Triton output in
    /// `triton_dir`.
    pub fn new(device: i32, triton_dir: &Path) -> Result<Self> {
        Ok(Self {
            device,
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
