// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! What the forward of one tensor-parallel rank runs on: its device and the
//! precompiled Triton kernels of the route.

use std::cell::RefCell;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use vllm_sys::triton::{TritonArg, TritonCache, TritonOptions};
use vllm_sys::{cuda, library, Device, Error, Event, EventOptions, Result, Stream, Tensor};

use crate::kernels::NewKernels;
use crate::own::OwnKernels;

/// Receives module outputs as the forward produces them, under the
/// reference's module path (`language_model.model.layers.0.linear_attn`, as
/// in the tape's module dumps): what parity tests and diagnosis compare.
pub type Observer = Box<dyn FnMut(&str, &[&Tensor]) -> Result<()>>;

/// Supplies a recorded QSA block selection in place of `persistent_topk`'s,
/// for the replay test of deviation A6 (the reference's selection is not
/// deterministic above the indexer budget): called with each selection's
/// visible block counts (`[rows]`) and the `block_indices` rows to fill;
/// returns `false` to let `persistent_topk` select.
pub type TopkReplay = Box<dyn FnMut(&Tensor, &Tensor) -> Result<bool>>;

/// The kernels of one rank. A rank's thread owns it: the Triton cache keeps
/// per-device modules and is not shared between threads.
pub struct Runtime {
    device: i32,
    multi_processor_count: i64,
    triton: TritonCache,
    new_kernels: NewKernels,
    qwen4_kernels: Option<OwnKernels>,
    muse_kernels: Option<OwnKernels>,
    observer: RefCell<Option<Observer>>,
    topk_replay: RefCell<Option<TopkReplay>>,
}

impl fmt::Debug for Runtime {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Runtime")
            .field("device", &self.device)
            .field("multi_processor_count", &self.multi_processor_count)
            .field("triton", &self.triton)
            .field("new_kernels", &self.new_kernels)
            .field("observing", &self.observing())
            .field(
                "replaying_topk",
                &self.topk_replay.try_borrow().map_or(true, |r| r.is_some()),
            )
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
            new_kernels: NewKernels::NONE,
            qwen4_kernels: None,
            muse_kernels: None,
            observer: RefCell::new(None),
            topk_replay: RefCell::new(None),
        })
    }

    /// The runtime with `kernels` in the place of the original's; the cubins
    /// of those that are no Triton kernels are in `dir`.
    pub fn with_new_kernels(mut self, kernels: NewKernels, dir: &Path) -> Result<Self> {
        self.new_kernels = kernels;
        let load = |wanted: bool, name| {
            wanted
                .then(|| OwnKernels::load(self.device, dir, name))
                .transpose()
        };
        self.qwen4_kernels = load(kernels.of_qwen4(), "qwen4")?;
        self.muse_kernels = load(kernels.decoder_layer, "muse")?;
        Ok(self)
    }

    pub fn new_kernels(&self) -> NewKernels {
        self.new_kernels
    }

    /// The kernels of `rust/kernels/qwen4.cu`, if any of them is in use.
    pub(crate) fn qwen4_kernels(&self) -> Option<&OwnKernels> {
        self.qwen4_kernels.as_ref()
    }

    /// The kernels of `rust/kernels/muse.cu`, if they are in use.
    pub(crate) fn muse_kernels(&self) -> Option<&OwnKernels> {
        self.muse_kernels.as_ref()
    }

    /// Installs (or with `None` removes) a replay of QSA block selections.
    pub fn set_topk_replay(&self, replay: Option<TopkReplay>) {
        *self.topk_replay.borrow_mut() = replay;
    }

    /// Fills `block_indices` from the replay, if one is installed and has
    /// a selection for this call; `false` when `persistent_topk` must
    /// select.
    pub fn replay_topk(&self, visible_blocks: &Tensor, block_indices: &Tensor) -> Result<bool> {
        let mut slot = self
            .topk_replay
            .try_borrow_mut()
            .map_err(|_| Error::new("the top-k replay ran the forward"))?;
        match slot.as_mut() {
            Some(replay) => replay(visible_blocks, block_indices),
            None => Ok(false),
        }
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
            .map_err(|_| Error::new("the observer ran the forward"))?;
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

    /// An event behind everything launched so far on the current stream. Its
    /// [`Event::synchronize`] puts the thread to sleep: libtorch's own waits,
    /// such as that of [`Tensor::to_vec`], keep a CPU core busy.
    pub fn launched(&self) -> Result<Event> {
        Stream::current(self.device)?.record_event(EventOptions {
            blocking: true,
            ..EventOptions::default()
        })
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

    /// The cache directory of the variant `function(*args)` would run with
    /// Triton's default launch options.
    pub fn triton_variant(&self, function: &str, args: &[TritonArg<'_>]) -> Result<String> {
        self.triton
            .cache_dir_for(function, args, TritonOptions::default())
            .map(str::to_owned)
    }

    /// The cache directories of the Triton variants launched so far (for
    /// tests).
    pub fn launched_triton_variants(&self) -> Vec<String> {
        self.triton.launched_variants()
    }

    /// `function[grid](*args)` with the variant in `cache_dir`
    /// ([`Runtime::triton_variant`]), whatever these arguments would select.
    pub fn triton_in_variant(
        &self,
        function: &str,
        cache_dir: &str,
        grid: [u32; 3],
        args: &[TritonArg<'_>],
    ) -> Result<()> {
        self.triton
            .launch_variant(self.device, function, cache_dir, grid, args)
    }
}

/// A grid dimension from a Python int; launch dimensions are 32-bit.
pub fn grid_dim(n: i64) -> Result<u32> {
    u32::try_from(n).map_err(|_| Error::new(format!("grid dimension {n} out of range")))
}

/// How the load of a library of operators ended.
pub(crate) type LoadOnce = OnceLock<std::result::Result<(), String>>;

/// Loads a library of operators, unless the process has.
pub(crate) fn load_once(loaded: &LoadOnce, load: fn() -> Result<PathBuf>) -> Result<()> {
    loaded
        .get_or_init(|| load().map(drop).map_err(|e| e.message().to_owned()))
        .clone()
        .map_err(Error::new)
}

/// Loads the fork's kernels for mode `fast` once per process.
pub(crate) fn load_sm75_fork() -> Result<()> {
    static LOADED: LoadOnce = LoadOnce::new();
    load_once(&LOADED, library::load_sm75_fork)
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
