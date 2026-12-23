// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA devices and the caching allocator of libtorch.

use crate::error::{check, Result};
use crate::ffi;

/// Number of visible CUDA devices.
pub fn device_count() -> Result<i32> {
    let mut out = 0;
    // SAFETY: out is a valid out-pointer.
    let status = unsafe { ffi::vs_cuda_device_count(&mut out) };
    check(status)?;
    Ok(out)
}

/// Waits until all work on `device` has finished.
pub fn synchronize(device: i32) -> Result<()> {
    // SAFETY: plain value argument; the shim checks the device index.
    check(unsafe { ffi::vs_cuda_synchronize(device) })
}

/// `torch.cuda.set_device(device)` for the calling thread: the device that
/// work without a device of its own goes to. Operators without a device
/// guard (the fork's FlashQLA prefill, for one) launch on it, so every TP
/// rank's thread sets its rank's device first, as each reference worker
/// does for its process.
pub fn set_device(device: i32) -> Result<()> {
    // SAFETY: plain value argument; the shim checks the device index.
    check(unsafe { ffi::vs_cuda_set_device(device) })
}

/// `torch.cuda.current_device()` of the calling thread.
pub fn current_device() -> Result<i32> {
    let mut out = 0;
    // SAFETY: out is a valid out-pointer.
    let status = unsafe { ffi::vs_cuda_current_device(&mut out) };
    check(status)?;
    Ok(out)
}

/// Fails unless `device` is the calling thread's current device.
pub fn require_current_device(device: i32, what: &str) -> Result<()> {
    let current = current_device()?;
    if current != device {
        return Err(crate::Error::new(format!(
            "{what} needs cuda:{device} as the thread's current device, it is cuda:{current} \
             (call cuda::set_device in the rank's thread first)"
        )));
    }
    Ok(())
}

/// Number of streaming multiprocessors of `device`
/// (`torch.cuda.get_device_properties(device).multi_processor_count`, which
/// vLLM's `num_compute_units` returns).
pub fn multi_processor_count(device: i32) -> Result<i32> {
    let mut out = 0;
    // SAFETY: out is a valid out-pointer; the shim checks the device index.
    let status = unsafe { ffi::vs_cuda_multi_processor_count(device, &mut out) };
    check(status)?;
    Ok(out)
}

/// Counters of the libtorch CUDA caching allocator for one device (all pools).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryStats {
    pub allocated_bytes: i64,
    pub allocated_peak_bytes: i64,
    pub reserved_bytes: i64,
    pub reserved_peak_bytes: i64,
}

/// Same counters as `torch.cuda.memory_stats(device)` (`allocated_bytes.all.*`,
/// `reserved_bytes.all.*`).
pub fn memory_stats(device: i32) -> Result<MemoryStats> {
    let mut raw = ffi::VsMemoryStats::default();
    // SAFETY: raw is a valid out-pointer; the shim checks the device index.
    let status = unsafe { ffi::vs_cuda_memory_stats(device, &mut raw) };
    check(status)?;
    Ok(MemoryStats {
        allocated_bytes: raw.allocated_bytes,
        allocated_peak_bytes: raw.allocated_peak_bytes,
        reserved_bytes: raw.reserved_bytes,
        reserved_peak_bytes: raw.reserved_peak_bytes,
    })
}

/// Resets the peak counters of `device`.
pub fn reset_peak_memory_stats(device: i32) -> Result<()> {
    // SAFETY: plain value argument; the shim checks the device index.
    check(unsafe { ffi::vs_cuda_reset_peak_memory_stats(device) })
}

/// Free and total memory of a device as CUDA reports them to every process
/// (`torch.cuda.mem_get_info`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemInfo {
    pub free_bytes: i64,
    pub total_bytes: i64,
}

/// `torch.cuda.mem_get_info(device)`.
pub fn mem_get_info(device: i32) -> Result<MemInfo> {
    let (mut free_bytes, mut total_bytes) = (0, 0);
    // SAFETY: both are valid out-pointers; the shim checks the device index.
    let status = unsafe { ffi::vs_cuda_mem_get_info(device, &mut free_bytes, &mut total_bytes) };
    check(status)?;
    Ok(MemInfo {
        free_bytes,
        total_bytes,
    })
}

/// `torch.cuda.empty_cache()`: hands the caching allocator's unused blocks
/// back to CUDA, so that [`mem_get_info`] sees them free.
pub fn empty_cache() -> Result<()> {
    // SAFETY: no arguments.
    check(unsafe { ffi::vs_cuda_empty_cache() })
}

/// How often, in this process, the driver found no device memory for a kernel
/// launch or module load and the shim ran [`empty_cache`] and tried again. The
/// driver takes a kernel's local memory at its first launch and keeps it; the
/// caching allocator would hold on to unused blocks meanwhile.
pub fn driver_memory_retries() -> u64 {
    // SAFETY: no arguments; the shim reads a counter.
    unsafe { ffi::vs_driver_memory_retries() }
}

/// `torch.cuda._sleep(cycles)`: launches a kernel on the current stream that
/// spins for `cycles` GPU clock cycles. Used to hold a stream busy, e.g. to
/// test ordering between streams.
pub fn sleep(cycles: i64) -> Result<()> {
    // SAFETY: plain value argument; the shim rejects negative cycle counts.
    check(unsafe { ffi::vs_cuda_sleep(cycles) })
}
