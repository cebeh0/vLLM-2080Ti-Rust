// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! CUDA devices and the caching allocator of libtorch.

use std::env;
use std::ffi::CString;

use crate::error::{check, Error, Result};
use crate::{ffi, read_string};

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

/// `torch.cuda.memory._set_allocator_settings`: settings of this process's
/// caching allocator in the form of `PYTORCH_CUDA_ALLOC_CONF`, for the memory
/// it reserves from then on.
pub fn set_allocator_settings(settings: &str) -> Result<()> {
    let settings =
        CString::new(settings).map_err(|_| Error::new("allocator settings contain NUL"))?;
    // SAFETY: settings is NUL-terminated and outlives the call.
    check(unsafe { ffi::vs_cuda_set_allocator_settings(settings.as_ptr()) })
}

/// Whether this process's caching allocator reserves expandable segments.
pub fn expandable_segments() -> Result<bool> {
    let mut out = 0;
    // SAFETY: out is a valid out-pointer.
    check(unsafe { ffi::vs_cuda_expandable_segments(&mut out) })?;
    Ok(out != 0)
}

/// Turns expandable segments on, unless `PYTORCH_ALLOC_CONF` or
/// `PYTORCH_CUDA_ALLOC_CONF` has settings: those stay as they are, and an
/// empty variable is none. This is the rule by which the reference's launcher
/// turns them on for 4 x T10. Every rank's process calls it before it
/// allocates on its device. Returns whether they are on.
pub fn default_to_expandable_segments() -> Result<bool> {
    let given = ["PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"]
        .iter()
        .any(|name| env::var_os(name).is_some_and(|value| !value.is_empty()));
    if !given {
        set_allocator_settings("expandable_segments:True")?;
    }
    expandable_segments()
}

/// The settings of this process's caching allocator that were applied last,
/// from the environment or by [`set_allocator_settings`].
pub fn allocator_settings() -> Result<String> {
    read_string(|buf, len, needed| {
        // SAFETY: read_string passes either a null buffer with len 0 or a
        // buffer of len writable bytes, and a valid out-pointer for needed.
        unsafe { ffi::vs_cuda_allocator_settings(buf, len, needed) }
    })
}

/// `non_expandable_allocations()` of `vllm/device_allocator/alloc_conf.py`:
/// runs `work` with expandable segments off and restores the settings after
/// it, also when it fails. Memory reserved meanwhile stays in plain segments,
/// which CUDA IPC can share with the other ranks.
pub fn without_expandable_segments<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    if !expandable_segments()? {
        return work();
    }
    /// Puts the settings back, also when `work` panics.
    struct Restore(String);
    impl Drop for Restore {
        fn drop(&mut self) {
            // The settings were in force before, so libtorch takes them.
            let _ = set_allocator_settings(&self.0);
        }
    }
    let before = allocator_settings()?;
    set_allocator_settings(&without_expandable(&before))?;
    let _restore = Restore(before);
    work()
}

/// `with_conf_flag(conf, "expandable_segments", False)`. libtorch resets every
/// option the string does not name, so the others are kept as they are.
fn without_expandable(settings: &str) -> String {
    const KEY: &str = "expandable_segments";
    let mut fields: Vec<&str> = settings
        .split(',')
        .map(str::trim)
        .filter(|field| !field.is_empty())
        .filter(|field| field.split(':').next().map(str::trim) != Some(KEY))
        .collect();
    fields.push("expandable_segments:False");
    fields.join(",")
}

/// Whether CUDA IPC can share the allocation that holds the device address
/// `address`, as the ranks do with the inputs of a captured all-reduce. It
/// cannot share expandable segments.
pub fn ipc_shareable(device: i32, address: u64) -> Result<bool> {
    let mut out = 0;
    // SAFETY: plain values and a valid out-pointer; the driver looks the
    // address up and refuses one it does not know.
    check(unsafe { ffi::vs_cuda_ipc_shareable(device, address, &mut out) })?;
    Ok(out != 0)
}

/// `torch._C._host_emptyCache()`: frees the unused blocks of the pinned host
/// memory cache.
pub fn host_empty_cache() -> Result<()> {
    // SAFETY: no arguments.
    check(unsafe { ffi::vs_host_empty_cache() })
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

#[cfg(test)]
mod tests {
    use super::without_expandable;

    #[test]
    fn other_allocator_settings_are_kept() {
        for (settings, expected) in [
            ("", "expandable_segments:False"),
            ("expandable_segments:True", "expandable_segments:False"),
            (
                "expandable_segments:True, max_split_size_mb:512",
                "max_split_size_mb:512,expandable_segments:False",
            ),
            (
                "max_split_size_mb:512,,expandable_segments : true",
                "max_split_size_mb:512,expandable_segments:False",
            ),
        ] {
            assert_eq!(without_expandable(settings), expected, "{settings:?}");
        }
    }
}
