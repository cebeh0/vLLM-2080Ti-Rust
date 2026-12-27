// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Page-locked host memory that kernels read
//! (`models/qwen4_exp/common/exact_pinned.py`).

use std::fmt;
use std::os::raw::c_void;
use std::ptr::{self, NonNull};
use std::slice;

use crate::error::{check, Error, Result};
use crate::ffi;
use crate::tensor::{DType, Tensor};

/// Page-locked host memory of exactly the size asked for
/// (`empty_exact_pinned`; the allocator of libtorch would round it up to a
/// power of two). The host fills it, then kernels read it through a tensor of
/// the device ([`HostMemory::into_tensor`]).
///
/// The reference allocates from a CPU of the GPU's NUMA node; this does not.
pub struct HostMemory {
    raw: NonNull<ffi::VsHostMemory>,
    data: NonNull<u8>,
    len: usize,
}

impl HostMemory {
    /// `len` bytes with any values, for kernels on CUDA device `device`.
    pub fn new(len: usize, device: i32) -> Result<Self> {
        let (mut raw, mut data) = (ptr::null_mut(), ptr::null_mut::<c_void>());
        // SAFETY: plain values and valid out-pointers.
        check(unsafe { ffi::vs_host_memory_new(len, device, &mut raw, &mut data) })?;
        let null = || Error::new("the shim returned no host memory");
        Ok(Self {
            raw: NonNull::new(raw).ok_or_else(null)?,
            data: NonNull::new(data.cast()).ok_or_else(null)?,
            len,
        })
    }

    /// The memory, to fill it.
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: data points to len bytes that this value owns: no tensor
        // shares them before into_tensor consumes it, and the borrow of self
        // lasts as long as the slice. They are memory that the CUDA driver
        // mapped: bytes with some value, although nothing has written them.
        unsafe { slice::from_raw_parts_mut(self.data.as_ptr(), self.len) }
    }

    /// The memory as a contiguous tensor of its device
    /// (`get_accelerator_view_from_cpu_tensor`), whose elements take all of
    /// it. Its last copy frees the memory, once the device has finished its
    /// work.
    pub fn into_tensor(self, sizes: &[i64], dtype: DType) -> Result<Tensor> {
        let mut raw = ptr::null_mut();
        // SAFETY: self.raw is a live handle, sizes points to sizes.len()
        // readable i64 values and raw is a valid out-pointer. The shim checks
        // that the tensor has as many bytes as the memory, which it shares.
        check(unsafe {
            ffi::vs_host_memory_view(
                self.raw.as_ptr(),
                sizes.as_ptr(),
                sizes.len(),
                dtype.to_raw(),
                &mut raw,
            )
        })?;
        Tensor::from_raw(raw)
    }
}

impl Drop for HostMemory {
    fn drop(&mut self) {
        // SAFETY: raw was returned by vs_host_memory_new, is owned by this
        // value and is released exactly once, here.
        unsafe { ffi::vs_host_memory_free(self.raw.as_ptr()) }
    }
}

impl fmt::Debug for HostMemory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HostMemory")
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}
