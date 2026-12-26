// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

use std::fmt;
use std::mem::size_of_val;
use std::os::raw::c_void;
use std::ptr::{self, NonNull};
use std::slice;

use crate::error::{check, Error, Result};
use crate::ffi;

/// Element type of a tensor. The numeric values are those of `c10::ScalarType`
/// (checked by `static_assert` in `cpp/src/shim.cpp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    U8,
    I8,
    I16,
    I32,
    I64,
    F16,
    F32,
    F64,
    Bool,
    BF16,
    F8E5M2,
    F8E4M3,
    U16,
    U32,
    U64,
}

impl DType {
    pub(crate) fn to_raw(self) -> i32 {
        match self {
            Self::U8 => 0,
            Self::I8 => 1,
            Self::I16 => 2,
            Self::I32 => 3,
            Self::I64 => 4,
            Self::F16 => 5,
            Self::F32 => 6,
            Self::F64 => 7,
            Self::Bool => 11,
            Self::BF16 => 15,
            Self::F8E5M2 => 23,
            Self::F8E4M3 => 24,
            Self::U16 => 27,
            Self::U32 => 28,
            Self::U64 => 29,
        }
    }

    pub(crate) fn from_raw(raw: i32) -> Result<Self> {
        Ok(match raw {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::I16,
            3 => Self::I32,
            4 => Self::I64,
            5 => Self::F16,
            6 => Self::F32,
            7 => Self::F64,
            11 => Self::Bool,
            15 => Self::BF16,
            23 => Self::F8E5M2,
            24 => Self::F8E4M3,
            27 => Self::U16,
            28 => Self::U32,
            29 => Self::U64,
            other => {
                return Err(Error::new(format!(
                    "c10::ScalarType {other} is not supported by vllm-sys"
                )))
            }
        })
    }

    /// Size of one element in bytes.
    pub fn size_in_bytes(self) -> usize {
        match self {
            Self::U8 | Self::I8 | Self::Bool | Self::F8E5M2 | Self::F8E4M3 => 1,
            Self::I16 | Self::U16 | Self::F16 | Self::BF16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

/// Device of a tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Device {
    Cpu,
    /// CUDA device by index, as seen through `CUDA_VISIBLE_DEVICES`.
    Cuda(i32),
}

impl Device {
    pub(crate) fn to_raw(self) -> (i32, i32) {
        match self {
            Self::Cpu => (0, -1),
            Self::Cuda(index) => (1, index),
        }
    }

    fn from_raw(device_type: i32, device_index: i32) -> Result<Self> {
        match device_type {
            0 => Ok(Self::Cpu),
            1 => Ok(Self::Cuda(device_index)),
            other => Err(Error::new(format!(
                "c10::DeviceType {other} is not supported by vllm-sys"
            ))),
        }
    }
}

mod sealed {
    pub trait Sealed {}
}

/// Host element types that can be copied to and from tensors.
///
/// Sealed: every implementor is plain data in which every bit pattern is a
/// valid value and whose size equals the element size of [`Element::DTYPE`].
/// [`Tensor::to_vec`] relies on both properties.
pub trait Element: Copy + Default + sealed::Sealed + 'static {
    const DTYPE: DType;
}

macro_rules! element {
    ($($ty:ty => $dtype:ident),* $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}
            impl Element for $ty {
                const DTYPE: DType = DType::$dtype;
            }
        )*
    };
}

element!(
    u8 => U8,
    i8 => I8,
    i16 => I16,
    i32 => I32,
    i64 => I64,
    f32 => F32,
    f64 => F64,
    half::f16 => F16,
    half::bf16 => BF16,
);

/// Owning handle to one `at::Tensor` reference.
///
/// Not `Send`/`Sync` (the raw handle makes it neither): operators may write
/// into a tensor through a shared reference, so a tensor must stay on the
/// thread that uses it. The runtime runs one thread per GPU.
pub struct Tensor {
    ptr: NonNull<ffi::VsTensor>,
}

impl Tensor {
    /// Takes ownership of a handle returned by the shim.
    pub(crate) fn from_raw(raw: *mut ffi::VsTensor) -> Result<Self> {
        NonNull::new(raw)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| Error::new("shim returned a null tensor handle"))
    }

    pub(crate) fn as_ptr(&self) -> *const ffi::VsTensor {
        self.ptr.as_ptr()
    }

    /// Uninitialized contiguous tensor.
    pub fn empty(sizes: &[i64], dtype: DType, device: Device) -> Result<Self> {
        let (device_type, device_index) = device.to_raw();
        let mut raw = ptr::null_mut();
        // SAFETY: sizes points to sizes.len() readable i64 values; raw is a
        // valid out-pointer for the duration of the call.
        let status = unsafe {
            ffi::vs_tensor_empty(
                sizes.as_ptr(),
                sizes.len(),
                dtype.to_raw(),
                device_type,
                device_index,
                &mut raw,
            )
        };
        check(status)?;
        Self::from_raw(raw)
    }

    /// Contiguous tensor holding a copy of `data`, which must contain exactly
    /// the product of `sizes` elements.
    pub fn from_slice<T: Element>(data: &[T], sizes: &[i64], device: Device) -> Result<Self> {
        let (device_type, device_index) = device.to_raw();
        let mut raw = ptr::null_mut();
        // SAFETY: data points to size_of_val(data) readable bytes and sizes to
        // sizes.len() readable i64 values; the shim copies synchronously and
        // keeps no pointer to either. raw is a valid out-pointer.
        let status = unsafe {
            ffi::vs_tensor_from_host(
                data.as_ptr().cast::<c_void>(),
                size_of_val(data),
                sizes.as_ptr(),
                sizes.len(),
                T::DTYPE.to_raw(),
                device_type,
                device_index,
                &mut raw,
            )
        };
        check(status)?;
        Self::from_raw(raw)
    }

    /// Contiguous tensor of any dtype holding a copy of `bytes`, which must be
    /// exactly the product of `sizes` elements of `dtype` in row-major order
    /// and native (little-endian) byte order.
    pub fn from_bytes(bytes: &[u8], sizes: &[i64], dtype: DType, device: Device) -> Result<Self> {
        let mut numel: i64 = 1;
        for &s in sizes {
            if s < 0 {
                return Err(Error::new(format!("negative size in {sizes:?}")));
            }
            numel = numel
                .checked_mul(s)
                .ok_or_else(|| Error::new(format!("element count of {sizes:?} overflows")))?;
        }
        let expected = usize::try_from(numel)
            .ok()
            .and_then(|n| n.checked_mul(dtype.size_in_bytes()))
            .ok_or_else(|| Error::new(format!("byte size of {sizes:?} overflows")))?;
        if bytes.len() != expected {
            return Err(Error::new(format!(
                "{} bytes given for {sizes:?} of {dtype:?}, which needs {expected}",
                bytes.len()
            )));
        }
        let (device_type, device_index) = device.to_raw();
        let mut raw = ptr::null_mut();
        // SAFETY: bytes points to bytes.len() readable bytes and sizes to
        // sizes.len() readable i64 values; the shim copies synchronously and
        // keeps no pointer to either. raw is a valid out-pointer.
        let status = unsafe {
            ffi::vs_tensor_from_host(
                bytes.as_ptr().cast::<c_void>(),
                bytes.len(),
                sizes.as_ptr(),
                sizes.len(),
                dtype.to_raw(),
                device_type,
                device_index,
                &mut raw,
            )
        };
        check(status)?;
        Self::from_raw(raw)
    }

    /// Overwrites the contiguous tensor with `data`, one value for each of
    /// its elements in row-major order: `self.copy_(torch.tensor(data,
    /// pin_memory=True), non_blocking=True)`.
    ///
    /// On the GPU the copy runs behind the work of the current stream so far,
    /// and the host does not wait for it. `data` may change right after the
    /// call. While a graph is captured this is an error.
    pub fn write<T: Element>(&self, data: &[T]) -> Result<()> {
        let dtype = self.dtype()?;
        if dtype != T::DTYPE {
            return Err(Error::new(format!(
                "{:?} values for a tensor of {dtype:?}",
                T::DTYPE
            )));
        }
        // SAFETY: self.as_ptr() is a live handle and data points to
        // size_of_val(data) readable bytes, which the shim copies before it
        // returns. It checks that the tensor has exactly that many.
        let status = unsafe {
            ffi::vs_tensor_write(
                self.as_ptr(),
                data.as_ptr().cast::<c_void>(),
                size_of_val(data),
            )
        };
        check(status)
    }

    /// [`Tensor::write`] for a tensor of any dtype, from the bytes of its
    /// elements in native (little-endian) byte order.
    pub fn write_bytes(&self, bytes: &[u8]) -> Result<()> {
        // SAFETY: as in Tensor::write.
        let status = unsafe {
            ffi::vs_tensor_write(self.as_ptr(), bytes.as_ptr().cast::<c_void>(), bytes.len())
        };
        check(status)
    }

    /// [`Tensor::write_bytes`] of bytes that `fill` puts into the memory from
    /// which they are copied. It starts with any values, so `fill` has to
    /// write all of it.
    pub fn write_with(&self, fill: impl FnOnce(&mut [u8]) -> Result<()>) -> Result<()> {
        let (mut raw, mut data, mut nbytes) = (ptr::null_mut(), ptr::null_mut(), 0);
        // SAFETY: self.as_ptr() is a live handle; the others are valid
        // out-pointers.
        check(unsafe { ffi::vs_tensor_staging(self.as_ptr(), &mut raw, &mut data, &mut nbytes) })?;
        let staging = Self::from_raw(raw)?;
        if nbytes > 0 {
            // SAFETY: data points to nbytes bytes of staging, which outlives
            // the slice and has no other handle. They are memory that the
            // CUDA driver or the C library mapped for libtorch: bytes with
            // some value, although nothing has written them for this tensor.
            fill(unsafe { slice::from_raw_parts_mut(data.cast::<u8>(), nbytes) })?;
        }
        // SAFETY: both handles are live; the shim checks that staging fits.
        check(unsafe { ffi::vs_tensor_write_staged(self.as_ptr(), staging.as_ptr()) })
    }

    /// [`Tensor::from_slice`] that does not wait for the device
    /// (`async_tensor_h2d`): the values arrive behind the work of the current
    /// stream so far, as with [`Tensor::write`]. What a step brings along
    /// goes this way, since the work of the step before may still run.
    pub fn from_slice_async<T: Element>(data: &[T], sizes: &[i64], device: Device) -> Result<Self> {
        let t = Self::empty(sizes, T::DTYPE, device)?;
        t.write(data)?;
        Ok(t)
    }

    /// [`Tensor::from_bytes`] as [`Tensor::from_slice_async`].
    pub fn from_bytes_async(
        bytes: &[u8],
        sizes: &[i64],
        dtype: DType,
        device: Device,
    ) -> Result<Self> {
        let t = Self::empty(sizes, dtype, device)?;
        t.write_bytes(bytes)?;
        Ok(t)
    }

    /// Copies the bytes of the tensor (in row-major order) to the host,
    /// whatever its dtype.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let numel = usize::try_from(self.numel()?)
            .map_err(|_| Error::new("tensor reports a negative element count"))?;
        let mut out = vec![0u8; numel * self.dtype()?.size_in_bytes()];
        // SAFETY: out owns out.len() writable bytes; every byte pattern is a
        // valid u8. The shim checks that the tensor holds exactly that many
        // bytes before it writes.
        let status = unsafe {
            ffi::vs_tensor_to_host(self.as_ptr(), out.as_mut_ptr().cast::<c_void>(), out.len())
        };
        check(status)?;
        Ok(out)
    }

    /// Copies the tensor (in row-major order) to the host.
    pub fn to_vec<T: Element>(&self) -> Result<Vec<T>> {
        let dtype = self.dtype()?;
        if dtype != T::DTYPE {
            return Err(Error::new(format!(
                "tensor has dtype {dtype:?}, requested {:?}",
                T::DTYPE
            )));
        }
        let numel = usize::try_from(self.numel()?)
            .map_err(|_| Error::new("tensor reports a negative element count"))?;
        let mut out = vec![T::default(); numel];
        // SAFETY: out owns size_of_val(&out[..]) writable bytes. T is an
        // Element of the tensor's dtype, so the element sizes agree and every
        // byte pattern the shim writes is a valid T. The shim checks that the
        // tensor holds exactly that many bytes before it writes.
        let status = unsafe {
            ffi::vs_tensor_to_host(
                self.as_ptr(),
                out.as_mut_ptr().cast::<c_void>(),
                size_of_val(&out[..]),
            )
        };
        check(status)?;
        Ok(out)
    }

    /// Second handle to the same storage.
    pub fn shallow_clone(&self) -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: self.as_ptr() is a live handle; raw is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_share(self.as_ptr(), &mut raw) };
        check(status)?;
        Self::from_raw(raw)
    }

    pub fn dim(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_ndim(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    pub fn sizes(&self) -> Result<Vec<i64>> {
        let mut out = vec![0; self.dim()?];
        // SAFETY: out has out.len() writable i64 slots and the shim writes at
        // most that many.
        let status = unsafe { ffi::vs_tensor_sizes(self.as_ptr(), out.as_mut_ptr(), out.len()) };
        check(status)?;
        Ok(out)
    }

    pub fn strides(&self) -> Result<Vec<i64>> {
        let mut out = vec![0; self.dim()?];
        // SAFETY: out has out.len() writable i64 slots and the shim writes at
        // most that many.
        let status = unsafe { ffi::vs_tensor_strides(self.as_ptr(), out.as_mut_ptr(), out.len()) };
        check(status)?;
        Ok(out)
    }

    pub fn dtype(&self) -> Result<DType> {
        let mut raw = 0;
        // SAFETY: self.as_ptr() is a live handle; raw is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_dtype(self.as_ptr(), &mut raw) };
        check(status)?;
        DType::from_raw(raw)
    }

    pub fn device(&self) -> Result<Device> {
        let (mut device_type, mut device_index) = (0, 0);
        // SAFETY: self.as_ptr() is a live handle; both out-pointers are valid.
        let status =
            unsafe { ffi::vs_tensor_device(self.as_ptr(), &mut device_type, &mut device_index) };
        check(status)?;
        Device::from_raw(device_type, device_index)
    }

    pub fn numel(&self) -> Result<i64> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_numel(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    /// Address of the first element (`Tensor.data_ptr()`); a device address
    /// for CUDA tensors.
    pub fn data_ptr(&self) -> Result<u64> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_data_ptr(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    pub fn is_contiguous(&self) -> Result<bool> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_is_contiguous(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out != 0)
    }

    /// `Tensor.storage_offset()`, in elements.
    pub fn storage_offset(&self) -> Result<i64> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_storage_offset(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    /// `Tensor.untyped_storage().nbytes()`.
    pub fn storage_nbytes(&self) -> Result<i64> {
        let mut out = 0;
        // SAFETY: self.as_ptr() is a live handle; out is a valid out-pointer.
        let status = unsafe { ffi::vs_tensor_storage_nbytes(self.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    /// vLLM's `is_weak_contiguous` (vllm/distributed/utils.py): contiguous,
    /// or the tensor covers its storage exactly from its offset to the end.
    pub fn is_weak_contiguous(&self) -> Result<bool> {
        if self.is_contiguous()? {
            return Ok(true);
        }
        let element = i64::try_from(self.dtype()?.size_in_bytes())
            .map_err(|_| Error::new("element size does not fit i64"))?;
        Ok(self.storage_nbytes()? - self.storage_offset()? * element == self.numel()? * element)
    }
}

impl Drop for Tensor {
    fn drop(&mut self) {
        // SAFETY: ptr was returned by the shim, is owned by this value and is
        // released exactly once, here.
        unsafe { ffi::vs_tensor_free(self.ptr.as_ptr()) }
    }
}

impl fmt::Debug for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut s = f.debug_struct("Tensor");
        match (self.sizes(), self.dtype(), self.device()) {
            (Ok(sizes), Ok(dtype), Ok(device)) => {
                s.field("sizes", &sizes)
                    .field("dtype", &dtype)
                    .field("device", &device);
            }
            _ => {
                s.field("handle", &self.ptr);
            }
        }
        s.finish()
    }
}
