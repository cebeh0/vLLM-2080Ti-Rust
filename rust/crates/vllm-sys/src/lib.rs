// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! C ABI to libtorch 2.14.0+cu130 and to the kernel libraries of the
//! reference image `vllm-2080ti:0.3.5-post8-vllm0.34.0`.
//!
//! This is the only crate of the port that contains `unsafe` code. Every
//! `unsafe` block carries a `SAFETY` comment; the C++ side
//! (`cpp/src/shim.cpp`) turns every C++ exception into a status code, so no
//! exception crosses the boundary.

use std::os::raw::c_char;
use std::ptr;

mod error;
mod ffi;
mod graph;
mod group;
mod host;
mod op;
#[cfg(feature = "sim-tp")]
mod sim_tp;
mod stream;
mod tensor;

pub mod cubin;
pub mod cuda;
pub mod dist;
pub mod file;
pub mod flashinfer;
pub mod library;
pub mod nvml;
pub mod pcie_ipc;
pub mod triton;
pub mod tvm;
pub mod w4a8;

pub use error::{Error, Result};
pub use graph::{Graph, GraphPool, Pieces};
pub use host::HostMemory;
pub use op::{Arg, Operator, Value};
pub use stream::{Event, EventOptions, Stream, StreamGuard};
pub use tensor::{DType, Device, Element, Tensor};

use error::check;

/// libtorch version (`MAJOR.MINOR.PATCH`) of the headers the shim was built with.
pub fn torch_version() -> Result<String> {
    read_string(|buf, len, needed| {
        // SAFETY: read_string passes either a null buffer with len 0 or a
        // buffer of len writable bytes, and a valid out-pointer for needed.
        unsafe { ffi::vs_torch_version(buf, len, needed) }
    })
}

/// Reads a string through a shim getter that follows the two-call convention
/// of `vllm_shim.h`: first with a null buffer to learn the length, then with a
/// buffer of that length plus the terminating zero.
pub(crate) fn read_string(
    mut getter: impl FnMut(*mut c_char, usize, *mut usize) -> i32,
) -> Result<String> {
    let mut needed = 0usize;
    check(getter(ptr::null_mut(), 0, &mut needed))?;
    let mut buf = vec![0u8; needed + 1];
    let mut written = 0usize;
    check(getter(
        buf.as_mut_ptr().cast::<c_char>(),
        buf.len(),
        &mut written,
    ))?;
    if written != needed {
        return Err(Error::new("string changed between the two shim calls"));
    }
    buf.truncate(needed);
    String::from_utf8(buf).map_err(|e| Error::new(format!("shim returned non-UTF-8 text: {e}")))
}
