// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! TVM-FFI modules (apache-tvm-ffi 0.1.11), the ABI of the FlashInfer 0.7.3
//! kernels.
//!
//! A module is loaded with `tvm::ffi::Module::LoadFromFile`, as
//! `tvm_ffi.load_module` does. A call passes tensors as `ffi::Tensor` made from
//! DLPack and, while the call runs, sets the TVM-FFI environment stream of the
//! device of the first CUDA tensor argument to torch's current stream on that
//! device. That is what the Python bindings of tvm_ffi do for torch tensors
//! (`TVMFFIPyFuncCall`), so kernels run on [`crate::Stream::current`].
//!
//! Nothing here checks argument types: the module function checks its typed
//! signature and raises an error, which comes back as [`crate::Error`].

use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::rc::Rc;

use crate::error::{check, Error, Result};
use crate::ffi;
use crate::tensor::Tensor;

#[derive(Debug)]
struct ModuleHandle {
    ptr: NonNull<ffi::VsTvmModule>,
}

impl Drop for ModuleHandle {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_tvm_module_load and is released exactly
        // once; every function holds an Rc to this handle and is gone.
        unsafe { ffi::vs_tvm_module_free(self.ptr.as_ptr()) }
    }
}

/// A loaded TVM-FFI module. Not `Send`: the port drives each GPU from one
/// thread and keeps all FFI handles on it.
#[derive(Debug, Clone)]
pub struct TvmModule {
    handle: Rc<ModuleHandle>,
}

impl TvmModule {
    /// Loads the shared library at `path` as a TVM-FFI module. Loading runs
    /// the library's static initializers; callers check the file first (see
    /// [`crate::flashinfer::load`]). The library stays mapped for the life of
    /// the process, so that no other one takes the addresses the CUDA runtime
    /// knows its kernels by.
    pub fn load(path: &Path) -> Result<Self> {
        let c_path = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| Error::new("module path contains a NUL byte"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: c_path is NUL-terminated and outlives the call; raw is a
        // valid out-pointer.
        check(unsafe { ffi::vs_tvm_module_load(c_path.as_ptr(), &mut raw) })
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null module"))?;
        Ok(Self {
            handle: Rc::new(ModuleHandle { ptr }),
        })
    }

    /// The exported function `name` (`TVM_FFI_DLL_EXPORT_TYPED_FUNC`).
    pub fn function(&self, name: &str) -> Result<TvmFunction> {
        let c_name = CString::new(name).map_err(|_| Error::new("function name contains NUL"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: the module handle is live; c_name is NUL-terminated and
        // outlives the call; raw is a valid out-pointer.
        check(unsafe {
            ffi::vs_tvm_module_function(self.handle.ptr.as_ptr(), c_name.as_ptr(), &mut raw)
        })?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null function"))?;
        Ok(TvmFunction {
            ptr,
            name: name.to_owned(),
            _module: Rc::clone(&self.handle),
        })
    }
}

/// An argument of [`TvmFunction::call`].
#[derive(Debug, Clone, Copy)]
pub enum TvmArg<'a> {
    /// `None`, also for an absent `Optional<T>`.
    None,
    Int(i64),
    Bool(bool),
    Float(f64),
    /// Passed as `ffi::Tensor`; binds to `TensorView`, `Tensor` and
    /// `Optional<TensorView>` parameters.
    Tensor(&'a Tensor),
    /// `ffi::Array<int64_t>`.
    IntArray(&'a [i64]),
}

impl TvmArg<'_> {
    fn to_raw(self) -> ffi::VsTvmArg {
        let mut raw = ffi::VsTvmArg {
            kind: ffi::VS_TVM_NONE,
            tensor: ptr::null(),
            i: 0,
            f: 0.0,
            ints: ptr::null(),
            len: 0,
        };
        match self {
            TvmArg::None => {}
            TvmArg::Int(v) => {
                raw.kind = ffi::VS_TVM_INT;
                raw.i = v;
            }
            TvmArg::Bool(v) => {
                raw.kind = ffi::VS_TVM_BOOL;
                raw.i = i64::from(v);
            }
            TvmArg::Float(v) => {
                raw.kind = ffi::VS_TVM_FLOAT;
                raw.f = v;
            }
            TvmArg::Tensor(t) => {
                raw.kind = ffi::VS_TVM_TENSOR;
                raw.tensor = t.as_ptr();
            }
            TvmArg::IntArray(v) => {
                raw.kind = ffi::VS_TVM_INT_ARRAY;
                raw.ints = v.as_ptr();
                raw.len = v.len();
            }
        }
        raw
    }
}

/// Result of [`TvmFunction::call`]. Functions that return objects (strings,
/// tensors, arrays) are refused by the shim; for arrays of integers there is
/// [`TvmFunction::call_ints`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TvmValue {
    None,
    Int(i64),
    Bool(bool),
    Float(f64),
}

/// A function of a [`TvmModule`]; keeps the module loaded.
#[derive(Debug)]
pub struct TvmFunction {
    ptr: NonNull<ffi::VsTvmFunction>,
    name: String,
    _module: Rc<ModuleHandle>,
}

impl Drop for TvmFunction {
    fn drop(&mut self) {
        // SAFETY: ptr came from vs_tvm_module_function and is released once.
        unsafe { ffi::vs_tvm_function_free(self.ptr.as_ptr()) }
    }
}

impl TvmFunction {
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Calls the function. Errors raised by the function (signature checks,
    /// `TVM_FFI_ICHECK`, CUDA errors) are returned with its name in front.
    pub fn call(&self, args: &[TvmArg<'_>]) -> Result<TvmValue> {
        let raw: Vec<ffi::VsTvmArg> = args.iter().map(|a| a.to_raw()).collect();
        let mut out = ffi::VsTvmValue {
            kind: ffi::VS_TVM_NONE,
            i: 0,
            f: 0.0,
        };
        // SAFETY: raw holds args.len() initialised entries whose tensor and
        // array pointers borrow from args, which outlive the call; out is a
        // valid out-pointer. The shim keeps its own references to the tensors
        // for the duration of the call.
        check(unsafe { ffi::vs_tvm_call(self.ptr.as_ptr(), raw.as_ptr(), raw.len(), &mut out) })
            .map_err(|e| Error::new(format!("{}: {e}", self.name)))?;
        match out.kind {
            ffi::VS_TVM_NONE => Ok(TvmValue::None),
            ffi::VS_TVM_INT => Ok(TvmValue::Int(out.i)),
            ffi::VS_TVM_BOOL => Ok(TvmValue::Bool(out.i != 0)),
            ffi::VS_TVM_FLOAT => Ok(TvmValue::Float(out.f)),
            other => Err(Error::new(format!(
                "{}: shim returned unknown value kind {other}",
                self.name
            ))),
        }
    }

    /// [`Self::call`] for a function that returns `ffi::Array<int64_t>`, such
    /// as the plans of FlashInfer's attention (18 entries at most).
    pub fn call_ints(&self, args: &[TvmArg<'_>]) -> Result<Vec<i64>> {
        let raw: Vec<ffi::VsTvmArg> = args.iter().map(|a| a.to_raw()).collect();
        let mut out = vec![0_i64; 64];
        let mut len = 0;
        // SAFETY: as in `call`; out has room for out.len() integers and len is
        // a valid out-pointer.
        check(unsafe {
            ffi::vs_tvm_call_ints(
                self.ptr.as_ptr(),
                raw.as_ptr(),
                raw.len(),
                out.as_mut_ptr(),
                out.len(),
                &mut len,
            )
        })
        .map_err(|e| Error::new(format!("{}: {e}", self.name)))?;
        out.truncate(len);
        Ok(out)
    }
}
