// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

use std::ffi::CString;
use std::fmt;
use std::os::raw::c_char;
use std::ptr::{self, NonNull};

use crate::error::{check, Error, Result};
use crate::stream::Stream;
use crate::tensor::{DType, Device, Tensor};
use crate::{ffi, read_string};

/// Argument of a boxed operator call.
#[derive(Debug, Clone, Copy)]
pub enum Arg<'a> {
    None,
    Tensor(&'a Tensor),
    Int(i64),
    Double(f64),
    Bool(bool),
    IntList(&'a [i64]),
    /// `int[][]`, e.g. of `_C_custom_ar::register_graph_buffers`.
    IntListList(&'a [Vec<i64>]),
    Str(&'a str),
    /// A `Stream` argument, e.g. of `aten::record_stream`.
    Stream(Stream),
    /// `Tensor[]`, e.g. of `aten::cat`.
    TensorList(&'a [&'a Tensor]),
    /// `Tensor?[]`, e.g. of `aten::index.Tensor`.
    OptionalTensorList(&'a [Option<&'a Tensor>]),
    /// `Device`, e.g. of `aten::to.device`.
    Device(Device),
    DoubleList(&'a [f64]),
    BoolList(&'a [bool]),
    /// `ScalarType`, passed as its `c10::ScalarType` value.
    ScalarType(DType),
}

/// Return value of a boxed operator call.
#[derive(Debug)]
pub enum Value {
    None,
    Tensor(Tensor),
    Int(i64),
    Double(f64),
    Bool(bool),
    IntList(Vec<i64>),
    Str(String),
    TensorList(Vec<Tensor>),
}

/// Operator registered in the libtorch dispatcher (aten, vLLM, Humming, ...).
pub struct Operator {
    ptr: NonNull<ffi::VsOp>,
    name: String,
}

impl Operator {
    /// Looks up `name` (e.g. `_C::rms_norm`) with `overload` (`""` for the
    /// default overload).
    pub fn find(name: &str, overload: &str) -> Result<Self> {
        let c_name =
            CString::new(name).map_err(|_| Error::new("operator name contains a NUL byte"))?;
        let c_overload = CString::new(overload)
            .map_err(|_| Error::new("operator overload contains a NUL byte"))?;
        let mut raw = ptr::null_mut();
        // SAFETY: both strings are NUL-terminated and outlive the call; raw is
        // a valid out-pointer.
        let status = unsafe { ffi::vs_op_find(c_name.as_ptr(), c_overload.as_ptr(), &mut raw) };
        check(status)?;
        let ptr = NonNull::new(raw).ok_or_else(|| Error::new("shim returned a null operator"))?;
        let name = if overload.is_empty() {
            name.to_owned()
        } else {
            format!("{name}.{overload}")
        };
        Ok(Self { ptr, name })
    }

    /// Qualified name including the overload.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Schema as printed by libtorch (same text as `str(torch.ops.ns.op.overload._schema)`).
    pub fn schema(&self) -> Result<String> {
        let op = self.ptr.as_ptr();
        read_string(|buf, len, needed| {
            // SAFETY: op is a live operator handle; read_string passes either a
            // null buffer with len 0 or a buffer of len writable bytes, and a
            // valid out-pointer for needed.
            unsafe { ffi::vs_op_schema(op, buf, len, needed) }
        })
    }

    /// Calls the operator boxed. `args` must list every schema argument,
    /// defaults included. Returns the schema's return values in order.
    pub fn call(&self, args: &[Arg<'_>]) -> Result<Vec<Value>> {
        let mut stack = Stack::new()?;
        for arg in args {
            stack.push(arg)?;
        }
        // SAFETY: both handles are live; the stack holds its own references to
        // all argument tensors, so borrowed tensors may be dropped afterwards.
        let status = unsafe { ffi::vs_op_call(self.ptr.as_ptr(), stack.ptr.as_ptr()) };
        check(status).map_err(|e| Error::new(format!("{}: {}", self.name, e.message())))?;
        (0..stack.len()?).map(|i| stack.value(i)).collect()
    }
}

// SAFETY: an Operator owns a heap copy of a c10::OperatorHandle (shim.cpp,
// struct vs_op), which points into the dispatcher's operator table; entries
// of registered operators stay valid for the life of the process. The handle
// is never mutated after vs_op_find, and Dispatcher::callBoxed may be called
// from any thread at the same time, so moving the handle to another thread
// or sharing it between threads is sound.
unsafe impl Send for Operator {}
// SAFETY: see the Send impl above; &Operator only allows calls and reads.
unsafe impl Sync for Operator {}

impl Drop for Operator {
    fn drop(&mut self) {
        // SAFETY: ptr was returned by vs_op_find, is owned by this value and is
        // released exactly once, here.
        unsafe { ffi::vs_op_free(self.ptr.as_ptr()) }
    }
}

impl fmt::Debug for Operator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Operator")
            .field("name", &self.name)
            .finish()
    }
}

/// Owned `std::vector<c10::IValue>`.
struct Stack {
    ptr: NonNull<ffi::VsStack>,
}

impl Stack {
    fn new() -> Result<Self> {
        let mut raw = ptr::null_mut();
        // SAFETY: raw is a valid out-pointer.
        let status = unsafe { ffi::vs_stack_new(&mut raw) };
        check(status)?;
        NonNull::new(raw)
            .map(|ptr| Self { ptr })
            .ok_or_else(|| Error::new("shim returned a null stack"))
    }

    fn push(&mut self, arg: &Arg<'_>) -> Result<()> {
        let s = self.ptr.as_ptr();
        let status = match *arg {
            // SAFETY (all arms): s is the live stack owned by self. Pointer and
            // length arguments describe borrowed memory that outlives the call;
            // the shim copies it into the IValue.
            Arg::None => {
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_none(s) }
            }
            Arg::Tensor(t) => {
                // SAFETY: see above; t.as_ptr() is a live tensor handle.
                unsafe { ffi::vs_stack_push_tensor(s, t.as_ptr()) }
            }
            Arg::Int(v) => {
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_int(s, v) }
            }
            Arg::Double(v) => {
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_double(s, v) }
            }
            Arg::Bool(v) => {
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_bool(s, i32::from(v)) }
            }
            Arg::IntList(v) => {
                // SAFETY: see above; v points to v.len() readable i64 values.
                unsafe { ffi::vs_stack_push_int_list(s, v.as_ptr(), v.len()) }
            }
            Arg::IntListList(v) => {
                let flat: Vec<i64> = v.iter().flatten().copied().collect();
                let lens: Vec<usize> = v.iter().map(Vec::len).collect();
                // SAFETY: see above; lens holds v.len() lengths, which add up to
                // the number of readable i64 values in flat.
                unsafe {
                    ffi::vs_stack_push_int_list_list(s, flat.as_ptr(), lens.as_ptr(), lens.len())
                }
            }
            Arg::Str(v) => {
                // SAFETY: see above; v points to v.len() readable bytes.
                unsafe { ffi::vs_stack_push_string(s, v.as_ptr().cast::<c_char>(), v.len()) }
            }
            Arg::Stream(v) => {
                // SAFETY: see above; v is a stream value produced by the shim.
                unsafe { ffi::vs_stack_push_stream(s, v.to_raw()) }
            }
            Arg::TensorList(v) => {
                let handles: Vec<*const ffi::VsTensor> = v.iter().map(|t| t.as_ptr()).collect();
                // SAFETY: see above; handles holds v.len() live tensor handles
                // borrowed from v for the duration of the call.
                unsafe { ffi::vs_stack_push_tensor_list(s, handles.as_ptr(), handles.len()) }
            }
            Arg::OptionalTensorList(v) => {
                let handles: Vec<*const ffi::VsTensor> = v
                    .iter()
                    .map(|t| t.map_or(ptr::null(), |t| t.as_ptr()))
                    .collect();
                // SAFETY: see above; handles holds v.len() entries, each null or
                // a live tensor handle borrowed from v for the call.
                unsafe {
                    ffi::vs_stack_push_optional_tensor_list(s, handles.as_ptr(), handles.len())
                }
            }
            Arg::Device(d) => {
                let (device_type, device_index) = d.to_raw();
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_device(s, device_type, device_index) }
            }
            Arg::DoubleList(v) => {
                // SAFETY: see above; v points to v.len() readable f64 values.
                unsafe { ffi::vs_stack_push_double_list(s, v.as_ptr(), v.len()) }
            }
            Arg::BoolList(v) => {
                let raw: Vec<i32> = v.iter().map(|&b| i32::from(b)).collect();
                // SAFETY: see above; raw holds v.len() readable i32 values.
                unsafe { ffi::vs_stack_push_bool_list(s, raw.as_ptr(), raw.len()) }
            }
            Arg::ScalarType(dtype) => {
                // SAFETY: see above.
                unsafe { ffi::vs_stack_push_int(s, i64::from(dtype.to_raw())) }
            }
        };
        check(status)
    }

    fn len(&self) -> Result<usize> {
        let mut out = 0;
        // SAFETY: the stack is live; out is a valid out-pointer.
        let status = unsafe { ffi::vs_stack_len(self.ptr.as_ptr(), &mut out) };
        check(status)?;
        Ok(out)
    }

    fn value(&self, index: usize) -> Result<Value> {
        let s = self.ptr.as_ptr();
        let mut kind = 0;
        // SAFETY: the stack is live; kind is a valid out-pointer. The shim
        // checks the index.
        let status = unsafe { ffi::vs_stack_kind(s, index, &mut kind) };
        check(status)?;
        match kind {
            ffi::VS_VALUE_NONE => Ok(Value::None),
            ffi::VS_VALUE_TENSOR => {
                let mut raw = ptr::null_mut();
                // SAFETY: as above; raw is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_tensor(s, index, &mut raw) };
                check(status)?;
                Tensor::from_raw(raw).map(Value::Tensor)
            }
            ffi::VS_VALUE_INT => {
                let mut v = 0;
                // SAFETY: as above; v is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_int(s, index, &mut v) };
                check(status)?;
                Ok(Value::Int(v))
            }
            ffi::VS_VALUE_DOUBLE => {
                let mut v = 0.0;
                // SAFETY: as above; v is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_double(s, index, &mut v) };
                check(status)?;
                Ok(Value::Double(v))
            }
            ffi::VS_VALUE_BOOL => {
                let mut v = 0;
                // SAFETY: as above; v is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_bool(s, index, &mut v) };
                check(status)?;
                Ok(Value::Bool(v != 0))
            }
            ffi::VS_VALUE_INT_LIST => {
                let mut len = 0;
                // SAFETY: as above; len is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_int_list_len(s, index, &mut len) };
                check(status)?;
                let mut v = vec![0; len];
                // SAFETY: as above; v holds len writable i64 values.
                let status = unsafe { ffi::vs_stack_get_int_list(s, index, v.as_mut_ptr(), len) };
                check(status)?;
                Ok(Value::IntList(v))
            }
            ffi::VS_VALUE_STRING => read_string(|buf, len, needed| {
                // SAFETY: as above; read_string passes either a null buffer
                // with len 0 or a buffer of len writable bytes.
                unsafe { ffi::vs_stack_get_string(s, index, buf, len, needed) }
            })
            .map(Value::Str),
            ffi::VS_VALUE_TENSOR_LIST => {
                let mut len = 0;
                // SAFETY: as above; len is a valid out-pointer.
                let status = unsafe { ffi::vs_stack_get_tensor_list_len(s, index, &mut len) };
                check(status)?;
                (0..len)
                    .map(|item| {
                        let mut raw = ptr::null_mut();
                        // SAFETY: as above; the shim checks item against the
                        // list length; raw is a valid out-pointer.
                        let status =
                            unsafe { ffi::vs_stack_get_tensor_list_item(s, index, item, &mut raw) };
                        check(status)?;
                        Tensor::from_raw(raw)
                    })
                    .collect::<Result<Vec<_>>>()
                    .map(Value::TensorList)
            }
            other => Err(Error::new(format!(
                "return value {index} has IValue kind {other}, which vllm-sys does not convert"
            ))),
        }
    }
}

impl Drop for Stack {
    fn drop(&mut self) {
        // SAFETY: ptr was returned by vs_stack_new, is owned by this value and
        // is released exactly once, here.
        unsafe { ffi::vs_stack_free(self.ptr.as_ptr()) }
    }
}
