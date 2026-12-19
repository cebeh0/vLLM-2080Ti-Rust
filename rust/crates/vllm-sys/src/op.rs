// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

use std::ffi::CString;
use std::fmt;
use std::os::raw::c_char;
use std::ptr::{self, NonNull};

use crate::error::{check, Error, Result};
use crate::stream::Stream;
use crate::tensor::Tensor;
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
    Str(&'a str),
    /// A `Stream` argument, e.g. of `aten::record_stream`.
    Stream(Stream),
}

/// Return value of a boxed operator call.
#[derive(Debug)]
pub enum Value {
    None,
    Tensor(Tensor),
    Int(i64),
    Double(f64),
    Bool(bool),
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
            Arg::Str(v) => {
                // SAFETY: see above; v points to v.len() readable bytes.
                unsafe { ffi::vs_stack_push_string(s, v.as_ptr().cast::<c_char>(), v.len()) }
            }
            Arg::Stream(v) => {
                // SAFETY: see above; v is a stream value produced by the shim.
                unsafe { ffi::vs_stack_push_stream(s, v.to_raw()) }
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
