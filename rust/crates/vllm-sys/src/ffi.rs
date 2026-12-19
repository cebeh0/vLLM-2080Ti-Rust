// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

//! Raw declarations of `cpp/include/vllm_shim.h`. Kept private to this crate;
//! the safe types in the sibling modules are the public interface.

use std::os::raw::{c_char, c_void};

/// Opaque `vs_tensor` (owns one `at::Tensor` reference).
#[repr(C)]
pub(crate) struct VsTensor {
    _private: [u8; 0],
}

/// Opaque `vs_stack` (a `std::vector<c10::IValue>`).
#[repr(C)]
pub(crate) struct VsStack {
    _private: [u8; 0],
}

/// Opaque `vs_op` (a `c10::OperatorHandle`).
#[repr(C)]
pub(crate) struct VsOp {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct VsMemoryStats {
    pub(crate) allocated_bytes: i64,
    pub(crate) allocated_peak_bytes: i64,
    pub(crate) reserved_bytes: i64,
    pub(crate) reserved_peak_bytes: i64,
}

pub(crate) const VS_VALUE_NONE: i32 = 0;
pub(crate) const VS_VALUE_TENSOR: i32 = 1;
pub(crate) const VS_VALUE_INT: i32 = 2;
pub(crate) const VS_VALUE_DOUBLE: i32 = 3;
pub(crate) const VS_VALUE_BOOL: i32 = 4;
pub(crate) const VS_VALUE_STRING: i32 = 6;
pub(crate) const VS_VALUE_TENSOR_LIST: i32 = 8;

extern "C" {
    pub(crate) fn vs_last_error() -> *const c_char;
    pub(crate) fn vs_torch_version(buf: *mut c_char, len: usize, needed: *mut usize) -> i32;
    pub(crate) fn vs_load_library(path: *const c_char) -> i32;

    pub(crate) fn vs_cuda_device_count(out: *mut i32) -> i32;
    pub(crate) fn vs_cuda_synchronize(device: i32) -> i32;
    pub(crate) fn vs_cuda_memory_stats(device: i32, out: *mut VsMemoryStats) -> i32;
    pub(crate) fn vs_cuda_reset_peak_memory_stats(device: i32) -> i32;

    pub(crate) fn vs_tensor_empty(
        sizes: *const i64,
        ndim: usize,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        out: *mut *mut VsTensor,
    ) -> i32;
    pub(crate) fn vs_tensor_from_host(
        data: *const c_void,
        nbytes: usize,
        sizes: *const i64,
        ndim: usize,
        dtype: i32,
        device_type: i32,
        device_index: i32,
        out: *mut *mut VsTensor,
    ) -> i32;
    pub(crate) fn vs_tensor_to_host(t: *const VsTensor, dst: *mut c_void, nbytes: usize) -> i32;
    pub(crate) fn vs_tensor_share(t: *const VsTensor, out: *mut *mut VsTensor) -> i32;
    pub(crate) fn vs_tensor_free(t: *mut VsTensor);
    pub(crate) fn vs_tensor_ndim(t: *const VsTensor, out: *mut usize) -> i32;
    pub(crate) fn vs_tensor_sizes(t: *const VsTensor, out: *mut i64, len: usize) -> i32;
    pub(crate) fn vs_tensor_strides(t: *const VsTensor, out: *mut i64, len: usize) -> i32;
    pub(crate) fn vs_tensor_dtype(t: *const VsTensor, out: *mut i32) -> i32;
    pub(crate) fn vs_tensor_device(
        t: *const VsTensor,
        device_type: *mut i32,
        device_index: *mut i32,
    ) -> i32;
    pub(crate) fn vs_tensor_numel(t: *const VsTensor, out: *mut i64) -> i32;
    pub(crate) fn vs_tensor_is_contiguous(t: *const VsTensor, out: *mut i32) -> i32;

    pub(crate) fn vs_op_find(
        name: *const c_char,
        overload: *const c_char,
        out: *mut *mut VsOp,
    ) -> i32;
    pub(crate) fn vs_op_schema(
        op: *const VsOp,
        buf: *mut c_char,
        len: usize,
        needed: *mut usize,
    ) -> i32;
    pub(crate) fn vs_op_free(op: *mut VsOp);
    pub(crate) fn vs_op_call(op: *const VsOp, stack: *mut VsStack) -> i32;

    pub(crate) fn vs_stack_new(out: *mut *mut VsStack) -> i32;
    pub(crate) fn vs_stack_free(s: *mut VsStack);
    pub(crate) fn vs_stack_push_none(s: *mut VsStack) -> i32;
    pub(crate) fn vs_stack_push_tensor(s: *mut VsStack, t: *const VsTensor) -> i32;
    pub(crate) fn vs_stack_push_int(s: *mut VsStack, v: i64) -> i32;
    pub(crate) fn vs_stack_push_double(s: *mut VsStack, v: f64) -> i32;
    pub(crate) fn vs_stack_push_bool(s: *mut VsStack, v: i32) -> i32;
    pub(crate) fn vs_stack_push_int_list(s: *mut VsStack, v: *const i64, len: usize) -> i32;
    pub(crate) fn vs_stack_push_string(s: *mut VsStack, v: *const c_char, len: usize) -> i32;
    pub(crate) fn vs_stack_len(s: *const VsStack, out: *mut usize) -> i32;
    pub(crate) fn vs_stack_kind(s: *const VsStack, index: usize, out: *mut i32) -> i32;
    pub(crate) fn vs_stack_get_tensor(
        s: *const VsStack,
        index: usize,
        out: *mut *mut VsTensor,
    ) -> i32;
    pub(crate) fn vs_stack_get_int(s: *const VsStack, index: usize, out: *mut i64) -> i32;
    pub(crate) fn vs_stack_get_double(s: *const VsStack, index: usize, out: *mut f64) -> i32;
    pub(crate) fn vs_stack_get_bool(s: *const VsStack, index: usize, out: *mut i32) -> i32;
    pub(crate) fn vs_stack_get_tensor_list_len(
        s: *const VsStack,
        index: usize,
        out: *mut usize,
    ) -> i32;
    pub(crate) fn vs_stack_get_tensor_list_item(
        s: *const VsStack,
        index: usize,
        item: usize,
        out: *mut *mut VsTensor,
    ) -> i32;
    pub(crate) fn vs_stack_get_string(
        s: *const VsStack,
        index: usize,
        buf: *mut c_char,
        len: usize,
        needed: *mut usize,
    ) -> i32;
}
