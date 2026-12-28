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

/// Opaque `vs_event` (owns one `at::cuda::CUDAEvent`).
#[repr(C)]
pub(crate) struct VsEvent {
    _private: [u8; 0],
}

/// Opaque `vs_stream_guard` (a `c10::cuda::CUDAStreamGuard`).
#[repr(C)]
pub(crate) struct VsStreamGuard {
    _private: [u8; 0],
}

/// Opaque `vs_tvm_module` (a `tvm::ffi::Module`).
#[repr(C)]
pub(crate) struct VsTvmModule {
    _private: [u8; 0],
}

/// Opaque `vs_tvm_function` (a `tvm::ffi::Function`).
#[repr(C)]
pub(crate) struct VsTvmFunction {
    _private: [u8; 0],
}

/// Opaque `vs_graph` (owns one `at::cuda::CUDAGraph`).
#[repr(C)]
pub(crate) struct VsGraph {
    _private: [u8; 0],
}

/// Opaque `vs_host_memory` (owns or shares page-locked host memory).
#[repr(C)]
pub(crate) struct VsHostMemory {
    _private: [u8; 0],
}

/// `vs_nvml_sensors`: -1 for what the card does not have.
#[repr(C)]
pub(crate) struct VsNvmlSensors {
    pub(crate) name: [u8; 96],
    pub(crate) temperature: i64,
    pub(crate) slowdown_temperature: i64,
    pub(crate) fan: i64,
    pub(crate) power: i64,
    pub(crate) power_limit: i64,
    pub(crate) clock: i64,
    pub(crate) max_clock: i64,
    pub(crate) memory_clock: i64,
    pub(crate) load: i64,
    pub(crate) memory_used: i64,
    pub(crate) memory_total: i64,
    pub(crate) throttle_reasons: i64,
}

/// `vs_mempool` (`at::cuda::MempoolId_t`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct VsMempool {
    pub(crate) first: u64,
    pub(crate) second: u64,
}

/// Opaque `vs_nccl_comm` (owns one `ncclComm_t`).
#[repr(C)]
pub(crate) struct VsNcclComm {
    _private: [u8; 0],
}

/// `VS_NCCL_UNIQUE_ID_BYTES` (`sizeof(ncclUniqueId)`).
pub(crate) const VS_NCCL_UNIQUE_ID_BYTES: usize = 128;

pub(crate) const VS_TVM_NONE: i32 = 0;
pub(crate) const VS_TVM_INT: i32 = 1;
pub(crate) const VS_TVM_BOOL: i32 = 2;
pub(crate) const VS_TVM_FLOAT: i32 = 3;
pub(crate) const VS_TVM_TENSOR: i32 = 4;
pub(crate) const VS_TVM_INT_ARRAY: i32 = 5;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VsTvmArg {
    pub(crate) kind: i32,
    pub(crate) tensor: *const VsTensor,
    pub(crate) i: i64,
    pub(crate) f: f64,
    pub(crate) ints: *const i64,
    pub(crate) len: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VsTvmValue {
    pub(crate) kind: i32,
    pub(crate) i: i64,
    pub(crate) f: f64,
}

/// Opaque `vs_module` (a loaded `CUmodule`).
#[repr(C)]
pub(crate) struct VsModule {
    _private: [u8; 0],
}

/// Opaque `vs_function` (a `CUfunction` with its parameter sizes).
#[repr(C)]
pub(crate) struct VsFunction {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct VsFunctionAttributes {
    pub(crate) num_regs: i32,
    pub(crate) local_size_bytes: i32,
    pub(crate) shared_size_bytes: i32,
    pub(crate) const_size_bytes: i32,
    pub(crate) max_threads_per_block: i32,
    pub(crate) max_dynamic_shared_size_bytes: i32,
    pub(crate) binary_version: i32,
}

pub(crate) const VS_KERNEL_ARG_TENSOR: i32 = 1;
pub(crate) const VS_KERNEL_ARG_NULL_POINTER: i32 = 2;
pub(crate) const VS_KERNEL_ARG_SCALAR: i32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VsKernelArg {
    pub(crate) kind: i32,
    pub(crate) size: u32,
    pub(crate) tensor: *const VsTensor,
    pub(crate) bits: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct VsLaunchConfig {
    pub(crate) grid: [u32; 3],
    pub(crate) block: [u32; 3],
    pub(crate) shared_bytes: u32,
    pub(crate) stream: VsStream,
    pub(crate) cooperative: i32,
    pub(crate) programmatic_serialization: i32,
}

/// `vs_stream`: a `c10::cuda::CUDAStream` by value.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct VsStream {
    pub(crate) id: i64,
    pub(crate) device: i32,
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
pub(crate) const VS_VALUE_INT_LIST: i32 = 5;
pub(crate) const VS_VALUE_STRING: i32 = 6;
pub(crate) const VS_VALUE_TENSOR_LIST: i32 = 8;

extern "C" {
    pub(crate) fn vs_last_error() -> *const c_char;
    pub(crate) fn vs_torch_version(buf: *mut c_char, len: usize, needed: *mut usize) -> i32;
    pub(crate) fn vs_load_library(path: *const c_char) -> i32;

    pub(crate) fn vs_cuda_device_count(out: *mut i32) -> i32;
    pub(crate) fn vs_cuda_synchronize(device: i32) -> i32;
    pub(crate) fn vs_cuda_set_device(device: i32) -> i32;
    pub(crate) fn vs_cuda_current_device(out: *mut i32) -> i32;
    pub(crate) fn vs_cuda_multi_processor_count(device: i32, out: *mut i32) -> i32;
    pub(crate) fn vs_cuda_memory_stats(device: i32, out: *mut VsMemoryStats) -> i32;
    pub(crate) fn vs_cuda_reset_peak_memory_stats(device: i32) -> i32;
    pub(crate) fn vs_cuda_mem_get_info(device: i32, free: *mut i64, total: *mut i64) -> i32;
    pub(crate) fn vs_cuda_empty_cache() -> i32;
    pub(crate) fn vs_cuda_set_allocator_settings(settings: *const c_char) -> i32;
    pub(crate) fn vs_cuda_allocator_settings(
        buf: *mut c_char,
        len: usize,
        needed: *mut usize,
    ) -> i32;
    pub(crate) fn vs_cuda_expandable_segments(out: *mut i32) -> i32;
    pub(crate) fn vs_cuda_ipc_shareable(device: i32, ptr: u64, out: *mut i32) -> i32;
    pub(crate) fn vs_driver_memory_retries() -> u64;
    pub(crate) fn vs_cuda_sleep(cycles: i64) -> i32;
    pub(crate) fn vs_cuda_can_access_peer(device: i32, peer: i32, out: *mut i32) -> i32;
    pub(crate) fn vs_nvml_nvlink_p2p(physical_a: i32, physical_b: i32, out: *mut i32) -> i32;
    pub(crate) fn vs_nvml_open() -> i32;
    pub(crate) fn vs_nvml_close() -> i32;
    pub(crate) fn vs_nvml_card(physical: i32, out: *mut VsNvmlSensors) -> i32;

    pub(crate) fn vs_stream_current(device: i32, out: *mut VsStream) -> i32;
    pub(crate) fn vs_stream_default(device: i32, out: *mut VsStream) -> i32;
    pub(crate) fn vs_stream_from_pool(device: i32, priority: i32, out: *mut VsStream) -> i32;
    pub(crate) fn vs_stream_set_current(s: VsStream) -> i32;
    pub(crate) fn vs_stream_synchronize(s: VsStream) -> i32;
    pub(crate) fn vs_stream_query(s: VsStream, out: *mut i32) -> i32;
    pub(crate) fn vs_stream_raw(s: VsStream, out: *mut *mut c_void) -> i32;
    pub(crate) fn vs_stream_priority(s: VsStream, out: *mut i32) -> i32;
    pub(crate) fn vs_stream_is_capturing(s: VsStream, out: *mut i32) -> i32;
    pub(crate) fn vs_stream_guard_new(s: VsStream, out: *mut *mut VsStreamGuard) -> i32;
    pub(crate) fn vs_stream_guard_free(g: *mut VsStreamGuard);

    pub(crate) fn vs_graph_pool_handle(out: *mut VsMempool) -> i32;
    pub(crate) fn vs_host_empty_cache() -> i32;
    pub(crate) fn vs_graph_new(out: *mut *mut VsGraph) -> i32;
    pub(crate) fn vs_graph_free(g: *mut VsGraph);
    pub(crate) fn vs_graph_capture_begin(g: *mut VsGraph, pool: VsMempool) -> i32;
    pub(crate) fn vs_graph_capture_end(g: *mut VsGraph) -> i32;
    pub(crate) fn vs_graph_capture_abandon(g: *mut VsGraph) -> i32;
    pub(crate) fn vs_graph_replay(g: *mut VsGraph) -> i32;
    pub(crate) fn vs_graph_alias(
        g: *const VsGraph,
        pool: VsMempool,
        t: *const VsTensor,
        out: *mut *mut VsTensor,
    ) -> i32;

    pub(crate) fn vs_event_new(enable_timing: i32, blocking: i32, out: *mut *mut VsEvent) -> i32;
    pub(crate) fn vs_event_free(e: *mut VsEvent);
    pub(crate) fn vs_event_record(e: *mut VsEvent, s: VsStream) -> i32;
    pub(crate) fn vs_event_wait(e: *mut VsEvent, s: VsStream) -> i32;
    pub(crate) fn vs_event_query(e: *const VsEvent, out: *mut i32) -> i32;
    pub(crate) fn vs_event_synchronize(e: *const VsEvent) -> i32;
    pub(crate) fn vs_event_elapsed_ms(
        start: *const VsEvent,
        end: *const VsEvent,
        out: *mut f32,
    ) -> i32;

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
    pub(crate) fn vs_tensor_write(t: *const VsTensor, data: *const c_void, nbytes: usize) -> i32;
    pub(crate) fn vs_tensor_staging(
        t: *const VsTensor,
        out: *mut *mut VsTensor,
        data: *mut *mut c_void,
        nbytes: *mut usize,
    ) -> i32;
    pub(crate) fn vs_tensor_write_staged(t: *const VsTensor, staging: *const VsTensor) -> i32;
    pub(crate) fn vs_host_memory_new(
        nbytes: usize,
        device: i32,
        out: *mut *mut VsHostMemory,
        data: *mut *mut c_void,
    ) -> i32;
    pub(crate) fn vs_host_memory_free(m: *mut VsHostMemory);
    pub(crate) fn vs_host_memory_view(
        m: *const VsHostMemory,
        sizes: *const i64,
        ndim: usize,
        dtype: i32,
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
    pub(crate) fn vs_tensor_data_ptr(t: *const VsTensor, out: *mut u64) -> i32;
    pub(crate) fn vs_tensor_storage_offset(t: *const VsTensor, out: *mut i64) -> i32;
    pub(crate) fn vs_tensor_storage_nbytes(t: *const VsTensor, out: *mut i64) -> i32;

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

    pub(crate) fn vs_nccl_version(out: *mut i32) -> i32;
    pub(crate) fn vs_nccl_get_unique_id(out: *mut u8, len: usize) -> i32;
    pub(crate) fn vs_nccl_comm_init_rank(
        device: i32,
        nranks: i32,
        id: *const u8,
        id_len: usize,
        rank: i32,
        out: *mut *mut VsNcclComm,
    ) -> i32;
    pub(crate) fn vs_nccl_comm_abort(c: *mut VsNcclComm);
    pub(crate) fn vs_nccl_comm_free(c: *mut VsNcclComm);
    pub(crate) fn vs_exit_now(status: i32) -> !;
    pub(crate) fn vs_nccl_all_reduce(
        c: *const VsNcclComm,
        input: *const VsTensor,
        output: *const VsTensor,
        op: i32,
        s: VsStream,
    ) -> i32;
    pub(crate) fn vs_nccl_all_gather(
        c: *const VsNcclComm,
        input: *const VsTensor,
        output: *const VsTensor,
        s: VsStream,
    ) -> i32;
    pub(crate) fn vs_nccl_reduce_scatter(
        c: *const VsNcclComm,
        input: *const VsTensor,
        output: *const VsTensor,
        op: i32,
        s: VsStream,
    ) -> i32;

    pub(crate) fn vs_stack_new(out: *mut *mut VsStack) -> i32;
    pub(crate) fn vs_stack_free(s: *mut VsStack);
    pub(crate) fn vs_stack_push_none(s: *mut VsStack) -> i32;
    pub(crate) fn vs_stack_push_tensor(s: *mut VsStack, t: *const VsTensor) -> i32;
    pub(crate) fn vs_stack_push_int(s: *mut VsStack, v: i64) -> i32;
    pub(crate) fn vs_stack_push_double(s: *mut VsStack, v: f64) -> i32;
    pub(crate) fn vs_stack_push_bool(s: *mut VsStack, v: i32) -> i32;
    pub(crate) fn vs_stack_push_int_list(s: *mut VsStack, v: *const i64, len: usize) -> i32;
    pub(crate) fn vs_stack_push_int_list_list(
        s: *mut VsStack,
        v: *const i64,
        lens: *const usize,
        count: usize,
    ) -> i32;
    pub(crate) fn vs_stack_push_string(s: *mut VsStack, v: *const c_char, len: usize) -> i32;
    pub(crate) fn vs_stack_push_stream(s: *mut VsStack, v: VsStream) -> i32;
    pub(crate) fn vs_stack_push_tensor_list(
        s: *mut VsStack,
        v: *const *const VsTensor,
        len: usize,
    ) -> i32;
    pub(crate) fn vs_stack_push_optional_tensor_list(
        s: *mut VsStack,
        v: *const *const VsTensor,
        len: usize,
    ) -> i32;
    pub(crate) fn vs_stack_push_device(s: *mut VsStack, device_type: i32, device_index: i32)
        -> i32;
    pub(crate) fn vs_stack_push_double_list(s: *mut VsStack, v: *const f64, len: usize) -> i32;
    pub(crate) fn vs_stack_push_bool_list(s: *mut VsStack, v: *const i32, len: usize) -> i32;

    pub(crate) fn vs_module_load(
        device: i32,
        image: *const c_void,
        len: usize,
        out: *mut *mut VsModule,
    ) -> i32;
    pub(crate) fn vs_module_free(m: *mut VsModule);
    pub(crate) fn vs_module_function(
        m: *const VsModule,
        name: *const c_char,
        out: *mut *mut VsFunction,
    ) -> i32;
    pub(crate) fn vs_function_free(f: *mut VsFunction);
    pub(crate) fn vs_function_attributes_get(
        f: *const VsFunction,
        out: *mut VsFunctionAttributes,
    ) -> i32;
    pub(crate) fn vs_function_param_sizes(
        f: *const VsFunction,
        out: *mut usize,
        len: usize,
        count: *mut usize,
    ) -> i32;
    pub(crate) fn vs_function_prepare_shared_triton(f: *const VsFunction, shared: i32) -> i32;
    pub(crate) fn vs_launch(
        f: *const VsFunction,
        config: *const VsLaunchConfig,
        args: *const VsKernelArg,
        nargs: usize,
    ) -> i32;
    pub(crate) fn vs_tvm_module_load(path: *const c_char, out: *mut *mut VsTvmModule) -> i32;
    pub(crate) fn vs_tvm_module_free(m: *mut VsTvmModule);
    pub(crate) fn vs_tvm_module_function(
        m: *const VsTvmModule,
        name: *const c_char,
        out: *mut *mut VsTvmFunction,
    ) -> i32;
    pub(crate) fn vs_tvm_function_free(f: *mut VsTvmFunction);
    pub(crate) fn vs_tvm_call(
        f: *const VsTvmFunction,
        args: *const VsTvmArg,
        nargs: usize,
        out: *mut VsTvmValue,
    ) -> i32;
    pub(crate) fn vs_tvm_call_ints(
        f: *const VsTvmFunction,
        args: *const VsTvmArg,
        nargs: usize,
        out: *mut i64,
        capacity: usize,
        len: *mut usize,
    ) -> i32;
    pub(crate) fn vs_stack_len(s: *const VsStack, out: *mut usize) -> i32;
    pub(crate) fn vs_stack_kind(s: *const VsStack, index: usize, out: *mut i32) -> i32;
    pub(crate) fn vs_stack_get_tensor(
        s: *const VsStack,
        index: usize,
        out: *mut *mut VsTensor,
    ) -> i32;
    pub(crate) fn vs_stack_get_int(s: *const VsStack, index: usize, out: *mut i64) -> i32;
    pub(crate) fn vs_stack_get_int_list_len(
        s: *const VsStack,
        index: usize,
        out: *mut usize,
    ) -> i32;
    pub(crate) fn vs_stack_get_int_list(
        s: *const VsStack,
        index: usize,
        out: *mut i64,
        len: usize,
    ) -> i32;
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
