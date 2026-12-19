// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// C ABI between Rust and libtorch 2.14.0+cu130 of the reference image.
//
// Conventions:
// - Every function returns 0 on success and a non-zero status on failure.
//   The message of the last failure on the calling thread is available
//   through vs_last_error() until the next shim call on that thread.
// - No C++ exception crosses this boundary.
// - Handles (vs_tensor, vs_stack, vs_op) are owned by the caller and released
//   with the matching *_free function.
// - dtype and device_type values are the numeric values of c10::ScalarType
//   and c10::DeviceType; shim.cpp checks them with static_assert.

#ifndef VLLM_SHIM_H
#define VLLM_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vs_tensor vs_tensor;
typedef struct vs_stack vs_stack;
typedef struct vs_op vs_op;

typedef struct vs_memory_stats {
  int64_t allocated_bytes;
  int64_t allocated_peak_bytes;
  int64_t reserved_bytes;
  int64_t reserved_peak_bytes;
} vs_memory_stats;

// Value kinds of vs_stack entries.
enum {
  VS_VALUE_NONE = 0,
  VS_VALUE_TENSOR = 1,
  VS_VALUE_INT = 2,
  VS_VALUE_DOUBLE = 3,
  VS_VALUE_BOOL = 4,
  VS_VALUE_INT_LIST = 5,
  VS_VALUE_STRING = 6,
  VS_VALUE_OTHER = 7,
  VS_VALUE_TENSOR_LIST = 8,
};

const char* vs_last_error(void);

// String getters copy at most len - 1 bytes plus a terminating zero into buf
// (buf may be NULL when len is 0) and store the full length without the
// terminating zero in *needed.

// libtorch version "MAJOR.MINOR.PATCH" from the headers the shim was built with.
int32_t vs_torch_version(char* buf, size_t len, size_t* needed);

// Loads a shared library that registers operators in the libtorch dispatcher.
// The library stays loaded for the life of the process.
int32_t vs_load_library(const char* path);

int32_t vs_cuda_device_count(int32_t* out);
int32_t vs_cuda_synchronize(int32_t device);
int32_t vs_cuda_memory_stats(int32_t device, vs_memory_stats* out);
int32_t vs_cuda_reset_peak_memory_stats(int32_t device);

// Tensors.
int32_t vs_tensor_empty(const int64_t* sizes, size_t ndim, int32_t dtype,
                        int32_t device_type, int32_t device_index,
                        vs_tensor** out);
// Creates a contiguous tensor and copies nbytes of host data into it.
int32_t vs_tensor_from_host(const void* data, size_t nbytes,
                            const int64_t* sizes, size_t ndim, int32_t dtype,
                            int32_t device_type, int32_t device_index,
                            vs_tensor** out);
// Copies a tensor of exactly nbytes (in row-major order) into host memory.
int32_t vs_tensor_to_host(const vs_tensor* t, void* dst, size_t nbytes);
// New handle to the same storage (shared, reference counted).
int32_t vs_tensor_share(const vs_tensor* t, vs_tensor** out);
void vs_tensor_free(vs_tensor* t);

int32_t vs_tensor_ndim(const vs_tensor* t, size_t* out);
// Writes min(len, ndim) sizes / strides.
int32_t vs_tensor_sizes(const vs_tensor* t, int64_t* out, size_t len);
int32_t vs_tensor_strides(const vs_tensor* t, int64_t* out, size_t len);
int32_t vs_tensor_dtype(const vs_tensor* t, int32_t* out);
int32_t vs_tensor_device(const vs_tensor* t, int32_t* device_type,
                         int32_t* device_index);
int32_t vs_tensor_numel(const vs_tensor* t, int64_t* out);
int32_t vs_tensor_is_contiguous(const vs_tensor* t, int32_t* out);

// Dispatcher operators.
int32_t vs_op_find(const char* name, const char* overload, vs_op** out);
// Copies the operator schema as text.
int32_t vs_op_schema(const vs_op* op, char* buf, size_t len, size_t* needed);
void vs_op_free(vs_op* op);
// Calls the operator boxed under c10::InferenceMode (the reference runs the
// model forward under torch.inference_mode()). The stack must hold every
// argument of the schema, defaults included; on success it holds the returns.
int32_t vs_op_call(const vs_op* op, vs_stack* stack);

// Argument / return stack.
int32_t vs_stack_new(vs_stack** out);
void vs_stack_free(vs_stack* s);
int32_t vs_stack_push_none(vs_stack* s);
int32_t vs_stack_push_tensor(vs_stack* s, const vs_tensor* t);
int32_t vs_stack_push_int(vs_stack* s, int64_t v);
int32_t vs_stack_push_double(vs_stack* s, double v);
int32_t vs_stack_push_bool(vs_stack* s, int32_t v);
int32_t vs_stack_push_int_list(vs_stack* s, const int64_t* v, size_t len);
int32_t vs_stack_push_string(vs_stack* s, const char* v, size_t len);
int32_t vs_stack_len(const vs_stack* s, size_t* out);
int32_t vs_stack_kind(const vs_stack* s, size_t index, int32_t* out);
int32_t vs_stack_get_tensor(const vs_stack* s, size_t index, vs_tensor** out);
int32_t vs_stack_get_int(const vs_stack* s, size_t index, int64_t* out);
int32_t vs_stack_get_double(const vs_stack* s, size_t index, double* out);
int32_t vs_stack_get_bool(const vs_stack* s, size_t index, int32_t* out);
int32_t vs_stack_get_string(const vs_stack* s, size_t index, char* buf,
                            size_t len, size_t* needed);
int32_t vs_stack_get_tensor_list_len(const vs_stack* s, size_t index,
                                     size_t* out);
int32_t vs_stack_get_tensor_list_item(const vs_stack* s, size_t index,
                                      size_t item, vs_tensor** out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // VLLM_SHIM_H
