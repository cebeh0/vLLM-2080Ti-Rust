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
// - Handles (vs_tensor, vs_stack, vs_op, vs_event, vs_stream_guard,
//   vs_module, vs_function, vs_tvm_module, vs_tvm_function, vs_nccl_comm, vs_graph) are owned
//   by the caller and released with the matching *_free function.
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
typedef struct vs_event vs_event;
typedef struct vs_stream_guard vs_stream_guard;
typedef struct vs_module vs_module;
typedef struct vs_function vs_function;
typedef struct vs_tvm_module vs_tvm_module;
typedef struct vs_tvm_function vs_tvm_function;
typedef struct vs_graph vs_graph;
typedef struct vs_host_memory vs_host_memory;

// A CUDA stream of libtorch (c10::cuda::CUDAStream), passed by value. Only
// values produced by the shim are valid; streams are never destroyed (they
// come from libtorch's per-device pools).
typedef struct vs_stream {
  int64_t id;
  int32_t device;
} vs_stream;

// Id of a memory pool for CUDA graphs (at::cuda::MempoolId_t).
typedef struct vs_mempool {
  uint64_t first;
  uint64_t second;
} vs_mempool;

// What NVML says about a card; -1 for what the card does not have.
typedef struct vs_nvml_sensors {
  char name[96];  // zero-terminated
  int64_t temperature;           // degrees Celsius
  int64_t slowdown_temperature;  // degrees Celsius
  int64_t fan;                   // percent
  int64_t power;                 // mW
  int64_t power_limit;           // mW, the enforced one
  int64_t clock;                 // MHz, of the graphics domain
  int64_t max_clock;             // MHz, of the graphics domain
  int64_t memory_clock;          // MHz
  int64_t load;                  // percent of the time with a kernel
  int64_t memory_used;           // bytes
  int64_t memory_total;          // bytes
  int64_t throttle_reasons;      // nvmlClocksThrottleReason* bits
} vs_nvml_sensors;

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
// The calling thread's current CUDA device (torch.cuda.set_device /
// torch.cuda.current_device). Per thread, as CUDA keeps it.
int32_t vs_cuda_set_device(int32_t device);
int32_t vs_cuda_current_device(int32_t* out);
// torch.cuda.get_device_properties(device).multi_processor_count.
int32_t vs_cuda_multi_processor_count(int32_t device, int32_t* out);
int32_t vs_cuda_memory_stats(int32_t device, vs_memory_stats* out);
int32_t vs_cuda_reset_peak_memory_stats(int32_t device);
// torch.cuda.mem_get_info(device): free and total bytes of the device
// (cudaMemGetInfo), as every process sees them.
int32_t vs_cuda_mem_get_info(int32_t device, int64_t* free_bytes, int64_t* total_bytes);
// torch.cuda.empty_cache(): returns the caching allocator's unused blocks
// to CUDA.
int32_t vs_cuda_empty_cache(void);
// The caching allocator's settings of this process, in the form of
// PYTORCH_CUDA_ALLOC_CONF; they apply to the memory it reserves from then on.
int32_t vs_cuda_set_allocator_settings(const char* settings);
// The settings string that was applied last, from the environment or by
// vs_cuda_set_allocator_settings; empty if there was none.
int32_t vs_cuda_allocator_settings(char* buf, size_t len, size_t* needed);
// Whether the caching allocator reserves expandable segments (0 or 1).
int32_t vs_cuda_expandable_segments(int32_t* out);
// *out = 1 if CUDA IPC can share the allocation that holds the device address
// ptr (cudaIpcGetMemHandle on its base), 0 if CUDA refuses it as an invalid
// value, as it does for the virtual memory behind expandable segments.
int32_t vs_cuda_ipc_shareable(int32_t device, uint64_t ptr, int32_t* out);
// How often a kernel launch or module load of this shim found no device memory
// for the driver, emptied the cache and tried again. Not while the current
// stream records a graph: the allocator cannot empty its cache then.
uint64_t vs_driver_memory_retries(void);
// at::cuda::sleep: launches a kernel that spins for the given number of GPU
// clock cycles on the current stream (torch.cuda._sleep).
int32_t vs_cuda_sleep(int64_t cycles);

// The custom all-reduce's peer-access check (_can_p2p).
// *out = 1 if device can access memory on peer (cudaDeviceCanAccessPeer).
int32_t vs_cuda_can_access_peer(int32_t device, int32_t peer, int32_t* out);
// NVML, loaded like pynvml from libnvidia-ml.so.1, for vLLM's
// CudaPlatform.is_fully_connected: *out = 1 if nvmlDeviceGetP2PStatus of the
// two physical device indices reports NVML_P2P_STATUS_OK for
// NVML_P2P_CAPS_INDEX_NVLINK, 0 if it reports another status or an error
// (vLLM treats an error as "not connected"). NVML is initialized and shut
// down around the query, as vLLM's with_nvml_context does.
int32_t vs_nvml_nvlink_p2p(int32_t physical_a, int32_t physical_b, int32_t* out);
// The sensors of the cards, for the server's status page. NVML counts its
// users: it is initialized from the first vs_nvml_open to the last
// vs_nvml_close, and vs_nvml_card works in between, from any thread.
int32_t vs_nvml_open(void);
int32_t vs_nvml_close(void);
// The card with this physical index. A value it does not have is -1, also if
// the driver's NVML does not have the function.
int32_t vs_nvml_card(int32_t physical, vs_nvml_sensors* out);

// Streams. Semantics as in torch.cuda: the current stream is per thread and
// per device; kernels launched through the dispatcher use it.
int32_t vs_stream_current(int32_t device, vs_stream* out);
int32_t vs_stream_default(int32_t device, vs_stream* out);
// torch.cuda.Stream(device, priority): a stream from libtorch's pool. Lower
// numbers are higher priorities; out-of-range values are clamped by libtorch.
int32_t vs_stream_from_pool(int32_t device, int32_t priority, vs_stream* out);
// torch.cuda.set_stream.
int32_t vs_stream_set_current(vs_stream s);
int32_t vs_stream_synchronize(vs_stream s);
// *out = 1 if all work on the stream has completed, else 0.
int32_t vs_stream_query(vs_stream s, int32_t* out);
// The cudaStream_t, for launches outside the dispatcher.
int32_t vs_stream_raw(vs_stream s, void** out);
int32_t vs_stream_priority(vs_stream s, int32_t* out);
// c10::cuda::CUDAStreamGuard: makes s and its device current for the calling
// thread; vs_stream_guard_free restores the previous stream and device.
int32_t vs_stream_guard_new(vs_stream s, vs_stream_guard** out);
void vs_stream_guard_free(vs_stream_guard* g);

// Events (at::cuda::CUDAEvent), flags as torch.cuda.Event(enable_timing,
// blocking). The event takes its device on the first record.
int32_t vs_event_new(int32_t enable_timing, int32_t blocking, vs_event** out);
void vs_event_free(vs_event* e);
int32_t vs_event_record(vs_event* e, vs_stream s);
// torch.cuda.Event.wait(stream): later work on s waits for the event.
int32_t vs_event_wait(vs_event* e, vs_stream s);
// *out = 1 if the recorded work has completed (or nothing was recorded).
int32_t vs_event_query(const vs_event* e, int32_t* out);
int32_t vs_event_synchronize(const vs_event* e);
// Milliseconds from start to end; both need enable_timing and a record.
int32_t vs_event_elapsed_ms(const vs_event* start, const vs_event* end,
                            float* out);

// Tensors.
int32_t vs_tensor_empty(const int64_t* sizes, size_t ndim, int32_t dtype,
                        int32_t device_type, int32_t device_index,
                        vs_tensor** out);
// Creates a contiguous tensor and copies nbytes of host data into it.
int32_t vs_tensor_from_host(const void* data, size_t nbytes,
                            const int64_t* sizes, size_t ndim, int32_t dtype,
                            int32_t device_type, int32_t device_index,
                            vs_tensor** out);
// Overwrites a contiguous tensor of exactly nbytes with host data, without
// waiting for the device: the data goes to pinned memory first and from
// there behind the work of the current stream. Not while a graph is captured.
int32_t vs_tensor_write(const vs_tensor* t, const void* data, size_t nbytes);
// The same in two steps, for a caller that computes the data in place: the
// pinned memory (nbytes at data, uninitialized) and, once it is filled, the copy.
int32_t vs_tensor_staging(const vs_tensor* t, vs_tensor** out, void** data,
                          size_t* nbytes);
int32_t vs_tensor_write_staged(const vs_tensor* t, const vs_tensor* staging);
// Copies a tensor of exactly nbytes (in row-major order) into host memory.
int32_t vs_tensor_to_host(const vs_tensor* t, void* dst, size_t nbytes);
// New handle to the same storage (shared, reference counted).
int32_t vs_tensor_share(const vs_tensor* t, vs_tensor** out);
void vs_tensor_free(vs_tensor* t);

// nbytes of page-locked host memory (cudaHostAlloc, without the rounding of
// torch's allocator for it), uninitialized at *data, which kernels on device
// can read. It is freed with its last holder, *out or a view, once the device
// has finished its work.
int32_t vs_host_memory_new(size_t nbytes, int32_t device, vs_host_memory** out,
                           void** data);
void vs_host_memory_free(vs_host_memory* m);
// The whole memory as a contiguous tensor of its device (as
// _C.get_cuda_view_from_cpu_tensor of vLLM makes one), which holds it.
int32_t vs_host_memory_view(const vs_host_memory* m, const int64_t* sizes,
                            size_t ndim, int32_t dtype, vs_tensor** out);

int32_t vs_tensor_ndim(const vs_tensor* t, size_t* out);
// Writes min(len, ndim) sizes / strides.
int32_t vs_tensor_sizes(const vs_tensor* t, int64_t* out, size_t len);
int32_t vs_tensor_strides(const vs_tensor* t, int64_t* out, size_t len);
int32_t vs_tensor_dtype(const vs_tensor* t, int32_t* out);
int32_t vs_tensor_device(const vs_tensor* t, int32_t* device_type,
                         int32_t* device_index);
int32_t vs_tensor_numel(const vs_tensor* t, int64_t* out);
int32_t vs_tensor_is_contiguous(const vs_tensor* t, int32_t* out);
// Address of the first element (Tensor.data_ptr()).
int32_t vs_tensor_data_ptr(const vs_tensor* t, uint64_t* out);
// Tensor.storage_offset() in elements and Tensor.untyped_storage().nbytes(),
// for vLLM's is_weak_contiguous.
int32_t vs_tensor_storage_offset(const vs_tensor* t, int64_t* out);
int32_t vs_tensor_storage_nbytes(const vs_tensor* t, int64_t* out);

// Dispatcher operators.
int32_t vs_op_find(const char* name, const char* overload, vs_op** out);
// Copies the operator schema as text.
int32_t vs_op_schema(const vs_op* op, char* buf, size_t len, size_t* needed);
void vs_op_free(vs_op* op);
// Calls the operator boxed under c10::InferenceMode (the reference runs the
// model forward under torch.inference_mode()). The stack must hold every
// argument of the schema, defaults included; on success it holds the returns.
int32_t vs_op_call(const vs_op* op, vs_stack* stack);

// Cubin modules through the CUDA driver API. Entry points are resolved with
// cudaGetDriverEntryPointByVersion on first use, so the shim does not link
// libcuda. Only ELF cubins are accepted: PTX or fatbins with PTX could make
// the driver JIT-compile at run time.
int32_t vs_module_load(int32_t device, const void* image, size_t len,
                       vs_module** out);
void vs_module_free(vs_module* m);
int32_t vs_module_function(const vs_module* m, const char* name,
                           vs_function** out);
void vs_function_free(vs_function* f);

typedef struct vs_function_attributes {
  int32_t num_regs;
  int32_t local_size_bytes;
  int32_t shared_size_bytes;  // static shared memory
  int32_t const_size_bytes;
  int32_t max_threads_per_block;
  int32_t max_dynamic_shared_size_bytes;
  int32_t binary_version;  // e.g. 75 for sm_75
} vs_function_attributes;
int32_t vs_function_attributes_get(const vs_function* f,
                                   vs_function_attributes* out);
// Kernel parameter sizes in bytes (cuFuncGetParamInfo), in order. Writes
// min(len, count) sizes and stores the count in *count.
int32_t vs_function_param_sizes(const vs_function* f, size_t* out, size_t len,
                                size_t* count);
// Shared-memory setup of Triton 3.8's loadBinary (driver.c) for a kernel
// that uses `shared` bytes of dynamic shared memory.
int32_t vs_function_prepare_shared_triton(const vs_function* f,
                                          int32_t shared);

enum {
  VS_KERNEL_ARG_TENSOR = 1,        // data pointer of a CUDA tensor
  VS_KERNEL_ARG_NULL_POINTER = 2,  // a null device pointer
  VS_KERNEL_ARG_SCALAR = 3,        // `size` low bytes of `bits`
};
typedef struct vs_kernel_arg {
  int32_t kind;
  uint32_t size;
  const vs_tensor* tensor;
  uint64_t bits;  // little-endian value
} vs_kernel_arg;

typedef struct vs_launch_config {
  uint32_t grid[3];
  uint32_t block[3];
  uint32_t shared_bytes;
  vs_stream stream;
  int32_t cooperative;
  int32_t programmatic_serialization;
} vs_launch_config;
// cuLaunchKernelEx. The arguments must match the kernel parameters in count
// and size; tensors and the stream must be on the device of the function.
int32_t vs_launch(const vs_function* f, const vs_launch_config* config,
                  const vs_kernel_arg* args, size_t nargs);

// TVM-FFI modules (FlashInfer 0.7.3), loaded with tvm::ffi::Module::LoadFromFile
// as tvm_ffi.load_module does. Calls follow the Python call path of tvm_ffi
// 0.1.11: tensors are passed as ffi::Tensor made from DLPack, and while the
// call runs, the environment stream of the device of the first CUDA tensor
// argument is torch's current stream on that device.
int32_t vs_tvm_module_load(const char* path, vs_tvm_module** out);
void vs_tvm_module_free(vs_tvm_module* m);
int32_t vs_tvm_module_function(const vs_tvm_module* m, const char* name,
                               vs_tvm_function** out);
void vs_tvm_function_free(vs_tvm_function* f);

enum {
  VS_TVM_NONE = 0,
  VS_TVM_INT = 1,
  VS_TVM_BOOL = 2,
  VS_TVM_FLOAT = 3,
  VS_TVM_TENSOR = 4,     // argument only
  VS_TVM_INT_ARRAY = 5,  // argument only: ffi::Array<int64_t>
};
typedef struct vs_tvm_arg {
  int32_t kind;
  const vs_tensor* tensor;
  int64_t i;  // INT, BOOL (0/1)
  double f;
  const int64_t* ints;
  size_t len;
} vs_tvm_arg;
typedef struct vs_tvm_value {
  int32_t kind;  // NONE, INT, BOOL, FLOAT
  int64_t i;
  double f;
} vs_tvm_value;
int32_t vs_tvm_call(const vs_tvm_function* f, const vs_tvm_arg* args,
                    size_t nargs, vs_tvm_value* out);
// The same call for a function that returns ffi::Array<int64_t>. Fails if the
// array has more than `capacity` entries.
int32_t vs_tvm_call_ints(const vs_tvm_function* f, const vs_tvm_arg* args,
                         size_t nargs, int64_t* out, size_t capacity,
                         size_t* len);

// NCCL 2.31.2 of the image, called the way vLLM's pynccl calls it. One
// communicator per rank; in this runtime each rank is a thread of one process.
typedef struct vs_nccl_comm vs_nccl_comm;
// sizeof(ncclUniqueId).
#define VS_NCCL_UNIQUE_ID_BYTES 128
// ncclGetVersion, e.g. 23102 for 2.31.2.
int32_t vs_nccl_version(int32_t* out);
// ncclGetUniqueId into out[0..len); len must be VS_NCCL_UNIQUE_ID_BYTES.
int32_t vs_nccl_get_unique_id(uint8_t* out, size_t len);
// ncclCommInitRank with device current. Blocks until all nranks ranks have
// called it with the same id, so the ranks must call it concurrently.
int32_t vs_nccl_comm_init_rank(int32_t device, int32_t nranks, const uint8_t* id, size_t id_len,
                               int32_t rank, vs_nccl_comm** out);
// ncclCommAbort: ends the operations that still run on the device and releases
// the communicator without waiting for the other ranks. Later calls on it fail;
// the handle still needs vs_nccl_comm_free.
void vs_nccl_comm_abort(vs_nccl_comm* c);
// ncclCommDestroy, which waits for the ranks on this host to call it as well;
// after vs_nccl_comm_abort only the handle's memory.
void vs_nccl_comm_free(vs_nccl_comm* c);
// _exit: ends the process without exit handlers. Does not return.
void vs_exit_now(int32_t status);
// ncclAllReduce of in into out (both contiguous, same dtype and numel, on the
// communicator's device) on stream s. op: ncclRedOp_t (0 sum, 1 prod, 2 max,
// 3 min, 4 avg). Dtypes as pynccl: int8, uint8, int32, int64, float16,
// float32, float64, bfloat16, float8_e4m3fn.
int32_t vs_nccl_all_reduce(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                           int32_t op, vs_stream s);
// ncclAllGather of in into out (out numel = nranks * in numel, rank-major).
int32_t vs_nccl_all_gather(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                           vs_stream s);
// ncclReduceScatter of in into out (in numel = nranks * out numel; rank r
// receives the reduction of the r-th of nranks equal parts of in). op as for
// vs_nccl_all_reduce.
int32_t vs_nccl_reduce_scatter(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                               int32_t op, vs_stream s);

// CUDA graphs (at::cuda::CUDAGraph).
// torch.cuda.graph_pool_handle(): a new pool id.
int32_t vs_graph_pool_handle(vs_mempool* out);
// torch._C._host_emptyCache(): frees the unused blocks of pinned host memory.
int32_t vs_host_empty_cache(void);
// *out = 1 if work on the stream is recorded into a graph
// (cudaStreamIsCapturing; also for a capture that has become invalid).
int32_t vs_stream_is_capturing(vs_stream s, int32_t* out);
int32_t vs_graph_new(vs_graph** out);
// Destroys the graph and gives its hold on the pool up.
void vs_graph_free(vs_graph* g);
// CUDAGraph::capture_begin(pool) on the current stream, which must not be a
// default stream, with torch's default error mode "global".
int32_t vs_graph_capture_begin(vs_graph* g, vs_mempool pool);
// CUDAGraph::capture_end(): ends the capture and instantiates the graph.
int32_t vs_graph_capture_end(vs_graph* g);
// Ends the capture without a graph to replay, after the recorded work failed.
int32_t vs_graph_capture_abandon(vs_graph* g);
// CUDAGraph::replay(): launches the graph on the current stream.
int32_t vs_graph_replay(vs_graph* g);
// weak_ref_tensor(t): a tensor on the memory of t, which lies in the pool of g, that does not
// keep the memory from being used again in later captures of the pool. It keeps g, and so the
// pool, alive.
int32_t vs_graph_alias(const vs_graph* g, vs_mempool pool, const vs_tensor* t, vs_tensor** out);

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
int32_t vs_stack_push_stream(vs_stack* s, vs_stream v);
// Tensor[]: len live handles.
int32_t vs_stack_push_tensor_list(vs_stack* s, const vs_tensor* const* v, size_t len);
// Tensor?[]: len entries, null for None.
int32_t vs_stack_push_optional_tensor_list(vs_stack* s, const vs_tensor* const* v, size_t len);
int32_t vs_stack_push_device(vs_stack* s, int32_t device_type, int32_t device_index);
int32_t vs_stack_push_double_list(vs_stack* s, const double* v, size_t len);
int32_t vs_stack_push_bool_list(vs_stack* s, const int32_t* v, size_t len);
// int[][]: count lists of lens[i] values each, one after the other in v.
int32_t vs_stack_push_int_list_list(vs_stack* s, const int64_t* v, const size_t* lens,
                                    size_t count);
int32_t vs_stack_len(const vs_stack* s, size_t* out);
int32_t vs_stack_kind(const vs_stack* s, size_t index, int32_t* out);
int32_t vs_stack_get_tensor(const vs_stack* s, size_t index, vs_tensor** out);
int32_t vs_stack_get_int(const vs_stack* s, size_t index, int64_t* out);
int32_t vs_stack_get_double(const vs_stack* s, size_t index, double* out);
int32_t vs_stack_get_bool(const vs_stack* s, size_t index, int32_t* out);
int32_t vs_stack_get_string(const vs_stack* s, size_t index, char* buf,
                            size_t len, size_t* needed);
int32_t vs_stack_get_int_list_len(const vs_stack* s, size_t index, size_t* out);
// Copies the list's len values; len must be its length.
int32_t vs_stack_get_int_list(const vs_stack* s, size_t index, int64_t* out, size_t len);
int32_t vs_stack_get_tensor_list_len(const vs_stack* s, size_t index,
                                     size_t* out);
int32_t vs_stack_get_tensor_list_item(const vs_stack* s, size_t index,
                                      size_t item, vs_tensor** out);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // VLLM_SHIM_H
