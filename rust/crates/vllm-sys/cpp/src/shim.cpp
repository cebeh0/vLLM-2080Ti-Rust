// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Implementation of the C ABI declared in vllm_shim.h on top of libtorch.

#include "vllm_shim.h"

#include <ATen/ATen.h>
#include <ATen/DLConvertor.h>
#include <ATen/cuda/CUDAGraph.h>
#include <ATen/cuda/CachingHostAllocator.h>
#include <ATen/cuda/Sleep.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceType.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/ScalarType.h>
#include <c10/core/AllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <torch/headeronly/version.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/extra/module.h>
#include <tvm/ffi/function.h>

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <nccl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <exception>
#include <memory>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

// Rust mirrors these numeric values (vllm-sys/src/tensor.rs).
static_assert(static_cast<int>(c10::ScalarType::Byte) == 0, "ScalarType::Byte");
static_assert(static_cast<int>(c10::ScalarType::Char) == 1, "ScalarType::Char");
static_assert(static_cast<int>(c10::ScalarType::Short) == 2, "ScalarType::Short");
static_assert(static_cast<int>(c10::ScalarType::Int) == 3, "ScalarType::Int");
static_assert(static_cast<int>(c10::ScalarType::Long) == 4, "ScalarType::Long");
static_assert(static_cast<int>(c10::ScalarType::Half) == 5, "ScalarType::Half");
static_assert(static_cast<int>(c10::ScalarType::Float) == 6, "ScalarType::Float");
static_assert(static_cast<int>(c10::ScalarType::Double) == 7, "ScalarType::Double");
static_assert(static_cast<int>(c10::ScalarType::Bool) == 11, "ScalarType::Bool");
static_assert(static_cast<int>(c10::ScalarType::BFloat16) == 15, "ScalarType::BFloat16");
static_assert(static_cast<int>(c10::ScalarType::Float8_e5m2) == 23, "ScalarType::Float8_e5m2");
static_assert(static_cast<int>(c10::ScalarType::Float8_e4m3fn) == 24, "ScalarType::Float8_e4m3fn");
static_assert(static_cast<int>(c10::ScalarType::UInt16) == 27, "ScalarType::UInt16");
static_assert(static_cast<int>(c10::ScalarType::UInt32) == 28, "ScalarType::UInt32");
static_assert(static_cast<int>(c10::ScalarType::UInt64) == 29, "ScalarType::UInt64");
static_assert(static_cast<int>(c10::DeviceType::CPU) == 0, "DeviceType::CPU");
static_assert(static_cast<int>(c10::DeviceType::CUDA) == 1, "DeviceType::CUDA");
// The image's nvidia-nccl-cu13 (CMakeLists.txt checks the library's sha256).
static_assert(NCCL_VERSION_CODE == 23102, "NCCL 2.31.2");
static_assert(sizeof(ncclUniqueId) == VS_NCCL_UNIQUE_ID_BYTES, "ncclUniqueId size");
// vllm-sys/src/dist.rs mirrors ncclRedOp_t.
static_assert(ncclSum == 0 && ncclProd == 1 && ncclMax == 2 && ncclMin == 3 && ncclAvg == 4,
              "ncclRedOp_t");

struct vs_tensor {
  at::Tensor t;
};

struct vs_stack {
  std::vector<c10::IValue> v;
};

struct vs_op {
  c10::OperatorHandle h;
};

struct vs_event {
  at::cuda::CUDAEvent e;
};

struct vs_stream_guard {
  c10::cuda::CUDAStreamGuard g;
};

struct vs_graph {
  // Shared with the tensors of vs_graph_alias.
  std::shared_ptr<at::cuda::CUDAGraph> g = std::make_shared<at::cuda::CUDAGraph>();
};

struct vs_host_memory {
  // Shared with the tensors of vs_host_memory_view.
  std::shared_ptr<void> p;
  size_t nbytes;
  int32_t device;
};

struct vs_module {
  CUmodule m;
  c10::DeviceIndex device;
};

struct vs_function {
  CUfunction f;
  c10::DeviceIndex device;
  std::vector<size_t> param_sizes;
};

struct vs_tvm_module {
  tvm::ffi::Module m;
};

struct vs_tvm_function {
  tvm::ffi::Function f;
  std::string name;
};

struct vs_nccl_comm {
  ncclComm_t comm;
  c10::DeviceIndex device;
  int32_t rank;
  int32_t nranks;
};

static_assert(std::endian::native == std::endian::little,
              "vs_kernel_arg scalars are passed as little-endian bits");

namespace {

thread_local std::string g_last_error;

template <class F>
int32_t guarded(F&& f) {
  try {
    std::forward<F>(f)();
    return 0;
  } catch (const c10::Error& e) {
    g_last_error = e.what_without_backtrace();
  } catch (const std::exception& e) {
    g_last_error = e.what();
  } catch (...) {
    g_last_error = "unknown C++ exception";
  }
  return 1;
}

void require(bool ok, const char* what) {
  if (!ok) {
    throw std::invalid_argument(what);
  }
}

void copy_string(const std::string& s, char* buf, size_t len, size_t* needed) {
  if (needed != nullptr) {
    *needed = s.size();
  }
  if (buf != nullptr && len > 0) {
    const size_t n = std::min(len - 1, s.size());
    std::memcpy(buf, s.data(), n);
    buf[n] = '\0';
  }
}

c10::Device make_device(int32_t device_type, int32_t device_index) {
  const auto type = static_cast<c10::DeviceType>(device_type);
  require(type == c10::DeviceType::CPU || type == c10::DeviceType::CUDA,
          "device type must be CPU (0) or CUDA (1)");
  if (type == c10::DeviceType::CPU) {
    return c10::Device(type);
  }
  require(device_index >= 0 && device_index < 128, "CUDA device index out of range");
  return c10::Device(type, static_cast<c10::DeviceIndex>(device_index));
}

at::TensorOptions make_options(int32_t dtype, int32_t device_type, int32_t device_index) {
  require(dtype >= 0 && dtype < static_cast<int32_t>(c10::ScalarType::NumOptions),
          "dtype out of range");
  return at::TensorOptions()
      .dtype(static_cast<c10::ScalarType>(dtype))
      .device(make_device(device_type, device_index));
}

// Checks the index and initializes the CUDA state of libtorch (including the
// caching allocator) the way torch.cuda._lazy_init() does before
// torch.cuda.memory_stats() and friends. Allocations initialize it on their own.
c10::DeviceIndex cuda_index(int32_t device) {
  require(device >= 0 && device < c10::cuda::device_count(), "CUDA device index out of range");
  at::globalContext().lazyInitDevice(c10::DeviceType::CUDA);
  return static_cast<c10::DeviceIndex>(device);
}

c10::cuda::CUDAStream to_cuda(vs_stream s) {
  return c10::cuda::CUDAStream::unpack3(s.id, cuda_index(s.device), c10::DeviceType::CUDA);
}

vs_stream from_cuda(const c10::cuda::CUDAStream& stream) {
  return vs_stream{stream.id(), static_cast<int32_t>(stream.device_index())};
}

// --- CUDA driver API -------------------------------------------------------

// Fallback values of Triton 3.8 driver.c for enums missing from cuda.h.
constexpr int kFuncAttributeSharedMemoryMode = 17;   // CU_FUNC_ATTRIBUTE_SHARED_MEMORY_MODE
constexpr int kSharedMemoryModeAllowOversized = 3;   // CU_SHARED_MEMORY_MODE_ALLOW_OVERSIZED_SHARED_MEMORY
constexpr int kDefaultMaxSharedBytes = 49152;

struct DriverApi {
  PFN_cuGetErrorName_v6000 get_error_name;
  PFN_cuGetErrorString_v6000 get_error_string;
  PFN_cuCtxGetCurrent_v4000 ctx_get_current;
  PFN_cuCtxSetCurrent_v4000 ctx_set_current;
  PFN_cuCtxGetDevice_v2000 ctx_get_device;
  PFN_cuDeviceGet_v2000 device_get;
  PFN_cuDevicePrimaryCtxRetain_v7000 primary_ctx_retain;
  PFN_cuDeviceGetAttribute_v2000 device_get_attribute;
  PFN_cuModuleLoadData_v2000 module_load_data;
  PFN_cuModuleUnload_v2000 module_unload;
  PFN_cuModuleGetFunction_v2000 module_get_function;
  PFN_cuFuncGetAttribute_v2020 func_get_attribute;
  PFN_cuFuncSetAttribute_v9000 func_set_attribute;
  PFN_cuFuncSetCacheConfig_v3000 func_set_cache_config;
  PFN_cuFuncGetParamInfo_v12040 func_get_param_info;
  PFN_cuLaunchKernelEx_v11060 launch_kernel_ex;
  PFN_cuMemGetAddressRange_v3020 mem_get_address_range;
};

// Resolves the driver function `symbol` with the ABI of CUDA `version`,
// which is the version in the name of the PFN typedef.
template <class F>
void resolve(F& fn, const char* symbol, unsigned int version) {
  void* p = nullptr;
  cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
  const cudaError_t err =
      cudaGetDriverEntryPointByVersion(symbol, &p, version, cudaEnableDefault, &status);
  if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || p == nullptr) {
    throw std::runtime_error(std::string("CUDA driver function ") + symbol + " (ABI " +
                             std::to_string(version) +
                             ") is not available: " + cudaGetErrorString(err));
  }
  fn = reinterpret_cast<F>(p);
}

const DriverApi& driver() {
  // A throwing initializer leaves the static uninitialized; the next call
  // tries again.
  static const DriverApi api = [] {
    DriverApi a{};
    resolve(a.get_error_name, "cuGetErrorName", 6000);
    resolve(a.get_error_string, "cuGetErrorString", 6000);
    resolve(a.ctx_get_current, "cuCtxGetCurrent", 4000);
    resolve(a.ctx_set_current, "cuCtxSetCurrent", 4000);
    resolve(a.ctx_get_device, "cuCtxGetDevice", 2000);
    resolve(a.device_get, "cuDeviceGet", 2000);
    resolve(a.primary_ctx_retain, "cuDevicePrimaryCtxRetain", 7000);
    resolve(a.device_get_attribute, "cuDeviceGetAttribute", 2000);
    resolve(a.module_load_data, "cuModuleLoadData", 2000);
    resolve(a.module_unload, "cuModuleUnload", 2000);
    resolve(a.module_get_function, "cuModuleGetFunction", 2000);
    resolve(a.func_get_attribute, "cuFuncGetAttribute", 2020);
    resolve(a.func_set_attribute, "cuFuncSetAttribute", 9000);
    resolve(a.func_set_cache_config, "cuFuncSetCacheConfig", 3000);
    resolve(a.func_get_param_info, "cuFuncGetParamInfo", 12040);
    resolve(a.launch_kernel_ex, "cuLaunchKernelEx", 11060);
    resolve(a.mem_get_address_range, "cuMemGetAddressRange", 3020);
    return a;
  }();
  return api;
}

// Work on the stream is recorded into a graph, or was until the capture
// became invalid.
bool is_capturing(cudaStream_t stream) {
  cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
  const cudaError_t err = cudaStreamIsCapturing(stream, &status);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaStreamIsCapturing: ") + cudaGetErrorString(err));
  }
  return status != cudaStreamCaptureStatusNone;
}

// Host memory for the values of a contiguous tensor, pinned if the tensor is
// on a GPU.
at::Tensor staging_of(const at::Tensor& dst) {
  require(dst.is_contiguous(), "tensor is not contiguous");
  c10::InferenceMode mode;
  return at::empty(dst.sizes(), dst.options().device(c10::kCPU).pinned_memory(!dst.is_cpu()));
}

// Copies src, from staging_of, to dst without waiting for the device.
void write_staged(const at::Tensor& dst, const at::Tensor& src) {
  // A graph would copy from the pinned block again with every replay.
  require(dst.is_cpu() || !is_capturing(c10::cuda::getCurrentCUDAStream(dst.device().index())),
          "host data written while a graph is captured");
  // The operators run in inference mode, and only there their outputs may
  // be written to.
  c10::InferenceMode mode;
  // Once src is dropped, the pinned block goes back to its allocator, which
  // hands it out again only after the copy has run (copy_ records an event on
  // it).
  dst.copy_(src, /*non_blocking=*/true);
}

std::atomic<uint64_t> g_driver_memory_retries{0};

// Runs a driver call that may need device memory of its own: a kernel's local
// memory at its first launch, a module's code. The caching allocator gives its
// unused blocks back to CUDA only for its own requests (as malloc does in
// CUDACachingAllocator.cpp), so without memory for the driver this gives them
// back and tries once more. A launch that failed this way has enqueued nothing.
// While a graph is recorded the allocator cannot empty its cache (it would have
// to wait for the device), so the error stands.
template <class Call>
CUresult with_driver_memory(Call call) {
  CUresult result = call();
  if (result == CUDA_ERROR_OUT_OF_MEMORY && !is_capturing(c10::cuda::getCurrentCUDAStream())) {
    g_driver_memory_retries.fetch_add(1, std::memory_order_relaxed);
    c10::cuda::CUDACachingAllocator::emptyCache();
    result = call();
  }
  return result;
}

void cu_check(CUresult result, const char* what) {
  if (result == CUDA_SUCCESS) {
    return;
  }
  const char* name = nullptr;
  const char* text = nullptr;
  driver().get_error_name(result, &name);
  driver().get_error_string(result, &text);
  throw std::runtime_error(std::string(what) + " failed: " + (name != nullptr ? name : "?") +
                           " (" + (text != nullptr ? text : "?") + ")");
}

// Makes the primary context of `device` current on this thread, as libtorch
// and Triton (driver.c: cuCtxGetCurrent, else cuDevicePrimaryCtxRetain) use it.
// Call with a CUDAGuard for `device` alive.
void ensure_context(c10::DeviceIndex device) {
  CUcontext ctx = nullptr;
  cu_check(driver().ctx_get_current(&ctx), "cuCtxGetCurrent");
  if (ctx != nullptr) {
    CUdevice current = -1;
    cu_check(driver().ctx_get_device(&current), "cuCtxGetDevice");
    if (current == device) {
      return;
    }
  }
  CUdevice dev = -1;
  cu_check(driver().device_get(&dev, device), "cuDeviceGet");
  cu_check(driver().primary_ctx_retain(&ctx, dev), "cuDevicePrimaryCtxRetain");
  cu_check(driver().ctx_set_current(ctx), "cuCtxSetCurrent");
}

// Checks that [image, image + len) holds a complete 64-bit ELF file (a
// cubin), so that the driver neither reads past the buffer nor JIT-compiles.
void require_cubin(const void* image, size_t len) {
  require(image != nullptr, "image is null");
  const auto* b = static_cast<const unsigned char*>(image);
  require(len >= 64 && b[0] == 0x7f && b[1] == 'E' && b[2] == 'L' && b[3] == 'F' && b[4] == 2,
          "image is not a 64-bit ELF cubin (PTX and fatbins are refused: they could be "
          "JIT-compiled at run time)");
  uint64_t shoff = 0;
  uint16_t shentsize = 0;
  uint16_t shnum = 0;
  std::memcpy(&shoff, b + 0x28, sizeof(shoff));
  std::memcpy(&shentsize, b + 0x3A, sizeof(shentsize));
  std::memcpy(&shnum, b + 0x3C, sizeof(shnum));
  require(shoff <= len && static_cast<uint64_t>(shentsize) * shnum <= len - shoff,
          "cubin is truncated (section headers past the end of the image)");
  uint64_t phoff = 0;
  uint16_t phentsize = 0;
  uint16_t phnum = 0;
  std::memcpy(&phoff, b + 0x20, sizeof(phoff));
  std::memcpy(&phentsize, b + 0x36, sizeof(phentsize));
  std::memcpy(&phnum, b + 0x38, sizeof(phnum));
  require(phoff <= len && static_cast<uint64_t>(phentsize) * phnum <= len - phoff,
          "cubin is truncated (program headers past the end of the image)");
  for (uint16_t i = 0; i < shnum; ++i) {
    const unsigned char* sh = b + shoff + static_cast<uint64_t>(i) * shentsize;
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t size = 0;
    std::memcpy(&type, sh + 0x04, sizeof(type));
    std::memcpy(&offset, sh + 0x18, sizeof(offset));
    std::memcpy(&size, sh + 0x20, sizeof(size));
    constexpr uint32_t kNoBits = 8;
    require(type == kNoBits || (offset <= len && size <= len - offset),
            "cubin is truncated (section data past the end of the image)");
  }
}

// Sets the TVM-FFI environment stream of one CUDA device for the lifetime of
// the guard and restores the previous one, as TVMFFIPyFuncCall does around
// a call from Python.
class TvmEnvStreamGuard {
 public:
  TvmEnvStreamGuard(int32_t device, TVMFFIStreamHandle stream) : device_(device) {
    if (TVMFFIEnvSetStream(kDLCUDA, device_, stream, &previous_) != 0) {
      throw std::runtime_error("TVMFFIEnvSetStream failed");
    }
  }
  TvmEnvStreamGuard(const TvmEnvStreamGuard&) = delete;
  TvmEnvStreamGuard& operator=(const TvmEnvStreamGuard&) = delete;
  ~TvmEnvStreamGuard() { TVMFFIEnvSetStream(kDLCUDA, device_, previous_, nullptr); }

 private:
  int32_t device_;
  TVMFFIStreamHandle previous_ = nullptr;
};

int func_attribute(CUfunction f, CUfunction_attribute attribute, const char* what) {
  int value = 0;
  cu_check(driver().func_get_attribute(&value, attribute, f), what);
  return value;
}

const c10::IValue& stack_at(const vs_stack* s, size_t index) {
  require(s != nullptr, "stack is null");
  require(index < s->v.size(), "stack index out of range");
  return s->v[index];
}

// --- Multi-GPU: CUDA runtime, NVML, NCCL -------------------------------------

void cuda_check(cudaError_t status, const char* what) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status));
  }
}

// NVML through dlopen, as pynvml does; the image ships no nvml.h. The
// numeric values are those of the image's pynvml (NVML_SUCCESS,
// NVML_P2P_CAPS_INDEX_NVLINK, NVML_P2P_STATUS_OK).
constexpr int kNvmlSuccess = 0;
constexpr int kNvmlP2pCapsIndexNvlink = 2;
constexpr int kNvmlP2pStatusOk = 0;

struct NvmlDevice;

struct NvmlApi {
  int (*init_with_flags)(unsigned int);
  int (*shutdown)();
  const char* (*error_string)(int);
  int (*device_get_handle_by_index)(unsigned int, NvmlDevice**);
  int (*device_get_p2p_status)(NvmlDevice*, NvmlDevice*, int, int*);
};

template <class F>
void nvml_symbol(void* handle, const char* name, F& out) {
  void* p = dlsym(handle, name);
  if (p == nullptr) {
    throw std::runtime_error(std::string("libnvidia-ml.so.1 has no ") + name);
  }
  out = reinterpret_cast<F>(p);
}

const NvmlApi& nvml() {
  static const NvmlApi api = [] {
    // Never closed, like pynvml's CDLL handle.
    void* handle = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
      const char* err = dlerror();
      throw std::runtime_error(std::string("dlopen libnvidia-ml.so.1 failed: ") +
                               (err ? err : "unknown error"));
    }
    NvmlApi a{};
    nvml_symbol(handle, "nvmlInitWithFlags", a.init_with_flags);
    nvml_symbol(handle, "nvmlShutdown", a.shutdown);
    nvml_symbol(handle, "nvmlErrorString", a.error_string);
    nvml_symbol(handle, "nvmlDeviceGetHandleByIndex_v2", a.device_get_handle_by_index);
    nvml_symbol(handle, "nvmlDeviceGetP2PStatus", a.device_get_p2p_status);
    return a;
  }();
  return api;
}

void nvml_check(int status, const char* what) {
  if (status != kNvmlSuccess) {
    throw std::runtime_error(std::string(what) + ": " + nvml().error_string(status));
  }
}

// The functions of the status page. Apart from the server's own needs above:
// a driver without one of them only leaves its value out.
constexpr int kNvmlTemperatureGpu = 0;
constexpr int kNvmlTemperatureThresholdSlowdown = 1;
constexpr int kNvmlClockGraphics = 0;
constexpr int kNvmlClockMem = 2;

struct NvmlUtilization {
  unsigned int gpu;
  unsigned int memory;
};

// nvmlMemory_v2_t. Unlike the first version it counts what the driver keeps
// for itself apart from what is used, as nvidia-smi does.
struct NvmlMemory {
  unsigned int version;
  unsigned long long total;
  unsigned long long reserved;
  unsigned long long free;
  unsigned long long used;
};

struct NvmlSensors {
  int (*name)(NvmlDevice*, char*, unsigned int);
  int (*temperature)(NvmlDevice*, int, unsigned int*);
  int (*temperature_threshold)(NvmlDevice*, int, unsigned int*);
  int (*fan)(NvmlDevice*, unsigned int*);
  int (*power)(NvmlDevice*, unsigned int*);
  int (*power_limit)(NvmlDevice*, unsigned int*);
  int (*clock)(NvmlDevice*, int, unsigned int*);
  int (*max_clock)(NvmlDevice*, int, unsigned int*);
  int (*utilization)(NvmlDevice*, NvmlUtilization*);
  int (*memory)(NvmlDevice*, NvmlMemory*);
  int (*throttle_reasons)(NvmlDevice*, unsigned long long*);
};

const NvmlSensors& nvml_sensors() {
  static const NvmlSensors sensors = [] {
    nvml();  // An error if there is no library.
    void* handle = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    const auto find = [&](const char* name, auto& out) {
      out = reinterpret_cast<std::decay_t<decltype(out)>>(handle ? dlsym(handle, name) : nullptr);
    };
    NvmlSensors s{};
    find("nvmlDeviceGetName", s.name);
    find("nvmlDeviceGetTemperature", s.temperature);
    find("nvmlDeviceGetTemperatureThreshold", s.temperature_threshold);
    find("nvmlDeviceGetFanSpeed", s.fan);
    find("nvmlDeviceGetPowerUsage", s.power);
    find("nvmlDeviceGetEnforcedPowerLimit", s.power_limit);
    find("nvmlDeviceGetClockInfo", s.clock);
    find("nvmlDeviceGetMaxClockInfo", s.max_clock);
    find("nvmlDeviceGetUtilizationRates", s.utilization);
    find("nvmlDeviceGetMemoryInfo_v2", s.memory);
    find("nvmlDeviceGetCurrentClocksThrottleReasons", s.throttle_reasons);
    return s;
  }();
  return sensors;
}

// The value a getter writes behind its other arguments, -1 without one.
template <class T, class F, class... Args>
int64_t nvml_value(F getter, NvmlDevice* device, Args... args) {
  T value{};
  if (getter == nullptr || getter(device, args..., &value) != kNvmlSuccess) {
    return -1;
  }
  return static_cast<int64_t>(value);
}

void nccl_check(ncclResult_t status, ncclComm_t comm, const char* what) {
  if (status == ncclSuccess) {
    return;
  }
  std::string message = std::string(what) + ": " + ncclGetErrorString(status);
  const char* last = ncclGetLastError(comm);
  if (last != nullptr && *last != '\0') {
    message += std::string(" (") + last + ")";
  }
  throw std::runtime_error(message);
}

// ncclDataTypeEnum._torch_to_nccl_map of the reference's pynccl_wrapper.py
// (fp8_dtype() is float8_e4m3fn on CUDA).
ncclDataType_t nccl_dtype(c10::ScalarType t) {
  switch (t) {
    case c10::ScalarType::Char:
      return ncclInt8;
    case c10::ScalarType::Byte:
      return ncclUint8;
    case c10::ScalarType::Int:
      return ncclInt32;
    case c10::ScalarType::Long:
      return ncclInt64;
    case c10::ScalarType::Half:
      return ncclFloat16;
    case c10::ScalarType::Float:
      return ncclFloat32;
    case c10::ScalarType::Double:
      return ncclFloat64;
    case c10::ScalarType::BFloat16:
      return ncclBfloat16;
    case c10::ScalarType::Float8_e4m3fn:
      return ncclFloat8e4m3;
    default:
      throw std::invalid_argument(std::string("NCCL collectives do not take dtype ") +
                                  c10::toString(t));
  }
}

// pynccl passes data_ptr() and numel(), which is only correct for contiguous
// tensors on the communicator's device; reject anything else.
void require_nccl_tensor(const vs_nccl_comm* c, const vs_tensor* t, const char* what) {
  require(t != nullptr, "null tensor");
  const auto& x = t->t;
  if (!x.defined() || !x.is_cuda() || x.get_device() != c->device || !x.is_contiguous()) {
    throw std::invalid_argument(std::string(what) + " must be a contiguous tensor on cuda:" +
                                std::to_string(c->device));
  }
}

c10::cuda::CUDAStream require_nccl_stream(const vs_nccl_comm* c, vs_stream s) {
  require(c->comm != nullptr, "communicator was aborted");
  const auto stream = to_cuda(s);
  require(stream.device_index() == c->device, "stream is not on the communicator's device");
  return stream;
}

// Calls `f` as the Python bindings of tvm_ffi do (vllm_shim.h).
tvm::ffi::Any tvm_call(const vs_tvm_function& f, const vs_tvm_arg* args, size_t nargs) {
  // Owners of the objects behind the views during the call.
  std::vector<tvm::ffi::Any> owners;
  owners.reserve(nargs);
  std::vector<tvm::ffi::AnyView> views(nargs);
  int32_t cuda_device = -1;
  for (size_t i = 0; i < nargs; ++i) {
    const auto& arg = args[i];
    switch (arg.kind) {
      case VS_TVM_NONE:
        break;  // a default AnyView is None
      case VS_TVM_INT:
        views[i] = arg.i;
        break;
      case VS_TVM_BOOL:
        views[i] = arg.i != 0;
        break;
      case VS_TVM_FLOAT:
        views[i] = arg.f;
        break;
      case VS_TVM_TENSOR: {
        require(arg.tensor != nullptr, "tensor argument is null");
        const at::Tensor& t = arg.tensor->t;
        if (cuda_device < 0 && t.is_cuda()) {
          cuda_device = t.device().index();
        }
        owners.emplace_back(tvm::ffi::Tensor::FromDLPackVersioned(at::toDLPackVersioned(t)));
        views[i] = owners.back();
        break;
      }
      case VS_TVM_INT_ARRAY:
        require(arg.ints != nullptr || arg.len == 0, "int array is null");
        owners.emplace_back(tvm::ffi::Array<int64_t>(arg.ints, arg.ints + arg.len));
        views[i] = owners.back();
        break;
      default:
        throw std::invalid_argument("unknown TVM-FFI argument kind " + std::to_string(arg.kind));
    }
  }
  tvm::ffi::Any result;
  if (cuda_device >= 0) {
    const auto stream = c10::cuda::getCurrentCUDAStream(static_cast<c10::DeviceIndex>(cuda_device));
    const TvmEnvStreamGuard env_stream(cuda_device, static_cast<TVMFFIStreamHandle>(stream.stream()));
    f.f.CallPacked(views.data(), static_cast<int32_t>(nargs), &result);
  } else {
    f.f.CallPacked(views.data(), static_cast<int32_t>(nargs), &result);
  }
  return result;
}

}  // namespace

extern "C" {

const char* vs_last_error(void) { return g_last_error.c_str(); }

int32_t vs_torch_version(char* buf, size_t len, size_t* needed) {
  return guarded([&] {
    const std::string version = std::to_string(TORCH_VERSION_MAJOR) + "." +
                                std::to_string(TORCH_VERSION_MINOR) + "." +
                                std::to_string(TORCH_VERSION_PATCH);
    copy_string(version, buf, len, needed);
  });
}

int32_t vs_load_library(const char* path) {
  return guarded([&] {
    require(path != nullptr, "path is null");
    // RTLD_LAZY: the vLLM kernel libraries are Python extension modules whose
    // only Python symbol (PyModule_Create2) sits in the module init function,
    // which is never called here. Operator registration runs in the static
    // initializers during dlopen. The handle is never closed because closing
    // would unregister the operators.
    void* handle = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (handle == nullptr) {
      const char* err = dlerror();
      throw std::runtime_error(std::string("dlopen failed: ") + (err ? err : path));
    }
  });
}

int32_t vs_cuda_device_count(int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = static_cast<int32_t>(c10::cuda::device_count());
  });
}

int32_t vs_cuda_synchronize(int32_t device) {
  return guarded([&] {
    c10::cuda::CUDAGuard guard(cuda_index(device));
    c10::cuda::device_synchronize();
  });
}

int32_t vs_cuda_set_device(int32_t device) {
  return guarded([&] { c10::cuda::set_device(cuda_index(device)); });
}

int32_t vs_cuda_current_device(int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = static_cast<int32_t>(c10::cuda::current_device());
  });
}

int32_t vs_cuda_multi_processor_count(int32_t device, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    // The same field torch reads into multi_processor_count (cudaDeviceProp
    // ::multiProcessorCount); the attribute query avoids filling the whole
    // property struct.
    int count = 0;
    cuda_check(cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, cuda_index(device)),
               "cudaDeviceGetAttribute(cudaDevAttrMultiProcessorCount)");
    *out = static_cast<int32_t>(count);
  });
}

int32_t vs_cuda_memory_stats(int32_t device, vs_memory_stats* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStats(cuda_index(device));
    // Index 0 is StatType::AGGREGATE (small and large pools together).
    const auto& allocated = stats.allocated_bytes[0];
    const auto& reserved = stats.reserved_bytes[0];
    out->allocated_bytes = allocated.current;
    out->allocated_peak_bytes = allocated.peak;
    out->reserved_bytes = reserved.current;
    out->reserved_peak_bytes = reserved.peak;
  });
}

int32_t vs_cuda_reset_peak_memory_stats(int32_t device) {
  return guarded([&] { c10::cuda::CUDACachingAllocator::resetPeakStats(cuda_index(device)); });
}

int32_t vs_cuda_mem_get_info(int32_t device, int64_t* free_bytes, int64_t* total_bytes) {
  return guarded([&] {
    require(free_bytes != nullptr && total_bytes != nullptr, "out is null");
    // torch.cuda.mem_get_info: cudaMemGetInfo under a guard for the device.
    const c10::cuda::CUDAGuard guard(cuda_index(device));
    size_t free = 0;
    size_t total = 0;
    cuda_check(cudaMemGetInfo(&free, &total), "cudaMemGetInfo");
    *free_bytes = static_cast<int64_t>(free);
    *total_bytes = static_cast<int64_t>(total);
  });
}

int32_t vs_cuda_empty_cache(void) {
  return guarded([&] { c10::cuda::CUDACachingAllocator::emptyCache(); });
}

int32_t vs_cuda_set_allocator_settings(const char* settings) {
  return guarded([&] {
    require(settings != nullptr, "settings is null");
    c10::CachingAllocator::setAllocatorSettings(settings);
  });
}

int32_t vs_cuda_allocator_settings(char* buf, size_t len, size_t* needed) {
  return guarded(
      [&] { copy_string(c10::CachingAllocator::getAllocatorSettings(), buf, len, needed); });
}

int32_t vs_cuda_ipc_shareable(int32_t device, uint64_t ptr, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const c10::DeviceIndex index = cuda_index(device);
    const c10::cuda::CUDAGuard guard(index);
    ensure_context(index);
    CUdeviceptr base = 0;
    size_t size = 0;
    cu_check(driver().mem_get_address_range(&base, &size, static_cast<CUdeviceptr>(ptr)),
             "cuMemGetAddressRange");
    cudaIpcMemHandle_t handle{};
    const cudaError_t status = cudaIpcGetMemHandle(&handle, reinterpret_cast<void*>(base));
    if (status == cudaErrorInvalidValue) {
      // The runtime keeps a failed call's status as its last error; this one
      // is an answer.
      (void)cudaGetLastError();
      *out = 0;
      return;
    }
    cuda_check(status, "cudaIpcGetMemHandle");
    *out = 1;
  });
}

int32_t vs_cuda_expandable_segments(int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = c10::CachingAllocator::AcceleratorAllocatorConfig::use_expandable_segments() ? 1 : 0;
  });
}

uint64_t vs_driver_memory_retries(void) {
  return g_driver_memory_retries.load(std::memory_order_relaxed);
}

int32_t vs_cuda_sleep(int64_t cycles) {
  return guarded([&] {
    require(cycles >= 0, "cycles must not be negative");
    at::cuda::sleep(cycles);
  });
}

int32_t vs_cuda_can_access_peer(int32_t device, int32_t peer, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    int can = 0;
    cuda_check(cudaDeviceCanAccessPeer(&can, cuda_index(device), cuda_index(peer)),
               "cudaDeviceCanAccessPeer");
    *out = can != 0 ? 1 : 0;
  });
}

int32_t vs_nvml_nvlink_p2p(int32_t physical_a, int32_t physical_b, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require(physical_a >= 0 && physical_b >= 0, "device index is negative");
    const auto& api = nvml();
    nvml_check(api.init_with_flags(0), "nvmlInitWithFlags");
    int connected = 0;
    try {
      NvmlDevice* a = nullptr;
      NvmlDevice* b = nullptr;
      nvml_check(api.device_get_handle_by_index(static_cast<unsigned int>(physical_a), &a),
                 "nvmlDeviceGetHandleByIndex");
      nvml_check(api.device_get_handle_by_index(static_cast<unsigned int>(physical_b), &b),
                 "nvmlDeviceGetHandleByIndex");
      int status = -1;
      // vLLM catches NVMLError of this call and reports "not connected".
      if (api.device_get_p2p_status(a, b, kNvmlP2pCapsIndexNvlink, &status) == kNvmlSuccess) {
        connected = status == kNvmlP2pStatusOk ? 1 : 0;
      }
    } catch (...) {
      api.shutdown();
      throw;
    }
    nvml_check(api.shutdown(), "nvmlShutdown");
    *out = connected;
  });
}

int32_t vs_nvml_open(void) {
  return guarded([&] { nvml_check(nvml().init_with_flags(0), "nvmlInitWithFlags"); });
}

int32_t vs_nvml_close(void) {
  return guarded([&] { nvml_check(nvml().shutdown(), "nvmlShutdown"); });
}

int32_t vs_nvml_card(int32_t physical, vs_nvml_sensors* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require(physical >= 0, "device index is negative");
    NvmlDevice* card = nullptr;
    nvml_check(nvml().device_get_handle_by_index(static_cast<unsigned int>(physical), &card),
               "nvmlDeviceGetHandleByIndex");
    const auto& api = nvml_sensors();
    vs_nvml_sensors s{};
    if (api.name == nullptr || api.name(card, s.name, sizeof(s.name)) != kNvmlSuccess) {
      s.name[0] = '\0';
    }
    s.temperature = nvml_value<unsigned int>(api.temperature, card, kNvmlTemperatureGpu);
    s.slowdown_temperature = nvml_value<unsigned int>(api.temperature_threshold, card,
                                                      kNvmlTemperatureThresholdSlowdown);
    s.fan = nvml_value<unsigned int>(api.fan, card);
    s.power = nvml_value<unsigned int>(api.power, card);
    s.power_limit = nvml_value<unsigned int>(api.power_limit, card);
    s.clock = nvml_value<unsigned int>(api.clock, card, kNvmlClockGraphics);
    s.max_clock = nvml_value<unsigned int>(api.max_clock, card, kNvmlClockGraphics);
    s.memory_clock = nvml_value<unsigned int>(api.clock, card, kNvmlClockMem);
    s.throttle_reasons = nvml_value<unsigned long long>(api.throttle_reasons, card);
    NvmlUtilization load{};
    const bool has_load =
        api.utilization != nullptr && api.utilization(card, &load) == kNvmlSuccess;
    s.load = has_load ? static_cast<int64_t>(load.gpu) : -1;
    NvmlMemory memory{};
    memory.version = sizeof(NvmlMemory) | (2U << 24U);
    const bool has_memory = api.memory != nullptr && api.memory(card, &memory) == kNvmlSuccess;
    s.memory_used = has_memory ? static_cast<int64_t>(memory.used) : -1;
    s.memory_total = has_memory ? static_cast<int64_t>(memory.total) : -1;
    *out = s;
  });
}

int32_t vs_stream_current(int32_t device, vs_stream* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = from_cuda(c10::cuda::getCurrentCUDAStream(cuda_index(device)));
  });
}

int32_t vs_stream_default(int32_t device, vs_stream* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = from_cuda(c10::cuda::getDefaultCUDAStream(cuda_index(device)));
  });
}

int32_t vs_stream_from_pool(int32_t device, int32_t priority, vs_stream* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = from_cuda(c10::cuda::getStreamFromPool(static_cast<int>(priority),
                                                  cuda_index(device)));
  });
}

int32_t vs_stream_set_current(vs_stream s) {
  return guarded([&] { c10::cuda::setCurrentCUDAStream(to_cuda(s)); });
}

int32_t vs_stream_synchronize(vs_stream s) {
  return guarded([&] { to_cuda(s).synchronize(); });
}

int32_t vs_stream_query(vs_stream s, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = to_cuda(s).query() ? 1 : 0;
  });
}

int32_t vs_stream_raw(vs_stream s, void** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = static_cast<void*>(to_cuda(s).stream());
  });
}

int32_t vs_stream_priority(vs_stream s, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = to_cuda(s).priority();
  });
}

int32_t vs_stream_guard_new(vs_stream s, vs_stream_guard** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = new vs_stream_guard{c10::cuda::CUDAStreamGuard(to_cuda(s))};
  });
}

void vs_stream_guard_free(vs_stream_guard* g) { delete g; }

int32_t vs_stream_is_capturing(vs_stream s, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = is_capturing(to_cuda(s).stream()) ? 1 : 0;
  });
}

int32_t vs_graph_pool_handle(vs_mempool* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const c10::MempoolId_t id = at::cuda::graph_pool_handle();
    *out = vs_mempool{id.first, id.second};
  });
}

int32_t vs_host_empty_cache(void) {
  return guarded([&] { at::getHostAllocator(at::kCUDA)->empty_cache(); });
}

int32_t vs_graph_new(vs_graph** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = new vs_graph{};
  });
}

void vs_graph_free(vs_graph* g) { delete g; }

int32_t vs_graph_capture_begin(vs_graph* g, vs_mempool pool) {
  return guarded([&] {
    require(g != nullptr, "graph is null");
    g->g->capture_begin({pool.first, pool.second}, cudaStreamCaptureModeGlobal);
  });
}

int32_t vs_graph_capture_end(vs_graph* g) {
  return guarded([&] {
    require(g != nullptr, "graph is null");
    g->g->capture_end();
  });
}

int32_t vs_graph_capture_abandon(vs_graph* g) {
  return guarded([&] {
    require(g != nullptr, "graph is null");
    g->g->capture_end_pre();
  });
}

int32_t vs_graph_replay(vs_graph* g) {
  return guarded([&] {
    require(g != nullptr, "graph is null");
    require(g->g->has_graph_exec(), "the graph has no finished capture");
    g->g->replay();
  });
}

int32_t vs_graph_alias(const vs_graph* g, vs_mempool pool, const vs_tensor* t, vs_tensor** out) {
  return guarded([&] {
    require(g != nullptr && t != nullptr && out != nullptr, "null argument");
    require(g->g->has_graph_exec(), "the graph has no finished capture");
    const c10::MempoolId_t id{pool.first, pool.second};
    const auto address = reinterpret_cast<uintptr_t>(t->t.storage().data());
    const auto in_pool = [&](const auto& segment) {
      return segment.owner_private_pool_id == id && address >= segment.address &&
             address < segment.address + segment.total_size;
    };
    const auto segments = c10::cuda::CUDACachingAllocator::snapshot(id, false).segments;
    require(t->t.is_cuda() && std::any_of(segments.begin(), segments.end(), in_pool),
            "the tensor does not lie in the graph's pool");
    *out = new vs_tensor{at::from_blob(t->t.data_ptr(), t->t.sizes(), t->t.strides(),
                                       [keep = g->g](void*) {}, t->t.options())};
  });
}

int32_t vs_event_new(int32_t enable_timing, int32_t blocking, vs_event** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    // As torch/csrc/cuda/Event.cpp builds the flags of torch.cuda.Event.
    const unsigned int flags = (blocking != 0 ? cudaEventBlockingSync : cudaEventDefault) |
                               (enable_timing != 0 ? cudaEventDefault : cudaEventDisableTiming);
    *out = new vs_event{at::cuda::CUDAEvent(flags)};
  });
}

void vs_event_free(vs_event* e) { delete e; }

int32_t vs_event_record(vs_event* e, vs_stream s) {
  return guarded([&] {
    require(e != nullptr, "event is null");
    e->e.record(to_cuda(s));
  });
}

int32_t vs_event_wait(vs_event* e, vs_stream s) {
  return guarded([&] {
    require(e != nullptr, "event is null");
    e->e.block(to_cuda(s));
  });
}

int32_t vs_event_query(const vs_event* e, int32_t* out) {
  return guarded([&] {
    require(e != nullptr && out != nullptr, "null argument");
    *out = e->e.query() ? 1 : 0;
  });
}

int32_t vs_event_synchronize(const vs_event* e) {
  return guarded([&] {
    require(e != nullptr, "event is null");
    e->e.synchronize();
  });
}

int32_t vs_event_elapsed_ms(const vs_event* start, const vs_event* end, float* out) {
  return guarded([&] {
    require(start != nullptr && end != nullptr && out != nullptr, "null argument");
    *out = start->e.elapsed_time(end->e);
  });
}

int32_t vs_tensor_empty(const int64_t* sizes, size_t ndim, int32_t dtype, int32_t device_type,
                        int32_t device_index, vs_tensor** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require(sizes != nullptr || ndim == 0, "sizes is null");
    auto t = at::empty(c10::IntArrayRef(sizes, ndim), make_options(dtype, device_type, device_index));
    *out = new vs_tensor{std::move(t)};
  });
}

int32_t vs_tensor_from_host(const void* data, size_t nbytes, const int64_t* sizes, size_t ndim,
                            int32_t dtype, int32_t device_type, int32_t device_index,
                            vs_tensor** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require(sizes != nullptr || ndim == 0, "sizes is null");
    const auto options = make_options(dtype, device_type, device_index);
    auto dst = at::empty(c10::IntArrayRef(sizes, ndim), options);
    require(static_cast<size_t>(dst.nbytes()) == nbytes, "byte length does not match shape and dtype");
    if (nbytes > 0) {
      require(data != nullptr, "data is null");
      // from_blob does not copy; copy_ below copies synchronously before the
      // borrowed host buffer goes out of scope.
      auto src = at::from_blob(const_cast<void*>(data), c10::IntArrayRef(sizes, ndim),
                               options.device(c10::kCPU));
      dst.copy_(src, /*non_blocking=*/false);
    }
    *out = new vs_tensor{std::move(dst)};
  });
}

int32_t vs_host_memory_new(size_t nbytes, int32_t device, vs_host_memory** out, void** data) {
  return guarded([&] {
    require(out != nullptr && data != nullptr, "null argument");
    require(nbytes > 0, "no bytes to allocate");
    c10::cuda::CUDAGuard guard(cuda_index(device));
    void* p = nullptr;
    C10_CUDA_CHECK(cudaHostAlloc(&p, nbytes, cudaHostAllocDefault));
    // Kernels that read the memory may still be running; the runtime does not
    // say that cudaFreeHost waits for them.
    std::shared_ptr<void> memory(p, [device](void* p) {
      int previous = 0;
      const bool known = cudaGetDevice(&previous) == cudaSuccess;
      cudaSetDevice(device);
      cudaDeviceSynchronize();
      cudaFreeHost(p);
      if (known) cudaSetDevice(previous);
    });
    *data = p;
    *out = new vs_host_memory{std::move(memory), nbytes, device};
  });
}

void vs_host_memory_free(vs_host_memory* m) { delete m; }

int32_t vs_host_memory_view(const vs_host_memory* m, const int64_t* sizes, size_t ndim,
                            int32_t dtype, vs_tensor** out) {
  return guarded([&] {
    require(m != nullptr && out != nullptr, "null argument");
    require(sizes != nullptr || ndim == 0, "sizes is null");
    const auto options =
        make_options(dtype, static_cast<int32_t>(c10::DeviceType::CUDA), m->device);
    // Checks the sizes too: an empty tensor on no device takes no memory.
    const auto shape = at::empty(c10::IntArrayRef(sizes, ndim), options.device(c10::kMeta));
    require(static_cast<size_t>(shape.nbytes()) == m->nbytes,
            "byte length does not match shape and dtype");
    *out = new vs_tensor{at::from_blob(m->p.get(), c10::IntArrayRef(sizes, ndim),
                                       [keep = m->p](void*) {}, options)};
  });
}

int32_t vs_tensor_write(const vs_tensor* t, const void* data, size_t nbytes) {
  return guarded([&] {
    require(t != nullptr, "tensor is null");
    const auto& dst = t->t;
    require(static_cast<size_t>(dst.nbytes()) == nbytes, "byte length does not match tensor");
    const auto src = staging_of(dst);
    if (nbytes == 0) return;
    require(data != nullptr, "data is null");
    std::memcpy(src.data_ptr(), data, nbytes);
    write_staged(dst, src);
  });
}

int32_t vs_tensor_staging(const vs_tensor* t, vs_tensor** out, void** data, size_t* nbytes) {
  return guarded([&] {
    require(t != nullptr && out != nullptr && data != nullptr && nbytes != nullptr,
            "null argument");
    auto staging = staging_of(t->t);
    *data = staging.data_ptr();
    *nbytes = static_cast<size_t>(staging.nbytes());
    *out = new vs_tensor{std::move(staging)};
  });
}

int32_t vs_tensor_write_staged(const vs_tensor* t, const vs_tensor* staging) {
  return guarded([&] {
    require(t != nullptr && staging != nullptr, "null argument");
    require(staging->t.is_cpu() && staging->t.sizes() == t->t.sizes() &&
                staging->t.dtype() == t->t.dtype(),
            "the staging memory is that of another tensor");
    if (t->t.numel() == 0) return;
    write_staged(t->t, staging->t);
  });
}

int32_t vs_tensor_to_host(const vs_tensor* t, void* dst, size_t nbytes) {
  return guarded([&] {
    require(t != nullptr, "tensor is null");
    auto host = t->t.contiguous().to(c10::kCPU);
    require(static_cast<size_t>(host.nbytes()) == nbytes, "byte length does not match tensor");
    if (nbytes > 0) {
      require(dst != nullptr, "destination is null");
      std::memcpy(dst, host.data_ptr(), nbytes);
    }
  });
}

int32_t vs_tensor_share(const vs_tensor* t, vs_tensor** out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = new vs_tensor{t->t};
  });
}

void vs_tensor_free(vs_tensor* t) { delete t; }

int32_t vs_tensor_ndim(const vs_tensor* t, size_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = static_cast<size_t>(t->t.dim());
  });
}

int32_t vs_tensor_sizes(const vs_tensor* t, int64_t* out, size_t len) {
  return guarded([&] {
    require(t != nullptr && (out != nullptr || len == 0), "null argument");
    const auto sizes = t->t.sizes();
    for (size_t i = 0; i < len && i < sizes.size(); ++i) {
      out[i] = sizes[i];
    }
  });
}

int32_t vs_tensor_strides(const vs_tensor* t, int64_t* out, size_t len) {
  return guarded([&] {
    require(t != nullptr && (out != nullptr || len == 0), "null argument");
    const auto strides = t->t.strides();
    for (size_t i = 0; i < len && i < strides.size(); ++i) {
      out[i] = strides[i];
    }
  });
}

int32_t vs_tensor_dtype(const vs_tensor* t, int32_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = static_cast<int32_t>(t->t.scalar_type());
  });
}

int32_t vs_tensor_device(const vs_tensor* t, int32_t* device_type, int32_t* device_index) {
  return guarded([&] {
    require(t != nullptr && device_type != nullptr && device_index != nullptr, "null argument");
    const auto d = t->t.device();
    *device_type = static_cast<int32_t>(d.type());
    *device_index = static_cast<int32_t>(d.index());
  });
}

int32_t vs_tensor_numel(const vs_tensor* t, int64_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = t->t.numel();
  });
}

int32_t vs_tensor_data_ptr(const vs_tensor* t, uint64_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = reinterpret_cast<uint64_t>(t->t.data_ptr());
  });
}

int32_t vs_tensor_storage_offset(const vs_tensor* t, int64_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = t->t.storage_offset();
  });
}

int32_t vs_tensor_storage_nbytes(const vs_tensor* t, int64_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    require(t->t.has_storage(), "tensor has no storage");
    *out = static_cast<int64_t>(t->t.storage().nbytes());
  });
}

int32_t vs_tensor_is_contiguous(const vs_tensor* t, int32_t* out) {
  return guarded([&] {
    require(t != nullptr && out != nullptr, "null argument");
    *out = t->t.is_contiguous() ? 1 : 0;
  });
}

int32_t vs_op_find(const char* name, const char* overload, vs_op** out) {
  return guarded([&] {
    require(name != nullptr && overload != nullptr && out != nullptr, "null argument");
    auto handle = c10::Dispatcher::singleton().findSchema({name, overload});
    if (!handle.has_value()) {
      throw std::runtime_error(std::string("operator not registered: ") + name +
                               (overload[0] != '\0' ? std::string(".") + overload : std::string()));
    }
    *out = new vs_op{*handle};
  });
}

int32_t vs_op_schema(const vs_op* op, char* buf, size_t len, size_t* needed) {
  return guarded([&] {
    require(op != nullptr, "op is null");
    std::ostringstream os;
    os << op->h.schema();
    copy_string(os.str(), buf, len, needed);
  });
}

void vs_op_free(vs_op* op) { delete op; }

int32_t vs_op_call(const vs_op* op, vs_stack* stack) {
  return guarded([&] {
    require(op != nullptr && stack != nullptr, "null argument");
    const auto expected = op->h.schema().arguments().size();
    if (stack->v.size() != expected) {
      std::ostringstream os;
      os << "operator " << op->h.schema().name() << " expects " << expected
         << " arguments (boxed calls need every argument, defaults included), got "
         << stack->v.size();
      throw std::invalid_argument(os.str());
    }
    c10::InferenceMode inference_mode;
    op->h.callBoxed(stack->v);
  });
}

int32_t vs_stack_new(vs_stack** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    *out = new vs_stack{};
  });
}

void vs_stack_free(vs_stack* s) { delete s; }

int32_t vs_stack_push_none(vs_stack* s) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back();
  });
}

int32_t vs_stack_push_tensor(vs_stack* s, const vs_tensor* t) {
  return guarded([&] {
    require(s != nullptr && t != nullptr, "null argument");
    s->v.emplace_back(t->t);
  });
}

int32_t vs_stack_push_int(vs_stack* s, int64_t v) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back(v);
  });
}

int32_t vs_stack_push_double(vs_stack* s, double v) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back(v);
  });
}

int32_t vs_stack_push_bool(vs_stack* s, int32_t v) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back(v != 0);
  });
}

int32_t vs_module_load(int32_t device, const void* image, size_t len, vs_module** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require_cubin(image, len);
    const auto index = cuda_index(device);
    const c10::cuda::CUDAGuard guard(index);
    ensure_context(index);
    CUmodule m = nullptr;
    cu_check(with_driver_memory([&] { return driver().module_load_data(&m, image); }),
             "cuModuleLoadData");
    *out = new vs_module{m, index};
  });
}

void vs_module_free(vs_module* m) {
  if (m == nullptr) {
    return;
  }
  // Errors cannot be reported from here; the module is unloaded with its
  // context at process exit in any case.
  guarded([&] {
    const c10::cuda::CUDAGuard guard(m->device);
    ensure_context(m->device);
    cu_check(driver().module_unload(m->m), "cuModuleUnload");
  });
  delete m;
}

int32_t vs_module_function(const vs_module* m, const char* name, vs_function** out) {
  return guarded([&] {
    require(m != nullptr && name != nullptr && out != nullptr, "null argument");
    const c10::cuda::CUDAGuard guard(m->device);
    ensure_context(m->device);
    CUfunction f = nullptr;
    cu_check(driver().module_get_function(&f, m->m, name), "cuModuleGetFunction");
    std::vector<size_t> sizes;
    constexpr size_t kMaxParams = 4096;
    for (size_t i = 0; i < kMaxParams; ++i) {
      size_t offset = 0;
      size_t size = 0;
      const CUresult r = driver().func_get_param_info(f, i, &offset, &size);
      if (r == CUDA_ERROR_INVALID_VALUE) {
        break;  // past the last parameter
      }
      cu_check(r, "cuFuncGetParamInfo");
      sizes.push_back(size);
    }
    require(sizes.size() < kMaxParams, "kernel reports too many parameters");
    *out = new vs_function{f, m->device, std::move(sizes)};
  });
}

void vs_function_free(vs_function* f) { delete f; }

int32_t vs_function_attributes_get(const vs_function* f, vs_function_attributes* out) {
  return guarded([&] {
    require(f != nullptr && out != nullptr, "null argument");
    const c10::cuda::CUDAGuard guard(f->device);
    ensure_context(f->device);
    out->num_regs = func_attribute(f->f, CU_FUNC_ATTRIBUTE_NUM_REGS, "NUM_REGS");
    out->local_size_bytes =
        func_attribute(f->f, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, "LOCAL_SIZE_BYTES");
    out->shared_size_bytes =
        func_attribute(f->f, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "SHARED_SIZE_BYTES");
    out->const_size_bytes =
        func_attribute(f->f, CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES, "CONST_SIZE_BYTES");
    out->max_threads_per_block =
        func_attribute(f->f, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, "MAX_THREADS_PER_BLOCK");
    out->max_dynamic_shared_size_bytes = func_attribute(
        f->f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, "MAX_DYNAMIC_SHARED_SIZE_BYTES");
    out->binary_version =
        func_attribute(f->f, CU_FUNC_ATTRIBUTE_BINARY_VERSION, "BINARY_VERSION");
  });
}

int32_t vs_function_param_sizes(const vs_function* f, size_t* out, size_t len, size_t* count) {
  return guarded([&] {
    require(f != nullptr && count != nullptr && (out != nullptr || len == 0), "null argument");
    *count = f->param_sizes.size();
    std::copy_n(f->param_sizes.begin(), std::min(len, f->param_sizes.size()), out);
  });
}

int32_t vs_function_prepare_shared_triton(const vs_function* f, int32_t shared) {
  return guarded([&] {
    require(f != nullptr, "function is null");
    require(shared >= 0, "shared must not be negative");
    const c10::cuda::CUDAGuard guard(f->device);
    ensure_context(f->device);
    CUdevice dev = -1;
    cu_check(driver().device_get(&dev, f->device), "cuDeviceGet");
    int shared_optin = 0;
    cu_check(driver().device_get_attribute(
                 &shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev),
             "cuDeviceGetAttribute");
    // Same steps as loadBinary in triton/backends/nvidia/driver.c (3.8.0).
    if (shared > kDefaultMaxSharedBytes && shared_optin > kDefaultMaxSharedBytes) {
      if (driver().func_set_attribute(
              f->f, static_cast<CUfunction_attribute>(kFuncAttributeSharedMemoryMode),
              kSharedMemoryModeAllowOversized) != CUDA_SUCCESS) {
        cu_check(driver().func_set_cache_config(f->f, CU_FUNC_CACHE_PREFER_SHARED),
                 "cuFuncSetCacheConfig");
        const int shared_static =
            func_attribute(f->f, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, "SHARED_SIZE_BYTES");
        cu_check(driver().func_set_attribute(f->f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                                             shared_optin - shared_static),
                 "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)");
      }
    }
  });
}

int32_t vs_launch(const vs_function* f, const vs_launch_config* config, const vs_kernel_arg* args,
                  size_t nargs) {
  return guarded([&] {
    require(f != nullptr && config != nullptr && (args != nullptr || nargs == 0),
            "null argument");
    const auto stream = to_cuda(config->stream);
    require(stream.device_index() == f->device, "stream is on another device than the kernel");
    if (nargs != f->param_sizes.size()) {
      throw std::invalid_argument("kernel takes " + std::to_string(f->param_sizes.size()) +
                                  " parameters, got " + std::to_string(nargs));
    }
    std::vector<uint64_t> storage(nargs);
    std::vector<void*> params(nargs);
    for (size_t i = 0; i < nargs; ++i) {
      const auto& arg = args[i];
      size_t size = 0;
      switch (arg.kind) {
        case VS_KERNEL_ARG_TENSOR: {
          require(arg.tensor != nullptr, "tensor argument is null");
          const auto& t = arg.tensor->t;
          if (!t.is_cuda() || t.device().index() != f->device) {
            throw std::invalid_argument("kernel parameter " + std::to_string(i) +
                                        ": tensor is not on the kernel's CUDA device");
          }
          const auto ptr = reinterpret_cast<uintptr_t>(t.data_ptr());
          std::memcpy(&storage[i], &ptr, sizeof(ptr));
          size = sizeof(CUdeviceptr);
          break;
        }
        case VS_KERNEL_ARG_NULL_POINTER:
          storage[i] = 0;
          size = sizeof(CUdeviceptr);
          break;
        case VS_KERNEL_ARG_SCALAR:
          require(arg.size == 1 || arg.size == 2 || arg.size == 4 || arg.size == 8,
                  "scalar size must be 1, 2, 4 or 8 bytes");
          storage[i] = arg.bits;
          size = arg.size;
          break;
        default:
          throw std::invalid_argument("unknown kernel argument kind " + std::to_string(arg.kind));
      }
      if (size != f->param_sizes[i]) {
        throw std::invalid_argument("kernel parameter " + std::to_string(i) + " has " +
                                    std::to_string(f->param_sizes[i]) + " bytes, argument has " +
                                    std::to_string(size));
      }
      // Little-endian: the first `size` bytes of storage[i] are the value.
      params[i] = &storage[i];
    }

    CUlaunchAttribute attrs[2];
    unsigned int num_attrs = 0;
    if (config->programmatic_serialization != 0) {
      attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
      attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
      ++num_attrs;
    }
    if (config->cooperative != 0) {
      attrs[num_attrs].id = CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
      attrs[num_attrs].value.cooperative = 1;
      ++num_attrs;
    }
    CUlaunchConfig launch{};
    launch.gridDimX = config->grid[0];
    launch.gridDimY = config->grid[1];
    launch.gridDimZ = config->grid[2];
    launch.blockDimX = config->block[0];
    launch.blockDimY = config->block[1];
    launch.blockDimZ = config->block[2];
    launch.sharedMemBytes = config->shared_bytes;
    launch.hStream = stream.stream();
    launch.attrs = attrs;
    launch.numAttrs = num_attrs;

    const c10::cuda::CUDAGuard guard(f->device);
    ensure_context(f->device);
    cu_check(with_driver_memory([&] {
               return driver().launch_kernel_ex(&launch, f->f, params.data(), nullptr);
             }),
             "cuLaunchKernelEx");
  });
}

int32_t vs_tvm_module_load(const char* path, vs_tvm_module** out) {
  return guarded([&] {
    require(path != nullptr && out != nullptr, "null argument");
    auto loaded = tvm::ffi::Module::LoadFromFile(path);
    // The library stays mapped when the last reference to the module is gone.
    // The CUDA runtime finds a kernel by the address of its host function and
    // keeps what it knows about it: another library with kernels at the
    // addresses of an unloaded one would launch those of the old one. The
    // reference holds its modules in a cache and never unloads one either.
    void* kept = dlopen(path, RTLD_LAZY | RTLD_NOLOAD | RTLD_NODELETE);
    if (kept == nullptr) {
      const char* why = dlerror();
      throw std::runtime_error(std::string("cannot keep ") + path + " loaded: " +
                               (why != nullptr ? why : "unknown error"));
    }
    dlclose(kept);
    *out = new vs_tvm_module{std::move(loaded)};
  });
}

void vs_tvm_module_free(vs_tvm_module* m) { delete m; }

int32_t vs_tvm_module_function(const vs_tvm_module* m, const char* name, vs_tvm_function** out) {
  return guarded([&] {
    require(m != nullptr && name != nullptr && out != nullptr, "null argument");
    auto f = m->m->GetFunction(name);
    if (!f.has_value()) {
      throw std::invalid_argument(std::string("module has no function ") + name);
    }
    *out = new vs_tvm_function{*f, name};
  });
}

void vs_tvm_function_free(vs_tvm_function* f) { delete f; }

int32_t vs_tvm_call(const vs_tvm_function* f, const vs_tvm_arg* args, size_t nargs,
                    vs_tvm_value* out) {
  return guarded([&] {
    require(f != nullptr && out != nullptr && (args != nullptr || nargs == 0), "null argument");
    const tvm::ffi::Any result = tvm_call(*f, args, nargs);
    *out = vs_tvm_value{VS_TVM_NONE, 0, 0.0};
    switch (result.type_index()) {
      case kTVMFFINone:
        break;
      case kTVMFFIInt:
        *out = vs_tvm_value{VS_TVM_INT, result.cast<int64_t>(), 0.0};
        break;
      case kTVMFFIBool:
        *out = vs_tvm_value{VS_TVM_BOOL, result.cast<bool>() ? 1 : 0, 0.0};
        break;
      case kTVMFFIFloat:
        *out = vs_tvm_value{VS_TVM_FLOAT, 0, result.cast<double>()};
        break;
      default:
        throw std::runtime_error(f->name + " returned " + result.GetTypeKey() +
                                 ", which vllm-sys does not convert");
    }
  });
}

int32_t vs_tvm_call_ints(const vs_tvm_function* f, const vs_tvm_arg* args, size_t nargs,
                         int64_t* out, size_t capacity, size_t* len) {
  return guarded([&] {
    require(f != nullptr && out != nullptr && len != nullptr && (args != nullptr || nargs == 0),
            "null argument");
    const auto result = tvm_call(*f, args, nargs).cast<tvm::ffi::Array<int64_t>>();
    if (result.size() > capacity) {
      throw std::runtime_error(f->name + " returned " + std::to_string(result.size()) +
                               " integers, the caller has room for " + std::to_string(capacity));
    }
    std::copy(result.begin(), result.end(), out);
    *len = result.size();
  });
}

int32_t vs_stack_push_stream(vs_stack* s, vs_stream v) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back(c10::Stream(to_cuda(v)));
  });
}

int32_t vs_stack_push_int_list(vs_stack* s, const int64_t* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    c10::List<int64_t> list;
    list.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      list.push_back(v[i]);
    }
    s->v.emplace_back(std::move(list));
  });
}

int32_t vs_stack_push_tensor_list(vs_stack* s, const vs_tensor* const* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    c10::List<at::Tensor> list;
    list.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      require(v[i] != nullptr, "null tensor in list");
      list.push_back(v[i]->t);
    }
    s->v.emplace_back(std::move(list));
  });
}

int32_t vs_stack_push_optional_tensor_list(vs_stack* s, const vs_tensor* const* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    c10::List<std::optional<at::Tensor>> list;
    list.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      list.push_back(v[i] == nullptr ? std::optional<at::Tensor>() : std::optional<at::Tensor>(v[i]->t));
    }
    s->v.emplace_back(std::move(list));
  });
}

int32_t vs_stack_push_device(vs_stack* s, int32_t device_type, int32_t device_index) {
  return guarded([&] {
    require(s != nullptr, "stack is null");
    s->v.emplace_back(make_device(device_type, device_index));
  });
}

int32_t vs_stack_push_double_list(vs_stack* s, const double* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    c10::List<double> list;
    list.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      list.push_back(v[i]);
    }
    s->v.emplace_back(std::move(list));
  });
}

int32_t vs_stack_push_bool_list(vs_stack* s, const int32_t* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    c10::List<bool> list;
    list.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      list.push_back(v[i] != 0);
    }
    s->v.emplace_back(std::move(list));
  });
}

int32_t vs_stack_push_string(vs_stack* s, const char* v, size_t len) {
  return guarded([&] {
    require(s != nullptr && (v != nullptr || len == 0), "null argument");
    s->v.emplace_back(std::string(v, len));
  });
}

int32_t vs_stack_len(const vs_stack* s, size_t* out) {
  return guarded([&] {
    require(s != nullptr && out != nullptr, "null argument");
    *out = s->v.size();
  });
}

int32_t vs_stack_push_int_list_list(vs_stack* s, const int64_t* v, const size_t* lens,
                                    size_t count) {
  return guarded([&] {
    require(s != nullptr && (lens != nullptr || count == 0), "null argument");
    c10::List<c10::List<int64_t>> lists;
    lists.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      require(v != nullptr || lens[i] == 0, "null argument");
      c10::List<int64_t> list;
      list.reserve(lens[i]);
      for (size_t j = 0; j < lens[i]; ++j) {
        list.push_back(*v++);
      }
      lists.push_back(std::move(list));
    }
    s->v.emplace_back(std::move(lists));
  });
}

int32_t vs_stack_kind(const vs_stack* s, size_t index, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    // An undefined tensor (an output an op did not compute, e.g. a masked
    // gradient) is None, as torch's Python bindings return it.
    if (v.isNone() || (v.isTensor() && !v.toTensor().defined())) {
      *out = VS_VALUE_NONE;
    } else if (v.isTensor()) {
      *out = VS_VALUE_TENSOR;
    } else if (v.isInt()) {
      *out = VS_VALUE_INT;
    } else if (v.isDouble()) {
      *out = VS_VALUE_DOUBLE;
    } else if (v.isBool()) {
      *out = VS_VALUE_BOOL;
    } else if (v.isTensorList()) {
      *out = VS_VALUE_TENSOR_LIST;
    } else if (v.isIntList()) {
      *out = VS_VALUE_INT_LIST;
    } else if (v.isString()) {
      *out = VS_VALUE_STRING;
    } else {
      *out = VS_VALUE_OTHER;
    }
  });
}

int32_t vs_stack_get_tensor(const vs_stack* s, size_t index, vs_tensor** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isTensor() && v.toTensor().defined(), "stack value is not a defined tensor");
    *out = new vs_tensor{v.toTensor()};
  });
}

int32_t vs_stack_get_int_list_len(const vs_stack* s, size_t index, size_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isIntList(), "stack value is not an int list");
    *out = v.toIntList().size();
  });
}

int32_t vs_stack_get_int_list(const vs_stack* s, size_t index, int64_t* out, size_t len) {
  return guarded([&] {
    const auto& v = stack_at(s, index);
    require(v.isIntList(), "stack value is not an int list");
    const auto list = v.toIntList();
    require(list.size() == len && (out != nullptr || len == 0), "wrong length of an int list");
    for (size_t i = 0; i < len; ++i) {
      out[i] = list.get(i);
    }
  });
}

int32_t vs_stack_get_int(const vs_stack* s, size_t index, int64_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isInt(), "stack value is not an int");
    *out = v.toInt();
  });
}

int32_t vs_stack_get_double(const vs_stack* s, size_t index, double* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isDouble(), "stack value is not a double");
    *out = v.toDouble();
  });
}

int32_t vs_stack_get_bool(const vs_stack* s, size_t index, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isBool(), "stack value is not a bool");
    *out = v.toBool() ? 1 : 0;
  });
}

int32_t vs_stack_get_string(const vs_stack* s, size_t index, char* buf, size_t len,
                            size_t* needed) {
  return guarded([&] {
    const auto& v = stack_at(s, index);
    require(v.isString(), "stack value is not a string");
    copy_string(v.toStringRef(), buf, len, needed);
  });
}

int32_t vs_stack_get_tensor_list_len(const vs_stack* s, size_t index, size_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isTensorList(), "stack value is not a tensor list");
    *out = v.toTensorList().size();
  });
}

int32_t vs_stack_get_tensor_list_item(const vs_stack* s, size_t index, size_t item,
                                      vs_tensor** out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    require(v.isTensorList(), "stack value is not a tensor list");
    const auto list = v.toTensorList();
    require(item < list.size(), "tensor list index out of range");
    auto t = list.get(item);
    require(t.defined(), "tensor list item is undefined");
    *out = new vs_tensor{std::move(t)};
  });
}

int32_t vs_nccl_version(int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    int version = 0;
    nccl_check(ncclGetVersion(&version), nullptr, "ncclGetVersion");
    *out = version;
  });
}

int32_t vs_nccl_get_unique_id(uint8_t* out, size_t len) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    require(len == sizeof(ncclUniqueId), "unique id buffer must hold 128 bytes");
    ncclUniqueId id;
    nccl_check(ncclGetUniqueId(&id), nullptr, "ncclGetUniqueId");
    std::memcpy(out, &id, sizeof id);
  });
}

int32_t vs_nccl_comm_init_rank(int32_t device, int32_t nranks, const uint8_t* id, size_t id_len,
                               int32_t rank, vs_nccl_comm** out) {
  return guarded([&] {
    require(id != nullptr && out != nullptr, "null argument");
    require(id_len == sizeof(ncclUniqueId), "unique id must have 128 bytes");
    require(nranks > 0 && rank >= 0 && rank < nranks, "rank out of range");
    const auto index = cuda_index(device);
    ncclUniqueId uid;
    std::memcpy(&uid, id, sizeof uid);
    // pynccl: with torch.accelerator.device_index(device): ncclCommInitRank(...)
    c10::cuda::CUDAGuard guard(index);
    ncclComm_t comm = nullptr;
    nccl_check(ncclCommInitRank(&comm, nranks, uid, rank), nullptr, "ncclCommInitRank");
    *out = new vs_nccl_comm{comm, index, rank, nranks};
  });
}

void vs_nccl_comm_abort(vs_nccl_comm* c) {
  if (c != nullptr && c->comm != nullptr) {
    // Setting the device can throw; nothing may be thrown into Rust.
    guarded([&] {
      c10::cuda::CUDAGuard guard(c->device);
      (void)ncclCommAbort(c->comm);
    });
    c->comm = nullptr;
  }
}

void vs_nccl_comm_free(vs_nccl_comm* c) {
  if (c != nullptr) {
    if (c->comm != nullptr) {
      guarded([&] {
        c10::cuda::CUDAGuard guard(c->device);
        (void)ncclCommDestroy(c->comm);
      });
    }
    delete c;
  }
}

void vs_exit_now(int32_t status) { _exit(status); }

int32_t vs_nccl_all_reduce(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                           int32_t op, vs_stream s) {
  return guarded([&] {
    require(c != nullptr, "communicator is null");
    require_nccl_tensor(c, in, "all_reduce input");
    require_nccl_tensor(c, out, "all_reduce output");
    require(in->t.scalar_type() == out->t.scalar_type(), "input and output dtypes differ");
    require(in->t.numel() == out->t.numel(), "input and output sizes differ");
    require(op >= ncclSum && op <= ncclAvg, "reduction op out of range");
    const auto stream = require_nccl_stream(c, s);
    c10::cuda::CUDAGuard guard(c->device);
    nccl_check(ncclAllReduce(in->t.data_ptr(), out->t.data_ptr(),
                             static_cast<size_t>(in->t.numel()), nccl_dtype(in->t.scalar_type()),
                             static_cast<ncclRedOp_t>(op), c->comm, stream.stream()),
               c->comm, "ncclAllReduce");
  });
}

int32_t vs_nccl_all_gather(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                           vs_stream s) {
  return guarded([&] {
    require(c != nullptr, "communicator is null");
    require_nccl_tensor(c, in, "all_gather input");
    require_nccl_tensor(c, out, "all_gather output");
    require(in->t.scalar_type() == out->t.scalar_type(), "input and output dtypes differ");
    require(out->t.numel() == in->t.numel() * c->nranks,
            "all_gather output must hold nranks times the input");
    const auto stream = require_nccl_stream(c, s);
    c10::cuda::CUDAGuard guard(c->device);
    nccl_check(ncclAllGather(in->t.data_ptr(), out->t.data_ptr(),
                             static_cast<size_t>(in->t.numel()), nccl_dtype(in->t.scalar_type()),
                             c->comm, stream.stream()),
               c->comm, "ncclAllGather");
  });
}

int32_t vs_nccl_reduce_scatter(const vs_nccl_comm* c, const vs_tensor* in, const vs_tensor* out,
                               int32_t op, vs_stream s) {
  return guarded([&] {
    require(c != nullptr, "communicator is null");
    require_nccl_tensor(c, in, "reduce_scatter input");
    require_nccl_tensor(c, out, "reduce_scatter output");
    require(in->t.scalar_type() == out->t.scalar_type(), "input and output dtypes differ");
    require(in->t.numel() == out->t.numel() * c->nranks,
            "reduce_scatter input must hold nranks times the output");
    require(op >= ncclSum && op <= ncclAvg, "reduction op out of range");
    const auto stream = require_nccl_stream(c, s);
    c10::cuda::CUDAGuard guard(c->device);
    nccl_check(ncclReduceScatter(in->t.data_ptr(), out->t.data_ptr(),
                                 static_cast<size_t>(out->t.numel()),
                                 nccl_dtype(in->t.scalar_type()), static_cast<ncclRedOp_t>(op),
                                 c->comm, stream.stream()),
               c->comm, "ncclReduceScatter");
  });
}

}  // extern "C"
