// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Implementation of the C ABI declared in vllm_shim.h on top of libtorch.

#include "vllm_shim.h"

#include <ATen/ATen.h>
#include <ATen/cuda/Sleep.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/DeviceType.h>
#include <c10/core/InferenceMode.h>
#include <c10/core/ScalarType.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAEvent.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <torch/headeronly/version.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>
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
static_assert(static_cast<int>(c10::DeviceType::CPU) == 0, "DeviceType::CPU");
static_assert(static_cast<int>(c10::DeviceType::CUDA) == 1, "DeviceType::CUDA");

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

const c10::IValue& stack_at(const vs_stack* s, size_t index) {
  require(s != nullptr, "stack is null");
  require(index < s->v.size(), "stack index out of range");
  return s->v[index];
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

int32_t vs_cuda_sleep(int64_t cycles) {
  return guarded([&] {
    require(cycles >= 0, "cycles must not be negative");
    at::cuda::sleep(cycles);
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

int32_t vs_stack_kind(const vs_stack* s, size_t index, int32_t* out) {
  return guarded([&] {
    require(out != nullptr, "out is null");
    const auto& v = stack_at(s, index);
    if (v.isNone()) {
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
    require(v.isTensor(), "stack value is not a tensor");
    *out = new vs_tensor{v.toTensor()};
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
    *out = new vs_tensor{list.get(item)};
  });
}

}  // extern "C"
