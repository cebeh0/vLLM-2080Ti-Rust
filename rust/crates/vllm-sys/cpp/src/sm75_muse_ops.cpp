// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Registers the fork's kernels for Muse Glimmer as torch operators in the
// namespace sm75_muse. The kernels are the fork sources (v0.3.8)
// docker/sm75/runtime/muse/vllm_sm75_muse/{norm,embed}.cu (Apache-2.0),
// compiled unchanged. In the reference muse_fast.norm and
// PackedMuseEmbedding.embedding (the .py files beside them) call the same C
// functions through ctypes; the checks below are theirs, with those added that
// a wrong pointer would need: devices, layouts and sizes.

#include <ATen/Tensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>
#include <limits>
#include <optional>

// norm.cu; half2 is passed by address only.
extern "C" int muse_norm(const void* x, const void* w, const void* r, void* y, int rows, float eps,
                         cudaStream_t stream);
// embed.cu
extern "C" int gather_fp4(const long long* ids, const unsigned long long* w,
                          const unsigned char* s, const float* g, void* y, int rows, int vocab,
                          cudaStream_t stream);

namespace {

// Both kernels have the hidden size built in.
constexpr int64_t kHidden = 6656;

int rows_of(int64_t rows) {
  // gather_fp4 counts blocks of 16 values in an int.
  TORCH_CHECK(rows <= std::numeric_limits<int>::max() / (kHidden / 16), rows, " rows");
  return static_cast<int>(rows);
}

void check_rows(const at::Tensor& t, const at::Tensor& x, const char* name) {
  TORCH_CHECK(t.sizes() == x.sizes() && t.device() == x.device() && t.dtype() == at::kHalf &&
                  t.is_contiguous(),
              name, " must be contiguous FP16 like x, got ", t.sizes(), " ", t.dtype());
}

void check_status(int status, const char* name) {
  TORCH_CHECK(status == cudaSuccess, name, ": ",
              cudaGetErrorString(static_cast<cudaError_t>(status)));
}

void norm(const at::Tensor& x, const at::Tensor& weight, const std::optional<at::Tensor>& residual,
          const at::Tensor& out, double eps) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) == kHidden, "x must be [rows, 6656], got ", x.sizes());
  check_rows(x, x, "x");
  check_rows(out, x, "out");
  if (residual.has_value()) {
    check_rows(*residual, x, "residual");
  }
  TORCH_CHECK(weight.device() == x.device() && weight.dtype() == at::kHalf &&
                  weight.numel() == kHidden && weight.is_contiguous(),
              "weight must be contiguous FP16 with 6656 values, got ", weight.sizes(), " ",
              weight.dtype());
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  check_status(muse_norm(x.const_data_ptr(), weight.const_data_ptr(),
                         residual.has_value() ? residual->const_data_ptr() : nullptr,
                         out.mutable_data_ptr(), rows_of(x.size(0)), static_cast<float>(eps),
                         stream.stream()),
               "muse_norm");
}

void gather(const at::Tensor& ids, const at::Tensor& weight, const at::Tensor& weight_scale,
            const at::Tensor& weight_scale_2, const at::Tensor& out) {
  TORCH_CHECK(ids.dim() == 1 && ids.dtype() == at::kLong && ids.is_contiguous(),
              "ids must be contiguous [rows] int64, got ", ids.sizes(), " ", ids.dtype());
  const int64_t vocab = weight.size(0);
  TORCH_CHECK(weight.dim() == 2 && weight.size(1) == kHidden / 2 && weight.dtype() == at::kByte &&
                  weight.is_contiguous(),
              "weight must be contiguous [vocabulary, 3328] uint8, got ", weight.sizes(), " ",
              weight.dtype());
  TORCH_CHECK(weight_scale.dim() == 2 && weight_scale.size(0) == vocab &&
                  weight_scale.size(1) == kHidden / 16 &&
                  weight_scale.dtype() == at::kFloat8_e4m3fn && weight_scale.is_contiguous(),
              "weight_scale must be contiguous [vocabulary, 416] float8_e4m3fn, got ",
              weight_scale.sizes(), " ", weight_scale.dtype());
  TORCH_CHECK(weight_scale_2.numel() == 1 && weight_scale_2.dtype() == at::kFloat,
              "weight_scale_2 must be one float32");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == ids.size(0) && out.size(1) == kHidden &&
                  out.dtype() == at::kHalf && out.is_contiguous(),
              "out must be contiguous [rows, 6656] FP16, got ", out.sizes(), " ", out.dtype());
  for (const auto& t : {weight, weight_scale, weight_scale_2, out}) {
    TORCH_CHECK(t.device() == ids.device(), "all tensors must be on ", ids.device());
  }
  // The kernel indexes the blocks of the vocabulary with an int.
  TORCH_CHECK(vocab <= std::numeric_limits<int>::max() / (kHidden / 16), "vocabulary of ", vocab);
  const c10::cuda::CUDAGuard guard(ids.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(ids.device().index());
  check_status(
      gather_fp4(reinterpret_cast<const long long*>(ids.const_data_ptr()),
                 static_cast<const unsigned long long*>(weight.const_data_ptr()),
                 static_cast<const unsigned char*>(weight_scale.const_data_ptr()),
                 weight_scale_2.const_data_ptr<float>(), out.mutable_data_ptr(),
                 rows_of(ids.size(0)), static_cast<int>(vocab), stream.stream()),
      "gather_fp4");
}

}  // namespace

TORCH_LIBRARY(sm75_muse, m) {
  m.def(
      "norm(Tensor x, Tensor weight, Tensor? residual, Tensor(a!) out, float eps) -> ()");
  m.def(
      "gather_fp4(Tensor ids, Tensor weight, Tensor weight_scale, Tensor weight_scale_2, "
      "Tensor(a!) out) -> ()");
}

TORCH_LIBRARY_IMPL(sm75_muse, CUDA, m) {
  m.impl("norm", &norm);
  m.impl("gather_fp4", &gather);
}
