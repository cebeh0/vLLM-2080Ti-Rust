// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Registers the fork's kernels for Muse Glimmer as torch operators in the
// namespace sm75_muse. The kernels are the fork sources (v0.3.8)
// docker/sm75/runtime/muse/vllm_sm75_muse/{norm,embed,w4a8}.cu (Apache-2.0),
// compiled unchanged. In the reference muse_fast.py, muse_embed.py and w4a8.py
// beside them call the same C functions through ctypes; the checks below are
// theirs, with those added that a wrong pointer would need: devices, layouts
// and sizes.

#include <ATen/Functions.h>
#include <ATen/Tensor.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/util/Exception.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <optional>
#include <tuple>

// norm.cu; half2 is passed by address only.
extern "C" int muse_norm(const void* x, const void* w, const void* r, void* y, int rows, float eps,
                         cudaStream_t stream);
// embed.cu
extern "C" int gather_fp4(const long long* ids, const unsigned long long* w,
                          const unsigned char* s, const float* g, void* y, int rows, int vocab,
                          cudaStream_t stream);
// w4a8.cu
extern "C" {
int muse_w4a8_padded_n(int n);
int muse_w4a8_repack(const void* weight_packed, const void* weight_scale,
                     const void* weight_offset, void* out_codes, void* out_params, int n, int npad,
                     int k, cudaStream_t stream);
int muse_w4a8_quantize(const void* x, void* codes, void* sums, void* scales, int m, int k,
                       cudaStream_t stream);
int muse_w4a8_norm_quantize(const void* x, const void* w, void* codes, void* sums, void* scales,
                            int m, float eps, void* stream);
int muse_w4a8_silu_quantize(const void* gate_up, void* codes, void* sums, void* scales, int m,
                            void* stream);
int muse_w4a8_gemm(const void* weight_codes, const void* params, const void* act_codes,
                   const void* group_sums, const void* token_scales, void* out, int m, int n, int k,
                   int npad, cudaStream_t stream);
int muse_w4a8_gemm_pipeline_copy(const void* weight_codes, const void* params,
                                 const void* act_codes, const void* group_sums,
                                 const void* token_scales, void* out, int m, int n, int k, int npad,
                                 void* local_recv, void* peer_dst, void* local_flags,
                                 void* remote_flags, int base_seq, int chunk_rows, int buffer_slot,
                                 int local_dev, int peer_dev, void* compute_stream,
                                 void* copy_stream);
int muse_w4a8_fused_post_attn_norm_quant(const void* x_local, const void* x_peer,
                                         const void* hidden, const void* w_post,
                                         const void* w_preff, const void* flag, int base_seq,
                                         int chunk_rows, void* residual_out, void* codes,
                                         void* sums, void* scales, int m, float eps_post,
                                         float eps_preff, void* stream);
int muse_w4a8_fused_norm_residual(const void* x_local, const void* x_peer, const void* residual,
                                  const void* w, const void* flag, int base_seq, int chunk_rows,
                                  void* y, int m, float eps, void* stream);
int muse_w4a8_enable_peer(int peer_device);
int muse_w4a8_zero(void* ptr, size_t bytes);
}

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

// --- Fractional INT4 weights, INT8 activations ---------------------------------

// Inputs that share a scale and an offset.
constexpr int64_t kGroup = 256;
// The inputs of the MLP's second layer on one of two ranks, built into
// silu_quantize_9984.
constexpr int64_t kInner = 9984;

int to_int(int64_t value, const char* what) {
  TORCH_CHECK(value >= 0 && value <= std::numeric_limits<int>::max(), what, " ", value);
  return static_cast<int>(value);
}

void* to_address(int64_t address, const char* what) {
  TORCH_CHECK(address != 0, what, " is null");
  return reinterpret_cast<void*>(address);
}

void check_flat(const at::Tensor& t, at::ScalarType dtype, int64_t numel, const at::Tensor& like,
                const char* name) {
  TORCH_CHECK(t.dtype() == dtype && t.numel() == numel && t.is_contiguous() &&
                  t.device() == like.device(),
              name, " must be contiguous ", dtype, " with ", numel, " values on ", like.device(),
              ", got ", t.sizes(), " ", t.dtype(), " on ", t.device());
}

void check_half_rows(const at::Tensor& x, int64_t width, const char* name) {
  TORCH_CHECK(x.dim() == 2 && x.size(0) > 0 && x.size(1) == width && x.dtype() == at::kHalf &&
                  x.is_contiguous(),
              name, " must be contiguous [rows, ", width, "] FP16, got ", x.sizes(), " ",
              x.dtype());
}

void check_norm_weight(const at::Tensor& weight, const at::Tensor& x) {
  check_flat(weight, at::kHalf, kHidden, x, "the weight of a norm");
}

// Eight-bit codes of rows of activations, their sums per group and one scale
// per row, as _Workspace of w4a8.py lays them out.
using Quantized = std::tuple<at::Tensor, at::Tensor, at::Tensor>;

int64_t code_count(int64_t rows, int64_t width) { return (rows + 63) / 64 * 64 * width; }
int64_t sum_count(int64_t rows, int64_t width) { return width / kGroup * ((rows + 7) / 8 * 8); }

Quantized quantized_rows(int64_t rows, int64_t width, const at::Tensor& like) {
  return {at::empty({code_count(rows, width)}, like.options().dtype(at::kByte)),
          at::empty({sum_count(rows, width)}, like.options().dtype(at::kInt)),
          at::empty({rows}, like.options().dtype(at::kFloat))};
}

std::tuple<at::Tensor, at::Tensor> w4a8_repack(const at::Tensor& packed, const at::Tensor& scale,
                                               const at::Tensor& offset) {
  TORCH_CHECK(packed.dim() == 2 && packed.dtype() == at::kByte && packed.is_contiguous() &&
                  packed.size(1) % (kGroup / 2) == 0,
              "the weight must be contiguous [outputs, inputs / 2] uint8 with groups of 256 "
              "inputs, got ",
              packed.sizes(), " ", packed.dtype());
  const int64_t n = packed.size(0);
  const int64_t k = 2 * packed.size(1);
  check_flat(scale, at::kHalf, n * (k / kGroup), packed, "the scales");
  check_flat(offset, at::kHalf, n * (k / kGroup), packed, "the offsets");
  const int npad = muse_w4a8_padded_n(to_int(n, "outputs"));
  const at::Tensor codes = at::empty({k / 2 * npad}, packed.options());
  const at::Tensor params = at::empty({k / kGroup * npad}, packed.options().dtype(at::kInt));
  const c10::cuda::CUDAGuard guard(packed.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(packed.device().index());
  check_status(muse_w4a8_repack(packed.const_data_ptr(), scale.const_data_ptr(),
                                offset.const_data_ptr(), codes.mutable_data_ptr(),
                                params.mutable_data_ptr(), static_cast<int>(n), npad,
                                to_int(k, "inputs"), stream.stream()),
               "muse_w4a8_repack");
  return {codes, params};
}

Quantized w4a8_quantize(const at::Tensor& x) {
  TORCH_CHECK(x.dim() == 2 && x.size(1) % kGroup == 0, "x must be [rows, a multiple of 256], got ",
              x.sizes());
  check_half_rows(x, x.size(1), "x");
  const auto out = quantized_rows(x.size(0), x.size(1), x);
  const auto& [codes, sums, scales] = out;
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  check_status(muse_w4a8_quantize(x.const_data_ptr(), codes.mutable_data_ptr(),
                                  sums.mutable_data_ptr(), scales.mutable_data_ptr(),
                                  to_int(x.size(0), "rows"), to_int(x.size(1), "inputs"),
                                  stream.stream()),
               "muse_w4a8_quantize");
  return out;
}

Quantized w4a8_norm_quantize(const at::Tensor& x, const at::Tensor& weight, double eps) {
  check_half_rows(x, kHidden, "x");
  check_norm_weight(weight, x);
  const auto out = quantized_rows(x.size(0), kHidden, x);
  const auto& [codes, sums, scales] = out;
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  check_status(
      muse_w4a8_norm_quantize(x.const_data_ptr(), weight.const_data_ptr(), codes.mutable_data_ptr(),
                              sums.mutable_data_ptr(), scales.mutable_data_ptr(),
                              to_int(x.size(0), "rows"), static_cast<float>(eps), stream.stream()),
      "muse_w4a8_norm_quantize");
  return out;
}

Quantized w4a8_silu_quantize(const at::Tensor& gate_up) {
  check_half_rows(gate_up, 2 * kInner, "gate_up");
  const auto out = quantized_rows(gate_up.size(0), kInner, gate_up);
  const auto& [codes, sums, scales] = out;
  const c10::cuda::CUDAGuard guard(gate_up.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(gate_up.device().index());
  check_status(muse_w4a8_silu_quantize(gate_up.const_data_ptr(), codes.mutable_data_ptr(),
                                       sums.mutable_data_ptr(), scales.mutable_data_ptr(),
                                       to_int(gate_up.size(0), "rows"), stream.stream()),
               "muse_w4a8_silu_quantize");
  return out;
}

// The sizes of a product of `rows` rows with a weight of w4a8_repack, checked
// against the tensors.
struct Product {
  int m, n, k, npad;
};

Product check_product(const at::Tensor& weight, const at::Tensor& params, const at::Tensor& codes,
                      const at::Tensor& sums, const at::Tensor& scales, int64_t outputs,
                      int64_t inputs) {
  const int64_t rows = scales.numel();
  TORCH_CHECK(rows > 0 && outputs > 0 && inputs > 0 && inputs % kGroup == 0, "a product of ", rows,
              " rows of ", inputs, " with ", outputs, " outputs");
  const Product p{to_int(rows, "rows"), to_int(outputs, "outputs"), to_int(inputs, "inputs"),
                  muse_w4a8_padded_n(to_int(outputs, "outputs"))};
  check_flat(weight, at::kByte, inputs / 2 * p.npad, weight, "the weight");
  check_flat(params, at::kInt, inputs / kGroup * p.npad, weight, "the scales of the weight");
  check_flat(codes, at::kByte, code_count(rows, inputs), weight, "the codes of the rows");
  check_flat(sums, at::kInt, sum_count(rows, inputs), weight, "the sums of the rows");
  check_flat(scales, at::kFloat, rows, weight, "the scales of the rows");
  return p;
}

at::Tensor w4a8_gemm(const at::Tensor& weight, const at::Tensor& params, const at::Tensor& codes,
                     const at::Tensor& sums, const at::Tensor& scales, int64_t outputs,
                     int64_t inputs) {
  const Product p = check_product(weight, params, codes, sums, scales, outputs, inputs);
  const at::Tensor out = at::empty({p.m, p.n}, weight.options().dtype(at::kHalf));
  const c10::cuda::CUDAGuard guard(weight.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(weight.device().index());
  check_status(
      muse_w4a8_gemm(weight.const_data_ptr(), params.const_data_ptr(), codes.const_data_ptr(),
                     sums.const_data_ptr(), scales.const_data_ptr(), out.mutable_data_ptr(), p.m,
                     p.n, p.k, p.npad, stream.stream()),
      "muse_w4a8_gemm");
  return out;
}

// The product, whose finished rows `copy` carries to the peer meanwhile. The
// addresses are those of PeerExchange in w4a8.rs.
at::Tensor w4a8_gemm_send(const at::Tensor& weight, const at::Tensor& params,
                          const at::Tensor& codes, const at::Tensor& sums, const at::Tensor& scales,
                          int64_t outputs, int64_t inputs, int64_t receive, int64_t send,
                          int64_t own_flags, int64_t peer_flags, int64_t seq, int64_t chunk_rows,
                          int64_t peer_device, c10::Stream copy) {
  const Product p = check_product(weight, params, codes, sums, scales, outputs, inputs);
  // The kernels write no more than 16 chunks.
  TORCH_CHECK(chunk_rows > 0 && p.m <= 16 * chunk_rows, p.m, " rows in chunks of ", chunk_rows);
  const at::Tensor out = at::empty({p.m, p.n}, weight.options().dtype(at::kHalf));
  const c10::cuda::CUDAGuard guard(weight.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(weight.device().index());
  check_status(muse_w4a8_gemm_pipeline_copy(
                   weight.const_data_ptr(), params.const_data_ptr(), codes.const_data_ptr(),
                   sums.const_data_ptr(), scales.const_data_ptr(), out.mutable_data_ptr(), p.m,
                   p.n, p.k, p.npad, to_address(receive, "receive"), to_address(send, "send"),
                   to_address(own_flags, "own_flags"), to_address(peer_flags, "peer_flags"),
                   to_int(seq, "sequence number"), to_int(chunk_rows, "chunk_rows"), 0,
                   weight.device().index(), to_int(peer_device, "device"), stream.stream(),
                   c10::cuda::CUDAStream(copy).stream()),
               "muse_w4a8_gemm_pipeline_copy");
  return out;
}

Quantized w4a8_sum_norm_quantize(const at::Tensor& x, int64_t received, const at::Tensor& hidden,
                                 const at::Tensor& weight, const at::Tensor& next_weight,
                                 const at::Tensor& residual, int64_t flags, int64_t seq,
                                 int64_t chunk_rows, double eps, double next_eps) {
  check_half_rows(x, kHidden, "x");
  check_rows(hidden, x, "hidden");
  check_rows(residual, x, "residual");
  check_norm_weight(weight, x);
  check_norm_weight(next_weight, x);
  const auto out = quantized_rows(x.size(0), kHidden, x);
  const auto& [codes, sums, scales] = out;
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  check_status(muse_w4a8_fused_post_attn_norm_quant(
                   x.const_data_ptr(), to_address(received, "received"), hidden.const_data_ptr(),
                   weight.const_data_ptr(), next_weight.const_data_ptr(),
                   to_address(flags, "flags"), to_int(seq, "sequence number"),
                   to_int(chunk_rows, "chunk_rows"), residual.mutable_data_ptr(),
                   codes.mutable_data_ptr(), sums.mutable_data_ptr(), scales.mutable_data_ptr(),
                   to_int(x.size(0), "rows"), static_cast<float>(eps), static_cast<float>(next_eps),
                   stream.stream()),
               "muse_w4a8_fused_post_attn_norm_quant");
  return out;
}

void w4a8_sum_norm(const at::Tensor& x, int64_t received, const at::Tensor& residual,
                   const at::Tensor& weight, const at::Tensor& out, int64_t flags, int64_t seq,
                   int64_t chunk_rows, double eps) {
  check_half_rows(x, kHidden, "x");
  check_rows(residual, x, "residual");
  check_rows(out, x, "out");
  check_norm_weight(weight, x);
  const c10::cuda::CUDAGuard guard(x.device());
  const auto stream = c10::cuda::getCurrentCUDAStream(x.device().index());
  check_status(muse_w4a8_fused_norm_residual(
                   x.const_data_ptr(), to_address(received, "received"), residual.const_data_ptr(),
                   weight.const_data_ptr(), to_address(flags, "flags"),
                   to_int(seq, "sequence number"), to_int(chunk_rows, "chunk_rows"),
                   out.mutable_data_ptr(), to_int(x.size(0), "rows"), static_cast<float>(eps),
                   stream.stream()),
               "muse_w4a8_fused_norm_residual");
}

// For the current device. Since v0.3.9 w4a8_gemm_pipeline_copy ends the process
// unless this variable is set: the fork adds the parts in a kernel of their own
// until it has tried a time limit for the wait. Both ways give the same values
// (vllm-sys/tests/muse_ops.rs).
void w4a8_enable_peer(int64_t peer_device) {
  TORCH_CHECK(setenv("VLLM_MUSE_W4A8_PEER_TRUST_INITIALIZED", "1", 1) == 0, "setenv failed");
  check_status(muse_w4a8_enable_peer(to_int(peer_device, "device")), "muse_w4a8_enable_peer");
}

void w4a8_zero(int64_t address, int64_t bytes) {
  check_status(muse_w4a8_zero(to_address(address, "address"), to_int(bytes, "bytes")),
               "muse_w4a8_zero");
}

}  // namespace

TORCH_LIBRARY(sm75_muse, m) {
  m.def(
      "norm(Tensor x, Tensor weight, Tensor? residual, Tensor(a!) out, float eps) -> ()");
  m.def(
      "gather_fp4(Tensor ids, Tensor weight, Tensor weight_scale, Tensor weight_scale_2, "
      "Tensor(a!) out) -> ()");
  m.def("w4a8_repack(Tensor packed, Tensor scale, Tensor offset) -> (Tensor, Tensor)");
  m.def("w4a8_quantize(Tensor x) -> (Tensor, Tensor, Tensor)");
  m.def("w4a8_norm_quantize(Tensor x, Tensor weight, float eps) -> (Tensor, Tensor, Tensor)");
  m.def("w4a8_silu_quantize(Tensor gate_up) -> (Tensor, Tensor, Tensor)");
  m.def(
      "w4a8_gemm(Tensor weight, Tensor params, Tensor codes, Tensor sums, Tensor scales, "
      "int outputs, int inputs) -> Tensor");
  m.def(
      "w4a8_gemm_send(Tensor weight, Tensor params, Tensor codes, Tensor sums, Tensor scales, "
      "int outputs, int inputs, int receive, int send, int own_flags, int peer_flags, int seq, "
      "int chunk_rows, int peer_device, Stream copy) -> Tensor");
  m.def(
      "w4a8_sum_norm_quantize(Tensor x, int received, Tensor hidden, Tensor weight, "
      "Tensor next_weight, Tensor(a!) residual, int flags, int seq, int chunk_rows, float eps, "
      "float next_eps) -> (Tensor, Tensor, Tensor)");
  m.def(
      "w4a8_sum_norm(Tensor x, int received, Tensor residual, Tensor weight, Tensor(a!) out, "
      "int flags, int seq, int chunk_rows, float eps) -> ()");
  // These two take no tensor that would name a device.
  m.def("w4a8_enable_peer(int peer_device) -> ()", &w4a8_enable_peer);
  m.def("w4a8_zero(int address, int bytes) -> ()", &w4a8_zero);
}

TORCH_LIBRARY_IMPL(sm75_muse, CUDA, m) {
  m.impl("norm", &norm);
  m.impl("gather_fp4", &gather);
  m.impl("w4a8_repack", &w4a8_repack);
  m.impl("w4a8_quantize", &w4a8_quantize);
  m.impl("w4a8_norm_quantize", &w4a8_norm_quantize);
  m.impl("w4a8_silu_quantize", &w4a8_silu_quantize);
  m.impl("w4a8_gemm", &w4a8_gemm);
  m.impl("w4a8_gemm_send", &w4a8_gemm_send);
  m.impl("w4a8_sum_norm_quantize", &w4a8_sum_norm_quantize);
  m.impl("w4a8_sum_norm", &w4a8_sum_norm);
}
