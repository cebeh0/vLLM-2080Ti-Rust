// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Registers the entry points of the fork's SM75 extensions as torch operators
// in the namespace sm75_fork. The extensions themselves are the fork sources
// docker/sm75/runtime/qwen4/gdn_checkpoints.cu (MIT), qsa_sm75_paged.cu
// (Apache-2.0, kernel contributed by cghgoe in weicj/vLLM-2080Ti-Definitive#279)
// and qsa_det_topk.cu (Apache-2.0, since v0.3.9), compiled unchanged except that
// their PYBIND11_MODULE block is cut off (CMakeLists.txt). In the reference image
// the same functions are reached through that pybind11 block; the schemas below
// list the same parameters in the same order. Writes are annotated: with an initial state the GDN kernels
// store the final state into that tensor (gdn_checkpoints.cu: final_state =
// h0) and return it as the second list element.

#include <ATen/Tensor.h>
#include <c10/util/Exception.h>
#include <torch/library.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <vector>

// gdn_checkpoints.cu
std::vector<at::Tensor> gdn_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor gate,
                                    at::Tensor beta, std::optional<at::Tensor> initial_state,
                                    double scale);
std::vector<at::Tensor> gdn_forward_varlen(at::Tensor q, at::Tensor k, at::Tensor v,
                                           at::Tensor gate, at::Tensor beta,
                                           std::optional<at::Tensor> initial_state, double scale,
                                           at::Tensor cu_seqlens);
std::vector<at::Tensor> gdn_forward_varlen_checkpoints(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor gate, at::Tensor beta,
    at::Tensor initial_state, double scale, at::Tensor cu_seqlens, at::Tensor checkpoints,
    at::Tensor checkpoint_starts, int checkpoint_interval);

// qsa_sm75_paged.cu
void qsa_attn_wmma_launch(const at::Tensor& q, const at::Tensor& k_cache,
                          const at::Tensor& v_cache, const at::Tensor& indices,
                          const at::Tensor& block_table, const at::Tensor& token_to_req,
                          const at::Tensor& partial_output, const at::Tensor& partial_lse,
                          const at::Tensor& output, const at::Tensor& output_gate,
                          double softmax_scale, double output_scale, int64_t num_splits,
                          bool return_lse, const at::Tensor& lut);

// qsa_det_topk.cu, through qsa_det_topk_entry.inc
void qsa_det_topk_canonicalize(const at::Tensor& logits, const at::Tensor& visible,
                               const at::Tensor& indices, int64_t block_topk);

// The environment as the reference's launcher leaves it for this library
// (tools/docker_runtime.sh, QWEN4_SM75_TUNING=1): two warps per block of the
// GDN kernel unless the user exported another number; the kernel's own
// default is eight. The linker sends the library's calls of getenv here
// (--wrap): setenv would race with the threads of a server that read the
// environment.
extern "C" {
char* __real_getenv(const char* name);

__attribute__((visibility("hidden"))) char* __wrap_getenv(const char* name) {
  static char warps[] = "2";
  char* value = __real_getenv(name);
  if (value == nullptr && std::strcmp(name, "VLLM_QWEN4_SM75_GDN_WARPS") == 0) {
    return warps;
  }
  return value;
}
}

namespace {

// Operator schemas carry 64-bit ints; the fork function takes int. pybind11
// rejects Python ints outside the int range, so does this wrapper.
std::vector<at::Tensor> gdn_forward_varlen_checkpoints_op(
    at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor gate, at::Tensor beta,
    at::Tensor initial_state, double scale, at::Tensor cu_seqlens, at::Tensor checkpoints,
    at::Tensor checkpoint_starts, int64_t checkpoint_interval) {
  TORCH_CHECK(checkpoint_interval >= std::numeric_limits<int>::min() &&
                  checkpoint_interval <= std::numeric_limits<int>::max(),
              "checkpoint_interval does not fit into int");
  return gdn_forward_varlen_checkpoints(q, k, v, gate, beta, initial_state, scale, cu_seqlens,
                                        checkpoints, checkpoint_starts,
                                        static_cast<int>(checkpoint_interval));
}

}  // namespace

TORCH_LIBRARY(sm75_fork, m) {
  m.def(
      "gdn_forward(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
      "Tensor(a!)? initial_state, float scale) -> Tensor[]");
  m.def(
      "gdn_forward_varlen(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
      "Tensor(a!)? initial_state, float scale, Tensor cu_seqlens) -> Tensor[]");
  m.def(
      "gdn_forward_varlen_checkpoints(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
      "Tensor(a!) initial_state, float scale, Tensor cu_seqlens, Tensor(b!) checkpoints, "
      "Tensor checkpoint_starts, int checkpoint_interval) -> Tensor[]");
  m.def(
      "qsa_attn_wmma_launch(Tensor q, Tensor k_cache, Tensor v_cache, Tensor indices, "
      "Tensor block_table, Tensor token_to_req, Tensor(a!) partial_output, "
      "Tensor(b!) partial_lse, Tensor(c!) output, Tensor output_gate, float softmax_scale, "
      "float output_scale, int num_splits, bool return_lse, Tensor lut) -> ()");
  m.def(
      "canonicalize_topk(Tensor logits, Tensor visible, Tensor(a!) indices, int block_topk) "
      "-> ()");
}

TORCH_LIBRARY_IMPL(sm75_fork, CUDA, m) {
  m.impl("gdn_forward", &gdn_forward);
  m.impl("gdn_forward_varlen", &gdn_forward_varlen);
  m.impl("gdn_forward_varlen_checkpoints", &gdn_forward_varlen_checkpoints_op);
  m.impl("qsa_attn_wmma_launch", &qsa_attn_wmma_launch);
  m.impl("canonicalize_topk", &qsa_det_topk_canonicalize);
}
