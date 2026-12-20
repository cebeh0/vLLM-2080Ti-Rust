// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm) and PyTorch/libtorch.
//
// Registers the entry points of the fork's legacy FlashQLA GDN extension as
// torch operators in the namespace sm75_flashqla. The extension is the fork
// source tools/flashqla_sm75_patches/gdn_forward.cu (MIT, Copyright (c) 2026
// Qwen, Alibaba; docker/sm75/flashqla-LICENSE), compiled unchanged except that
// its PYBIND11_MODULE block is cut off (CMakeLists.txt). In the reference
// image the same functions are the module flash_qla_legacy_gdn, which
// vllm_sm75_flashqla (tools/flashqla_sm75_patches/sm_legacy.py) calls for the
// GDN prefill of gdn_prefill_backend flashqla_legacy. The schemas list the same
// parameters in the same order. Writes are annotated: with an initial state
// the kernel stores the final state into that tensor (gdn_forward.cu:
// final_state = h0) and returns it as the second list element.

#include <ATen/Tensor.h>
#include <torch/library.h>

#include <optional>
#include <vector>

// gdn_forward.cu
std::vector<at::Tensor> gdn_forward(at::Tensor q, at::Tensor k, at::Tensor v, at::Tensor gate,
                                    at::Tensor beta, std::optional<at::Tensor> initial_state,
                                    double scale);
std::vector<at::Tensor> gdn_forward_varlen(at::Tensor q, at::Tensor k, at::Tensor v,
                                           at::Tensor gate, at::Tensor beta,
                                           std::optional<at::Tensor> initial_state, double scale,
                                           at::Tensor cu_seqlens);

TORCH_LIBRARY(sm75_flashqla, m) {
  m.def(
      "gdn_forward(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
      "Tensor(a!)? initial_state, float scale) -> Tensor[]");
  m.def(
      "gdn_forward_varlen(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta, "
      "Tensor(a!)? initial_state, float scale, Tensor cu_seqlens) -> Tensor[]");
}

TORCH_LIBRARY_IMPL(sm75_flashqla, CUDA, m) {
  m.impl("gdn_forward", &gdn_forward);
  m.impl("gdn_forward_varlen", &gdn_forward_varlen);
}
