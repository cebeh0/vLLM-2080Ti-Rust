
// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive).
// Appended to the fork's qsa_det_topk.cu by cpp/CMakeLists.txt in place of its
// pybind11 block: canonicalize_topk is in an unnamed namespace.
void qsa_det_topk_canonicalize(const at::Tensor& logits, const at::Tensor& visible,
                               const at::Tensor& indices, int64_t block_topk) {
  canonicalize_topk(logits, visible, indices, block_topk);
}
