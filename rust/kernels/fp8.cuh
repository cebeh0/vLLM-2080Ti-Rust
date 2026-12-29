// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

#pragma once

#include <cstdint>

/// The nearest FP8 number (e4m3), at most 448.
__device__ __forceinline__ uint8_t to_fp8(float x) {
  const float size = fminf(fabsf(x), 448.f);
  uint32_t bits;
  if (size < 0x1p-6f) {
    bits = uint32_t(rintf(size * 512.f));
  } else {
    bits = __float_as_uint(size);
    bits += 0x7ffffu + (bits >> 20 & 1u);
    bits = (bits >> 20) - (120u << 3);
  }
  return uint8_t(bits | (__float_as_uint(x) >> 24 & 0x80u));
}
