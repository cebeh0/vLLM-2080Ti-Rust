// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// FP16 matrix products for up to 32 rows, summed in FP32: what the kernels of
// this directory have in common (docs/rust-port/FINDINGS-KERNELS.md).
//
// The matrix instruction of these cards multiplies 16 x 8 by 8 x 8 values. The
// weights are its first operand, 16 outputs at a time, and the rows its second.
// A warp makes 16 outputs for 8, 16, 24 or 32 rows ("tiles" of 8). Its lane 4 * i + j
// reads 8 neighbouring inputs k = 8 * j .. 8 * j + 8 of a chunk of 32: those of
// the outputs i (`upper`) and i + 8 (`lower`) and those of row i. Instruction q
// takes of each lane the inputs 8 * j + 2 * q and the next one. Which 8 inputs
// meet in an instruction does not matter for the sum, so nothing has to be
// sorted. At the end lane 4 * i + j holds the sums of the outputs i and i + 8
// for the rows 2 * j and 2 * j + 1 of each tile.
//
// Addresses count in units of the 16 bytes that a lane loads. A step is UNROLL
// chunks, a constant of the kind of rows; k has to be a multiple of
// 32 * UNROLL.

#pragma once

#include <cstdint>

namespace few_rows {

constexpr int LANES = 32;
constexpr int CHUNK_UNITS = 4;

__device__ __forceinline__ void mma(float (&c)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm volatile(
      "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(b));
}

__device__ __forceinline__ uint16_t to_half(float value) {
  uint16_t bits;
  asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
  return bits;
}

__device__ __forceinline__ float to_float(uint16_t bits) {
  float value;
  asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
  return value;
}

/// Two FP16 values in one register.
__device__ __forceinline__ uint32_t pack(float low, float high) {
  return uint32_t(to_half(low)) | uint32_t(to_half(high)) << 16;
}

__device__ __forceinline__ float low(uint32_t two) { return to_float(uint16_t(two)); }
__device__ __forceinline__ float high(uint32_t two) { return to_float(uint16_t(two >> 16)); }

/// a * b + c on two FP16 values, rounded once.
__device__ __forceinline__ uint32_t fma2(uint32_t a, uint32_t b, uint32_t c) {
  uint32_t out;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
  return out;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return x * sigmoid(x); }

__device__ __forceinline__ const uint4* units(const uint16_t* p) {
  return reinterpret_cast<const uint4*>(p);
}

/// Rows as they lie in memory, `[rows, k]`.
template <int TILES_>
struct PlainRows {
  // Two steps lie in registers; with more rows they have to be shorter.
  static constexpr int TILES = TILES_, UNROLL = TILES_ > 2 ? 2 : 4;
  using Raw = uint4;
  const uint4* x[TILES];

  __device__ __forceinline__ PlainRows(const uint16_t* rows_at, int k, int rows, int lane) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const int row = 8 * t + lane / 4;
      x[t] = row < rows ? units(rows_at) + int64_t(row) * (k / 8) + lane % 4 : nullptr;
    }
  }
  __device__ __forceinline__ Raw load(int t, int at) const {
    return x[t] ? x[t][at] : make_uint4(0, 0, 0, 0);
  }
  __device__ __forceinline__ uint4 values(int, int, const Raw& raw) { return raw; }
};

template <class Rows>
struct Step {
  uint4 upper[Rows::UNROLL], lower[Rows::UNROLL];
  typename Rows::Raw x[Rows::TILES][Rows::UNROLL];
};

template <class Rows>
__device__ __forceinline__ void load(
    Step<Rows>& step, const Rows& rows, const uint4* upper, const uint4* lower, int at) {
#pragma unroll
  for (int u = 0; u < Rows::UNROLL; ++u) {
    const int unit = at + CHUNK_UNITS * u;
    step.upper[u] = upper ? upper[unit] : make_uint4(0, 0, 0, 0);
    step.lower[u] = lower ? lower[unit] : make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int t = 0; t < Rows::TILES; ++t) step.x[t][u] = rows.load(t, unit);
  }
}

/// Adds to `sums` what warp `warp` of `warps` has to do of a product over
/// `k` inputs. `upper` and `lower` point to the lane's first unit; null
/// stands for weights of zero.
template <class Rows>
__device__ __forceinline__ void accumulate(
    float (&sums)[Rows::TILES][4], Rows& rows, const uint4* upper, const uint4* lower, int k,
    int warp, int warps) {
  constexpr int STEP_UNITS = Rows::UNROLL * CHUNK_UNITS;
  const int end = k / 8;
  int at = warp * STEP_UNITS;
  Step<Rows> next;
  if (at < end) load(next, rows, upper, lower, at);
  while (at < end) {
    const Step<Rows> now = next;
    const int here = at;
    at += warps * STEP_UNITS;
    // The next inputs are on their way while these are multiplied.
    if (at < end) load(next, rows, upper, lower, at);
#pragma unroll
    for (int u = 0; u < Rows::UNROLL; ++u) {
#pragma unroll
      for (int t = 0; t < Rows::TILES; ++t) {
        const uint4 x = rows.values(t, here + CHUNK_UNITS * u, now.x[t][u]);
        mma(sums[t], now.upper[u].x, now.lower[u].x, x.x);
        mma(sums[t], now.upper[u].y, now.lower[u].y, x.y);
        mma(sums[t], now.upper[u].z, now.lower[u].z, x.z);
        mma(sums[t], now.upper[u].w, now.lower[u].w, x.w);
      }
    }
  }
}

template <int TILES>
__device__ __forceinline__ void clear(float (&sums)[TILES][4]) {
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) sums[t][c] = 0.f;
  }
}

/// Adds the sums of all warps up; the first warp has them afterwards.
template <int TILES, int WARPS>
__device__ __forceinline__ void collect(
    float (&sums)[TILES][4], float (*parts)[LANES][TILES][4], int warp, int lane) {
  if constexpr (WARPS > 1) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
#pragma unroll
      for (int c = 0; c < 4; ++c) parts[warp][lane][t][c] = sums[t][c];
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float sum = parts[0][lane][t][c];
#pragma unroll
        for (int p = 1; p < WARPS; ++p) sum += parts[p][lane][t][c];
        sums[t][c] = sum;
      }
    }
  }
}

/// The row whose sum is `sums[t][c]` in lane `lane`; its output is
/// `lane / 4 + 8 * (c / 2)`.
__device__ __forceinline__ int row_of(int lane, int t, int c) { return 8 * t + 2 * (lane % 4) + c % 2; }

}  // namespace few_rows
