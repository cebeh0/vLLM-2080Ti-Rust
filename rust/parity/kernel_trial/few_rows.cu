// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// The trial of Phase 9, building block 3, in CUDA C++; oxide/src/main.rs is the
// same in Rust. An FP16 matrix product for few rows that reads every weight
// once and adds up in FP32:
//
//   y[r][m] = sum over k of w[m][k] * x[r][k]     r < rows <= 8 * TILES
//
// The matrix instruction of these cards multiplies 16 x 8 by 8 x 8 values. The
// weights are its first operand, 16 outputs at a time, and the rows its second.
//
// A block makes 16 outputs. Its warps share the inputs, step by step, and add
// their sums up at the end. Lane 4 * i + j of a warp reads 8 neighbouring
// inputs k = 8 * j .. 8 * j + 8 of a chunk of 32, for the outputs i and i + 8
// and for the row i. Instruction q takes of each lane the inputs 8 * j + 2 * q
// and the next one: which 8 inputs meet in an instruction does not matter for
// the sum, so nothing has to be sorted or to go through shared memory.
//
// Needs: m a multiple of 16, k of 128, everything 16-byte aligned.

#include <cstdint>

namespace {

constexpr int CHUNK = 32;  // inputs per lane group and load
constexpr int UNROLL = 4;  // chunks per step
constexpr int LANES = 32;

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

template <int TILES>
struct Step {
  uint4 upper[UNROLL], lower[UNROLL], x[TILES][UNROLL];
};

template <int TILES>
__device__ __forceinline__ void load(
    Step<TILES>& step, const uint4* upper, const uint4* lower, const uint4* const (&x)[TILES],
    const bool (&used)[TILES], int at) {
#pragma unroll
  for (int u = 0; u < UNROLL; ++u) {
    step.upper[u] = upper[at + 4 * u];
    step.lower[u] = lower[at + 4 * u];
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      step.x[t][u] = used[t] ? x[t][at + 4 * u] : make_uint4(0, 0, 0, 0);
    }
  }
}

template <int TILES, int WARPS>
__device__ __forceinline__ void few_rows(
    const uint16_t* w, const uint16_t* x, uint16_t* y, int m, int k, int rows) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
  const int i = lane / 4, j = lane % 4;
  const int first = 16 * blockIdx.x;

  // Addresses in units of the 16 bytes that a lane loads.
  const int row_units = k / 8;
  const uint4* upper = reinterpret_cast<const uint4*>(w) + int64_t(first + i) * row_units + j;
  const uint4* lower = upper + int64_t(8) * row_units;
  const uint4* xs[TILES];
  bool used[TILES];
  float sums[TILES][4];
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    xs[t] = reinterpret_cast<const uint4*>(x) + int64_t(8 * t + i) * row_units + j;
    used[t] = 8 * t + i < rows;
#pragma unroll
    for (int c = 0; c < 4; ++c) sums[t][c] = 0.f;
  }

  constexpr int STEP_UNITS = UNROLL * CHUNK / 8;
  Step<TILES> next;
  int at = warp * STEP_UNITS;
  if (at < row_units) load<TILES>(next, upper, lower, xs, used, at);
  while (at < row_units) {
    const Step<TILES> now = next;
    at += WARPS * STEP_UNITS;
    // The next inputs are on their way while these are multiplied.
    if (at < row_units) load<TILES>(next, upper, lower, xs, used, at);
#pragma unroll
    for (int u = 0; u < UNROLL; ++u) {
#pragma unroll
      for (int t = 0; t < TILES; ++t) {
        mma(sums[t], now.upper[u].x, now.lower[u].x, now.x[t][u].x);
        mma(sums[t], now.upper[u].y, now.lower[u].y, now.x[t][u].y);
        mma(sums[t], now.upper[u].z, now.lower[u].z, now.x[t][u].z);
        mma(sums[t], now.upper[u].w, now.lower[u].w, now.x[t][u].w);
      }
    }
  }

  // The first warp adds up the sums of all.
  __shared__ float parts[WARPS][LANES][TILES][4];
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) parts[warp][lane][t][c] = sums[t][c];
  }
  __syncthreads();
  if (warp != 0) return;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    if (!(8 * t + 2 * j < rows)) break;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      float sum = parts[0][lane][t][c];
#pragma unroll
      for (int p = 1; p < WARPS; ++p) sum += parts[p][lane][t][c];
      const int row = 8 * t + 2 * j + c % 2, out = first + i + 8 * (c / 2);
      if (row < rows) y[int64_t(row) * m + out] = to_half(sum);
    }
  }
}

}  // namespace

#define FEW_ROWS(TILES, WARPS)                                                               \
  extern "C" __global__ void few_rows_##TILES##x##WARPS(                                     \
      const uint16_t* w, const uint16_t* x, uint16_t* y, int m, int k, int rows) {           \
    few_rows<TILES, WARPS>(w, x, y, m, k, rows);                                             \
  }

FEW_ROWS(1, 2)
FEW_ROWS(1, 4)
FEW_ROWS(1, 8)
FEW_ROWS(2, 2)
FEW_ROWS(2, 4)
FEW_ROWS(2, 8)
