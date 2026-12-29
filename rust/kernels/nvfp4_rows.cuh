// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// Products of NVFP4 weights with up to 16 rows of FP16 values, summed in FP32.
//
// The weights lie as Humming's `weight_repack_nk<4, 16, ...>` leaves them
// (humming/kernel/process.cuh): one row of memory for 16 inputs, and in it 512
// bytes for 64 outputs, 16 for each lane of a warp. Lane 4 * i + j has in word
// g the outputs 16 * g + i and 16 * g + i + 8, of each the inputs 2 * j,
// 2 * j + 1, 8 + 2 * j and 9 + 2 * j, the even ones in the lower half of the
// word. Behind the matrix instruction this is the order that it takes. The
// scales, one FP8 number for an output's 16 inputs, are sorted for the lanes
// too: lane 4 * i + j reads the 8 bytes of the outputs i, i + 8, ..., i + 56.
//
// A code (E2M1) times its scale (E4M3) has six significant bits, so FP16 holds
// a weight exactly, and the sums are the only thing that is rounded.
//
// The rows should lie in the same order ("sorted"): 16 bytes per lane for 32
// inputs of the 8 rows of a tile. The kernels that make them write them so.

#pragma once

#include "few_rows.cuh"

namespace nvfp4_rows {

using namespace few_rows;

/// Outputs of a block; a lane has a pair of every GROUPS groups of 16.
constexpr int OUTPUTS = 64, GROUPS = 4;
/// Inputs of a step, two rows of the weights' memory.
constexpr int STEP = 32;
/// The sums come out this many times too small, see `weights_of`.
constexpr float SUM_SCALE = 256.f;

template <int TILES>
using Sums = float[GROUPS][TILES][4];

/// a * b on two FP16 values.
__device__ __forceinline__ uint32_t mul2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

struct Weights {
  const uint4* codes;
  const uint2* scales;
  /// The scale of the whole tensor.
  const float* scale;
  /// With the rows of zeros that Humming adds.
  int outputs;
};

/// The codes AT and AT + 4 of a word as FP16 numbers, 2^-14 times too small:
/// the code's exponent and fraction are the last bits of FP16's exponent and
/// the first of its fraction, and FP16's smallest numbers go on like E2M1's.
template <int AT>
__device__ __forceinline__ uint32_t codes_of(uint32_t word) {
  constexpr int TO_SIGN = 12 - 4 * AT, TO_REST = 9 - 4 * AT;
  uint32_t rest;
  if constexpr (TO_REST >= 0) rest = word << TO_REST;
  else rest = word >> -TO_REST;
  return (word << TO_SIGN & 0x80008000u) | (rest & 0x0e000e00u);
}

/// The scale in byte AT of a word, twice, 2^6 times too large. FP8's exponent
/// is read as FP16's, which makes it 2^8 times smaller. Scales have no sign.
template <int AT>
__device__ __forceinline__ uint32_t scale_of(uint32_t word) {
  return mul2((word >> 8 * AT & 0xffu) * 0x00800080u, 0x74007400u);
}

/// Adds a word's outputs for 16 inputs; `x` has a tile's inputs for the first
/// and for the last 8 of them.
template <int TILES>
__device__ __forceinline__ void add_word(
    float (&sums)[TILES][4], uint32_t word, uint32_t upper_scale, uint32_t lower_scale,
    const uint32_t (&first)[TILES], const uint32_t (&last)[TILES]) {
  const uint32_t upper0 = mul2(codes_of<0>(word), upper_scale);
  const uint32_t upper1 = mul2(codes_of<1>(word), upper_scale);
  const uint32_t lower0 = mul2(codes_of<2>(word), lower_scale);
  const uint32_t lower1 = mul2(codes_of<3>(word), lower_scale);
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    mma(sums[t], upper0, lower0, first[t]);
    mma(sums[t], upper1, lower1, last[t]);
  }
}

template <int TILES>
__device__ __forceinline__ void add_inputs(
    Sums<TILES>& sums, const uint4& codes, const uint2& scales, const uint32_t (&first)[TILES],
    const uint32_t (&last)[TILES]) {
  add_word<TILES>(sums[0], codes.x, scale_of<0>(scales.x), scale_of<1>(scales.x), first, last);
  add_word<TILES>(sums[1], codes.y, scale_of<2>(scales.x), scale_of<3>(scales.x), first, last);
  add_word<TILES>(sums[2], codes.z, scale_of<0>(scales.y), scale_of<1>(scales.y), first, last);
  add_word<TILES>(sums[3], codes.w, scale_of<2>(scales.y), scale_of<3>(scales.y), first, last);
}

/// Where the two values 2 * pair and 2 * pair + 1 of a row lie in sorted rows,
/// in units of two values.
template <int TILES>
__device__ __forceinline__ int64_t sorted_at(int row, int pair) {
  const int step = pair / (STEP / 2), in_step = pair % (STEP / 2);
  const int lane = 4 * (row % 8) + in_step % 4;
  return ((int64_t(step) * TILES + row / 8) * LANES + lane) * 4 + in_step / 4;
}

/// Rows in the order of the lanes.
template <int TILES>
struct SortedRows {
  using Raw = uint4;
  const uint4* x;

  __device__ __forceinline__ SortedRows(const uint32_t* rows, int lane)
      : x(reinterpret_cast<const uint4*>(rows) + lane) {}
  __device__ __forceinline__ Raw load(int t, int step) const {
    return x[(int64_t(step) * TILES + t) * LANES];
  }
  __device__ __forceinline__ uint4 values(const Raw& raw) const { return raw; }
};

/// Rows as they lie in memory, `[rows, k]`, times sorted ones.
template <int TILES>
struct GatedRows {
  struct Raw {
    uint4 x, gate;
  };
  const uint32_t* x[TILES];
  SortedRows<TILES> gates;

  __device__ __forceinline__ GatedRows(
      const uint32_t* rows_at, const uint32_t* gates_at, int k, int rows, int lane)
      : gates(gates_at, lane) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const int row = 8 * t + lane / 4;
      x[t] = row < rows ? rows_at + int64_t(row) * (k / 2) + lane % 4 : nullptr;
    }
  }
  __device__ __forceinline__ Raw load(int t, int step) const {
    Raw raw;
    raw.gate = gates.load(t, step);
    raw.x = make_uint4(0, 0, 0, 0);
    if (x[t]) {
      const uint32_t* at = x[t] + step * (STEP / 2);
      raw.x = make_uint4(at[0], at[4], at[8], at[12]);
    }
    return raw;
  }
  __device__ __forceinline__ uint4 values(const Raw& raw) const {
    return make_uint4(mul2(raw.x.x, raw.gate.x), mul2(raw.x.y, raw.gate.y),
                      mul2(raw.x.z, raw.gate.z), mul2(raw.x.w, raw.gate.w));
  }
};

template <int TILES, class Rows>
struct Step {
  uint4 codes[2];
  uint2 scales[2];
  typename Rows::Raw x[TILES];
};

/// Adds to `sums` the steps `first`, `first + stride`, ... of the product of
/// `block`'s outputs over `k` inputs.
template <int TILES, class Rows>
__device__ __forceinline__ void accumulate(
    Sums<TILES>& sums, const Rows& rows, const Weights& w, int block, int k, int first,
    int stride) {
  const int lane = threadIdx.x % LANES, steps = k / STEP;
  const int codes_stride = w.outputs / 2, scales_stride = w.outputs / 8;
  const uint4* codes = w.codes + LANES * block + lane;
  const uint2* scales = w.scales + 8 * block + lane / 4;
  auto load = [&](Step<TILES, Rows>& step, int s) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      step.codes[h] = codes[int64_t(2 * s + h) * codes_stride];
      step.scales[h] = scales[int64_t(2 * s + h) * scales_stride];
    }
#pragma unroll
    for (int t = 0; t < TILES; ++t) step.x[t] = rows.load(t, s);
  };
  Step<TILES, Rows> next;
  int at = first;
  if (at < steps) load(next, at);
  while (at < steps) {
    const Step<TILES, Rows> now = next;
    at += stride;
    // The next inputs are on their way while these are multiplied.
    if (at < steps) load(next, at);
    uint32_t x[4][TILES];
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const uint4 values = rows.values(now.x[t]);
      x[0][t] = values.x, x[1][t] = values.y, x[2][t] = values.z, x[3][t] = values.w;
    }
    add_inputs<TILES>(sums, now.codes[0], now.scales[0], x[0], x[1]);
    add_inputs<TILES>(sums, now.codes[1], now.scales[1], x[2], x[3]);
  }
}

/// The product of a block, part `part` of `parts` of its inputs, in the first
/// warp: the sums' output in lane l is `output_of`, their row few_rows'
/// `row_of`.
template <int TILES, int WARPS, class Rows>
__device__ __forceinline__ void product(
    Sums<TILES>& sums, const Rows& rows, const Weights& w, int block, int k, int part, int parts) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
#pragma unroll
  for (int g = 0; g < GROUPS; ++g) clear<TILES>(sums[g]);
  accumulate<TILES>(sums, rows, w, block, k, part * WARPS + warp, parts * WARPS);
  if constexpr (WARPS > 1) {
    __shared__ float shared[WARPS - 1][LANES][GROUPS][TILES][4];
    if (warp > 0) {
#pragma unroll
      for (int n = 0; n < GROUPS * TILES * 4; ++n) {
        shared[warp - 1][lane][n / (4 * TILES)][n / 4 % TILES][n % 4] =
            sums[n / (4 * TILES)][n / 4 % TILES][n % 4];
      }
    }
    __syncthreads();
    if (warp > 0) return;
#pragma unroll
    for (int p = 0; p < WARPS - 1; ++p) {
#pragma unroll
      for (int n = 0; n < GROUPS * TILES * 4; ++n) {
        sums[n / (4 * TILES)][n / 4 % TILES][n % 4] +=
            shared[p][lane][n / (4 * TILES)][n / 4 % TILES][n % 4];
      }
    }
  }
}

/// The output within a block of `sums[g][t][c]` in lane `lane`.
__device__ __forceinline__ int output_of(int lane, int g, int c) {
  return 16 * g + lane / 4 + 8 * (c / 2);
}

/// Memory where the blocks that make one result together leave their sums. The
/// last of them to arrive finishes the result, so no block waits for another.
struct Meeting {
  /// `[groups, members, lanes, GROUPS, TILES]`.
  float4* sums;
  /// How many members of a group are there; 0 before and after a launch.
  unsigned* arrived;
};

template <int TILES>
__device__ __forceinline__ float4* sums_at(
    const Meeting& meeting, int group, int member, int members, int lane) {
  return meeting.sums + ((int64_t(group) * members + member) * LANES + lane) * (GROUPS * TILES);
}

/// Leaves the sums of one member; whether all others have left theirs. For the
/// lanes of one warp.
template <int TILES>
__device__ __forceinline__ bool is_last(
    const Meeting& meeting, int group, int member, int members, const Sums<TILES>& sums) {
  const int lane = threadIdx.x % LANES;
  float4* at = sums_at<TILES>(meeting, group, member, members, lane);
#pragma unroll
  for (int g = 0; g < GROUPS; ++g) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      const float* c = sums[g][t];
      at[g * TILES + t] = make_float4(c[0], c[1], c[2], c[3]);
    }
  }
  __threadfence();
  __syncwarp();
  unsigned before = 0;
  if (lane == 0) before = atomicInc(meeting.arrived + group, unsigned(members - 1));
  before = __shfl_sync(~0u, before, 0);
  __threadfence();
  return before == unsigned(members - 1);
}

/// Adds the sums that a member left. They are read from the cache that all
/// blocks share.
template <int TILES>
__device__ __forceinline__ void add_member(
    Sums<TILES>& sums, const Meeting& meeting, int group, int member, int members) {
  const float4* at = sums_at<TILES>(meeting, group, member, members, threadIdx.x % LANES);
#pragma unroll
  for (int g = 0; g < GROUPS; ++g) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      float x, y, z, w;
      asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                   : "=f"(x), "=f"(y), "=f"(z), "=f"(w)
                   : "l"(at + g * TILES + t));
      sums[g][t][0] += x, sums[g][t][1] += y, sums[g][t][2] += z, sums[g][t][3] += w;
    }
  }
}

}  // namespace nvfp4_rows
