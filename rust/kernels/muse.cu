// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// Kernels for the decode steps of Muse Glimmer with up to 16 rows: six per
// layer, where the original has up to eighteen (docs/rust-port/
// FINDINGS-KERNELS.md). Between them lie only the attention itself and the sums
// over the cards. Values that the original rounds to FP16 between two of its
// kernels stay in FP32 here.
// crates/vllm-model/src/muse/own.rs launches them and checks the shapes.

#include "fp8.cuh"
#include "nvfp4_rows.cuh"

using namespace nvfp4_rows;

namespace {

// ---------------------------------------------------------------------------
// The norms: one behind attention or MLP, whose result is added to the hidden
// state, and the one in front of the next products.

constexpr int NORM_WARPS = 32, NORM_THREADS = NORM_WARPS * LANES;
/// Pairs of values that a thread has.
constexpr int NORM_PAIRS = 4;

/// The factor that makes the root mean square of a row 1.
__device__ __forceinline__ float norm_factor(
    const float2 (&x)[NORM_PAIRS], float (&partial)[NORM_WARPS], int hidden, float eps) {
  float sum = 0.f;
#pragma unroll
  for (int n = 0; n < NORM_PAIRS; ++n) sum += x[n].x * x[n].x + x[n].y * x[n].y;
#pragma unroll
  for (int far = 1; far < LANES; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
  if (threadIdx.x % LANES == 0) partial[threadIdx.x / LANES] = sum;
  __syncthreads();
  static_assert(NORM_WARPS == LANES, "a lane per warp");
  sum = partial[threadIdx.x % LANES];
#pragma unroll
  for (int far = 1; far < LANES; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
  return rsqrtf(sum / hidden + eps);
}

/// One row per block. `sum` = hidden + (1 + weight) * x / rms(x), or hidden
/// itself without `x`; `next` = (1 + next_weight) * sum / rms(sum), sorted.
template <int TILES>
__device__ __forceinline__ void norms(
    const uint32_t* x, const uint32_t* weight, const uint32_t* hidden, const uint32_t* next_weight,
    uint32_t* sum, uint32_t* next, int size, float eps, float next_eps) {
  const int row = blockIdx.x, pairs = size / 2;
  const int64_t start = int64_t(row) * pairs;
  float2 y[NORM_PAIRS];
  __shared__ float partial[2][NORM_WARPS];
  auto two = [](uint32_t bits) { return make_float2(low(bits), high(bits)); };
#pragma unroll
  for (int n = 0; n < NORM_PAIRS; ++n) {
    const int pair = NORM_THREADS * n + threadIdx.x;
    y[n] = pair < pairs ? two((x ? x : hidden)[start + pair]) : make_float2(0.f, 0.f);
  }
  if (x) {
    const float factor = norm_factor(y, partial[0], size, eps);
#pragma unroll
    for (int n = 0; n < NORM_PAIRS; ++n) {
      const int pair = NORM_THREADS * n + threadIdx.x;
      if (pair >= pairs) continue;
      const float2 w = two(weight[pair]), h = two(hidden[start + pair]);
      y[n].x = h.x + y[n].x * factor * (1.f + w.x);
      y[n].y = h.y + y[n].y * factor * (1.f + w.y);
      sum[start + pair] = pack(y[n].x, y[n].y);
    }
  }
  if (!next) return;
  const float factor = norm_factor(y, partial[1], size, next_eps);
#pragma unroll
  for (int n = 0; n < NORM_PAIRS; ++n) {
    const int pair = NORM_THREADS * n + threadIdx.x;
    if (pair >= pairs) continue;
    const float2 w = two(next_weight[pair]);
    next[sorted_at<TILES>(row, pair)] =
        pack(y[n].x * factor * (1.f + w.x), y[n].y * factor * (1.f + w.y));
  }
}

// ---------------------------------------------------------------------------
// The attention around its core.

constexpr int HEAD_DIM = 128, HEAD_BLOCKS = HEAD_DIM / OUTPUTS;

/// What the queries and keys of a step need besides their product.
struct Heads {
  /// Per row; without `cos_sin` the layer has no rotary positions.
  const int64_t* positions;
  const uint16_t* cos_sin;
  const int64_t* slots;
  uint16_t* queries;
  uint8_t *keys, *values;
  int64_t page_stride;
  int token_stride, page_tokens, query_heads;
  float query_factor, key_scale, value_scale, eps;

  __device__ __forceinline__ int64_t cache_at(int row) const {
    const int64_t slot = slots[row];
    return slot < 0 ? -1 : slot / page_tokens * page_stride + slot % page_tokens * token_stride;
  }
};

/// Norm and rotary position of a head whose two halves are in `halves`; queries
/// go to memory, keys to the cache.
template <int TILES>
__device__ __forceinline__ void finish_head(
    Sums<TILES> (&halves)[HEAD_BLOCKS], const Heads& to, int head, int rows) {
  const int lane = threadIdx.x % LANES;
  const bool is_query = head < to.query_heads;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float squares = 0.f;
#pragma unroll
      for (int n = 0; n < HEAD_BLOCKS * GROUPS * 2; ++n) {
        const float v = halves[n / (2 * GROUPS)][n / 2 % GROUPS][t][r + 2 * (n % 2)];
        squares += v * v;
      }
#pragma unroll
      for (int far = 4; far < LANES; far *= 2) squares += __shfl_xor_sync(~0u, squares, far);
      const int row = row_of(lane, t, r);
      if (row >= rows) continue;
      const float factor = rsqrtf(squares / HEAD_DIM + to.eps) * (is_query ? to.query_factor : 1.f);
      const uint16_t* table =
          to.cos_sin ? to.cos_sin + to.positions[row] * HEAD_DIM : nullptr;
      const int64_t cache = is_query ? 0 : to.cache_at(row);
#pragma unroll
      for (int n = 0; n < GROUPS * 2; ++n) {
        const int g = n / 2, c = r + 2 * (n % 2), angle = output_of(lane, g, c);
        const float x = halves[0][g][t][c] * factor, y = halves[1][g][t][c] * factor;
        float first = x, second = y;
        if (table) {
          const float cosine = to_float(table[angle]), sine = to_float(table[OUTPUTS + angle]);
          first = x * cosine - y * sine;
          second = y * cosine + x * sine;
        }
        if (is_query) {
          uint16_t* q = to.queries + int64_t(row * to.query_heads + head) * HEAD_DIM + angle;
          q[0] = to_half(first);
          q[OUTPUTS] = to_half(second);
        } else if (cache >= 0) {
          uint8_t* k = to.keys + cache + angle;
          k[0] = to_fp8(first / to.key_scale);
          k[OUTPUTS] = to_fp8(second / to.key_scale);
        }
      }
    }
  }
}

/// The products with the attention's input: 64 outputs per block, first those
/// of the queries, the key and the value, then those of the gate on the
/// attention's output, whose sigmoid goes to `gates`, sorted.
template <int TILES, int WARPS>
__device__ __forceinline__ void attention_in(
    const uint32_t* x, const Weights& qkv, const Weights& gate, const Meeting& meeting,
    const Heads& to, uint32_t* gates, int size, int rows) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, block = blockIdx.x;
  const int head_blocks = (to.query_heads + 1) * HEAD_BLOCKS, qkv_blocks = head_blocks + HEAD_BLOCKS;
  const bool is_gate = block >= qkv_blocks;
  const Weights w{is_gate ? gate.codes : qkv.codes, is_gate ? gate.scales : qkv.scales,
                  is_gate ? gate.scale : qkv.scale, is_gate ? gate.outputs : qkv.outputs};
  Sums<TILES> halves[HEAD_BLOCKS];
  // The half that this block makes, whichever it is, until its place is known.
  Sums<TILES>& sums = halves[0];
  product<TILES, WARPS>(sums, SortedRows<TILES>(x, lane), w, is_gate ? block - qkv_blocks : block,
                        size, 0, 1);
  if (warp != 0) return;
  const float scale = SUM_SCALE * *w.scale;
#pragma unroll
  for (int n = 0; n < GROUPS * TILES * 4; ++n) sums[n / (4 * TILES)][n / 4 % TILES][n % 4] *= scale;

  if (block < head_blocks) {
    const int head = block / HEAD_BLOCKS;
    if (!is_last<TILES>(meeting, head, block % HEAD_BLOCKS, HEAD_BLOCKS, sums)) return;
#pragma unroll
    for (int half = 0; half < HEAD_BLOCKS; ++half) {
#pragma unroll
      for (int g = 0; g < GROUPS; ++g) clear<TILES>(halves[half][g]);
      add_member<TILES>(halves[half], meeting, head, half, HEAD_BLOCKS);
    }
    finish_head<TILES>(halves, to, head, rows);
    return;
  }
#pragma unroll
  for (int n = 0; n < GROUPS * TILES * 4; ++n) {
    const int g = n / (4 * TILES), t = n / 4 % TILES, c = n % 4;
    const int row = row_of(lane, t, c);
    if (row >= rows) continue;
    if (is_gate) {
      const int output = (block - qkv_blocks) * OUTPUTS + output_of(lane, g, c);
      reinterpret_cast<uint16_t*>(gates + sorted_at<TILES>(row, output / 2))[output % 2] =
          to_half(sigmoid(sums[g][t][c]));
    } else {
      const int64_t cache = to.cache_at(row);
      const int d = (block - head_blocks) * OUTPUTS + output_of(lane, g, c);
      if (cache >= 0) to.values[cache + d] = to_fp8(sums[g][t][c] / to.value_scale);
    }
  }
}

/// A product whose result is all the kernel makes, `[rows, outputs]`.
template <int TILES, int WARPS, class Rows>
__device__ __forceinline__ void out(
    const Rows& in, const Weights& w, uint16_t* y, int inputs, int outputs, int rows) {
  const int lane = threadIdx.x % LANES, block = blockIdx.x;
  Sums<TILES> sums;
  product<TILES, WARPS>(sums, in, w, block, inputs, 0, 1);
  if (threadIdx.x >= LANES) return;
  const float scale = SUM_SCALE * *w.scale;
#pragma unroll
  for (int n = 0; n < GROUPS * TILES * 4; ++n) {
    const int g = n / (4 * TILES), t = n / 4 % TILES, c = n % 4;
    const int row = row_of(lane, t, c);
    if (row < rows) {
      y[int64_t(row) * outputs + block * OUTPUTS + output_of(lane, g, c)] =
          to_half(scale * sums[g][t][c]);
    }
  }
}

/// The way into the MLP: `act = silu(gate x) * up x`, sorted. The first half
/// of the blocks has the outputs of the gate, the second those of `up`.
template <int TILES, int WARPS>
__device__ __forceinline__ void mlp_in(
    const uint32_t* x, const Weights& w, const Meeting& meeting, uint32_t* act, int size, int inner,
    int rows) {
  const int lane = threadIdx.x % LANES, block = blockIdx.x;
  const int side_blocks = inner / OUTPUTS, group = block % side_blocks;
  Sums<TILES> gate, up;
  product<TILES, WARPS>(gate, SortedRows<TILES>(x, lane), w, block, size, 0, 1);
  if (threadIdx.x >= LANES) return;
  if (!is_last<TILES>(meeting, group, block / side_blocks, 2, gate)) return;
#pragma unroll
  for (int g = 0; g < GROUPS; ++g) clear<TILES>(gate[g]), clear<TILES>(up[g]);
  add_member<TILES>(gate, meeting, group, 0, 2);
  add_member<TILES>(up, meeting, group, 1, 2);
  const float scale = SUM_SCALE * *w.scale;
#pragma unroll
  for (int n = 0; n < GROUPS * TILES * 4; ++n) {
    const int g = n / (4 * TILES), t = n / 4 % TILES, c = n % 4;
    const int row = row_of(lane, t, c), output = group * OUTPUTS + output_of(lane, g, c);
    if (row >= rows) continue;
    reinterpret_cast<uint16_t*>(act + sorted_at<TILES>(row, output / 2))[output % 2] =
        to_half(silu(scale * gate[g][t][c]) * (scale * up[g][t][c]));
  }
}

}  // namespace

#define NORMS(TILES)                                                                              \
  extern "C" __global__ void norms_##TILES##x32(                                                  \
      const uint32_t* x, const uint32_t* weight, const uint32_t* hidden,                          \
      const uint32_t* next_weight, uint32_t* sum, uint32_t* next, int size, float eps,            \
      float next_eps) {                                                                           \
    norms<TILES>(x, weight, hidden, next_weight, sum, next, size, eps, next_eps);                 \
  }

#define PRODUCTS(TILES)                                                                           \
  extern "C" __global__ void attention_in_##TILES##x8(                                            \
      const uint32_t* x, const uint4* qkv_codes, const uint2* qkv_scales, const float* qkv_scale, \
      const uint4* gate_codes, const uint2* gate_scales, const float* gate_scale, float4* sums,   \
      unsigned* arrived, const int64_t* positions, const uint16_t* cos_sin, const int64_t* slots, \
      uint16_t* queries, uint32_t* gates, uint8_t* keys, uint8_t* values, int64_t page_stride,    \
      int token_stride, int page_tokens, int query_heads, float query_factor, float key_scale,    \
      float value_scale, float eps, int qkv_outputs, int gate_outputs, int size, int rows) {      \
    const Heads to{positions,    cos_sin,     slots,       queries,      keys,                    \
                   values,       page_stride, token_stride, page_tokens, query_heads,             \
                   query_factor, key_scale,   value_scale, eps};                                  \
    attention_in<TILES, 8>(x, {qkv_codes, qkv_scales, qkv_scale, qkv_outputs},                    \
                           {gate_codes, gate_scales, gate_scale, gate_outputs},                   \
                           {sums, arrived}, to, gates, size, rows);                               \
  }                                                                                               \
  extern "C" __global__ void attention_out_##TILES##x4(                                           \
      const uint32_t* x, const uint32_t* gates, const uint4* codes, const uint2* scales,          \
      const float* scale, uint16_t* y, int inputs, int outputs, int rows) {                       \
    const GatedRows<TILES> in(x, gates, inputs, rows, threadIdx.x % LANES);                       \
    out<TILES, 4>(in, {codes, scales, scale, outputs}, y, inputs, outputs, rows);                 \
  }                                                                                               \
  extern "C" __global__ void mlp_in_##TILES##x2(                                                  \
      const uint32_t* x, const uint4* codes, const uint2* scales, const float* scale,             \
      float4* sums, unsigned* arrived, uint32_t* act, int size, int inner, int rows) {            \
    mlp_in<TILES, 2>(x, {codes, scales, scale, 2 * inner}, {sums, arrived}, act, size, inner,     \
                     rows);                                                                       \
  }                                                                                               \
  extern "C" __global__ void mlp_out_##TILES##x8(                                                 \
      const uint32_t* act, const uint4* codes, const uint2* scales, const float* scale,           \
      uint16_t* y, int inputs, int outputs, int rows) {                                           \
    const SortedRows<TILES> in(act, threadIdx.x % LANES);                                         \
    out<TILES, 8>(in, {codes, scales, scale, outputs}, y, inputs, outputs, rows);                 \
  }

NORMS(1)
NORMS(2)
PRODUCTS(1)
PRODUCTS(2)
