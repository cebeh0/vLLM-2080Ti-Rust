// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// Qwen4's sparse attention for the few rows of a decode step, with keys and
// values in FP8. Every row has its own list of up to 2,051 tokens that it
// attends to. `attend` computes the softmax and the weighted sum of the values
// over a part of a row's list, `merge` puts the parts together. The same split
// as in the original's `_qsa_sparse_paged_gqa_splitk_kernel` and
// `_qsa_merge_splitk_kernel` (vllm/models/qwen4_exp/nvidia/ops/qsa.py), but the
// probabilities and the values' sums stay in FP32.

#pragma once

#include "few_rows.cuh"

namespace sparse_attention {

using namespace few_rows;

/// Queries that share a key and a value, and the length of each.
constexpr int HEADS = 8, DIMS = 256;
/// Tokens of a warp's product with the queries.
constexpr int WARP_TOKENS = 16;
/// Two warps share the 256 numbers of a value.
constexpr int VALUE_WARPS = 2, VALUE_THREADS = VALUE_WARPS * LANES;

/// What a part has of a head's softmax: the largest score in units of log 2
/// and the sum of 2^(score - largest).
struct Softmax {
  float largest, sum;
};

/// Two FP8 numbers (e4m3) as FP16 numbers of 1/256 the size, in one register.
__device__ __forceinline__ uint32_t halves_of(uint32_t two_bytes) {
  const uint32_t apart = (two_bytes & 0xffu) | (two_bytes & 0xff00u) << 8;
  return (apart & 0x00800080u) << 8 | (apart & 0x007f007fu) << 7;
}

template <int WARPS>
__device__ __forceinline__ void attend(
    const uint16_t* queries, const uint8_t* keys, const uint8_t* values, const int* lists,
    const int* pages, const int* request_of, float* parts, Softmax* softmax, float score_scale,
    int64_t page_stride, int token_stride, int list_stride, int table_stride, int cache_pages,
    int requests, int page_tokens, int table_width, int width, int chunks) {
  constexpr int TOKENS = WARP_TOKENS * WARPS;
  constexpr int GROUPS = WARPS / VALUE_WARPS, GROUP_TOKENS = TOKENS / GROUPS;
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, i = lane / 4, j = lane % 4;
  const int row = blockIdx.x / chunks, chunk = blockIdx.x % chunks;
  const int* list = lists + int64_t(row) * list_stride;
  // The last column of a list has the number of its tokens.
  const int request = request_of[row], first = chunk * TOKENS, count = min(list[width], width);
  Softmax* of_part = softmax + (int64_t(row) * chunks + chunk) * HEADS;
  if (first >= count || request < 0 || request >= requests) {
    if (threadIdx.x < HEADS) of_part[threadIdx.x] = {0.f, 0.f};
    return;
  }

  // Where the tokens' keys and values are, in bytes; -1 for none.
  __shared__ int64_t place[TOKENS];
  if (threadIdx.x < TOKENS) {
    const int at = first + threadIdx.x, token = at < count ? list[at] : -1;
    const int page = token / page_tokens;
    const int physical =
        token >= 0 && page < table_width ? pages[int64_t(request) * table_stride + page] : -1;
    place[threadIdx.x] = physical >= 0 && physical < cache_pages
        ? physical * page_stride + int64_t(token % page_tokens) * token_stride : -1;
  }
  __syncthreads();

  // The scores of the warp's 16 tokens for the 8 heads. A lane reads 4 times
  // 16 neighbouring numbers of the keys i and i + 8.
  const int64_t upper = place[WARP_TOKENS * warp + i], lower = place[WARP_TOKENS * warp + i + 8];
  const uint4* query = units(queries + int64_t(row * HEADS + i) * DIMS);
  const uint4 none = make_uint4(0, 0, 0, 0);
  uint4 key[2][4], of_query[4][2];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    key[0][u] = upper >= 0 ? reinterpret_cast<const uint4*>(keys + upper)[4 * u + j] : none;
    key[1][u] = lower >= 0 ? reinterpret_cast<const uint4*>(keys + lower)[4 * u + j] : none;
    of_query[u][0] = query[8 * u + 2 * j];
    of_query[u][1] = query[8 * u + 2 * j + 1];
  }
  float scores[4] = {0.f, 0.f, 0.f, 0.f};
  auto multiply = [&](uint32_t up, uint32_t low, uint32_t even, uint32_t odd) {
    mma(scores, halves_of(up & 0xffffu), halves_of(low & 0xffffu), even);
    mma(scores, halves_of(up >> 16), halves_of(low >> 16), odd);
  };
#pragma unroll
  for (int u = 0; u < 4; ++u) {
    multiply(key[0][u].x, key[1][u].x, of_query[u][0].x, of_query[u][0].y);
    multiply(key[0][u].y, key[1][u].y, of_query[u][0].z, of_query[u][0].w);
    multiply(key[0][u].z, key[1][u].z, of_query[u][1].x, of_query[u][1].y);
    multiply(key[0][u].w, key[1][u].w, of_query[u][1].z, of_query[u][1].w);
  }

  // The softmax over the block's tokens. Lane 4 * i + j has the tokens i and
  // i + 8 for the heads 2 * j and 2 * j + 1.
  __shared__ __align__(16) float weight[TOKENS][HEADS];
  __shared__ float of_warp[WARPS][HEADS];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    scores[c] = (c < 2 ? upper : lower) >= 0 ? scores[c] * score_scale : -INFINITY;
  }
  float even = fmaxf(scores[0], scores[2]), odd = fmaxf(scores[1], scores[3]);
#pragma unroll
  for (int far = 4; far < LANES; far *= 2) {
    even = fmaxf(even, __shfl_xor_sync(~0u, even, far));
    odd = fmaxf(odd, __shfl_xor_sync(~0u, odd, far));
  }
  if (i == 0) of_warp[warp][2 * j] = even, of_warp[warp][2 * j + 1] = odd;
  __syncthreads();
  even = of_warp[0][2 * j], odd = of_warp[0][2 * j + 1];
#pragma unroll
  for (int w = 1; w < WARPS; ++w) {
    even = fmaxf(even, of_warp[w][2 * j]);
    odd = fmaxf(odd, of_warp[w][2 * j + 1]);
  }
  const float largest[2] = {even, odd};
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    // No token at all leaves -inf - -inf.
    const float score = scores[c];
    scores[c] = score == -INFINITY ? 0.f : exp2f(score - largest[c % 2]);
    weight[WARP_TOKENS * warp + i + 8 * (c / 2)][2 * j + c % 2] = scores[c];
  }
  even = scores[0] + scores[2], odd = scores[1] + scores[3];
#pragma unroll
  for (int far = 4; far < LANES; far *= 2) {
    even += __shfl_xor_sync(~0u, even, far);
    odd += __shfl_xor_sync(~0u, odd, far);
  }
  __syncthreads();
  if (i == 0) of_warp[warp][2 * j] = even, of_warp[warp][2 * j + 1] = odd;

  // The weighted sums of the values. A thread has 4 of the 256 numbers, two
  // warps go through 32 tokens.
  const int group = warp / VALUE_WARPS, four = threadIdx.x % VALUE_THREADS;
  float sums[HEADS][4];
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
#pragma unroll
    for (int d = 0; d < 4; ++d) sums[h][d] = 0.f;
  }
  constexpr int UNROLL = 8;
  for (int at = group * GROUP_TOKENS; at < (group + 1) * GROUP_TOKENS; at += UNROLL) {
    uint32_t raw[UNROLL];
#pragma unroll
    for (int n = 0; n < UNROLL; ++n) {
      const int64_t token = place[at + n];
      raw[n] = token >= 0 ? reinterpret_cast<const uint32_t*>(values + token)[four] : 0;
    }
#pragma unroll
    for (int n = 0; n < UNROLL; ++n) {
      const uint32_t first_two = halves_of(raw[n] & 0xffffu), last_two = halves_of(raw[n] >> 16);
      const float value[4] = {low(first_two), high(first_two), low(last_two), high(last_two)};
      const float4* of_token = reinterpret_cast<const float4*>(weight[at + n]);
      const float4 a = of_token[0], b = of_token[1];
      const float w[HEADS] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
#pragma unroll
        for (int d = 0; d < 4; ++d) sums[h][d] = fmaf(w[h], value[d], sums[h][d]);
      }
    }
  }
  __shared__ __align__(16) float of_group[GROUPS > 1 ? GROUPS - 1 : 1][HEADS][DIMS];
  if constexpr (GROUPS > 1) {
    if (group > 0) {
#pragma unroll
      for (int h = 0; h < HEADS; ++h) {
        *reinterpret_cast<float4*>(&of_group[group - 1][h][4 * four]) =
            make_float4(sums[h][0], sums[h][1], sums[h][2], sums[h][3]);
      }
    }
  }
  __syncthreads();
  if (warp == 0 && i == 0) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float sum = 0.f;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) sum += of_warp[w][2 * j + c];
      of_part[2 * j + c] = {largest[c], sum};
    }
  }
  if (group > 0) return;
  float* out = parts + (int64_t(row) * chunks + chunk) * HEADS * DIMS;
#pragma unroll
  for (int h = 0; h < HEADS; ++h) {
    float4 sum = make_float4(sums[h][0], sums[h][1], sums[h][2], sums[h][3]);
#pragma unroll
    for (int g = 1; g < GROUPS; ++g) {
      const float4 more = *reinterpret_cast<const float4*>(&of_group[g - 1][h][4 * four]);
      sum.x += more.x, sum.y += more.y, sum.z += more.z, sum.w += more.w;
    }
    reinterpret_cast<float4*>(out + h * DIMS)[four] = sum;
  }
}

/// The attention's output of one row and head per block, times sigmoid(gate).
/// The gates may still lie between the queries of the projection. A list
/// without tokens gives zeros.
__device__ __forceinline__ void merge(
    const float* parts, const Softmax* softmax, const uint16_t* gates, uint16_t* y,
    float output_scale, int gate_row_stride, int gate_head_stride, int chunks) {
  const int head = blockIdx.x % HEADS, d = threadIdx.x;
  const int64_t row = blockIdx.x / HEADS;
  const Softmax* of_head = softmax + row * chunks * HEADS + head;
  float largest = -INFINITY;
  for (int c = 0; c < chunks; ++c) {
    const Softmax part = of_head[c * HEADS];
    if (part.sum > 0.f) largest = fmaxf(largest, part.largest);
  }
  float sum = 0.f, total = 0.f;
  const float* part = parts + (row * chunks * HEADS + head) * DIMS + d;
  for (int c = 0; c < chunks; ++c) {
    const Softmax of_part = of_head[c * HEADS];
    if (of_part.sum <= 0.f) continue;
    const float scale = exp2f(of_part.largest - largest);
    total += scale * of_part.sum;
    sum += scale * part[int64_t(c) * HEADS * DIMS];
  }
  const float value = total > 0.f ? sum * output_scale / total : 0.f;
  const float gate = to_float(gates[row * gate_row_stride + head * gate_head_stride + d]);
  y[(row * HEADS + head) * DIMS + d] = to_half(value * sigmoid(gate));
}

}  // namespace sparse_attention
