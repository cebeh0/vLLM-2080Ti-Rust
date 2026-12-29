// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// Qwen4's sparse attention between its projection and the choice of tokens, for
// the few rows of a decode step: norms and rotary positions of the queries and
// keys, the FP8 KV cache, and the index's compressed keys, one for four tokens.
// The original does this in sixteen kernels: `_fused_qk_rmsnorm_rope_gate_kernel`
// (vllm/model_executor/layers/fused_qk_norm_rope.py), `_triton_mrope_forward`
// (.../rotary_embedding/mrope.py), `_compress_qsa_groups_kernel` and
// `_store_qsa_rows_kernel` (vllm/models/qwen4_exp/nvidia/ops/qsa.py), two
// norms, the store of the cache and copies between them. Here every number is
// rounded once, when it is stored.

#pragma once

#include "few_rows.cuh"
#include "fp8.cuh"

namespace sparse_rows {

using namespace few_rows;

constexpr int HEADS = 8, DIMS = 256;
constexpr int INDEX_HEADS = 4, INDEX_DIMS = 128;
/// Tokens of a compressed key.
constexpr int GROUP = 4;
/// A block has a thread for each number of a head, or of two index heads.
constexpr int THREADS = DIMS, WARPS = THREADS / LANES;
/// Where a row of the projection has the key, the value, the index's queries
/// and its key. A query of the attention is followed by its gate.
constexpr int KEY = 2 * HEADS * DIMS, VALUE = KEY + DIMS;
constexpr int INDEX_QUERY = VALUE + DIMS, INDEX_KEY = INDEX_QUERY + INDEX_HEADS * INDEX_DIMS;
/// Blocks per row: its queries, its key and value, its index queries, its
/// index key.
constexpr int INDEX_BLOCKS = INDEX_HEADS * INDEX_DIMS / THREADS;
constexpr int ROW_BLOCKS = HEADS + 1 + INDEX_BLOCKS + 1;

/// The rotary table and which of a token's three positions an angle takes.
struct Rope {
  const uint16_t* cos_sin;
  int stride, dims, height, width;
};

/// Norm and rotary position of the vectors that a block has, DIM threads each:
/// the thread's number of the result.
template <int DIM>
__device__ __forceinline__ float norm_and_turn(
    float x, const uint16_t* weight, const Rope& rope, const int64_t (&position)[3], float eps) {
  constexpr int VECTORS = THREADS / DIM, WARPS_EACH = DIM / LANES;
  const int d = threadIdx.x % DIM, vector = threadIdx.x / DIM;
  __shared__ float squares[WARPS];
  __shared__ float numbers[VECTORS][INDEX_DIMS];
  float sum = x * x;
#pragma unroll
  for (int far = 1; far < LANES; far *= 2) sum += __shfl_xor_sync(~0u, sum, far);
  if (threadIdx.x % LANES == 0) squares[threadIdx.x / LANES] = sum;
  __syncthreads();
  sum = 0.f;
#pragma unroll
  for (int w = 0; w < WARPS_EACH; ++w) sum += squares[vector * WARPS_EACH + w];
  x *= rsqrtf(sum / DIM + eps) * (1.f + to_float(weight[d]));
  if (d < rope.dims) numbers[vector][d] = x;
  __syncthreads();
  if (d < rope.dims) {
    const int half = rope.dims / 2, angle = d < half ? d : d - half;
    const int axis = angle % 3 == 1 && angle < 3 * rope.height ? 1
        : angle % 3 == 2 && angle < 3 * rope.width             ? 2
                                                               : 0;
    const int64_t place = axis == 0 ? position[0] : axis == 1 ? position[1] : position[2];
    const uint16_t* table = rope.cos_sin + place * rope.stride;
    const float cosine = to_float(table[angle]), sine = to_float(table[half + angle]);
    const float other = numbers[vector][d < half ? d + half : angle];
    x = d < half ? x * cosine - other * sine : x * cosine + other * sine;
  }
  return x;
}

/// The step, as the original's kernels get it.
struct Rows {
  /// `[rows, stride]`: the projection.
  const uint16_t* projected;
  /// `[3, positions_stride]`.
  const int64_t* positions;
  /// Per row: slots in the KV cache, in the ring of the last index keys and in
  /// the compressed keys, -1 for none; the token's place and its request.
  const int64_t *slots, *ring_slots, *compressed_slots, *places;
  const int* request_of;
  /// Per request: its first row, and its block in the ring.
  const int *first_rows, *ring_blocks;
  int stride, positions_stride;
};

struct Caches {
  uint8_t *keys, *values;
  uint16_t *compressed, *ring_keys;
  int64_t* ring_positions;
  int64_t page_stride, compressed_page_stride, ring_page_stride, ring_positions_page_stride;
  int token_stride, page_tokens, compressed_page_rows;
  int ring_blocks, ring_size, ring_stride, ring_positions_stride;
};

__device__ __forceinline__ void sparse_rows(
    const Rows& in, const Caches& caches, const Rope& rope, const uint16_t* query_norm,
    const uint16_t* key_norm, const uint16_t* index_query_norm, const uint16_t* index_key_norm,
    uint16_t* queries, uint16_t* index_queries, float key_scale, float value_scale, float eps) {
  const int row = blockIdx.x / ROW_BLOCKS, block = blockIdx.x % ROW_BLOCKS, t = threadIdx.x;
  const uint16_t* x = in.projected + int64_t(row) * in.stride;
  auto position_of = [&](int64_t (&position)[3], int of_row) {
#pragma unroll
    for (int a = 0; a < 3; ++a) position[a] = in.positions[int64_t(a) * in.positions_stride + of_row];
  };
  int64_t position[3];

  if (block < HEADS) {
    position_of(position, row);
    const float y = norm_and_turn<DIMS>(
        to_float(x[2 * DIMS * block + t]), query_norm, rope, position, eps);
    queries[int64_t(row * HEADS + block) * DIMS + t] = to_half(y);
    return;
  }
  if (block == HEADS) {
    position_of(position, row);
    const float key = norm_and_turn<DIMS>(to_float(x[KEY + t]), key_norm, rope, position, eps);
    const int64_t slot = in.slots[row];
    if (slot < 0) return;
    const int64_t at = slot / caches.page_tokens * caches.page_stride +
        slot % caches.page_tokens * caches.token_stride + t;
    caches.keys[at] = to_fp8(key / key_scale);
    caches.values[at] = to_fp8(to_float(x[VALUE + t]) / value_scale);
    return;
  }
  const int d = t % INDEX_DIMS, second = t / INDEX_DIMS;
  if (block <= HEADS + INDEX_BLOCKS) {
    position_of(position, row);
    const int head = 2 * (block - HEADS - 1) + second;
    const float y = norm_and_turn<INDEX_DIMS>(
        to_float(x[INDEX_QUERY + head * INDEX_DIMS + d]), index_query_norm, rope, position, eps);
    index_queries[int64_t(row * INDEX_HEADS + head) * INDEX_DIMS + d] = to_half(y);
    return;
  }

  // The index's key of this row goes to the ring. If the row ends a group, the
  // mean of the group's keys is a compressed key. Those of tokens before this
  // step are in the ring, in slots that no row of this step writes.
  const int request = in.request_of[row], start = in.first_rows[request];
  const int64_t last = in.places[row], first_place = last - (row - start);
  const int64_t slot = in.compressed_slots[row];
  const int ring_block = in.ring_blocks[request];
  const bool has_ring = ring_block >= 0 && ring_block < caches.ring_blocks;
  if (slot >= 0 && last >= GROUP - 1) {
    float sum = 0.f;
#pragma unroll
    for (int g = GROUP - 1; g >= 0; --g) {
      const int64_t place = last - g;
      const int64_t in_ring = place % caches.ring_size;
      if (place >= first_place) {
        const int at = start + int(place - first_place);
        sum += to_float(in.projected[int64_t(at) * in.stride + INDEX_KEY + d]);
        if (g == GROUP - 1) position_of(position, at);
      } else {
        if (has_ring) {
          sum += to_float(caches.ring_keys[ring_block * caches.ring_page_stride +
                                           in_ring * caches.ring_stride + d]);
        }
        if (g == GROUP - 1) {
#pragma unroll
          for (int a = 0; a < 3; ++a) {
            position[a] = has_ring
                ? caches.ring_positions[ring_block * caches.ring_positions_page_stride +
                                        in_ring * caches.ring_positions_stride + a]
                : 0;
          }
        }
      }
    }
    const float y =
        norm_and_turn<INDEX_DIMS>(sum / GROUP, index_key_norm, rope, position, eps);
    if (second == 0) {
      caches.compressed[slot / caches.compressed_page_rows * caches.compressed_page_stride +
                        slot % caches.compressed_page_rows * INDEX_DIMS + d] = to_half(y);
    }
  }
  const int64_t ring_slot = in.ring_slots[row];
  if (ring_slot < 0 || second != 0) return;
  const int64_t of_block = ring_slot / caches.ring_size, at = ring_slot % caches.ring_size;
  if (of_block >= caches.ring_blocks) return;
  caches.ring_keys[of_block * caches.ring_page_stride + at * caches.ring_stride + d] =
      x[INDEX_KEY + d];
  if (d < 3) {
    caches.ring_positions[of_block * caches.ring_positions_page_stride +
                          at * caches.ring_positions_stride + d] =
        in.positions[int64_t(d) * in.positions_stride + row];
  }
}

}  // namespace sparse_rows
