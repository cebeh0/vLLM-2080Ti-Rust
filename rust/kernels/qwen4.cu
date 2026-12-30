// SPDX-License-Identifier: Apache-2.0
// Rust port of vLLM 2080 Ti Definitive Edition (github.com/weicj/vLLM-2080Ti-Definitive),
// based on upstream vLLM (github.com/vllm-project/vllm).

// Kernels for the decode steps of Qwen4 with up to 32 rows, four requests that
// verify seven drafts each. Each does what
// several of the original's kernels do one after the other and leaves out the
// roundings to FP16 between them (docs/rust-port/FINDINGS-KERNELS.md).
// crates/vllm-model/src/own.rs launches them and checks the shapes.

#include "few_rows.cuh"
#include "sparse_attention.cuh"
#include "sparse_rows.cuh"

using namespace few_rows;

namespace {

// ---------------------------------------------------------------------------
// The expert block around its routed experts: shared expert and routing.

/// Three products with the same rows: `act = silu(gate x) * up x` of the shared
/// expert, 8 outputs per block; the router's logits, 16 per block; and in the
/// last block the logit of the shared expert's own gate.
template <int TILES, int WARPS>
__device__ __forceinline__ void expert_in(
    const uint16_t* gate_up, const uint16_t* router, const uint16_t* shared_gate, const uint16_t* x,
    uint16_t* act, float* logits, float* gate, int hidden, int inner, int experts, int rows) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, i = lane / 4;
  const int act_blocks = inner / 8, router_blocks = experts / 16;
  const int block = blockIdx.x, router_block = block - act_blocks;
  const bool is_act = block < act_blocks, is_router = !is_act && router_block < router_blocks;

  const uint16_t *upper = nullptr, *lower = nullptr;
  if (is_act) {
    upper = gate_up + int64_t(8 * block + i) * hidden;
    lower = upper + int64_t(inner) * hidden;
  } else if (is_router) {
    upper = router + int64_t(16 * router_block + i) * hidden;
    lower = upper + int64_t(8) * hidden;
  } else if (i == 0) {
    upper = shared_gate;
  }

  float sums[TILES][4];
  clear(sums);
  PlainRows<TILES> in(x, hidden, rows, lane);
  accumulate(sums, in, upper ? units(upper) + lane % 4 : nullptr,
             lower ? units(lower) + lane % 4 : nullptr, hidden, warp, WARPS);
  __shared__ float parts[WARPS][LANES][TILES][4];
  collect<TILES, WARPS>(sums, parts, warp, lane);
  if (warp != 0) return;

#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int64_t row = row_of(lane, t, c);
      if (row >= rows) continue;
      if (is_act) {
        act[row * inner + 8 * block + i] = to_half(silu(sums[t][c]) * sums[t][c + 2]);
      } else if (is_router) {
        logits[row * experts + 16 * router_block + i] = sums[t][c];
        logits[row * experts + 16 * router_block + i + 8] = sums[t][c + 2];
      } else if (i == 0) {
        gate[row] = sums[t][c];
      }
    }
  }
}

/// A number that orders like the float.
__device__ __forceinline__ uint32_t ordered(float value) {
  const uint32_t bits = __float_as_uint(value);
  return bits >> 31 ? ~bits : bits | 0x80000000u;
}

__device__ __forceinline__ float unordered(uint32_t key) {
  return __uint_as_float(key >> 31 ? key & 0x7fffffffu : ~key);
}

constexpr int MAX_EXPERTS = 256;

/// The `top_k` most likely experts of one row, the likeliest first and of two
/// equal ones the one with the lower number, with their softmax; one warp. A
/// row that only pads the batch gets -1 for its experts, as in the original.
__device__ __forceinline__ void choose_experts(
    const float* logits, bool padding, float* weights, int* ids, int experts, int top_k,
    bool renormalize) {
  constexpr int PER_LANE = MAX_EXPERTS / LANES;
  const int lane = threadIdx.x;
  uint32_t values[PER_LANE];
#pragma unroll
  for (int n = 0; n < PER_LANE; ++n) {
    const int expert = LANES * n + lane;
    values[n] = expert < experts ? ordered(logits[expert]) : 0u;
  }
  float mine = 0.f, top = 0.f;
  int id = 0;
  for (int k = 0; k < top_k; ++k) {
    // The largest value, and then the lowest number that has it.
    uint32_t best = 0;
#pragma unroll
    for (int n = 0; n < PER_LANE; ++n) best = max(best, values[n]);
#pragma unroll
    for (int far = LANES / 2; far > 0; far /= 2) best = max(best, __shfl_xor_sync(~0u, best, far));
    int expert = MAX_EXPERTS;
#pragma unroll
    for (int n = PER_LANE - 1; n >= 0; --n) {
      if (values[n] == best) expert = LANES * n + lane;
    }
#pragma unroll
    for (int far = LANES / 2; far > 0; far /= 2) expert = min(expert, __shfl_xor_sync(~0u, expert, far));
#pragma unroll
    for (int n = 0; n < PER_LANE; ++n) {
      if (LANES * n + lane == expert) values[n] = 0u;
    }
    if (k == 0) top = unordered(best);
    if (lane == k) {
      mine = unordered(best);
      id = expert;
    }
  }
  const float share = lane < top_k ? __expf(mine - top) : 0.f;
  float total = share;
  if (!renormalize) {
    total = 0.f;
#pragma unroll
    for (int n = 0; n < PER_LANE; ++n) {
      const int expert = LANES * n + lane;
      if (expert < experts) total += __expf(logits[expert] - top);
    }
  }
#pragma unroll
  for (int far = LANES / 2; far > 0; far /= 2) total += __shfl_xor_sync(~0u, total, far);
  if (lane < top_k) {
    weights[lane] = share / total;
    ids[lane] = padding ? -1 : id;
  }
}

/// The shared expert's way back, `sigmoid(gate) * (down act)`, 16 outputs per
/// block, and next to it one block per row that chooses the experts.
template <int TILES, int WARPS>
__device__ __forceinline__ void expert_out(
    const uint16_t* down, const uint16_t* act, const float* logits, const float* gate,
    const uint8_t* padding, uint16_t* y, float* weights, int* ids, int hidden, int inner,
    int experts, int top_k, int renormalize, int rows) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES;
  const int row_block = int(blockIdx.x) - hidden / 16;
  if (row_block >= 0) {
    if (warp == 0) {
      choose_experts(logits + int64_t(row_block) * experts, padding[row_block] != 0,
                     weights + row_block * top_k, ids + row_block * top_k, experts, top_k,
                     renormalize != 0);
    }
    return;
  }
  const int first = 16 * blockIdx.x + lane / 4;
  const uint4* upper = units(down + int64_t(first) * inner) + lane % 4;
  float sums[TILES][4];
  clear(sums);
  PlainRows<TILES> in(act, inner, rows, lane);
  accumulate(sums, in, upper, upper + inner, inner, warp, WARPS);
  __shared__ float parts[WARPS][LANES][TILES][4];
  collect<TILES, WARPS>(sums, parts, warp, lane);
  if (warp != 0) return;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const int64_t row = row_of(lane, t, c);
      if (row >= rows) continue;
      const float open = sigmoid(gate[row]);
      y[row * hidden + first] = to_half(open * sums[t][c]);
      y[row * hidden + first + 8] = to_half(open * sums[t][c + 2]);
    }
  }
}

// ---------------------------------------------------------------------------
// The mix of a hyperconnection.

constexpr int STREAMS = 4;

/// The weight of a block's output in the sum with a stream of the state.
__device__ __forceinline__ float weight_of(uint16_t logit) {
  return 2.f * sigmoid(to_float(logit) / STREAMS);
}

/// The rows of one stream: the hidden state plus the block's output with its
/// weight, rounded to FP16 as the original stores it, times the affine part
/// of the norm. The norm's other factor is one number per row and stream and
/// goes on the sums; `squares` collects what it needs.
template <int TILES_>
struct MixRows {
  // With more there are not enough registers for two tiles.
  static constexpr int TILES = TILES_, UNROLL = TILES_ > 2 ? 1 : 4 / TILES_;
  struct Raw {
    uint4 state, block, affine;
  };
  const uint4 *state[TILES], *block[TILES], *affine;
  uint4* combined[TILES];
  float weight[TILES], squares[TILES];

  __device__ __forceinline__ Raw load(int t, int at) const {
    Raw raw;
    raw.state = state[t] ? state[t][at] : make_uint4(0, 0, 0, 0);
    raw.block = block[t] ? block[t][at] : make_uint4(0, 0, 0, 0);
    raw.affine = affine[at];
    return raw;
  }

  __device__ __forceinline__ uint32_t two(int t, uint32_t state, uint32_t block, uint32_t affine,
                                          uint32_t& sum) {
    float a = low(state), b = high(state);
    sum = state;
    if (this->block[t]) {
      a += weight[t] * low(block), b += weight[t] * high(block);
      sum = pack(a, b);
    }
    squares[t] += a * a + b * b;
    // From the sum as it is, not from the rounded one: one rounding, not two.
    return pack(a + a * low(affine), b + b * high(affine));
  }

  __device__ __forceinline__ uint4 values(int t, int at, const Raw& raw) {
    uint4 x, sum;
    x.x = two(t, raw.state.x, raw.block.x, raw.affine.x, sum.x);
    x.y = two(t, raw.state.y, raw.block.y, raw.affine.y, sum.y);
    x.z = two(t, raw.state.z, raw.block.z, raw.affine.z, sum.z);
    x.w = two(t, raw.state.w, raw.block.w, raw.affine.w, sum.w);
    if (combined[t]) combined[t][at] = sum;
    return x;
  }
};

/// The way down: one stream and 16 outputs per block. Writes the product's
/// part of the stream, `parts[stream][row][output]` in FP32, and per row and
/// stream the factor of the norm, 1 / sqrt(mean(x * x) + eps). With `block`
/// it first adds the output of the block before to every stream, with the
/// weight 2 * sigmoid(injection / 4) or, without an injection, 1, and stores
/// the new state in `combined`.
template <int TILES, int WARPS>
__device__ __forceinline__ void mix_down(
    const uint16_t* state, const uint16_t* block, const uint16_t* injection, const uint16_t* affine,
    const uint16_t* down, uint16_t* combined, float* scales, float* out, int injection_stride,
    int hidden, int outputs, int rows, float eps) {
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, i = lane / 4, j = lane % 4;
  const int stream = blockIdx.x % STREAMS, group = blockIdx.x / STREAMS;
  const int first = 16 * group + i;

  MixRows<TILES> in;
  in.affine = units(affine + stream * hidden) + j;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    const int64_t row = 8 * t + i;
    const bool used = row < rows;
    const int64_t at = (row * STREAMS + stream) * hidden;
    in.state[t] = used ? units(state + at) + j : nullptr;
    in.block[t] = used && block ? units(block + row * hidden) + j : nullptr;
    in.combined[t] =
        used && block && group == 0 ? reinterpret_cast<uint4*>(combined + at) + j : nullptr;
    in.weight[t] = used && injection
        ? weight_of(injection[row * injection_stride + stream]) : 1.f;
    in.squares[t] = 0.f;
  }

  const uint4* upper = units(down + int64_t(first) * STREAMS * hidden + stream * hidden) + j;
  const uint4* lower = upper + int64_t(8) * STREAMS * hidden / 8;
  float sums[TILES][4];
  clear(sums);
  accumulate(sums, in, upper, lower, hidden, warp, WARPS);
  __shared__ float parts[WARPS][LANES][TILES][4];
  __shared__ float squares[WARPS][LANES][TILES];
#pragma unroll
  for (int t = 0; t < TILES; ++t) squares[warp][lane][t] = in.squares[t];
  collect<TILES, WARPS>(sums, parts, warp, lane);
  if (warp != 0) return;

#pragma unroll
  for (int t = 0; t < TILES; ++t) {
    // Row i of the tile lies in the lanes 4 * i .. 4 * i + 4 of all warps.
    float square = 0.f;
#pragma unroll
    for (int p = 0; p < WARPS; ++p) square += squares[p][lane][t];
    square += __shfl_xor_sync(~0u, square, 1);
    square += __shfl_xor_sync(~0u, square, 2);
    const float scale = rsqrtf(square / hidden + eps);
    if (group == 0 && j == 0 && 8 * t + i < rows) scales[(8 * t + i) * STREAMS + stream] = scale;
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      const float of_row = __shfl_sync(~0u, scale, 4 * (2 * j + c));
      const int64_t row = row_of(lane, t, c);
      if (row >= rows) continue;
      float* to = out + (stream * rows + row) * outputs + first;
      to[0] = of_row * sums[t][c];
      to[8] = of_row * sums[t][c + 2];
    }
  }
}

/// The rows in shared memory, `[8 * TILES, k]`.
template <int TILES_>
struct SharedRows {
  static constexpr int TILES = TILES_, UNROLL = 4;
  struct Raw {};
  const uint4* x[TILES];

  __device__ __forceinline__ Raw load(int, int) const { return {}; }
  __device__ __forceinline__ uint4 values(int t, int at, const Raw&) { return x[t][at]; }
};

constexpr int LOWRANK = 256;

/// The way up: adds up the streams' parts of the way down, silu of their
/// mean, the product back to all streams and the mean of the streams, each
/// value with the sigmoid of its product as weight. 16 outputs per block, a
/// warp per stream. The last block, if there is an injection, adds up the
/// injection's logits for the next hyperconnection.
template <int TILES>
__device__ __forceinline__ void mix_up(
    const uint16_t* state, const uint16_t* block, const uint16_t* weights, const uint16_t* affine,
    const uint16_t* up, const float* scales, const float* parts, uint16_t* y, uint16_t* injection,
    int weights_stride, int injection_stride, int hidden, int outputs, int rows) {
  const int lane = threadIdx.x % LANES, stream = threadIdx.x / LANES, i = lane / 4, j = lane % 4;
  if (int(blockIdx.x) == hidden / 16) {
    static_assert(8 * TILES <= LANES, "a thread per row and stream");
    const int row = threadIdx.x / STREAMS, at = threadIdx.x % STREAMS;
    if (row >= rows) return;
    float sum = 0.f;
#pragma unroll
    for (int s = 0; s < STREAMS; ++s) sum += parts[int64_t(s * rows + row) * outputs + LOWRANK + at];
    injection[row * injection_stride + at] = to_half(sum);
    return;
  }

  // The product takes FP16 only. With more than 16 rows every input is two
  // numbers, the value and what its rounding left out.
  constexpr int PARTS = TILES > 2 ? 2 : 1;
  // Every lane makes 4 neighbouring values at a time.
  __shared__ __align__(16) uint32_t lowrank[PARTS * TILES * 8][LOWRANK / 2];
  constexpr int FOURS = TILES * 8 * LOWRANK / 4, THREADS = STREAMS * LANES;
#pragma unroll
  for (int n = 0; n < FOURS / THREADS; ++n) {
    const int four = THREADS * n + threadIdx.x;
    const int row = four / (LOWRANK / 4), at = four % (LOWRANK / 4);
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if (row < rows) {
#pragma unroll
      for (int s = 0; s < STREAMS; ++s) {
        const float4 part =
            reinterpret_cast<const float4*>(parts + int64_t(s * rows + row) * outputs)[at];
        sum.x += part.x, sum.y += part.y, sum.z += part.z, sum.w += part.w;
      }
    }
    float x = silu(sum.x / STREAMS), y = silu(sum.y / STREAMS);
    float z = silu(sum.z / STREAMS), w = silu(sum.w / STREAMS);
#pragma unroll
    for (int p = 0; p < PARTS; ++p) {
      const uint32_t xy = pack(x, y), zw = pack(z, w);
      lowrank[p * TILES * 8 + row][2 * at] = xy;
      lowrank[p * TILES * 8 + row][2 * at + 1] = zw;
      x -= low(xy), y -= high(xy), z -= low(zw), w -= high(zw);
    }
  }

  const int first = 16 * blockIdx.x + i;
  // The values that the products weigh, on their way in the meantime. With
  // `block` they are the sum that `mix_down` stores, not yet rounded.
  uint16_t raw[TILES][4], before[TILES][4], logits[TILES][2];
  const uint16_t* own_affine = affine + stream * hidden + first;
  const uint16_t affine_upper = own_affine[0], affine_lower = own_affine[8];
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t row = row_of(lane, t, c);
      const int at = first + 8 * (c / 2);
      raw[t][c] = row < rows ? state[(row * STREAMS + stream) * hidden + at] : 0;
      before[t][c] = row < rows && block ? block[row * hidden + at] : 0;
      if (c < 2) logits[t][c] = row < rows && weights ? weights[row * weights_stride + stream] : 0;
    }
  }
  __syncthreads();

  SharedRows<PARTS * TILES> in;
#pragma unroll
  for (int t = 0; t < PARTS * TILES; ++t) {
    in.x[t] = reinterpret_cast<const uint4*>(lowrank[8 * t + i]) + j;
  }
  const uint4* upper = units(up + int64_t(stream * hidden + first) * LOWRANK) + j;
  float parts_of[PARTS * TILES][4], sums[TILES][4];
  clear(parts_of);
  accumulate(parts_of, in, upper, upper + LOWRANK, LOWRANK, 0, 1);
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = row_of(lane, t, c);
      const float scale = row < rows ? scales[row * STREAMS + stream] : 0.f;
      // The logit 0 of a sum without weights gives the weight 1.
      const float sum = to_float(raw[t][c]) + weight_of(logits[t][c % 2]) * to_float(before[t][c]);
      const float x = sum * scale;
      float logit = parts_of[t][c];
      if constexpr (PARTS > 1) logit += parts_of[TILES + t][c];
      sums[t][c] = sigmoid(logit) * (x + x * to_float(c < 2 ? affine_upper : affine_lower));
    }
  }
  if constexpr (PARTS > 1) {
    // In the place of the inputs: with memory of its own only one block at a
    // time would fit on a processor.
    static_assert(sizeof(lowrank) >= sizeof(float[STREAMS][LANES][TILES][4]), "room for the sums");
    __syncthreads();
    collect<TILES, STREAMS>(sums, reinterpret_cast<float(*)[LANES][TILES][4]>(lowrank), stream, lane);
  } else {
    __shared__ float mixed[STREAMS][LANES][TILES][4];
    collect<TILES, STREAMS>(sums, mixed, stream, lane);
  }
  if (stream != 0) return;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t row = row_of(lane, t, c);
      if (row < rows) y[row * hidden + first + 8 * (c / 2)] = to_half(sums[t][c] / STREAMS);
    }
  }
}

// ---------------------------------------------------------------------------
// The gated delta net around its recurrence.

constexpr int HISTORY = 3;  // The convolution has a width of 4.
constexpr int NO_SLOT = 0;  // What the original calls NULL_BLOCK_ID.

/// The two products with the layer's input, 16 outputs per block: q, k, v and
/// z (`qkvz`), then b and a of every head (`ba`). q, k and v go through the
/// convolution with their history and silu, as
/// `_causal_conv1d_update_kernel` does it for requests that verify drafts:
/// request r has the rows `starts[r] .. starts[r + 1]`, its state is in slot
/// `slots[r * slot_stride]`, and of the tokens in it the first
/// `accepted[r]` - 1 are to be skipped. Writes q, k, v one after the other,
/// `[rows, key]`, `[rows, key]` and `[rows, value]`, and z `[rows, value]`,
/// b and a `[rows, heads]`.
template <int TILES, int WARPS>
__device__ __forceinline__ void gdn_in(
    const uint16_t* qkvz, const uint16_t* ba, const uint16_t* x, const uint16_t* conv,
    uint16_t* state, const int* slots, const int* starts, const int* accepted, uint16_t* qkv,
    uint16_t* z, uint16_t* gates, int64_t slot_size, int slot_stride, int requests, int hidden,
    int key, int value, int heads, int rows) {
  constexpr int ROWS = 8 * TILES;
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, i = lane / 4;
  const int channels = 2 * key + value, first = 16 * blockIdx.x;
  const bool is_gates = first >= channels + value;
  const uint16_t* weights = is_gates ? ba + int64_t(first - channels - value) * hidden
                                     : qkvz + int64_t(first) * hidden;
  const uint4* upper = units(weights + int64_t(i) * hidden) + lane % 4;
  float sums[TILES][4];
  clear(sums);
  PlainRows<TILES> in(x, hidden, rows, lane);
  accumulate(sums, in, upper, upper + hidden, hidden, warp, WARPS);
  __shared__ float parts[WARPS][LANES][TILES][4];
  collect<TILES, WARPS>(sums, parts, warp, lane);

  if (first >= channels) {
    if (warp != 0) return;
    // z, b or a, as they are.
    const int width = is_gates ? heads : value;
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = row_of(lane, t, c);
        if (row >= rows) continue;
        const int output = first + i + 8 * (c / 2) - channels - (is_gates ? value : 0);
        uint16_t* to = is_gates ? gates + int64_t(output / heads) * rows * heads : z;
        to[int64_t(row) * width + output % width] = to_half(sums[t][c]);
      }
    }
    return;
  }

  // The 16 channels of all rows and of the history before each request.
  __shared__ float now[ROWS][16];
  __shared__ uint16_t before[ROWS][HISTORY][16];
  if (warp == 0) {
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
#pragma unroll
      for (int c = 0; c < 4; ++c) now[row_of(lane, t, c)][i + 8 * (c / 2)] = sums[t][c];
    }
  }
  for (int n = threadIdx.x; n < requests * HISTORY * 16; n += WARPS * LANES) {
    const int request = n / (HISTORY * 16), back = n / 16 % HISTORY, channel = n % 16;
    const uint16_t* history = state + slots[request * slot_stride] * slot_size;
    before[request][back][channel] =
        history[int64_t(accepted[request] - 1 + back) * channels + first + channel];
  }
  __syncthreads();

  // The history moves on by one token.
  for (int n = threadIdx.x; n < requests * (HISTORY - 1) * 16; n += WARPS * LANES) {
    const int request = n / ((HISTORY - 1) * 16), back = n / 16 % (HISTORY - 1), channel = n % 16;
    const int slot = slots[request * slot_stride];
    if (slot != NO_SLOT) {
      state[slot * slot_size + back * channels + first + channel] = before[request][back + 1][channel];
    }
  }
  if (warp != 0) return;
  float filter[2][HISTORY + 1];
#pragma unroll
  for (int half = 0; half < 2; ++half) {
#pragma unroll
    for (int n = 0; n <= HISTORY; ++n) {
      filter[half][n] = to_float(conv[(first + i + 8 * half) * (HISTORY + 1) + n]);
    }
  }
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int row = row_of(lane, t, c), half = c / 2, channel = i + 8 * half;
      if (row >= rows) continue;
      int request = 0;
      while (request + 1 < requests && starts[request + 1] <= row) ++request;
      const int slot = slots[request * slot_stride], token = row - starts[request];
      float out = sums[t][c];
      if (slot != NO_SLOT) {
        state[slot * slot_size + int64_t(HISTORY - 1 + token) * channels + first + channel] = to_half(out);
        out *= filter[half][HISTORY];
#pragma unroll
        for (int n = 0; n < HISTORY; ++n) {
          const int at = token - HISTORY + n;
          const float x = at >= 0 ? now[starts[request] + at][channel]
                                  : to_float(before[request][at + HISTORY][channel]);
          out += filter[half][n] * x;
        }
        out = silu(out);
      }
      const int output = first + channel;
      const int part = output < key ? 0 : output < 2 * key ? 1 : 2;
      const int width = part < 2 ? key : value;
      qkv[int64_t(part) * rows * key + int64_t(row) * width + output - part * key] = to_half(out);
    }
  }
}

constexpr int HEAD_DIM = 128;

/// The way out: the norm over each head's 128 values of the recurrence's
/// output `x`, times `norm` and sigmoid(z), and the product with the result.
/// 16 outputs per block. A step of a warp is one head: four of its lanes have
/// all values of a row, so they know the norm before they multiply.
template <int TILES, int WARPS>
__device__ __forceinline__ void gdn_out(
    const uint16_t* weights, const uint16_t* norm, const uint16_t* x, const uint16_t* z,
    uint16_t* y, int heads, int hidden, int rows, float eps) {
  constexpr int CHUNKS = HEAD_DIM / 32, HEAD_UNITS = HEAD_DIM / 8;
  const int lane = threadIdx.x % LANES, warp = threadIdx.x / LANES, i = lane / 4, j = lane % 4;
  const int inner = heads * HEAD_DIM, first = 16 * blockIdx.x + i;
  const uint4* upper = units(weights + int64_t(first) * inner) + j;
  const uint4* lower = upper + inner;
  PlainRows<TILES> values(x, inner, rows, lane), gates(z, inner, rows, lane);
  uint4 scale[CHUNKS];
#pragma unroll
  for (int u = 0; u < CHUNKS; ++u) scale[u] = units(norm)[CHUNK_UNITS * u + j];

  float sums[TILES][4];
  clear(sums);
  for (int head = warp; head < heads; head += WARPS) {
    uint4 w[2][CHUNKS], raw[TILES][CHUNKS], gate[TILES][CHUNKS];
#pragma unroll
    for (int u = 0; u < CHUNKS; ++u) {
      const int at = head * HEAD_UNITS + CHUNK_UNITS * u;
      w[0][u] = upper[at];
      w[1][u] = lower[at];
#pragma unroll
      for (int t = 0; t < TILES; ++t) {
        raw[t][u] = values.load(t, at);
        gate[t][u] = gates.load(t, at);
      }
    }
#pragma unroll
    for (int t = 0; t < TILES; ++t) {
      float part[4] = {0.f, 0.f, 0.f, 0.f}, square = 0.f;
      auto add = [&](uint32_t x) {
        const float a = low(x), b = high(x);
        square += a * a + b * b;
      };
#pragma unroll
      for (int u = 0; u < CHUNKS; ++u) {
        add(raw[t][u].x), add(raw[t][u].y), add(raw[t][u].z), add(raw[t][u].w);
      }
      // Lanes 4 * i .. 4 * i + 4 have the head's values of row i. The norm's
      // factor has to go on the values, not on the sums: the recurrence's
      // outputs are so small that FP16 would lose digits of their products.
      square += __shfl_xor_sync(~0u, square, 1);
      square += __shfl_xor_sync(~0u, square, 2);
      const float factor = rsqrtf(square / HEAD_DIM + eps);
      auto two = [&](uint32_t x, uint32_t z, uint32_t n) {
        return pack(factor * low(x) * low(n) * sigmoid(low(z)),
                    factor * high(x) * high(n) * sigmoid(high(z)));
      };
#pragma unroll
      for (int u = 0; u < CHUNKS; ++u) {
        mma(part, w[0][u].x, w[1][u].x, two(raw[t][u].x, gate[t][u].x, scale[u].x));
        mma(part, w[0][u].y, w[1][u].y, two(raw[t][u].y, gate[t][u].y, scale[u].y));
        mma(part, w[0][u].z, w[1][u].z, two(raw[t][u].z, gate[t][u].z, scale[u].z));
        mma(part, w[0][u].w, w[1][u].w, two(raw[t][u].w, gate[t][u].w, scale[u].w));
      }
#pragma unroll
      for (int c = 0; c < 4; ++c) sums[t][c] += part[c];
    }
  }
  __shared__ float parts[WARPS][LANES][TILES][4];
  collect<TILES, WARPS>(sums, parts, warp, lane);
  if (warp != 0) return;
#pragma unroll
  for (int t = 0; t < TILES; ++t) {
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const int64_t row = row_of(lane, t, c);
      if (row < rows) y[row * hidden + first + 8 * (c / 2)] = to_half(sums[t][c]);
    }
  }
}

}  // namespace

#define EXPERT_IN(TILES, WARPS)                                                                       \
  extern "C" __global__ void expert_in_##TILES##x##WARPS(                                             \
      const uint16_t* gate_up, const uint16_t* router, const uint16_t* shared_gate, const uint16_t* x, \
      uint16_t* act, float* logits, float* gate, int hidden, int inner, int experts, int rows) {      \
    expert_in<TILES, WARPS>(                                                                          \
        gate_up, router, shared_gate, x, act, logits, gate, hidden, inner, experts, rows);            \
  }

#define EXPERT_OUT(TILES, WARPS)                                                                      \
  extern "C" __global__ void expert_out_##TILES##x##WARPS(                                            \
      const uint16_t* down, const uint16_t* act, const float* logits, const float* gate,              \
      const uint8_t* padding, uint16_t* y, float* weights, int* ids, int hidden, int inner,           \
      int experts, int top_k, int renormalize, int rows) {                                            \
    expert_out<TILES, WARPS>(down, act, logits, gate, padding, y, weights, ids, hidden, inner,        \
                             experts, top_k, renormalize, rows);                                      \
  }

#define MIX_DOWN(TILES, WARPS)                                                                        \
  extern "C" __global__ void mix_down_##TILES##x##WARPS(                                              \
      const uint16_t* state, const uint16_t* block, const uint16_t* injection,                        \
      const uint16_t* affine, const uint16_t* down, uint16_t* combined, float* scales, float* out,    \
      int injection_stride, int hidden, int outputs, int rows, float eps) {                           \
    mix_down<TILES, WARPS>(state, block, injection, affine, down, combined, scales, out,              \
                           injection_stride, hidden, outputs, rows, eps);                             \
  }

#define MIX_UP(TILES)                                                                                 \
  extern "C" __global__ void mix_up_##TILES##x4(                                                      \
      const uint16_t* state, const uint16_t* block, const uint16_t* weights,                          \
      const uint16_t* affine, const uint16_t* up, const float* scales, const float* parts,            \
      uint16_t* y, uint16_t* injection, int weights_stride, int injection_stride, int hidden,         \
      int outputs, int rows) {                                                                        \
    mix_up<TILES>(state, block, weights, affine, up, scales, parts, y, injection, weights_stride,     \
                  injection_stride, hidden, outputs, rows);                                           \
  }

#define GDN_IN(TILES, WARPS)                                                                          \
  extern "C" __global__ void gdn_in_##TILES##x##WARPS(                                                \
      const uint16_t* qkvz, const uint16_t* ba, const uint16_t* x, const uint16_t* conv,              \
      uint16_t* state, const int* slots, const int* starts, const int* accepted, uint16_t* qkv,       \
      uint16_t* z, uint16_t* gates, int64_t slot_size, int slot_stride, int requests, int hidden,     \
      int key, int value, int heads, int rows) {                                                      \
    gdn_in<TILES, WARPS>(qkvz, ba, x, conv, state, slots, starts, accepted, qkv, z, gates,            \
                         slot_size, slot_stride, requests, hidden, key, value, heads, rows);          \
  }

#define GDN_OUT(TILES, WARPS)                                                                         \
  extern "C" __global__ void gdn_out_##TILES##x##WARPS(                                               \
      const uint16_t* weights, const uint16_t* norm, const uint16_t* x, const uint16_t* z,            \
      uint16_t* y, int heads, int hidden, int rows, float eps) {                                      \
    gdn_out<TILES, WARPS>(weights, norm, x, z, y, heads, hidden, rows, eps);                          \
  }

#define ATTEND(WARPS)                                                                                 \
  extern "C" __global__ void attend_x##WARPS(                                                         \
      const uint16_t* queries, const uint8_t* keys, const uint8_t* values, const int* lists,          \
      const int* pages, const int* request_of, float* parts, sparse_attention::Softmax* softmax,      \
      float score_scale, int64_t page_stride, int token_stride, int list_stride, int table_stride,    \
      int cache_pages, int requests, int page_tokens, int table_width, int width, int chunks) {       \
    sparse_attention::attend<WARPS>(queries, keys, values, lists, pages, request_of, parts, softmax,  \
                                    score_scale, page_stride, token_stride, list_stride,              \
                                    table_stride, cache_pages, requests, page_tokens, table_width,    \
                                    width, chunks);                                                   \
  }

extern "C" __global__ void attend_merge_x8(
    const float* parts, const sparse_attention::Softmax* softmax, const uint16_t* gates, uint16_t* y,
    float output_scale, int gate_row_stride, int gate_head_stride, int chunks) {
  sparse_attention::merge(parts, softmax, gates, y, output_scale, gate_row_stride, gate_head_stride,
                          chunks);
}

extern "C" __global__ void sparse_rows_x8(
    const uint16_t* projected, const int64_t* positions, const int64_t* slots,
    const int64_t* ring_slots, const int64_t* compressed_slots, const int64_t* places,
    const int* request_of, const int* first_rows, const int* ring_block_of, uint8_t* keys,
    uint8_t* values, uint16_t* compressed, uint16_t* ring_keys, int64_t* ring_positions,
    const uint16_t* cos_sin, const uint16_t* query_norm, const uint16_t* key_norm,
    const uint16_t* index_query_norm, const uint16_t* index_key_norm, uint16_t* queries,
    uint16_t* index_queries, int64_t page_stride, int64_t compressed_page_stride,
    int64_t ring_page_stride, int64_t ring_positions_page_stride, float key_scale,
    float value_scale, float eps, int stride, int positions_stride, int token_stride,
    int page_tokens, int compressed_page_rows, int ring_blocks, int ring_size, int ring_stride,
    int ring_positions_stride, int cos_sin_stride, int rotary, int height, int width) {
  const sparse_rows::Rows in{projected,  positions,  slots,         ring_slots, compressed_slots, places,
                             request_of, first_rows, ring_block_of, stride,     positions_stride};
  const sparse_rows::Caches caches{
      keys, values, compressed, ring_keys, ring_positions, page_stride, compressed_page_stride,
      ring_page_stride, ring_positions_page_stride, token_stride, page_tokens, compressed_page_rows,
      ring_blocks, ring_size, ring_stride, ring_positions_stride};
  const sparse_rows::Rope rope{cos_sin, cos_sin_stride, rotary, height, width};
  sparse_rows::sparse_rows(in, caches, rope, query_norm, key_norm, index_query_norm, index_key_norm,
                           queries, index_queries, key_scale, value_scale, eps);
}

EXPERT_IN(1, 4)
EXPERT_IN(2, 4)
EXPERT_IN(3, 4)
EXPERT_IN(4, 4)
EXPERT_OUT(1, 1)
EXPERT_OUT(2, 1)
EXPERT_OUT(3, 1)
EXPERT_OUT(4, 1)
MIX_DOWN(1, 8)
MIX_DOWN(2, 8)
MIX_DOWN(3, 8)
MIX_DOWN(4, 8)
MIX_UP(1)
MIX_UP(2)
MIX_UP(3)
MIX_UP(4)
GDN_IN(1, 2)
GDN_IN(2, 2)
GDN_IN(3, 2)
GDN_IN(4, 2)
GDN_OUT(1, 4)
GDN_OUT(2, 4)
GDN_OUT(3, 4)
GDN_OUT(4, 4)
ATTEND(8)
