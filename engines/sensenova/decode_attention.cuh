#pragma once

#include "operators.cuh"

namespace sense {
inline constexpr int decode_tile = 128;

inline constexpr int decode_splits(int length, int tile) { return (length + tile - 1) / tile; }

// Split and merge follow Padra's BF16 decode schedule (b1abeef, Apache-2.0).
// SenseNova uses linear D256 KV, four Q heads per KV head and FP32 (max, sum, value) partials.
struct DecodeAttentionPartial {
  float value[256];
  float maximum, sum;
};

template <int Tile>
__global__ void split_decode_attention(const BF* query, const BF* keys, const BF* values,
                                       DecodeAttentionPartial* partial, int length) {
  constexpr int group = 4, dimension = 256, warps = 4;
  __shared__ float weights[group][Tile];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int kv_head = blockIdx.y, first_head = kv_head * group;
  const int begin = blockIdx.x * Tile, count = min(Tile, length - begin);
  auto* dst = partial + blockIdx.x * 16 + first_head;
  query += first_head * dimension;
  keys += begin * 1024 + kv_head * dimension;
  values += begin * 1024 + kv_head * dimension;

  // Each warp reads K once and shares it across all four queries.
  for (int row = warp; row < count; row += warps) {
    float dot[group]{};
#pragma unroll
    for (int d = lane; d < dimension; d += 32) {
      float key = fp(keys[row * 1024 + d]);
#pragma unroll
      for (int h = 0; h < group; ++h) dot[h] = fmaf(fp(query[h * dimension + d]), key, dot[h]);
    }
#pragma unroll
    for (int h = 0; h < group; ++h) {
      float score = warp_sum(dot[h]) * (1.f / 16);
      if (lane == 0) weights[h][row] = score;
    }
  }
  __syncthreads();

  // One warp per head computes its tile maximum and unnormalized weights.
  float maximum = -INFINITY;
  for (int row = lane; row < count; row += 32) maximum = fmaxf(maximum, weights[warp][row]);
  for (int offset = 16; offset; offset /= 2)
    maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
  maximum = __shfl_sync(0xffffffff, maximum, 0);
  float sum = 0;
  for (int row = lane; row < count; row += 32) {
    float weight = expf(weights[warp][row] - maximum);
    weights[warp][row] = weight;
    sum += weight;
  }
  sum = warp_sum(sum);
  if (lane == 0) {
    dst[warp].maximum = maximum;
    dst[warp].sum = sum;
  }
  __syncthreads();

  float low[group]{}, high[group]{};
  for (int row = 0; row < count; ++row) {
    const auto* value = values + row * 1024 + tid;
    float v0 = fp(value[0]), v1 = fp(value[128]);
#pragma unroll
    for (int h = 0; h < group; ++h) {
      low[h] = fmaf(weights[h][row], v0, low[h]);
      high[h] = fmaf(weights[h][row], v1, high[h]);
    }
  }
#pragma unroll
  for (int h = 0; h < group; ++h) {
    dst[h].value[tid] = low[h];
    dst[h].value[tid + 128] = high[h];
  }
}

__global__ void merge_decode_attention(const DecodeAttentionPartial* partial, const BF* query_gate,
                                       BF* context, int splits) {
  extern __shared__ float scales[];
  __shared__ float maxima[128];
  const int tid = threadIdx.x, head = blockIdx.x;
  partial += head;
  float maximum = -INFINITY;
  for (int split = tid; split < splits; split += 128)
    maximum = fmaxf(maximum, partial[split * 16].maximum);
  maxima[tid] = maximum;
  __syncthreads();
  for (int offset = 64; offset; offset /= 2) {
    if (tid < offset) maxima[tid] = fmaxf(maxima[tid], maxima[tid + offset]);
    __syncthreads();
  }
  float sum = 0;
  for (int split = tid; split < splits; split += 128) {
    const auto& tile = partial[split * 16];
    float scale = expf(tile.maximum - maxima[0]);
    scales[split] = scale;
    sum = fmaf(scale, tile.sum, sum);
  }
  sum = block_sum(sum);
  float low = 0, high = 0;
  for (int split = 0; split < splits; ++split) {
    const auto& tile = partial[split * 16];
    low = fmaf(scales[split], tile.value[tid], low);
    high = fmaf(scales[split], tile.value[tid + 128], high);
  }
  const auto* gate = query_gate + head * 512 + 256 + tid;
  context[head * 256 + tid] = bf(rounded(low / sum) * rounded(sigmoid(fp(gate[0]))));
  context[head * 256 + tid + 128] = bf(rounded(high / sum) * rounded(sigmoid(fp(gate[128]))));
}

template <int Tile = decode_tile>
void launch_split_decode_attention(const BF* query, const BF* keys, const BF* values, const BF* gate,
                                   BF* context, DecodeAttentionPartial* partial, int length) {
  int splits = decode_splits(length, Tile);
  split_decode_attention<Tile><<<dim3(splits, 4), 128>>>(query, keys, values, partial, length);
  merge_decode_attention<<<16, 128, splits * sizeof(float)>>>(partial, gate, context, splits);
}
}  // namespace sense
