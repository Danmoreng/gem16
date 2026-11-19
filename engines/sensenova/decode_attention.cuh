#pragma once

#include "operators.cuh"

namespace sense {
inline constexpr int decode_tile = 128;

__host__ __device__ inline constexpr int decode_splits(int length, int tile) {
  return (length + tile - 1) / tile;
}

// Split and merge follow Padra's BF16 decode schedule (b1abeef, Apache-2.0).
// SenseNova uses linear D256 KV, four Q heads per KV head and FP32 (max, sum, value) partials.
struct DecodeAttentionPartial {
  float value[256];
  float maximum, sum;
};

template <int Tile, int RowsPerTile = 1, bool Verify = false>
__global__ void split_decode_attention(const BF* query, const BF* keys, const BF* values,
                                       DecodeAttentionPartial* partial, int length, int rows = 1) {
  constexpr int group = 4, dimension = 256, warps = 4;
  static_assert(Verify || RowsPerTile == 1);
  __shared__ float weights[RowsPerTile][group][Tile];
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const int kv_head = blockIdx.y, first_head = kv_head * group;
  const int begin = blockIdx.x * Tile;
  const int first = Verify ? blockIdx.z * RowsPerTile : 0;
  const int active = Verify ? min(RowsPerTile, rows - first) : 1;
  const int last_count = min(Tile, length + first + active - 1 - begin);
  if constexpr (Verify) {
    if (last_count <= 0) return;
  }
  const int stride = Verify ? gridDim.x * 16 : 0;
  auto* dst = partial + first * stride + blockIdx.x * 16 + first_head;
  query += first * hidden + first_head * dimension;
  keys += begin * 1024 + kv_head * dimension;
  values += begin * 1024 + kv_head * dimension;
  int counts[RowsPerTile];
#pragma unroll
  for (int r = 0; r < RowsPerTile; ++r) counts[r] = min(Tile, length + first + r - begin);

  // Each warp reads K once for the four heads of each verify query row.
  for (int row = warp; row < last_count; row += warps) {
    float dot[RowsPerTile][group]{};
#pragma unroll
    for (int d = lane; d < dimension; d += 32) {
      float key = fp(keys[row * 1024 + d]);
#pragma unroll
      for (int r = 0; r < RowsPerTile; ++r) {
        if (r < active) {
#pragma unroll
          for (int h = 0; h < group; ++h)
            dot[r][h] = fmaf(fp(query[r * hidden + h * dimension + d]), key, dot[r][h]);
        }
      }
    }
#pragma unroll
    for (int r = 0; r < RowsPerTile; ++r) {
      if (r < active && row < counts[r]) {
#pragma unroll
        for (int h = 0; h < group; ++h) {
          float score = warp_sum(dot[r][h]) * (1.f / 16);
          if (lane == 0) weights[r][h][row] = score;
        }
      }
    }
  }
  __syncthreads();

  // One warp per head computes its tile maximum and unnormalized weights.
#pragma unroll
  for (int r = 0; r < RowsPerTile; ++r) {
    if (r >= active || counts[r] <= 0) continue;
    float maximum = -INFINITY;
    for (int row = lane; row < counts[r]; row += 32) maximum = fmaxf(maximum, weights[r][warp][row]);
    for (int offset = 16; offset; offset /= 2)
      maximum = fmaxf(maximum, __shfl_down_sync(0xffffffff, maximum, offset));
    maximum = __shfl_sync(0xffffffff, maximum, 0);
    float sum = 0;
    for (int row = lane; row < counts[r]; row += 32) {
      float weight = expf(weights[r][warp][row] - maximum);
      weights[r][warp][row] = weight;
      sum += weight;
    }
    sum = warp_sum(sum);
    if (lane == 0) {
      dst[r * stride + warp].maximum = maximum;
      dst[r * stride + warp].sum = sum;
    }
  }
  __syncthreads();

  float low[RowsPerTile][group]{}, high[RowsPerTile][group]{};
  for (int row = 0; row < last_count; ++row) {
    const auto* value = values + row * 1024 + tid;
    float v0 = fp(value[0]), v1 = fp(value[128]);
#pragma unroll
    for (int r = 0; r < RowsPerTile; ++r) {
      if (r < active && row < counts[r]) {
#pragma unroll
        for (int h = 0; h < group; ++h) {
          low[r][h] = fmaf(weights[r][h][row], v0, low[r][h]);
          high[r][h] = fmaf(weights[r][h][row], v1, high[r][h]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RowsPerTile; ++r) {
    if (r >= active || counts[r] <= 0) continue;
#pragma unroll
    for (int h = 0; h < group; ++h) {
      dst[r * stride + h].value[tid] = low[r][h];
      dst[r * stride + h].value[tid + 128] = high[r][h];
    }
  }
}

template <bool Verify = false>
__global__ void merge_decode_attention(const DecodeAttentionPartial* partial, const BF* query_gate,
                                       BF* context, int splits, int length = 0) {
  extern __shared__ float scales[];
  __shared__ float maxima[128];
  const int tid = threadIdx.x, head = blockIdx.x;
  if constexpr (Verify) {
    int row = blockIdx.y;
    partial += row * splits * 16;
    query_gate += row * 2 * hidden;
    context += row * hidden;
    splits = decode_splits(length + row, decode_tile);
  }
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
  merge_decode_attention<><<<16, 128, splits * sizeof(float)>>>(partial, gate, context, splits);
}

template <int RowsPerTile>
void launch_verify_decode_attention(const BF* query, const BF* keys, const BF* values, const BF* gate,
                                    BF* context, DecodeAttentionPartial* partial, int length, int rows) {
  int splits = decode_splits(length + rows - 1, decode_tile);
  split_decode_attention<decode_tile, RowsPerTile, true>
      <<<dim3(splits, 4, (rows + RowsPerTile - 1) / RowsPerTile), 128>>>(query, keys, values, partial, length, rows);
  merge_decode_attention<true><<<dim3(16, rows), 128, splits * sizeof(float)>>>(partial, gate, context, splits, length);
}
}  // namespace sense
