#pragma once
#include "operators.cuh"

namespace sense {
// Bound FP32 score storage independently of the logical chunk.
constexpr int attention_query_batch = 64;
constexpr int query_tile = 8, key_tile = 32, value_channels = 128;

// Stage 32 keys for all four query heads in the KV group. One warp owns a
// query row. Use the same four 32-lane partial sums as the decode dot product.
__global__ void prefill_scores(const BF* query, const BF* cache, float* out, int prefix, int rows) {
  int key_base = blockIdx.x * key_tile, kv = blockIdx.y, first = blockIdx.z * query_tile;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = first + warp, stride = prefix + rows;
  if (key_base >= prefix + min(first + query_tile, rows)) return;
  __shared__ BF keys[key_tile][256];
  __shared__ float results[query_tile][4][key_tile];
  for (int p = 0; p < key_tile; ++p) {
    int pos = key_base + p;
    keys[p][threadIdx.x] = pos < stride ? cache[pos * 1024 + kv * 256 + threadIdx.x] : 0;
  }
  float q[4][8];
#pragma unroll
  for (int h = 0; h < 4; ++h) {
#pragma unroll
    for (int j = 0; j < 8; ++j) q[h][j] = fp(query[min(row, rows - 1) * hidden + (4 * kv + h) * 256 + j * 32 + lane]);
  }
  __syncthreads();
  for (int p = 0; row < rows && p < key_tile && key_base + p <= prefix + row; ++p) {
    float k[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) k[j] = fp(keys[p][j * 32 + lane]);
#pragma unroll
    for (int h = 0; h < 4; ++h) {
      float part[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) part[j] = warp_sum(q[h][j] * k[j] + q[h][j + 4] * k[j + 4]);
      if (!lane) results[warp][h][p] = ((part[0] + part[2]) + (part[1] + part[3])) / 16;
    }
  }
  __syncthreads();
  for (int i = threadIdx.x; i < query_tile * 4 * key_tile; i += blockDim.x) {
    int p = i % key_tile, h = (i / key_tile) % 4, t = i / (key_tile * 4);
    if (first + t < rows && key_base + p <= prefix + first + t)
      out[((first + t) * 16 + kv * 4 + h) * stride + key_base + p] = results[t][h][p];
  }
}

// Stage values once for eight query rows. Each warp accumulates in the original
// increasing token order, including the partially visible causal tile.
__global__ void prefill_values(const float* scores, const BF* cache, const BF* gates, BF* out, int prefix, int rows) {
  int head = blockIdx.y, first = blockIdx.z * query_tile, channel = blockIdx.x * value_channels;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = first + warp, stride = prefix + rows;
  __shared__ float probabilities[query_tile][key_tile];
  __shared__ BF values[key_tile][value_channels];
  float accum[value_channels / 32] = {};
  int limit = prefix + min(first + query_tile, rows);
  for (int base = 0; base < limit; base += key_tile) {
    for (int i = threadIdx.x; i < key_tile * value_channels; i += blockDim.x) {
      int pos = base + i / value_channels;
      values[i / value_channels][i % value_channels] =
          pos < limit ? cache[pos * 1024 + (head / 4) * 256 + channel + i % value_channels] : 0;
    }
    int pos = base + lane;
    probabilities[warp][lane] = row < rows && pos <= prefix + row ? scores[(row * 16 + head) * stride + pos] : 0;
    __syncthreads();
#pragma unroll
    for (int p = 0; p < key_tile; ++p) {
      if (base + p <= prefix + row) {
#pragma unroll
        for (int j = 0; j < value_channels / 32; ++j)
          accum[j] = fmaf(probabilities[warp][p], fp(values[p][j * 32 + lane]), accum[j]);
      }
    }
    __syncthreads();
  }
  if (row < rows) {
#pragma unroll
    for (int j = 0; j < value_channels / 32; ++j) {
      int c = channel + j * 32 + lane;
      float gate = rounded(sigmoid(fp(gates[row * 8192 + head * 512 + 256 + c])));
      out[row * hidden + head * 256 + c] = bf(rounded(accum[j]) * gate);
    }
  }
}
}  // namespace sense
