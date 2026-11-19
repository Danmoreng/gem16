// Single-token operators for the pinned SenseNova Preview text decoder.
#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>

#include "model.h"

namespace sense {
__device__ inline float fp(BF x) { return __bfloat162float(__ushort_as_bfloat16(x)); }
__device__ inline BF bf(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
__device__ inline float rounded(float x) { return fp(bf(x)); }
__device__ inline float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
__device__ inline float softplus(float x) { return fmaxf(x, 0.f) + log1pf(expf(-fabsf(x))); }
__device__ inline float warp_sum(float x) {
  for (int n = 16; n; n /= 2) x += __shfl_down_sync(0xffffffff, x, n);
  return x;
}
// All block reductions use 128 threads.
__device__ inline float block_sum(float x) {
  __shared__ float partial[4];
  x = warp_sum(x);
  if (!(threadIdx.x % 32)) partial[threadIdx.x / 32] = x;
  __syncthreads();
  if (threadIdx.x < 32) x = warp_sum(threadIdx.x < 4 ? partial[threadIdx.x] : 0.f);
  if (threadIdx.x == 0) partial[0] = x;
  __syncthreads();
  float result = partial[0];
  __syncthreads();
  return result;
}
__global__ void rms(const BF* x, const BF* weight, BF* y, int width, int stride, int output_stride = 0) {
  x += blockIdx.x * stride;
  y += blockIdx.x * (output_stride ? output_stride : width);
  float sum = 0;
  for (int i = threadIdx.x; i < width; i += 128) sum += fp(x[i]) * fp(x[i]);
  float inv = rsqrtf(block_sum(sum) / width + 1e-6f);
  for (int i = threadIdx.x; i < width; i += 128) y[i] = bf(fp(x[i]) * inv * (1.f + fp(weight[i])));
}
__global__ void add_residual(BF* residual, const BF* branch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  residual[i] = bf(fp(residual[i]) + fp(branch[i]));
}
__global__ void swiglu(const BF* gate, BF* up) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float g = fp(gate[i]);
  up[i] = bf(rounded(g * sigmoid(g)) * fp(up[i]));
}
__global__ void router_logits(const BF* left, const BF* right, Router router, float* logits) {
  left += blockIdx.y * hidden;
  right += blockIdx.y * hidden;
  logits += blockIdx.y * 8;
  int row = blockIdx.x;
  float square = 0;
  for (int i = threadIdx.x; i < hidden; i += 128) square += fp(left[i]) * fp(left[i]) + fp(right[i]) * fp(right[i]);
  float inv = rsqrtf(block_sum(square) / (2 * hidden) + 1e-6f);
  float dot = 0;
  auto* w = router.weight + row * 2 * hidden;
  for (int i = threadIdx.x; i < hidden; i += 128) {
    dot = fmaf(fp(left[i]) * inv, w[i], dot);
    dot = fmaf(fp(right[i]) * inv, w[hidden + i], dot);
  }
  dot = block_sum(dot);
  if (!threadIdx.x) logits[row] = dot + router.bias[row];
}
__device__ inline void log_softmax_pair(float& x, float& y) {
  float delta = x - y;
  x = -softplus(-delta);
  y = -softplus(delta);
}
__global__ void sinkhorn(float* logits) {
  logits += blockIdx.x * 8;
  float a = logits[4], b = logits[5], c = logits[6], d = logits[7];
  for (int iter = 0; iter < 20; ++iter) {
    log_softmax_pair(a, b);
    log_softmax_pair(c, d);
    log_softmax_pair(a, c);
    log_softmax_pair(b, d);
  }
  logits[4] = rounded(expf(a));
  logits[5] = rounded(expf(b));
  logits[6] = rounded(expf(c));
  logits[7] = rounded(expf(d));
  for (int i = 0; i < 4; ++i) logits[i] = rounded(sigmoid(logits[i]) * (i < 2 ? 1.f : 2.f));
}
__global__ void read_streams(const BF* a, const BF* b, const float* r, BF* x) {
  r += blockIdx.y * 8;
  int i = blockIdx.y * hidden + blockIdx.x * blockDim.x + threadIdx.x;
  x[i] = bf(r[0] * fp(a[i]) + r[1] * fp(b[i]));
}
__global__ void merge_streams(BF* left, BF* right, const float* r, const BF* branch) {
  r += blockIdx.y * 8;
  int i = blockIdx.y * hidden + blockIdx.x * blockDim.x + threadIdx.x;
  float a = fp(left[i]), b = fp(right[i]), x = fp(branch[i]);
  left[i] = bf(rounded(r[4] * a + r[5] * b) + rounded(r[2] * x));
  right[i] = bf(rounded(r[6] * a + r[7] * b) + rounded(r[3] * x));
}
__global__ void mean_streams(BF* a, const BF* b) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  a[i] = bf(0.5f * (fp(a[i]) + fp(b[i])));
}

// One warp per row. BF16 weights stay resident in original checkpoint order.
template <int Width = hidden, int Tokens = 1>
__global__ void bf16_linear(const BF* w, const BF* x, BF* y, int rows, int count = 1) {
  int first = blockIdx.y * Tokens;
  x += first * Width;
  y += first * rows;
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (row >= rows) return;
  w += size_t(row) * Width;
  float sum[Tokens]{};
  for (int i = lane * 8; i < Width; i += 256) {
    uint4 weights = *reinterpret_cast<const uint4*>(w + i);
    auto* a = reinterpret_cast<const BF*>(&weights);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
      if (Tokens == 1 || first + t < count) {
        uint4 inputs = *reinterpret_cast<const uint4*>(x + t * Width + i);
        auto* b = reinterpret_cast<const BF*>(&inputs);
#pragma unroll
        for (int j = 0; j < 8; ++j) sum[t] = fmaf(fp(a[j]), fp(b[j]), sum[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < Tokens; ++t) {
    if (Tokens == 1 || first + t < count) {
      float result = warp_sum(sum[t]);
      if (!lane) y[t * rows + row] = bf(result);
    }
  }
}
template <bool batched = false>
__global__ void convolution(BF* qkv, BF* history, const BF* coeff, int rows = 1) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  BF* h = history + 3 * i;
  const BF* w = coeff + 4 * i;
  BF oldest = h[0], middle = h[1], latest = h[2];
  for (int t = 0; t < (batched ? rows : 1); ++t) {
    BF current = qkv[t * 8192 + i];
    float v = fp(oldest) * fp(w[0]) + fp(middle) * fp(w[1]) + fp(latest) * fp(w[2]) + fp(current) * fp(w[3]);
    oldest = middle;
    middle = latest;
    latest = current;
    qkv[t * 8192 + i] = bf(v * sigmoid(v));
  }
  h[0] = oldest;
  h[1] = middle;
  h[2] = latest;
}
__global__ void gdn_qk(const BF* qkv, float* normalized) {
  qkv += blockIdx.y * 8192;
  normalized += blockIdx.y * 4096;
  int i = blockIdx.x * 128 + threadIdx.x;
  float x = fp(qkv[i]);
  normalized[i] = x * rsqrtf(block_sum(x * x) + 1e-6f);
}
__global__ void decay_beta(const BF* a, const BF* b, const BF* a_log, const BF* dt, float* decay, float* beta) {
  int offset = blockIdx.x * 32;
  a += offset;
  b += offset;
  decay += offset;
  beta += offset;
  int i = threadIdx.x;
  decay[i] = expf(-expf(fp(a_log[i])) * softplus(fp(a[i]) + fp(dt[i])));
  beta[i] = rounded(sigmoid(fp(b[i])));
}
// State layout [value head, value channel, key channel]. Each warp updates one row.
template <bool batched = false>
__global__ void delta_rule(const float* qk, const BF* values, const float* decay, const float* beta, float* state,
                           BF* out, int rows = 1) {
  int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, head = row / 128;
  float cell[4];
  for (int j = 0; j < 4; ++j) cell[j] = state[row * 128 + lane + 32 * j];
  for (int t = 0; t < (batched ? rows : 1); ++t) {
    const float* q = qk + t * 4096 + (head / 2) * 128;
    const float* k = q + 2048;
    float memory = 0;
    for (int j = 0; j < 4; ++j) {
      int col = lane + 32 * j;
      cell[j] *= decay[t * 32 + head];
      memory = fmaf(k[col], cell[j], memory);
    }
    memory = __shfl_sync(0xffffffff, warp_sum(memory), 0);
    float delta = (fp(values[t * 8192 + row]) - memory) * beta[t * 32 + head], result = 0;
    for (int j = 0; j < 4; ++j) {
      int col = lane + 32 * j;
      cell[j] = fmaf(k[col], delta, cell[j]);
      result = fmaf(q[col], cell[j], result);
    }
    result = warp_sum(result);
    if (!lane) out[t * hidden + row] = bf(result * rsqrtf(128.f));
  }
  for (int j = 0; j < 4; ++j) state[row * 128 + lane + 32 * j] = cell[j];
}
__global__ void gated_norm(BF* out, const BF* z, const BF* w) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float x = fp(out[i]), gate = fp(z[i]);
  float inv = rsqrtf(block_sum(x * x) / 128.f + 1e-6f);
  out[i] = bf(x * inv * fp(w[threadIdx.x]) * (gate * sigmoid(gate)));
}
// Text positions are identical on all three mRoPE axes; rotate the first 64 dimensions.
__global__ void rope(BF* x, int pos) {
  pos += blockIdx.y;
  x += blockIdx.y * gridDim.x * 256;
  int i = threadIdx.x;
  BF* head = x + blockIdx.x * 256;
  float theta = pos * powf(1e7f, -float(i) / 32.f);
  float c = rounded(cosf(theta)), s = rounded(sinf(theta));
  float a = fp(head[i]), b = fp(head[32 + i]);
  head[i] = bf(rounded(a * c) - rounded(b * s));
  head[32 + i] = bf(rounded(b * c) + rounded(a * s));
}
__global__ void scores(const BF* q, const BF* cache, float* logits, int length) {
  int pos = blockIdx.x, head = blockIdx.y;
  auto* k = cache + pos * 1024 + (head / 4) * 256;
  q += head * 256;
  float dot = fp(q[threadIdx.x]) * fp(k[threadIdx.x]) + fp(q[threadIdx.x + 128]) * fp(k[threadIdx.x + 128]);
  dot = block_sum(dot);
  if (!threadIdx.x) logits[head * length + pos] = dot / 16;
}
__global__ void softmax(float* logits, int stride, int prefix = -1) {
  float* row = logits + (blockIdx.y * 16 + blockIdx.x) * stride;
  int length = prefix < 0 ? stride : prefix + int(blockIdx.y) + 1;
  __shared__ float maxima[128];
  float high = -INFINITY;
  for (int i = threadIdx.x; i < length; i += 128) high = fmaxf(high, row[i]);
  maxima[threadIdx.x] = high;
  __syncthreads();
  for (int n = 64; n; n /= 2) {
    if (threadIdx.x < n) maxima[threadIdx.x] = fmaxf(maxima[threadIdx.x], maxima[threadIdx.x + n]);
    __syncthreads();
  }
  float total = 0;
  for (int i = threadIdx.x; i < length; i += 128) {
    row[i] = expf(row[i] - maxima[0]);
    total += row[i];
  }
  total = block_sum(total);
  for (int i = threadIdx.x; i < length; i += 128) row[i] = row[i] / total;
}
__global__ void attention_values(const float* probs, const BF* cache, const BF* query_gate, BF* result, int length) {
  int head = blockIdx.x, chan = threadIdx.x;
  probs += head * length;
  float acc = 0;
  for (int i = 0; i < length; ++i) acc = fmaf(probs[i], fp(cache[i * 1024 + (head / 4) * 256 + chan]), acc);
  float gate = rounded(sigmoid(fp(query_gate[head * 512 + 256 + chan])));
  result[head * 256 + chan] = bf(rounded(acc) * gate);
}
__global__ void argmax(const BF* logits, int* winner, bool suppress_eos) {
  logits += size_t(blockIdx.x) * vocab;
  winner += blockIdx.x;
  __shared__ int ids[256];
  int best = threadIdx.x;
  for (int i = best + 256; i < vocab; i += 256)
    if ((!suppress_eos || (i != 248044 && i != 248046)) && fp(logits[i]) > fp(logits[best])) best = i;
  ids[threadIdx.x] = best;
  __syncthreads();
  for (int n = 128; n; n /= 2) {
    if (threadIdx.x < n) {
      int a = ids[threadIdx.x], b = ids[threadIdx.x + n];
      if (fp(logits[b]) > fp(logits[a]) || (fp(logits[a]) == fp(logits[b]) && b < a)) ids[threadIdx.x] = b;
    }
    __syncthreads();
  }
  if (!threadIdx.x) *winner = ids[0];
}
}  // namespace sense
