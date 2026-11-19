#pragma once
#include "operators.cuh"

namespace sense {
inline constexpr int gdn_recurrence_elements = 32 * 128 * 128;
inline constexpr int gdn_history_elements = 3 * 8192;
inline constexpr int gdn_visits = 42;

struct GdnReplayRecord {
  BF *raw, *values;
  float *keys, *decay, *beta;
};
struct GdnReplaySlot {
  float* tentative;
  GdnReplayRecord record;
};

// Keep the recurrence's FP32 update and warp-reduction order shared by the
// chronological verifier and accepted-prefix replay.
__device__ inline void update_gdn_cell(float (&cell)[4], const float (&k)[4], float decay, float beta, BF value) {
  float memory = 0;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    cell[j] *= decay;
    memory = fmaf(k[j], cell[j], memory);
  }
  memory = __shfl_sync(0xffffffff, warp_sum(memory), 0);
  float delta = (fp(value) - memory) * beta;
#pragma unroll
  for (int j = 0; j < 4; ++j) cell[j] = fmaf(k[j], delta, cell[j]);
}

// Store only the transitions needed to fold an accepted prefix. K is already
// normalized, V is post-convolution BF16, and the conv history needs raw QKV.
__global__ void record_gdn_replay(GdnReplayRecord record, const BF* raw, const BF* values,
                                  const float* qk, const float* decay, const float* beta) {
  const int row = blockIdx.y;
  const int lane = blockIdx.x * blockDim.x + threadIdx.x;
  record.raw[row * 8192 + lane] = raw[row * 8192 + lane];
  if (lane < hidden) record.values[row * hidden + lane] = values[row * 8192 + lane];
  if (lane < 2048) record.keys[row * 2048 + lane] = qk[row * 4096 + 2048 + lane];
  if (lane < 32) {
    record.decay[row * 32 + lane] = decay[row * 32 + lane];
    record.beta[row * 32 + lane] = beta[row * 32 + lane];
  }
}

__global__ void replay_gdn(GdnReplayRecord record, float* state, int rows) {
  const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, head = row / 128;
  float cell[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) cell[j] = state[row * 128 + lane + 32 * j];
  for (int t = 0; t < rows; ++t) {
    float k[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) k[j] = record.keys[t * 2048 + (head / 2) * 128 + lane + 32 * j];
    update_gdn_cell(cell, k, record.decay[t * 32 + head], record.beta[t * 32 + head], record.values[t * hidden + row]);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) state[row * 128 + lane + 32 * j] = cell[j];
}

// Write into independent FFN scratch. Every token can read the original three
// predecessors, including positions preceding the chunk.
__global__ void prefill_convolution(const BF* raw, const BF* history, const BF* coeff, BF* result) {
  int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  const BF* w = coeff + i * 4;
  BF x0 = t >= 3 ? raw[(t - 3) * 8192 + i] : history[3 * i + t];
  BF x1 = t >= 2 ? raw[(t - 2) * 8192 + i] : history[3 * i + t + 1];
  BF x2 = t >= 1 ? raw[(t - 1) * 8192 + i] : history[3 * i + t + 2];
  float v = fp(x0) * fp(w[0]) + fp(x1) * fp(w[1]) + fp(x2) * fp(w[2]) + fp(raw[t * 8192 + i]) * fp(w[3]);
  result[t * 8192 + i] = bf(v * sigmoid(v));
}
__global__ void commit_convolution(const BF* raw, BF* history, int rows) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  BF* h = history + 3 * i;
  BF previous[3];
  for (int j = 0; j < 3; ++j) {
    int t = rows + j - 3;
    previous[j] = t >= 0 ? raw[t * 8192 + i] : h[rows + j];
  }
  for (int j = 0; j < 3; ++j) h[j] = previous[j];
}

// Four warps process sixteen value channels of one recurrent head. Stage
// eight consecutive Q/K vectors together, then apply the reference FP32
// updates in time order with the same warp reduction for every channel.
__global__ void prefill_delta(const float* qk, const BF* values, const float* decay, const float* beta,
                              const float* state, float* final_state, BF* output, int rows) {
  constexpr int steps = 8, channels = 16;
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32, head = blockIdx.y,
      first = head * 128 + blockIdx.x * channels;
  __shared__ __align__(16) float q_tile[steps][128], k_tile[steps][128];
  __shared__ BF value_tile[steps][channels];
  __shared__ BF output_tile[steps][channels];
  __shared__ float decay_tile[steps], beta_tile[steps];
  float cell[4][4];
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int j = 0; j < 4; ++j) cell[r][j] = state[(first + warp * 4 + r) * 128 + lane + 32 * j];
  }
  for (int start = 0; start < rows; start += steps) {
    int count = min(rows - start, steps);
    for (int i = tid; i < count * 32; i += 128) {
      int t = i / 32, k = i % 32 * 4;
      const float* source = qk + (start + t) * 4096 + (head / 2) * 128 + k;
      *reinterpret_cast<float4*>(q_tile[t] + k) = *reinterpret_cast<const float4*>(source);
      *reinterpret_cast<float4*>(k_tile[t] + k) = *reinterpret_cast<const float4*>(source + 2048);
    }
    if (tid < count * channels)
      value_tile[tid / channels][tid % channels] = values[(start + tid / channels) * 8192 + first + tid % channels];
    if (tid < count) {
      decay_tile[tid] = decay[(start + tid) * 32 + head];
      beta_tile[tid] = beta[(start + tid) * 32 + head];
    }
    __syncthreads();
    for (int t = 0; t < count; ++t) {
      float q[4], k[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        q[j] = q_tile[t][lane + j * 32];
        k[j] = k_tile[t][lane + j * 32];
      }
#pragma unroll
      for (int r = 0; r < 4; ++r) {
        update_gdn_cell(cell[r], k, decay_tile[t], beta_tile[t], value_tile[t][warp * 4 + r]);
        float result = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) result = fmaf(q[j], cell[r][j], result);
        result = warp_sum(result);
        if (!lane) output_tile[t][warp * 4 + r] = bf(result * rsqrtf(128.f));
      }
    }
    __syncthreads();
    if (tid < count * channels)
      output[(start + tid / channels) * hidden + first + tid % channels] = output_tile[tid / channels][tid % channels];
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 4; ++r) {
#pragma unroll
    for (int j = 0; j < 4; ++j) final_state[(first + warp * 4 + r) * 128 + lane + 32 * j] = cell[r][j];
  }
}
}  // namespace sense
