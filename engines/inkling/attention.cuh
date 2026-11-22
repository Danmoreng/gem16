#include "device_math.cuh"

// One visit owns one circular array of complete K/V records.
struct KvRow {
  int8_t codes[2][1024];
  half scales[2][16];
};
static_assert(sizeof(KvRow) == 2112);

__global__ void write_kv(KvRow* row, const float* key, const float* value, const int* dynamic_pos = nullptr,
                         int slots = 0, size_t stride = 0) {
  row += blockIdx.z;
  key += blockIdx.z * stride;
  value += blockIdx.z * stride;
  if (dynamic_pos) row += *dynamic_pos % slots;
  int g = blockIdx.x, kind = blockIdx.y, lane = threadIdx.x;
  float x = (kind ? value : key)[g * 64 + lane];
  __shared__ float reduce[64];
  reduce[lane] = fabsf(x);
  for (int n = 32; n; n /= 2) {
    __syncthreads();
    if (lane < n) reduce[lane] = fmaxf(reduce[lane], reduce[lane + n]);
  }
  __syncthreads();
  half scale = __float2half_rn(reduce[0] == 0 ? 1.f : fmaxf(0x1p-24f, reduce[0] / 127.f));
  if (lane == 0) row->scales[kind][g] = scale;
  row->codes[kind][g * 64 + lane] = max(-127, min(127, __float2int_rn(x / __half2float(scale))));
}
__device__ float unpack(const KvRow& row, int kind, int i) {
  return bf(float(row.codes[kind][i]) * __half2float(row.scales[kind][i / 64]));
}
__global__ void attention_scores(const KvRow* cache, int slots, int pos, int count, const float* q, const float* r,
                                 const BFloat* profile, float* scores, const int* dynamic_pos = nullptr) {
  if (dynamic_pos) {
    pos = *dynamic_pos;
    count = min(pos + 1, slots);
  }
  int t = blockIdx.x * 8 + threadIdx.x / 32, h = blockIdx.y, lane = threadIdx.x % 32;
  for (; t < count; t += gridDim.x * 8) {
    int distance = count - 1 - t;
    const auto& row = cache[(pos - distance) % slots];
    float dot = 0;
    for (int i = lane; i < 128; i += 32) dot = fmaf(q[h * 128 + i], unpack(row, 0, (h / 3) * 128 + i), dot);
    float bias = lane < 16 && distance < 1024 ? r[h * 16 + lane] * float(profile[lane * 1024 + distance]) : 0;
    dot = warp_sum(dot);
    bias = warp_sum(bias);
    if (!lane) scores[h * count + t] = bf(bf(bf(dot) * 0.08838834764831845f) + bf(bias));
  }
}
template <class T>
__device__ void softmax_row(T* scores, const float* sinks, int count) {
  __shared__ float reduce[256];
  __shared__ float peak, denominator;
  T* s = scores + blockIdx.x * count;
  float top = sinks[blockIdx.x];
  for (int i = threadIdx.x; i < count; i += blockDim.x) top = fmaxf(top, float(s[i]));
  reduce[threadIdx.x] = top;
  for (int n = blockDim.x / 2; n; n /= 2) {
    __syncthreads();
    if (threadIdx.x < n) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + n]);
  }
  if (threadIdx.x == 0) peak = reduce[0];
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i <= count; i += blockDim.x)
    sum += expf((i == count ? sinks[blockIdx.x] : float(s[i])) - peak);
  sum = block_sum(sum, reduce);
  if (!threadIdx.x) denominator = sum;
  __syncthreads();
  for (int i = threadIdx.x; i < count; i += blockDim.x) s[i] = bf(expf(float(s[i]) - peak) / denominator);
}
__global__ void attention_softmax(float* scores, const float* sinks, int count, const int* dynamic_pos = nullptr,
                                  int slots = 0) {
  if (dynamic_pos) count = min(*dynamic_pos + 1, slots);
  softmax_row(scores, sinks, count);
}
struct GlobalSoftmaxWork {
  float peaks[24][8], sums[24][256];
  float2 norms[24];
};
__global__ void global_softmax_peaks(const float* scores, const float* sinks, int count, const int* dynamic_pos,
                                     GlobalSoftmaxWork* work) {
  if (dynamic_pos) count = *dynamic_pos + 1;
  const int head = blockIdx.x, group = blockIdx.y, lane = threadIdx.x;
  const auto* row = scores + head * count;
  float peak = sinks[head];
  for (int t = group * 32 + lane; t < count; t += 256) peak = fmaxf(peak, row[t]);
  for (int n = 16; n; n /= 2) peak = fmaxf(peak, __shfl_down_sync(0xffffffff, peak, n));
  if (!lane) work->peaks[head][group] = peak;
}
__global__ void global_softmax_sums(const float* scores, const float* sinks, int count, const int* dynamic_pos,
                                    GlobalSoftmaxWork* work) {
  if (dynamic_pos) count = *dynamic_pos + 1;
  const int head = blockIdx.x, thread = blockIdx.y * 32 + threadIdx.x;
  const auto* row = scores + head * count;
  float peak = work->peaks[head][0];
  for (int i = 1; i < 8; ++i) peak = fmaxf(peak, work->peaks[head][i]);
  // Keep every original lane's serial FP32 summation and sink index.
  float sum = 0;
  for (int t = thread; t <= count; t += 256) sum += expf((t == count ? sinks[head] : row[t]) - peak);
  work->sums[head][thread] = sum;
  if (!thread) work->norms[head].x = peak;
}
__global__ void global_softmax_merge(GlobalSoftmaxWork* work) {
  __shared__ float reduce[256];
  float sum = block_sum(work->sums[blockIdx.x][threadIdx.x], reduce);
  if (!threadIdx.x) work->norms[blockIdx.x].y = sum;
}
__global__ void global_softmax_apply(float* scores, int count, const int* dynamic_pos, const GlobalSoftmaxWork* work) {
  if (dynamic_pos) count = *dynamic_pos + 1;
  float* row = scores + blockIdx.x * count;
  const float2 norm = work->norms[blockIdx.x];
  for (int t = blockIdx.y * blockDim.x + threadIdx.x; t < count; t += gridDim.y * blockDim.x)
    row[t] = bf(expf(row[t] - norm.x) / norm.y);
}
__global__ void attention_values(const KvRow* cache, int slots, int pos, int count, const float* scores,
                                 const float* gate, float* out, const int* dynamic_pos = nullptr) {
  if (dynamic_pos) {
    pos = *dynamic_pos;
    count = min(pos + 1, slots);
  }
  int h = blockIdx.x, i = threadIdx.x;
  float sum = 0;
  for (int t = 0; t < count; ++t) {
    const auto& row = cache[(pos - count + 1 + t) % slots];
    sum = fmaf(scores[h * count + t], unpack(row, 1, (h / 3) * 128 + i), sum);
  }
  out[h * 128 + i] = bf(bf(sum) / (1.f + expf(-gate[h * 128 + i])));
}

// One warp reads each INT8 key for its three query heads. Preserve the
// scalar path's dot-product order, relative-table cutoff and BF16 boundaries.
template <bool skip_empty_bias>
__global__ void global_scores(const KvRow* __restrict__ cache, int count, const float* __restrict__ q,
                              const float* __restrict__ r, const BFloat* __restrict__ profile,
                              float* __restrict__ scores, const int* dynamic_pos = nullptr) {
  if (dynamic_pos) count = *dynamic_pos + 1;
  int t = blockIdx.x * 8 + threadIdx.x / 32, kv = blockIdx.y, lane = threadIdx.x % 32;
  for (; t < count; t += gridDim.x * 8) {
    float dot[3]{};
    for (int i = lane; i < 128; i += 32) {
      float k = unpack(cache[t], 0, kv * 128 + i);
#pragma unroll
      for (int j = 0; j < 3; ++j) dot[j] = fmaf(q[(kv * 3 + j) * 128 + i], k, dot[j]);
    }
    int distance = count - 1 - t;
    const bool has_bias = distance < 1024;
    float coefficient = has_bias && lane < 16 ? float(profile[lane * 1024 + distance]) : 0;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      int h = kv * 3 + j;
      float bias = 0;
      // Outside the relative table every lane contributed zero.
      if (!skip_empty_bias || has_bias) bias = warp_sum(lane < 16 ? r[h * 16 + lane] * coefficient : 0);
      float score = warp_sum(dot[j]);
      if (!lane) scores[h * count + t] = bf(bf(bf(score) * 0.08838834764831845f) + bf(bias));
    }
  }
}

// Probabilities have already been normalized with the sink and rounded.
// Each CTA accumulates one contiguous span for three heads sharing V.
constexpr int value_tile = 128;
__global__ void global_values(const KvRow* cache, int count, const float* scores, float* partials,
                              const int* dynamic_pos = nullptr) {
  if (dynamic_pos) count = *dynamic_pos + 1;
  for (int tile = blockIdx.x; tile * value_tile < count; tile += gridDim.x) {
    int kv = blockIdx.y, i = threadIdx.x;
    int end = min(count, int(tile + 1) * value_tile);
    float acc[3]{};
    for (int t = tile * value_tile; t < end; ++t) {
      float v = unpack(cache[t], 1, kv * 128 + i);
#pragma unroll
      for (int j = 0; j < 3; ++j) acc[j] = fmaf(scores[(kv * 3 + j) * count + t], v, acc[j]);
    }
#pragma unroll
    for (int j = 0; j < 3; ++j) partials[(tile * 24 + kv * 3 + j) * 128 + i] = acc[j];
  }
}

__global__ void merge_values(const float* partials, int tiles, const float* gate, float* out,
                             const int* dynamic_pos = nullptr) {
  if (dynamic_pos) tiles = (*dynamic_pos + value_tile) / value_tile;
  int i = blockIdx.x * 128 + threadIdx.x;
  float sum = 0;
  for (int t = 0; t < tiles; ++t) sum += partials[t * 3072 + i];
  out[i] = bf(bf(sum) / (1.f + expf(-gate[i])));
}

void split_attention(const KvRow* rows, int count, const float* q, const float* relative, const BFloat* table,
                     float* scores, const float* sinks, const float* gate, float* partials, float* output,
                     cudaStream_t stream = 0, const int* dynamic_pos = nullptr, bool segmented = false) {
  // Decode graph launches are fixed across all lengths in their interval.
  const int grid_count = dynamic_pos ? std::min(count, 8192) : count;
  const int tiles = (grid_count + value_tile - 1) / value_tile;
  const dim3 score_grid((grid_count + 7) / 8, 8);
  if (segmented) {
    global_scores<true><<<score_grid, 256, 0, stream>>>(rows, count, q, relative, table, scores, dynamic_pos);
    static_assert(sizeof(GlobalSoftmaxWork) <= (2048 / value_tile) * 3072 * sizeof(float));
    auto* work = reinterpret_cast<GlobalSoftmaxWork*>(partials);
    global_softmax_peaks<<<dim3(24, 8), 32, 0, stream>>>(scores, sinks, count, dynamic_pos, work);
    global_softmax_sums<<<dim3(24, 8), 32, 0, stream>>>(scores, sinks, count, dynamic_pos, work);
    global_softmax_merge<<<24, 256, 0, stream>>>(work);
    global_softmax_apply<<<dim3(24, 64), 256, 0, stream>>>(scores, count, dynamic_pos, work);
  } else {
    global_scores<false><<<score_grid, 256, 0, stream>>>(rows, count, q, relative, table, scores, dynamic_pos);
    attention_softmax<<<24, 256, 0, stream>>>(scores, sinks, count, dynamic_pos, 0x7fffffff);
  }
  const int value_blocks = dynamic_pos && segmented ? 4 * tiles : tiles;
  global_values<<<dim3(value_blocks, 8), 128, 0, stream>>>(rows, count, scores, partials, dynamic_pos);
  merge_values<<<24, 128, 0, stream>>>(partials, tiles, gate, output, dynamic_pos);
}
