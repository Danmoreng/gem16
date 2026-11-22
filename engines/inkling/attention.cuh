#include "device_math.cuh"

// One visit owns one circular array of complete K/V records.
struct KvRow {
  int8_t codes[2][1024];
  half scales[2][16];
};
static_assert(sizeof(KvRow) == 2112);

__global__ void write_kv(KvRow* row, const float* key, const float* value) {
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
                                 const BFloat* profile, float* scores) {
  int t = blockIdx.x * 8 + threadIdx.x / 32, h = blockIdx.y, lane = threadIdx.x % 32;
  if (t >= count) return;
  int distance = count - 1 - t;
  const auto& row = cache[(pos - distance) % slots];
  float dot = 0;
  for (int i = lane; i < 128; i += 32) dot = fmaf(q[h * 128 + i], unpack(row, 0, (h / 3) * 128 + i), dot);
  float bias = lane < 16 && distance < 1024 ? r[h * 16 + lane] * float(profile[lane * 1024 + distance]) : 0;
  dot = warp_sum(dot);
  bias = warp_sum(bias);
  if (!lane) scores[h * count + t] = bf(bf(bf(dot) * 0.08838834764831845f) + bf(bias));
}
__global__ void attention_softmax(float* scores, const float* sinks, int count) {
  __shared__ float reduce[256];
  __shared__ float peak, denominator;
  float* s = scores + blockIdx.x * count;
  float top = sinks[blockIdx.x];
  for (int i = threadIdx.x; i < count; i += blockDim.x) top = fmaxf(top, s[i]);
  reduce[threadIdx.x] = top;
  for (int n = blockDim.x / 2; n; n /= 2) {
    __syncthreads();
    if (threadIdx.x < n) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + n]);
  }
  if (threadIdx.x == 0) peak = reduce[0];
  __syncthreads();
  float sum = 0;
  for (int i = threadIdx.x; i <= count; i += blockDim.x) sum += expf((i == count ? sinks[blockIdx.x] : s[i]) - peak);
  sum = block_sum(sum, reduce);
  if (!threadIdx.x) denominator = sum;
  __syncthreads();
  for (int i = threadIdx.x; i < count; i += blockDim.x) s[i] = bf(expf(s[i] - peak) / denominator);
}
__global__ void attention_values(const KvRow* cache, int slots, int pos, int count, const float* scores,
                                 const float* gate, float* out) {
  int h = blockIdx.x, i = threadIdx.x;
  float sum = 0;
  for (int t = 0; t < count; ++t) {
    const auto& row = cache[(pos - count + 1 + t) % slots];
    sum = fmaf(scores[h * count + t], unpack(row, 1, (h / 3) * 128 + i), sum);
  }
  out[h * 128 + i] = bf(bf(sum) / (1.f + expf(-gate[h * 128 + i])));
}
