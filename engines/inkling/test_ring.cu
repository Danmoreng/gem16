#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "native_checkpoint.h"

namespace {
using namespace inkling;
#include "attention.cuh"

constexpr int capacity = 1031;
__host__ __device__ int value(int pos, int i) {
  if (pos < 7 || i % 64 == 63) return 127;
  return (pos * 3 + i) % 9 - 4;
}
__host__ __device__ int key(int pos, int i) {
  if (i % 64 == 63) return 127;
  return (pos + i) % 17 - 8;
}
__global__ void input(int pos, float* k, float* v) {
  int i = blockIdx.x * 128 + threadIdx.x;
  k[i] = key(pos, i);
  v[i] = value(pos, i);
}
__global__ void setup(float* q, float* r, BFloat* profile, float* sink, float* gate) {
  int i = blockIdx.x * 128 + threadIdx.x;
  if (i < 3072) {
    q[i] = i % 128 == 0 ? 1.f : 0.f;
    gate[i] = 0;
  }
  if (i < 384) r[i] = i % 16 == 0 ? 1.f : 0.f;
  if (i < 16 * 1024) profile[i] = __float2bfloat16_rn(i < 1024 ? ((i % 5) - 2) * .25f : 0);
  if (i < 24) sink[i] = .75f;
}
float rounded(float x) { return float(__float2bfloat16_rn(x)); }
void check(const KvRow* rows, int slots, int pos, const float* q, const float* r, BFloat* profile, const float* sink,
           const float* gate, float* scores, float* y) {
  int count = std::min(pos + 1, slots);
  attention_scores<<<dim3((count + 7) / 8, 24), 256>>>(rows, slots, pos, count, q, r, profile, scores);
  const int softmax_threads = count < 1024 ? 32 : 256;
  attention_softmax<<<24, softmax_threads>>>(scores, sink, count);
  attention_values<<<24, 128>>>(rows, slots, pos, count, scores, gate, y);
  std::vector<float> result(3072), prob(count);
  check_cuda(cudaMemcpy(result.data(), y, 3072 * 4, cudaMemcpyDeviceToHost));
  for (int h = 0; h < 24; ++h) {
    double denominator = std::exp(.75);
    int start = pos - count + 1;
    for (int j = 0; j < count; ++j) {
      int distance = pos - start - j;
      float bias = distance < 1024 ? ((distance % 5) - 2) * .25f : 0;
      float logit = rounded(rounded(key(start + j, h / 3 * 128) * .08838834764831845f) + bias);
      prob[j] = std::exp(logit);
      denominator += prob[j];
    }
    for (float& p : prob) p = rounded(p / denominator);
    for (int i = 0; i < 128; ++i) {
      double expected = 0;
      for (int j = 0; j < count; ++j) expected += double(prob[j]) * value(start + j, h / 3 * 128 + i);
      if (result[h * 128 + i] != rounded(rounded(expected) * .5f))
        throw std::runtime_error("attention disagrees with chronological CPU history");
    }
  }
}
}  // namespace
int main() try {
  DeviceBuffer history, work;
  history.allocate(sizeof(KvRow) * (1024 + capacity));
  work.allocate((24 * capacity + 20 * 1024) * sizeof(float));
  auto local = reinterpret_cast<KvRow*>(history.data);
  auto global = local + 1024;
  auto scores = reinterpret_cast<float*>(work.data);
  auto q = scores + 24 * capacity, r = q + 3072, sink = r + 384, gate = sink + 24;
  auto k = gate + 3072, v = k + 1024, y = v + 1024;
  auto profile = reinterpret_cast<BFloat*>(y + 3072);
  setup<<<128, 128>>>(q, r, profile, sink, gate);
  for (int pos = 0; pos < capacity; ++pos) {
    input<<<8, 128>>>(pos, k, v);
    write_kv<<<dim3(16, 2), 64>>>(local + pos % 1024, k, v);
    write_kv<<<dim3(16, 2), 64>>>(global + pos, k, v);
    if (pos == 0 || pos == 1023 || pos == 1024 || pos == 1030) {
      check(local, 1024, pos, q, r, profile, sink, gate, scores, y);
      check(global, capacity, pos, q, r, profile, sink, gate, scores, y);
    }
  }
  std::cout << "INT8 local/global outputs match independent chronological history at 0, 1023, 1024, 1030\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
