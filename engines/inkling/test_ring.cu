#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "native_checkpoint.h"

namespace {
using namespace inkling;
#include "attention.cuh"
struct Frame {
  float q[3072], relative[384], sinks[24], gate[3072], attended[3072];
  float2 attention_norm[24];
};
#include "prefill_attention.cuh"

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
void compare_output(const std::vector<float>& result, int slots, int pos) {
  int count = std::min(pos + 1, slots);
  std::vector<float> prob(count);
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
void check(const KvRow* rows, int slots, int pos, const float* q, const float* r, BFloat* profile, const float* sink,
           const float* gate, float* scores, float* y) {
  int count = std::min(pos + 1, slots);
  attention_scores<<<dim3((count + 7) / 8, 24), 256>>>(rows, slots, pos, count, q, r, profile, scores);
  const int softmax_threads = count < 1024 ? 32 : 256;
  attention_softmax<<<24, softmax_threads>>>(scores, sink, count);
  attention_values<<<24, 128>>>(rows, slots, pos, count, scores, gate, y);
  std::vector<float> result(3072);
  check_cuda(cudaMemcpy(result.data(), y, 3072 * 4, cudaMemcpyDeviceToHost));
  compare_output(result, slots, pos);
}
// Stage a chunk across both the local wrap and the global relative-bias cutoff.
void check_prefill_bands() {
  constexpr int rows = 23, base = 1021, global = base + rows, band = 17;
  DeviceBuffer state, queries, scratch;
  state.allocate((global + rows) * sizeof(KvRow));
  queries.allocate(rows * sizeof(Frame));
  auto cache = reinterpret_cast<KvRow*>(state.data), fresh = cache + global;
  auto frames = reinterpret_cast<Frame*>(queries.data);
  DeviceBuffer packed_query;
  packed_query.allocate(((band + 15) / 16) * 16 * 24 * 128 * sizeof(BFloat));
  auto packed = reinterpret_cast<uint4*>(packed_query.data);
  const int max_pitch = global * 24, max_tiles = (global + 31 + prefill_value_span - 1) / prefill_value_span;
  scratch.allocate((band * max_pitch + band * max_tiles * 3072 + 2048) * sizeof(float) + 16 * 1024 * sizeof(BFloat));
  auto scores = reinterpret_cast<float*>(scratch.data), partials = scores + band * max_pitch;
  auto k = partials + band * max_tiles * 3072, v = k + 1024;
  auto profile = reinterpret_cast<BFloat*>(v + 1024);
  for (int t = 0; t < global; ++t) {
    input<<<8, 128>>>(t, k, v);
    write_kv<<<dim3(16, 2), 64>>>(t < base ? cache + t : fresh + t - base, k, v);
  }
  for (int r = 0; r < rows; ++r)
    setup<<<128, 128>>>(frames[r].q, frames[r].relative, profile, frames[r].sinks, frames[r].gate);
  std::vector<float> result(3072);
  for (int slots : {1024, global}) {
    int queries = slots == 1024 ? 16 : 32;
    int tiles = (slots + queries - 1 + prefill_value_span - 1) / prefill_value_span;
    for (int first = 0; first < rows;) {
      int take = std::min(band, rows - first), count = std::min(slots, base + first + 1);
      if (count < 1024) take = std::min(take, 1024 - count);
      int heads = slots == 1024 ? 3 : 12;
      if (queries == 32 || take >= 16)
        pack_prompt_queries<<<dim3((take + 15) / 16, 24), 256>>>(frames + first, take, packed);
      for (int h = 0; h < 24; h += heads) {
        if (queries == 16 && take >= 16)
          launch_prompt_band<16, 3>(cache, fresh, slots, base, first, take, slots * heads, tiles, frames, profile, scores,
                                    partials, nullptr, heads, h, packed);
        else if (queries == 16)
          launch_prompt_band<16>(cache, fresh, slots, base, first, take, slots * heads, tiles, frames, profile, scores,
                                 partials, nullptr, heads, h, packed);
        else
          launch_prompt_band<32>(cache, fresh, slots, base, first, take, slots * heads, tiles, frames, profile, scores,
                                 partials, nullptr, heads, h, packed);
      }
      first += take;
    }
    for (int r = 0; r < rows; ++r) {
      check_cuda(cudaMemcpy(result.data(), frames[r].attended, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
      compare_output(result, slots, base + r);
    }
  }
  std::cout << "tensor prefill matches chronological CPU at every row across the local wrap and relative cutoff\n";
}
// Populate a legal INT8 cache with distinct per-head groups. Long tests
// examine the global path, where physical and chronological slots coincide.
__global__ void populate(KvRow* rows) {
  int pos = blockIdx.x;
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) {
    rows[pos].codes[0][i] = key(pos, i);
    rows[pos].codes[1][i] = value(pos, i);
  }
  if (threadIdx.x < 16) {
    rows[pos].scales[0][threadIdx.x] = __float2half(1.f);
    rows[pos].scales[1][threadIdx.x] = __float2half(threadIdx.x % 2 ? .5f : 1.f);
  }
}
void check_long() {
  constexpr int cap = 65536;
  DeviceBuffer cache, scratch;
  cache.allocate(sizeof(KvRow) * cap);
  scratch.allocate((24 * cap + (cap / value_tile) * 3072 + 32768) * sizeof(float));
  auto rows = reinterpret_cast<KvRow*>(cache.data);
  auto scores = reinterpret_cast<float*>(scratch.data);
  auto partials = scores + 24 * cap, q = partials + (cap / value_tile) * 3072, rel = q + 3072, gate = rel + 384,
       sink = gate + 3072;
  auto out = sink + 24;
  auto profile = reinterpret_cast<BFloat*>(out + 3072);
  auto dynamic_pos = reinterpret_cast<int*>(profile + 16 * 1024);
  setup<<<128, 128>>>(q, rel, profile, sink, gate);
  populate<<<cap, 128>>>(rows);
  std::vector<float> result(3072);
  cudaEvent_t start, end;
  check_cuda(cudaEventCreate(&start));
  check_cuda(cudaEventCreate(&end));
  for (int count : {2048, 8192, 32769, 65536}) {
    const int position = count - 1;
    check_cuda(cudaMemcpy(dynamic_pos, &position, sizeof(position), cudaMemcpyHostToDevice));
    std::vector<float> original_split(3072);
    for (int split : {0, 1, 2, 3}) {
      check_cuda(cudaEventRecord(start));
      for (int repeat = 0; repeat < 3; ++repeat) {
        if (split)
          split_attention(rows, count, q, rel, profile, scores, sink, gate, partials, out, nullptr,
                          split == 3 ? dynamic_pos : nullptr, split >= 2);
        else {
          attention_scores<<<dim3((count + 7) / 8, 24), 256>>>(rows, cap, count - 1, count, q, rel, profile, scores);
          attention_softmax<<<24, 256>>>(scores, sink, count);
          attention_values<<<24, 128>>>(rows, cap, count - 1, count, scores, gate, out);
        }
      }
      check_cuda(cudaEventRecord(end));
      check_cuda(cudaEventSynchronize(end));
      float ms;
      check_cuda(cudaEventElapsedTime(&ms, start, end));
      std::cout << "global_context=" << count << " split=" << split << " operator_ms=" << ms / 3 << '\n';
      check_cuda(cudaMemcpy(result.data(), out, result.size() * sizeof(float), cudaMemcpyDeviceToHost));
      if (split == 1) original_split = result;
      if (split >= 2 && std::memcmp(result.data(), original_split.data(), result.size() * sizeof(float)) != 0)
        throw std::runtime_error("segmented softmax altered the global output");
      for (int head = 0; head < 24; ++head) {
        std::vector<float> probabilities(count);
        double denom = std::exp(.75);
        for (int t = 0; t < count; ++t) {
          int distance = count - 1 - t;
          float bias = distance < 1024 ? ((distance % 5) - 2) * .25f : 0;
          float dot = key(t, (head / 3) * 128) * .08838834764831845f;
          probabilities[t] = std::exp(rounded(rounded(dot) + bias));
          denom += probabilities[t];
        }
        for (float& v : probabilities) v = rounded(v / denom);
        for (int dim : {0, 14, 62, 63, 64, 91, 127}) {
          int ch = (head / 3) * 128 + dim;
          double expected = 0;
          for (int t = 0; t < count; ++t) expected += probabilities[t] * value(t, ch) * (dim >= 64 ? .5 : 1.);
          float gold = rounded(rounded(expected) * .5f);
          float got = result[head * 128 + dim];
          if (!(std::abs(gold - got) <= std::max(1.e-6f, .008f * std::abs(gold))))
            throw std::runtime_error("long global attention differs from the CPU oracle");
        }
      }
    }
  }
  check_cuda(cudaEventDestroy(start));
  check_cuda(cudaEventDestroy(end));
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
    if (pos == 0 || pos == 1023 || pos == 1024 || pos == 1025 || pos == 1030) {
      check(local, 1024, pos, q, r, profile, sink, gate, scores, y);
      check(global, capacity, pos, q, r, profile, sink, gate, scores, y);
    }
  }
  check_prefill_bands();
  check_long();
  std::cout << "INT8 local/global outputs match independent chronological history at 0, 1023, 1024, 1025, 1030\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
