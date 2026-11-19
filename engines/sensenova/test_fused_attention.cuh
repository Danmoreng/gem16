#pragma once
#include <algorithm>
#include <cmath>
#include <iostream>

#include "fused_attention.h"
#include "operators.cuh"

namespace sense {
namespace {
__global__ void fill_attention_input(BF* data, int n, unsigned seed) {
  unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned x = i + seed;
  x = (x ^ (x >> 16)) * 0x7feb352du;
  x = (x ^ (x >> 15)) * 0x846ca68bu;
  data[i] = bf((int((x ^ (x >> 16)) & 65535) - 32768) / 16384.f);
}
float as_float(BF x) { return __bfloat162float(__ushort_as_bfloat16(x)); }
}  // namespace

void check_fused_attention() {
  constexpr int max_rows = 129;
  Storage memory;
  auto key = memory.reserve<BF>(max_context * 1024), value = memory.reserve<BF>(max_context * 1024);
  auto query = memory.reserve<BF>(max_rows * hidden), gates = memory.reserve<BF>(max_rows * 8192);
  auto actual = memory.reserve<BF>(max_rows * hidden), reference = memory.reserve<BF>(max_rows * hidden);
  auto scores_buf = memory.reserve<float>(16 * max_context), acc = memory.reserve<float>(max_rows * hidden);
  prepare_fused_attention();
  auto fill = [](BF* data, int n, unsigned seed) { fill_attention_input<<<(n + 255) / 256, 256>>>(data, n, seed); };
  fill(key, max_context * 1024, 31);
  fill(value, max_context * 1024, 97811);
  fill(query, max_rows * hidden, 48031);
  fill(gates, max_rows * 8192, 661);
  for (auto [prefix, rows] : {std::pair{0, 2}, {0, 64}, {7, 65}, {193, 129}, {max_context - 65, 65}}) {
    launch_fused_attention(query, key, value, gates, actual, acc, prefix, rows);
    for (int row = 0; row < rows; ++row) {
      int n = prefix + row + 1;
      scores<<<dim3(n, 16), 128>>>(query + row * hidden, key, scores_buf, n);
      softmax<<<16, 128>>>(scores_buf, n);
      attention_values<<<16, 256>>>(scores_buf, value, gates + row * 8192, reference + row * hidden, n);
    }
    std::vector<BF> a(rows * hidden), b(rows * hidden);
    check(cudaMemcpy(a.data(), actual, a.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), reference, b.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int h = 0; h < rows * 16; ++h) {
      double err = 0, sq = 0;
      for (int d = 0; d < 256; ++d) {
        float got = as_float(a[h * 256 + d]), ref = as_float(b[h * 256 + d]);
        if (!std::isfinite(got)) throw std::runtime_error("nonfinite fused attention");
        err += (got - ref) * (got - ref);
        sq += ref * ref;
      }
      worst = std::max(worst, std::sqrt(err / sq));
    }
    std::cout << "prefix=" << prefix << " rows=" << rows << " max_row_head_relative_l2=" << worst << '\n';
    if (worst >= 0.01) throw std::runtime_error("fused attention differs from scalar oracle");
    // The last input may influence only the last output. Perturb its V row and
    // compare the complete earlier output bitwise, including the partial query tile.
    fill(value + (prefix + rows - 1) * 1024, 1024, 777);
    launch_fused_attention(query, key, value, gates, actual, acc, prefix, rows);
    check(cudaMemcpy(b.data(), actual, b.size() * sizeof(BF), cudaMemcpyDeviceToHost));
    if (!std::equal(a.begin(), a.end() - hidden, b.begin()) || std::equal(a.end() - hidden, a.end(), b.end() - hidden))
      throw std::runtime_error("causal value boundary failed");
  }
}
}  // namespace sense
