#pragma once

#include "head_selection.cuh"

namespace sense {
inline void check_head_selection(bool benchmark) {
  constexpr int rows = 4;
  Storage memory;
  auto* logits = memory.reserve<BF>(rows * vocab);
  auto* peaks = memory.reserve<HeadPeak>(rows * head_tiles);
  auto* winners = memory.reserve<int>(rows);
  std::vector<BF> host(rows * vocab);
  auto read = [&](int n) {
    std::array<int, rows> result{};
    check(cudaMemcpy(result.data(), winners, n * sizeof(int), cudaMemcpyDeviceToHost));
    return result;
  };

  for (int fixture = 0; fixture < 3; ++fixture) {
    for (int row = 0; row < rows; ++row) {
      BF* values = host.data() + row * vocab;
      for (int id = 0; id < vocab; ++id) {
        float value = fixture == 0 ? float((id * 719 + row * 107) % 2047 - 1023) / 64
                                   : fixture == 1 ? -INFINITY : 0.f;
        values[id] = __bfloat16_as_ushort(__float2bfloat16_rn(value));
      }
      values[eos_message] = values[eos_text] = 0x7f80;  // +inf
      if (fixture == 0)
        values[19 + row * head_tile] = values[vocab - 1] = 0x4180;  // 16, above the background
      if (fixture == 2) values[0] = 0x8000;  // -0 ties with every +0
    }
    check(cudaMemcpy(logits, host.data(), host.size() * sizeof(BF), cudaMemcpyHostToDevice));
    for (int n = 1; n <= rows; ++n) {
      for (bool mask : {false, true}) {
        argmax<<<n, 256>>>(logits, winners, mask);
        auto expected = read(n);
        select_head(logits, peaks, winners, n, mask);
        if (read(n) != expected) throw std::runtime_error("Segmented BF16 head winner differs");
      }
    }
  }
  std::cout << "Exact BF16 top-1 for R=1..4, cross-tile ties, signed zero, infinities and both EOS IDs.\n";
  if (!benchmark) return;

  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  for (int n = 1; n <= rows; ++n) {
    for (bool segmented : {false, true}) {
      auto launch = [&] {
        if (segmented) select_head(logits, peaks, winners, n, true);
        else argmax<<<n, 256>>>(logits, winners, true);
      };
      for (int i = 0; i < 20; ++i) launch();
      check(cudaEventRecord(start));
      constexpr int repeats = 300;
      for (int i = 0; i < repeats; ++i) launch();
      check(cudaEventRecord(stop));
      check(cudaEventSynchronize(stop));
      float ms;
      check(cudaEventElapsedTime(&ms, start, stop));
      std::cout << "rows=" << n << " segmented=" << segmented << " us=" << ms * 1000 / repeats << '\n';
    }
  }
  check(cudaEventDestroy(stop));
  check(cudaEventDestroy(start));
}
}  // namespace sense
