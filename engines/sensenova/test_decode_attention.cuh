#pragma once

#include "decode_attention.cuh"
#include "test_fused_attention.cuh"

namespace sense {
inline void check_verify_attention(bool benchmark) {
  constexpr int max_rows = 4;
  Storage memory;
  auto* keys = memory.reserve<BF>(max_context * 1024);
  auto* values = memory.reserve<BF>(max_context * 1024);
  auto* query = memory.reserve<BF>(max_rows * hidden);
  auto* gates = memory.reserve<BF>(max_rows * 2 * hidden);
  auto* output = memory.reserve<BF>(max_rows * hidden);
  auto* partial = memory.reserve<DecodeAttentionPartial>(max_rows * 16 * decode_splits(max_context, decode_tile));
  auto* backup = memory.reserve<BF>(2048);
  auto fill = [](BF* data, int n, unsigned seed) { fill_attention_input<<<(n + 255) / 256, 256>>>(data, n, seed); };
  fill(keys, max_context * 1024, 8301);
  fill(values, max_context * 1024, 16821);
  fill(query, max_rows * hidden, 50347);
  fill(gates, max_rows * 2 * hidden, 623);
  auto launch = [&](int group, int length, int rows) {
    switch (group) {
      case 0:
        for (int r = 0; r < rows; ++r)
          launch_split_decode_attention(query + r * hidden, keys, values, gates + r * 2 * hidden,
                                        output + r * hidden, partial, length + r);
        break;
      case 1: launch_verify_decode_attention<1>(query, keys, values, gates, output, partial, length, rows); break;
      case 2: launch_verify_decode_attention<2>(query, keys, values, gates, output, partial, length, rows); break;
      case 4: launch_verify_decode_attention<4>(query, keys, values, gates, output, partial, length, rows); break;
    }
  };
  std::array<BF, max_rows * hidden> expected{}, got{};
  auto read = [&](auto& result, int rows) {
    check(cudaMemcpy(result.data(), output, rows * hidden * sizeof(BF), cudaMemcpyDeviceToHost));
  };
  for (int rows : {2, 3, 4}) {
    for (int length : {1, 127, 128, 129, 1024, 8192, 16384, max_context - rows + 1}) {
      launch(0, length, rows);
      read(expected, rows);
      for (int group : {1, 2, 4}) {
        launch(group, length, rows);
        read(got, rows);
        if (!std::equal(got.begin(), got.begin() + rows * hidden, expected.begin()))
          throw std::runtime_error("Batched verify attention differs from single rows");
      }
      constexpr size_t bytes = 1024 * sizeof(BF);
      auto* future_k = keys + length * 1024;
      auto* future_v = values + length * 1024;
      check(cudaMemcpyAsync(backup, future_k, bytes, cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(backup + 1024, future_v, bytes, cudaMemcpyDeviceToDevice));
      check(cudaMemsetAsync(future_k, 0xff, bytes));
      check(cudaMemsetAsync(future_v, 0xff, bytes));
      for (int group : {1, 2, 4}) {
        launch(group, length, rows);
        read(got, 1);
        if (!std::equal(got.begin(), got.begin() + hidden, expected.begin()))
          throw std::runtime_error("Batched verify attention consumed a masked future row");
      }
      check(cudaMemcpyAsync(future_k, backup, bytes, cudaMemcpyDeviceToDevice));
      check(cudaMemcpyAsync(future_v, backup + 1024, bytes, cudaMemcpyDeviceToDevice));
    }
  }
  std::cout << "Exact verify attention for R=2..4, grouped launches, shared KV and masked tile boundaries.\n";
  if (!benchmark) return;

  cudaEvent_t start{}, stop{};
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  for (int length : {128, 1024, 8192, 16384}) {
    for (int rows : {2, 3, 4}) {
      for (int group : {0, 1, 2, 4}) {
        for (int i = 0; i < 10; ++i) launch(group, length, rows);
        check(cudaEventRecord(start));
        constexpr int repeats = 80;
        for (int i = 0; i < repeats; ++i) launch(group, length, rows);
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        std::cout << "length=" << length << " rows=" << rows << " group=" << group
                  << " us=" << ms * 1000 / repeats << '\n';
      }
    }
  }
  check(cudaEventDestroy(stop));
  check(cudaEventDestroy(start));
}

void check_decode_attention(bool benchmark) {
  Storage memory;
  auto* keys = memory.reserve<BF>(max_context * 1024);
  auto* values = memory.reserve<BF>(max_context * 1024);
  auto* query = memory.reserve<BF>(hidden);
  auto* gates = memory.reserve<BF>(8192);
  auto* actual = memory.reserve<BF>(hidden);
  auto* expected = memory.reserve<BF>(hidden);
  auto* saved_tail = memory.reserve<BF>(2048);
  auto* score = memory.reserve<float>(16 * max_context);
  auto* partial = memory.reserve<DecodeAttentionPartial>(16 * decode_splits(max_context, 64));
  auto fill = [](BF* data, int n, unsigned seed) { fill_attention_input<<<(n + 255) / 256, 256>>>(data, n, seed); };
  fill(keys, max_context * 1024, 31);
  fill(values, max_context * 1024, 97811);
  fill(gates, 8192, 661);
  auto reference = [&](int length) {
    scores<<<dim3(length, 16), 128>>>(query, keys, score, length);
    softmax<<<16, 128>>>(score, length);
    attention_values<<<16, 256>>>(score, values, gates, expected, length);
  };
  auto candidate = [&](int tile, int length) {
    if (tile == 64) launch_split_decode_attention<64>(query, keys, values, gates, actual, partial, length);
    if (tile == 128) launch_split_decode_attention<128>(query, keys, values, gates, actual, partial, length);
    if (tile == 256) launch_split_decode_attention<256>(query, keys, values, gates, actual, partial, length);
  };
  if (benchmark) {
    fill(query, hidden, 48031);
    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    for (int length : {128, 1024, 8192, 16384, max_context}) {
      for (int tile : {0, 64, 128, 256}) {
        auto launch = [&] { if (tile == 0) reference(length); else candidate(tile, length); };
        constexpr int repeats = 100;
        for (int i = 0; i < 10; ++i) launch();
        check(cudaEventRecord(start));
        for (int i = 0; i < repeats; ++i) launch();
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float ms;
        check(cudaEventElapsedTime(&ms, start, stop));
        std::cout << "length=" << length << " tile=" << tile << " us=" << ms * 1000 / repeats << '\n';
      }
    }
    check(cudaEventDestroy(stop));
    check(cudaEventDestroy(start));
    return;
  }

  std::array<BF, hidden> got{}, ref{}, masked{};
  auto read = [&](auto& dst, BF* src) { check(cudaMemcpy(dst.data(), src, sizeof(dst), cudaMemcpyDeviceToHost)); };
  for (int fixture = 0; fixture < 3; ++fixture) {
    if (fixture == 0) fill(query, hidden, 48031);
    if (fixture == 1) check(cudaMemset(query, 0, hidden * sizeof(BF)));
    if (fixture == 2) {
      // Different Q heads and large positive/negative logits across tiles.
      for (int i = 0; i < hidden; ++i)
        ref[i] = __bfloat16_as_ushort(__float2bfloat16_rn(float((i * 103 + i / 256) % 67 - 33)));
      check(cudaMemcpy(query, ref.data(), sizeof(ref), cudaMemcpyHostToDevice));
    }
    for (int tile : {64, 128, 256}) {
      double worst = 0;
      float max_abs = 0;
      for (int length : {1, tile - 1, tile, tile + 1, 1024, 8192, 16384, max_context}) {
        reference(length);
        candidate(tile, length);
        read(ref, expected);
        read(got, actual);
        for (int h = 0; h < 16; ++h) {
          double error = 0, energy = 0;
          for (int d = 0; d < 256; ++d) {
            int i = h * 256 + d;
            float a = as_float(got[i]), b = as_float(ref[i]);
            if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite decode attention");
            error += (a - b) * (a - b);
            energy += b * b;
            max_abs = std::max(max_abs, std::abs(a - b));
          }
          worst = std::max(worst, std::sqrt(error / energy));
        }
        if (length == 1 && got != ref) throw std::runtime_error("single-row decode attention differs");
        if (length < max_context) {
          constexpr size_t bytes = 1024 * sizeof(BF);
          auto* future_k = keys + length * 1024;
          auto* future_v = values + length * 1024;
          check(cudaMemcpyAsync(saved_tail, future_k, bytes, cudaMemcpyDeviceToDevice));
          check(cudaMemcpyAsync(saved_tail + 1024, future_v, bytes, cudaMemcpyDeviceToDevice));
          check(cudaMemsetAsync(future_k, 0xff, bytes));
          check(cudaMemsetAsync(future_v, 0xff, bytes));
          candidate(tile, length);
          read(masked, actual);
          if (masked != got) throw std::runtime_error("decode attention read a future KV row");
          check(cudaMemcpyAsync(future_k, saved_tail, bytes, cudaMemcpyDeviceToDevice));
          check(cudaMemcpyAsync(future_v, saved_tail + 1024, bytes, cudaMemcpyDeviceToDevice));
        }
      }
      std::cout << "fixture=" << fixture << " tile=" << tile << " max_head_relative_l2=" << worst
                << " max_abs=" << max_abs << '\n';
      if (!(worst < .005) || max_abs > .016f) throw std::runtime_error("decode attention differs from scalar oracle");
    }
  }
}
}  // namespace sense
