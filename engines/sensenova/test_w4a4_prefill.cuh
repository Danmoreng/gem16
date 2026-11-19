#pragma once

#include <cmath>
#include <iostream>

#include "cuda/nvfp4/reference.h"
#include "cuda/nvfp4/sm120.h"
#include "session.cuh"
#include "test_fused_attention.cuh"

namespace sense {
namespace {
// Test-only inverse layout. The other kernel reads the same source weights
// and scales through its independent Row8/K64 address calculation.
__global__ void retile_w4a4_for_oracle(Matrix matrix, uint8_t* packed, uint8_t* scales) {
  int k_blocks = matrix.cols / 64;
  int row_block = blockIdx.x * blockDim.x + threadIdx.x;
  if (row_block >= matrix.rows * k_blocks) return;
  int row = row_block / k_blocks, k = row_block % k_blocks;
  size_t tile = (size_t(row / 8) * k_blocks + k) * 8 + row % 8;
  const auto* weight = reinterpret_cast<const uint4*>(matrix.packed) + row_block * 2;
  auto* out = reinterpret_cast<uint4*>(packed) + tile * 2;
  out[0] = weight[0];
  out[1] = weight[1];
  auto offset = w4a4_scale_offset(row, k * 4, matrix.cols / 16);
  reinterpret_cast<uint32_t*>(scales)[tile] = *reinterpret_cast<const uint32_t*>(matrix.blocks + offset);
}

__global__ void check_w4a4_quantization(const uint8_t* packed, const uint8_t* compact,
                                       const uint8_t* candidate_packed, const uint8_t* candidate_scales,
                                       int rows, int groups, int padded_rows, int* mismatch) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= padded_rows * groups) return;
  int row = i / groups;
  auto expected = row < rows ? compact[i] : 0;
  if (candidate_scales[w4a4_scale_offset(row, i % groups, groups)] != expected ||
      (row < rows && reinterpret_cast<const uint64_t*>(packed)[i] !=
                     reinterpret_cast<const uint64_t*>(candidate_packed)[i]))
    atomicExch(mismatch, 1);
}
}  // namespace

inline void check_cutlass_w4a4(const Model& model) {
  int sm_count = prepare_cutlass_w4a4();
  constexpr int max_rows = 129;
  constexpr int max_elements = hidden * inner;
  Storage scratch;
  auto* input = scratch.reserve<BF>(max_rows * inner);
  auto* expected = scratch.reserve<BF>(max_rows * inner);
  auto* actual = scratch.reserve<BF>(max_rows * inner);
  auto* tiled = scratch.reserve<uint8_t>(max_elements / 2);
  auto* tiled_scales = scratch.reserve<uint8_t>(max_elements / 16);
  auto* packed = scratch.reserve<uint8_t>(max_rows * inner / 2);
  auto* compact = scratch.reserve<uint8_t>(max_rows * inner / 16);
  auto* candidate_packed = scratch.reserve<uint8_t>(max_rows * inner / 2);
  auto* candidate_scales = scratch.reserve<uint8_t>(w4a4_padded_rows(max_rows) * inner / 16);
  auto* mismatch = scratch.reserve<int>(1);
  constexpr std::array batch_sizes{1, 33, max_rows};
  double worst = 0;
  int count = 0;
  size_t identical = 0, elements = 0;
  for (const auto& layer : model.layers) {
    for (const auto& matrix : {layer.gate, layer.up, layer.down, layer.qkv, layer.z, layer.q,
                               layer.k, layer.v, layer.out}) {
      if (!matrix.packed) continue;
      int n = batch_sizes[count % batch_sizes.size()];
      std::vector<BF> x(n * matrix.cols), a(n * matrix.rows), b(n * matrix.rows);
      for (size_t i = 0; i < x.size(); ++i) {
        int v = int((i * 719 + count * 61) % 2047) - 1023;
        float factor = i / 16 % 7 == 0 ? 0.f : i / 16 % 11 == 0 ? 5.f : i / 16 % 5 == 0 ? .001f : .625f;
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v * factor / matrix.activation_divisor));
      }
      check(cudaMemcpy(input, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice));
      int work = matrix.rows * matrix.cols / 64;
      retile_w4a4_for_oracle<<<(work + 255) / 256, 256>>>(matrix, tiled, tiled_scales);
      Session::success(gem16::internal::LaunchNvfp4ReferenceActivationQuantizationBf16(
          input, packed, compact, x.size(), matrix.activation_divisor, nullptr));
      quantize_cutlass_w4a4(input, candidate_packed, candidate_scales, n, matrix.cols, matrix.activation_divisor);
      check(cudaMemset(mismatch, 0, sizeof(int)));
      int padded = w4a4_padded_rows(n), groups = matrix.cols / 16;
      check_w4a4_quantization<<<(padded * groups + 255) / 256, 256>>>(
          packed, compact, candidate_packed, candidate_scales, n, groups, padded, mismatch);
      int flag;
      check(cudaMemcpy(&flag, mismatch, sizeof(int), cudaMemcpyDeviceToHost));
      if (flag) throw std::runtime_error("W4A4 activation bytes or scales differ at matrix " + std::to_string(count));
      Session::success(gem16::internal::LaunchNvfp4Sm120DirectProjectionBf16Batch(
          packed, compact, tiled, tiled_scales, expected, n, matrix.rows, matrix.cols,
          matrix.activation_divisor, matrix.weight_divisor, nullptr));
      check(cudaMemset(actual, 0xff, b.size() * sizeof(BF)));
      launch_cutlass_w4a4(matrix, candidate_packed, candidate_scales, actual, n, sm_count);
      check(cudaMemcpy(a.data(), expected, a.size() * sizeof(BF), cudaMemcpyDeviceToHost));
      check(cudaMemcpy(b.data(), actual, b.size() * sizeof(BF), cudaMemcpyDeviceToHost));
      double error = 0, energy = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        double ref = as_float(a[i]), diff = as_float(b[i]) - ref;
        error += diff * diff;
        energy += ref * ref;
        identical += a[i] == b[i];
      }
      elements += a.size();
      double relative = std::sqrt(error / energy);
      if (!(relative < .001)) throw std::runtime_error("CUTLASS projection differs at matrix " + std::to_string(count));
      worst = std::max(worst, relative);
      ++count;
    }
  }
  if (count != 200) throw std::runtime_error("incomplete CUTLASS W4A4 coverage");
  std::cout << "matrices=" << count << " exact_packed_activations_and_scales=1 worst_relative_l2=" << worst
            << " exact_bf16=" << identical << '/' << elements << '\n';
}

inline void check_w4a8_decode_layout(const Model& model) {
  Storage scratch;
  auto* input = scratch.reserve<BF>(4 * inner);
  auto* packed = scratch.reserve<uint8_t>(4 * inner);
  auto* scales = scratch.reserve<uint8_t>(4 * inner / 16);
  auto* tiled = scratch.reserve<uint8_t>(hidden * inner / 2);
  auto* tiled_scales = scratch.reserve<uint8_t>(hidden * inner / 16);
  auto* expected = scratch.reserve<BF>(4 * inner);
  auto* actual = scratch.reserve<BF>(4 * inner);
  int count = 0;
  for (const auto& layer : model.layers) {
    for (const auto& matrix : {layer.gate, layer.up, layer.down, layer.qkv, layer.z, layer.q,
                               layer.k, layer.v, layer.out}) {
      if (!matrix.packed) continue;
      Matrix reference = matrix;
      reference.packed = tiled;
      reference.blocks = tiled_scales;
      int work = matrix.rows * matrix.cols / 64;
      retile_w4a4_for_oracle<<<(work + 255) / 256, 256>>>(matrix, tiled, tiled_scales);
      std::vector<BF> x(4 * matrix.cols);
      for (size_t i = 0; i < x.size(); ++i) {
        int value = int((i * 719 + count * 61) % 2047) - 1023;
        float factor = i / 16 % 7 == 0 ? 0.f : .625f;
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(value * factor / matrix.activation_divisor));
      }
      check(cudaMemcpy(input, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice));
      a8::quantize<<<4 * matrix.cols / 128, 128>>>(input, packed, scales, matrix.activation_global_scale);
      for (int n : {1, 2, 3, 4}) {
        if (n == 1) {
          a8::project<<<matrix.rows / 16, 32 * a8::warps>>>(reference, packed, scales, expected);
          a8::project<1, true><<<matrix.rows / 16, 32 * a8::warps>>>(matrix, packed, scales, actual);
        } else {
          dim3 grid(1, matrix.rows / 16);
          a8::project<4><<<grid, 32 * a8::warps>>>(reference, packed, scales, expected, n);
          a8::project<4, true><<<grid, 32 * a8::warps>>>(matrix, packed, scales, actual, n);
        }
        std::vector<BF> a(n * matrix.rows), b(n * matrix.rows);
        check(cudaMemcpy(a.data(), expected, a.size() * sizeof(BF), cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), actual, b.size() * sizeof(BF), cudaMemcpyDeviceToHost));
        if (a != b) throw std::runtime_error("W4A8 resident layout differs at matrix " + std::to_string(count));
      }
      ++count;
    }
  }
  if (count != 200) throw std::runtime_error("incomplete W4A8 resident layout coverage");
  std::cout << "Exact W4A8 BF16 outputs for all 200 matrices at 1, 2, 3 and 4 rows.\n";
}
}  // namespace sense
