// Experimental SM120 E2M1-weight / E4M3-activation projections for decode and batched prefill.
#pragma once
#include <cuda_fp8.h>

#include "model.h"
#include "w4a4_prefill.h"

namespace sense {
namespace a8 {
constexpr int warps = 8;
constexpr float range_ratio = 448.f / 6.f;

// Use the checkpoint's W4A4 calibration and its dynamic 16-element scale. Map
// the same real-valued range onto E4M3's 448 maximum instead of E2M1's 6.
__global__ void quantize(const BF* input, uint8_t* values, uint8_t* scales, float global_scale) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __bfloat162float(__ushort_as_bfloat16(input[i]));
  float high = fabsf(x);
  for (int offset = 8; offset; offset /= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, offset, 16));
  __nv_fp8_e4m3 scale(high / (6.f * global_scale));
  if ((i % 16) == 0) scales[i / 16] = scale.__x;
  float local = float(scale);
  values[i] = __nv_fp8_e4m3(local == 0.f ? 0.f : x / (local * (global_scale * (6.f / 448.f)))).__x;
}

__device__ inline float decode_scale(uint8_t byte) {
  __nv_fp8_e4m3 value;
  value.__x = byte;
  return float(value);
}

// PTX f8f6f4 operands carry each E2M1 nibble in bits [5:2] of a byte.
__device__ inline unsigned fragment_bits(unsigned x) {
  return ((x & 0xf) << 2) | ((x & 0xf0) << 6) | ((x & 0xf00) << 10) | ((x & 0xf000) << 14);
}

__device__ inline unsigned fragment(const uint8_t* bytes) {
  return fragment_bits(*reinterpret_cast<const uint16_t*>(bytes));
}

template <int tokens = 1, bool cutlass_layout = false>
__global__ void project(Matrix m, const uint8_t* activation, const uint8_t* activation_scales, BF* out, int count = 1) {
  static_assert(tokens == 1 || tokens == 4 || tokens == 32);
  constexpr int groups = tokens == 1 ? 1 : tokens / 4;
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = lane / 4, quarter = lane % 4;
  int first = tokens == 1 ? 0 : int(blockIdx.x) * tokens;
  int output_tile = tokens == 1 ? int(blockIdx.x) : int(blockIdx.y);
  int blocks = m.cols / 64;
  float accum0[groups] = {}, accum1[groups] = {};
  for (int block = warp; block < blocks; block += warps) {
    const uint8_t *row0, *row8, *scales0, *scales8;
    if constexpr (cutlass_layout) {
      int output = 16 * output_tile + row;
      row0 = m.packed + size_t(output) * (m.cols / 2) + block * 32;
      row8 = row0 + 4 * m.cols;
      scales0 = m.blocks + w4a4_scale_offset(output, block * 4, blocks * 4);
      scales8 = m.blocks + w4a4_scale_offset(output + 8, block * 4, blocks * 4);
    } else {
      size_t base = (size_t(2 * output_tile) * blocks + block) * 8 + row;
      row0 = m.packed + base * 32;
      row8 = row0 + blocks * 8 * 32;
      scales0 = m.blocks + base * 4;
      scales8 = scales0 + blocks * 8 * 4;
    }
    unsigned scale_word0 = 0, scale_word8 = 0;
    if constexpr (cutlass_layout) {
      scale_word0 = *reinterpret_cast<const unsigned*>(scales0);
      scale_word8 = *reinterpret_cast<const unsigned*>(scales8);
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      int group = 2 * half;
      unsigned w0, w1, w2, w3;
      if constexpr (cutlass_layout) {
        // A quartet uses both halves of the aligned 16-byte stripe for one weight row.
        const auto packed0 = *reinterpret_cast<const uint4*>(row0 + half * 16);
        const auto packed8 = *reinterpret_cast<const uint4*>(row8 + half * 16);
        int shift = (quarter % 2) * 16;
        w0 = fragment_bits((quarter < 2 ? packed0.x : packed0.y) >> shift);
        w1 = fragment_bits((quarter < 2 ? packed8.x : packed8.y) >> shift);
        w2 = fragment_bits((quarter < 2 ? packed0.z : packed0.w) >> shift);
        w3 = fragment_bits((quarter < 2 ? packed8.z : packed8.w) >> shift);
      } else {
        auto weights0 = row0 + half * 16 + 2 * quarter;
        auto weights8 = row8 + half * 16 + 2 * quarter;
        w0 = fragment(weights0);
        w1 = fragment(weights8);
        w2 = fragment(weights0 + 8);
        w3 = fragment(weights8 + 8);
      }
      float s00, s01, s80, s81;
      if constexpr (cutlass_layout) {
        s00 = decode_scale(scale_word0 >> (8 * group));
        s01 = decode_scale(scale_word0 >> (8 * (group + 1)));
        s80 = decode_scale(scale_word8 >> (8 * group));
        s81 = decode_scale(scale_word8 >> (8 * (group + 1)));
      } else {
        s00 = decode_scale(scales0[group]);
        s01 = decode_scale(scales0[group + 1]);
        s80 = decode_scale(scales8[group]);
        s81 = decode_scale(scales8[group + 1]);
      }
#pragma unroll
      for (int g = 0; g < groups; ++g) {
        // Adjacent MMA output columns select separately scaled 16-value halves.
        // Reuse the weight fragments and scales for four prompt rows per instruction.
        int input_row = tokens == 1 ? 0 : min(first + 4 * g + row / 2, count - 1);
        int result_row = tokens == 1 ? 0 : min(first + 4 * g + quarter, count - 1);
        auto values = activation + input_row * m.cols + block * 64 + half * 32 + quarter * 4;
        unsigned low = row % 2 == 0 ? *reinterpret_cast<const unsigned*>(values) : 0;
        unsigned high = row % 2 == 1 ? *reinterpret_cast<const unsigned*>(values + 16) : 0;
        float p0, p1, p2, p3;
        asm volatile(
            "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e4m3.f32 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
            : "=f"(p0), "=f"(p1), "=f"(p2), "=f"(p3)
            : "r"(w0), "r"(w1), "r"(w2), "r"(w3), "r"(low), "r"(high), "f"(0.f));
        if (tokens != 1 || quarter == 0) {
          auto scales = activation_scales + result_row * (m.cols / 16) + block * 4 + group;
          float s0 = decode_scale(scales[0]), s1 = decode_scale(scales[1]);
          accum0[g] = fmaf(p0, s0 * s00, accum0[g]);
          accum0[g] = fmaf(p1, s1 * s01, accum0[g]);
          accum1[g] = fmaf(p2, s0 * s80, accum1[g]);
          accum1[g] = fmaf(p3, s1 * s81, accum1[g]);
        }
      }
    }
  }
  __shared__ float partial[warps][tokens][16];
  if (tokens != 1 || quarter == 0) {
#pragma unroll
    for (int g = 0; g < groups; ++g) {
      int token = tokens == 1 ? 0 : 4 * g + quarter;
      partial[warp][token][row] = accum0[g];
      partial[warp][token][row + 8] = accum1[g];
    }
  }
  __syncthreads();
  for (int id = threadIdx.x; id < tokens * 16; id += blockDim.x) {
    int t = id / 16, r = id % 16;
    if (tokens == 1 || first + t < count) {
      float sum = 0;
      for (int w = 0; w < warps; ++w) sum += partial[w][t][r];
      out[(first + t) * m.rows + output_tile * 16 + r] = __bfloat16_as_ushort(
          __float2bfloat16_rn(sum * ((1.f / range_ratio) / (m.activation_divisor * m.weight_divisor))));
    }
  }
}
}  // namespace a8
}  // namespace sense
