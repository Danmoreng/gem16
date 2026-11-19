#include <cuda_bf16.h>
#include <cuda/std/bit>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include "prefill_projection.h"

namespace sense {
namespace {
// The smallest positive product of two E4M3 values is 2^-18. The largest
// is 448^2. The /4 and /64 encodings both preserve these products exactly.
template <bool Partial>
__global__ void scaled_activation(const BF* input, __half* output, float global) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  float x = __bfloat162float(__ushort_as_bfloat16(input[i]));
  float high = fabsf(x);
  for (int offset = 8; offset; offset /= 2) high = fmaxf(high, __shfl_xor_sync(0xffffffff, high, offset, 16));
  float scale = float(__nv_fp8_e4m3(high / (6.f * global)));
  float quantized = float(__nv_fp8_e4m3(scale == 0.f ? 0.f : x / (scale * (global * (6.f / 448.f)))));
  output[i] = __float2half_rn(quantized * ((Partial ? 1.f / 64.f : .25f) * scale));
}

__device__ void load_fragment(const __half* shared, unsigned (&fragment)[4]) {
  unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3},[%4];"
               : "=r"(fragment[0]), "=r"(fragment[1]), "=r"(fragment[2]), "=r"(fragment[3])
               : "r"(address));
}

__device__ void multiply_fragment(float* sum, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(sum[0]), "+f"(sum[1]), "+f"(sum[2]), "+f"(sum[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ void multiply_half_fragment(unsigned* sum, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};"
               : "+r"(sum[0]), "+r"(sum[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Reuse a 64-wide contracting tile across several output and token warps.
// Weights are unpacked and scaled only in registers and thread-block shared memory.
template <int M, int N, int WarpM, int WarpN, bool Prefetch, bool Partial = false>
__global__ void scaled_project(Matrix w, const __half* input, BF* output, int rows) {
  constexpr int threads = M / WarpM * (N / WarpN) * 32;
  constexpr int a_loads = M * 8 / threads, b_loads = N * 8 / threads;
  static_assert(M * 8 % threads == 0 && N * 8 % threads == 0);
  __shared__ __align__(16) __half a_tile[M][72], b_tile[N][72];
  int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  int warp_m = warp / (N / WarpN) * WarpM, warp_n = warp % (N / WarpN) * WarpN;
  int first_m = blockIdx.x * M, first_n = blockIdx.y * N, k_blocks = w.cols / 64;
  float accum[WarpM / 16][WarpN / 8][4] = {};
  uint4 next_a[a_loads];
  unsigned next_b[b_loads];
  float next_scale[b_loads];
  auto load = [&](int k_block) {
#pragma unroll
    for (int j = 0; j < a_loads; ++j) {
      int i = tid + j * threads, row = min(first_m + i / 8, rows - 1);
      next_a[j] = *reinterpret_cast<const uint4*>(input + row * w.cols + k_block * 64 + i % 8 * 8);
    }
#pragma unroll
    for (int j = 0; j < b_loads; ++j) {
      int i = tid + j * threads, row = first_n + i / 8, k = i % 8 * 8;
      // The validated checkpoint bounds each packed matrix to 24 MiB.
      int index = ((row / 8) * k_blocks + k_block) * 8 + row % 8;
      next_b[j] = *reinterpret_cast<const unsigned*>(w.packed + index * 32 + k / 2);
      __nv_fp8_e4m3 scale;
      scale.__x = w.blocks[index * 4 + k / 16];
      next_scale[j] = float(scale);
    }
  };
  load(0);
  for (int block = 0; block < k_blocks; ++block) {
    if constexpr (!Prefetch) {
      if (block) load(block);
    }
#pragma unroll
    for (int j = 0; j < a_loads; ++j) {
      int i = tid + j * threads;
      *reinterpret_cast<uint4*>(&a_tile[i / 8][i % 8 * 8]) = next_a[j];
    }
#pragma unroll
    for (int j = 0; j < b_loads; ++j) {
      int i = tid + j * threads;
      uint4 expanded;
      __half2 sf = __float2half2_rn(next_scale[j] * (Partial ? 1.f / 16384.f : 1.f));
#pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        unsigned char packed_pair = next_b[j] >> (pair * 8);
        reinterpret_cast<__half2*>(&expanded)[pair] =
            __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2(packed_pair, __NV_E2M1)), sf);
      }
      *reinterpret_cast<uint4*>(&b_tile[i / 8][i % 8 * 8]) = expanded;
    }
    if constexpr (Prefetch) {
      if (block + 1 < k_blocks) load(block + 1);
    }
    __syncthreads();
    // The partial mode rounds two m16n8k16 products into FP16, then
    // promotes that sum to the persistent FP32 accumulator. Its power-of-two
    // shifts keep even worst-case K=32 partial sums in finite FP16 range.
    unsigned partial[WarpM / 16][WarpN / 8][2] = {};
#pragma unroll
    for (int k = 0; k < 64; k += 16) {
      unsigned a[WarpM / 16][4], b[WarpN / 16][4];
#pragma unroll
      for (int m = 0; m < WarpM / 16; ++m) load_fragment(&a_tile[warp_m + m * 16 + lane % 16][k + lane / 16 * 8], a[m]);
#pragma unroll
      for (int n = 0; n < WarpN / 16; ++n)
        load_fragment(&b_tile[warp_n + n * 16 + lane % 8 + lane / 16 * 8][k + lane / 8 % 2 * 8], b[n]);
#pragma unroll
      for (int m = 0; m < WarpM / 16; ++m) {
#pragma unroll
        for (int n = 0; n < WarpN / 8; ++n) {
          const unsigned* weight = b[n / 2] + n % 2 * 2;
          if constexpr (Partial)
            multiply_half_fragment(partial[m][n], a[m], weight);
          else
            multiply_fragment(accum[m][n], a[m], weight);
        }
      }
      if constexpr (Partial) {
        if (k % 32 == 16) {
#pragma unroll
          for (int m = 0; m < WarpM / 16; ++m) {
#pragma unroll
            for (int n = 0; n < WarpN / 8; ++n) {
#pragma unroll
              for (int j = 0; j < 2; ++j) {
                float2 pair = __half22float2(cuda::std::bit_cast<__half2>(partial[m][n][j]));
                accum[m][n][2 * j] += pair.x;
                accum[m][n][2 * j + 1] += pair.y;
                partial[m][n][j] = 0;
              }
            }
          }
        }
      }
    }
    __syncthreads();
  }
  float factor = (Partial ? 1048576.f : 4.f) * ((6.f / 448.f) / (w.activation_divisor * w.weight_divisor));
#pragma unroll
  for (int m = 0; m < WarpM / 16; ++m) {
#pragma unroll
    for (int n = 0; n < WarpN / 8; ++n) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int row = first_m + warp_m + m * 16 + lane / 4 + j / 2 * 8;
        int channel = first_n + warp_n + n * 8 + lane % 4 * 2 + j % 2;
        if (row < rows)
          output[row * w.rows + channel] = __bfloat16_as_ushort(__float2bfloat16_rn(accum[m][n][j] * factor));
      }
    }
  }
}
}  // namespace

void launch_scaled_projection(const Matrix& w, const BF* input, BF* scratch, BF* output, int rows, bool partial) {
  auto* activation = reinterpret_cast<__half*>(scratch);
  if (partial) {
    scaled_activation<true><<<rows * w.cols / 128, 128>>>(input, activation, w.activation_global_scale);
    if (w.rows >= 8192)
      scaled_project<64, 128, 32, 64, true, true>
          <<<dim3((rows + 63) / 64, w.rows / 128), 128>>>(w, activation, output, rows);
    else
      scaled_project<64, 64, 32, 32, true, true>
          <<<dim3((rows + 63) / 64, w.rows / 64), 128>>>(w, activation, output, rows);
    check(cudaGetLastError());
    return;
  }
  scaled_activation<false><<<rows * w.cols / 128, 128>>>(input, activation, w.activation_global_scale);
  if (w.rows >= 8192 && rows >= 128)
    scaled_project<128, 128, 64, 32, true>
        <<<dim3((rows + 127) / 128, w.rows / 128), 256>>>(w, activation, output, rows);
  else
    scaled_project<64, 64, 32, 32, false><<<dim3((rows + 63) / 64, w.rows / 64), 128>>>(w, activation, output, rows);
  check(cudaGetLastError());
}
}  // namespace sense
