#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <mma.h>

#include <cfloat>
#include <cstdio>
#include <stdexcept>

#include "gem16/status.h"
#include "operators.h"
// clang-format off
#include "exllamav3_quant/util.cuh"
#include "exllamav3_quant/quant/codebook.cuh"
// clang-format on

namespace inkling {
namespace {
using gem16::Status;
using gem16::StatusCode;
#include "cuda/trellis35/detail/codec.cuh"
#include "cuda/trellis35/detail/h128_butterfly.cuh"

__device__ float bf(float v) { return float(__float2bfloat16_rn(v)); }
__device__ float sigmoid(float x) { return 1.f / (1.f + expf(-x)); }
template <class T>
__device__ T* batch_row(T* ptr, int row, size_t stride) {
  using Byte = std::conditional_t<std::is_const_v<T>, const char, char>;
  return reinterpret_cast<T*>(reinterpret_cast<Byte*>(ptr) + row * stride);
}
__global__ void project_kernel(Matrix w, const float* x, float* y, bool round_output, int lanes, size_t stride) {
  x = batch_row(x, blockIdx.y, stride);
  y = batch_row(y, blockIdx.y, stride);
  int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  if (row >= w.rows) return;
  auto start = size_t(row) * w.cols;
  int lane = threadIdx.x % lanes;
  float scale = w.scales ? float(static_cast<const __nv_bfloat16*>(w.scales)[row]) : 1;
  float sum = 0;
  // The FP32 controller reads eight adjacent features per lane.
  // Its input and stored weights are exactly representable as BF16.
  if (!round_output && w.type == Matrix::BF16 && w.cols == 64 && lanes == 8) {
    for (int i = lane * 8; i < lane * 8 + 8; ++i)
      sum = fmaf(x[i], float(static_cast<const __nv_bfloat16*>(w.data)[start + i]), sum);
  } else {
    for (int i = lane; i < w.cols; i += lanes) {
      float v;
      if (w.type == Matrix::FP8)
        v = bf(float(static_cast<const __nv_fp8_e4m3*>(w.data)[start + i]) * scale);
      else if (w.type == Matrix::BF16)
        v = float(static_cast<const __nv_bfloat16*>(w.data)[start + i]);
      else
        v = static_cast<const float*>(w.data)[start + i];
      sum = fmaf(x[i], v, sum);
    }
  }
  for (int n = lanes / 2; n; n /= 2) sum += __shfl_down_sync(__activemask(), sum, n, lanes);
  if (!lane) y[row] = round_output ? bf(sum) : sum;
}
__global__ void project_forget_gain_kernel(Matrix forget, Matrix gain, const float* x, float* f, float* g) {
  constexpr int lanes = 8, cols = 64;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  if (row >= forget.rows) return;
  const int lane = threadIdx.x % lanes, start = lane * lanes;
  const auto* fw = static_cast<const __nv_bfloat16*>(forget.data) + row * cols;
  const auto* gw = static_cast<const __nv_bfloat16*>(gain.data) + row * cols;
  float fs = 0, gs = 0;
#pragma unroll
  for (int k = start; k < start + lanes; ++k) {
    const float value = x[k];
    fs = fmaf(value, float(fw[k]), fs);
    gs = fmaf(value, float(gw[k]), gs);
  }
  const unsigned mask = __activemask();
  for (int n = lanes / 2; n; n /= 2) {
    fs += __shfl_down_sync(mask, fs, n, lanes);
    gs += __shfl_down_sync(mask, gs, n, lanes);
  }
  if (!lane) {
    f[row] = fs;
    g[row] = gs;
  }
}
__global__ void project_fp8_head(Matrix w, const float* input, float* output) {
  constexpr int width = 2304, lanes = 16, tile = 4 * lanes;
  __shared__ float x[width];
  for (int k = threadIdx.x; k < width; k += blockDim.x) x[k] = input[k];
  __syncthreads();
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  if (row >= w.rows) return;
  const int lane = threadIdx.x % lanes;
  const unsigned mask = __activemask();
  const auto* words = static_cast<const uint32_t*>(w.data) + size_t(row) * (width / 4);
  const float scale = float(static_cast<const __nv_bfloat16*>(w.scales)[row]);
  float sum = 0;
  for (int k = 0; k < width; k += tile) {
    const uint32_t word = words[k / 4 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      // Redistribute the contiguous load to the scalar head's original lanes.
      const uint32_t group = __shfl_sync(mask, word, lane / 4 + j * (lanes / 4), lanes);
      __nv_fp8_e4m3 weight;
      weight.__x = (group >> ((lane % 4) * 8)) & 255;
      sum = fmaf(x[k + j * lanes + lane], bf(float(weight) * scale), sum);
    }
  }
  for (int n = lanes / 2; n; n /= 2) sum += __shfl_down_sync(mask, sum, n, lanes);
  if (!lane) output[row] = bf(sum);
}
struct ControllerDownWeights {
  const void* data[3];
};
const void* controller_down_data(Matrix weight) {
  if (weight.type != Matrix::BF16 || weight.rows != 64 || weight.cols != 4608)
    throw std::runtime_error("unsupported Inkling controller down shape");
  return weight.data;
}
__global__ void project_controller_down_kernel(ControllerDownWeights weights, const float* input, float* output) {
  constexpr int cols = 4608, rows = 64, lanes = 32;
  const int group = blockIdx.y, row = (blockIdx.x * blockDim.x + threadIdx.x) / lanes;
  const int lane = threadIdx.x % lanes;
  const auto* w = static_cast<const __nv_bfloat16*>(weights.data[group]) + row * cols;
  const auto* x = input + group * cols;
  float sum = 0;
  for (int k = lane; k < cols; k += lanes) sum = fmaf(x[k], float(w[k]), sum);
  for (int n = lanes / 2; n; n /= 2) sum += __shfl_down_sync(0xffffffff, sum, n);
  if (!lane) output[group * rows + row] = bf(sum);
}
template <int M, bool wide_weights>
__global__ void controller_down_prefill(ControllerDownWeights weights, const __nv_bfloat16* packed_input, float* output,
                                        int rows, size_t stride) {
  using namespace nvcuda;
  using B = __nv_bfloat16;
  constexpr int N = 64, K = M == 16 ? 128 : 64, P = K + 8, cols = 4608, threads = 128;
  constexpr int warp_columns = M == 16 ? 16 : 32, column_warps = N / warp_columns;
  __shared__ __align__(32) float shared[(M + N) * P / 2];
  auto* a = reinterpret_cast<B*>(shared);
  auto* b = a + M * P;
  const int group = blockIdx.y, first = blockIdx.x * M;
  const auto* x = reinterpret_cast<const uint4*>(packed_input + group * rows * cols);
  const auto* w = static_cast<const B*>(weights.data[group]);
  const int warp = threadIdx.x / 32, wm = (warp / column_warps) * 16, wn = (warp % column_warps) * warp_columns;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[warp_columns / 16];
  for (auto& tile : acc) wmma::fill_fragment(tile, 0.f);
  for (int k = 0; k < cols; k += K) {
    for (int i = threadIdx.x; i < M * K / 8; i += threads) {
      const int r = i / (K / 8), c = (i % (K / 8)) * 8;
      uint4 values{};
      if (first + r < rows) values = x[((first + r) * cols + k + c) / 8];
      *reinterpret_cast<uint4*>(a + r * P + c) = values;
    }
    for (int i = threadIdx.x; i < N * K / 8; i += threads) {
      const int r = i / (K / 8), c = (i % (K / 8)) * 8;
      auto* tile = b + r * P + c;
      const auto* weight = w + r * cols + k + c;
      if constexpr (wide_weights) {
        *reinterpret_cast<uint4*>(tile) = *reinterpret_cast<const uint4*>(weight);
      } else {
#pragma unroll
        for (int j = 0; j < 8; ++j) tile[j] = weight[j];
      }
    }
    __syncthreads();
    // Keep the sequence of 16-wide FP32 MMA updates for every result.
    for (int u = 0; u < K; u += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> ar;
      wmma::load_matrix_sync(ar, a + wm * P + u, P);
      for (int n = 0; n < warp_columns / 16; ++n) {
        wmma::fragment<wmma::matrix_b, 16, 16, 16, B, wmma::col_major> br;
        wmma::load_matrix_sync(br, b + (wn + n * 16) * P + u, P);
        wmma::mma_sync(acc[n], ar, br, acc[n]);
      }
    }
    __syncthreads();
  }
  for (int n = 0; n < warp_columns / 16; ++n)
    wmma::store_matrix_sync(shared + wm * N + wn + n * 16, acc[n], N, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < M * N; i += threads)
    if (first + i / N < rows) batch_row(output, first + i / N, stride)[group * N + i % N] = bf(shared[i]);
}
template <bool fp8, bool wide_weights = false, bool packed_a = false>
__global__ void dense_prefill(Matrix w, const float* input, float* output, bool rounded, int rows, size_t stride,
                              const __nv_bfloat16* packed_input) {
  using namespace nvcuda;
  using B = __nv_bfloat16;
  using B2 = __nv_bfloat162;
  constexpr int M = 64, N = 128, K = 32, P = 40;
  __shared__ __align__(32) float shared[M * N];
  B* a = reinterpret_cast<B*>(shared);
  B* b = a + M * P;
  int mb = blockIdx.y * M, nb = blockIdx.x * N;
  int warp = threadIdx.x / 32, wm = (warp / 4) * 32, wn = (warp % 4) * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
  for (auto& u : acc)
    for (auto& v : u) wmma::fill_fragment(v, 0.f);
  for (int k = 0; k < w.cols; k += K) {
    if constexpr (packed_a) {
      static_assert(M * K / 8 == 256 && P % 8 == 0);
      const int r = threadIdx.x / (K / 8), c = 8 * (threadIdx.x % (K / 8));
      uint4 values{};
      if (mb + r < rows)
        values = reinterpret_cast<const uint4*>(packed_input)[((mb + r) * w.cols + k + c) / 8];
      *reinterpret_cast<uint4*>(a + r * P + c) = values;
    } else {
      for (int index = threadIdx.x; index < M * K / 2; index += 256) {
        int r = index / (K / 2), c = 2 * (index % (K / 2));
        float2 x = {};
        if (mb + r < rows) {
          const auto* pair = batch_row(input, mb + r, stride) + k + c;
          x = reinterpret_cast<uintptr_t>(pair) % alignof(float2) == 0 ? *reinterpret_cast<const float2*>(pair)
                                                                       : make_float2(pair[0], pair[1]);
        }
        *reinterpret_cast<B2*>(a + r * P + c) = __float22bfloat162_rn(x);
      }
    }
    if constexpr (wide_weights) {
      static_assert(fp8 && N * K / 16 == 256);
      const int r = threadIdx.x / (K / 16), c = 16 * (threadIdx.x % (K / 16));
      uint4 words{};
      float scale = 1;
      if (nb + r < w.rows) {
        const int at = (nb + r) * w.cols + k + c;
        words = static_cast<const uint4*>(w.data)[at / 16];
        scale = float(static_cast<const B*>(w.scales)[nb + r]);
      }
      const uint32_t encoded[] = {words.x, words.y, words.z, words.w};
      auto* dst = reinterpret_cast<B2*>(b + r * P + c);
#pragma unroll
      for (int group = 0; group < 4; ++group) {
        __nv_fp8x4_e4m3 packed;
        packed.__x = encoded[group];
        const auto x = static_cast<float4>(packed);
        dst[group * 2] = __floats2bfloat162_rn(x.x * scale, x.y * scale);
        dst[group * 2 + 1] = __floats2bfloat162_rn(x.z * scale, x.w * scale);
      }
    } else {
      for (int index = threadIdx.x; index < N * K / 2; index += 256) {
        int r = index / (K / 2), c = 2 * (index % (K / 2));
        B2 weight = __floats2bfloat162_rn(0, 0);
        if (nb + r < w.rows) {
          int at = (nb + r) * w.cols + k + c;
          if constexpr (fp8) {
            float2 x = static_cast<float2>(static_cast<const __nv_fp8x2_e4m3*>(w.data)[at / 2]);
            float scale = float(static_cast<const B*>(w.scales)[nb + r]);
            weight = __floats2bfloat162_rn(x.x * scale, x.y * scale);
          } else
            weight = static_cast<const B2*>(w.data)[at / 2];
        }
        *reinterpret_cast<B2*>(b + r * P + c) = weight;
      }
    }
    __syncthreads();
    for (int u = 0; u < K; u += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, B, wmma::row_major> ar[2];
      wmma::fragment<wmma::matrix_b, 16, 16, 16, B, wmma::col_major> br[2];
      for (int j = 0; j < 2; ++j) {
        wmma::load_matrix_sync(ar[j], a + (wm + j * 16) * P + u, P);
        wmma::load_matrix_sync(br[j], b + (wn + j * 16) * P + u, P);
      }
      for (int m = 0; m < 2; ++m)
        for (int n = 0; n < 2; ++n) wmma::mma_sync(acc[m][n], ar[m], br[n], acc[m][n]);
    }
    __syncthreads();
  }
  for (int m = 0; m < 2; ++m)
    for (int n = 0; n < 2; ++n)
      wmma::store_matrix_sync(shared + (wm + m * 16) * N + wn + n * 16, acc[m][n], N, wmma::mem_row_major);
  __syncthreads();
  for (int index = threadIdx.x; index < M * N; index += 256)
    if (mb + index / N < rows && nb + index % N < w.rows)
      batch_row(output, mb + index / N, stride)[nb + index % N] = rounded ? bf(shared[index]) : shared[index];
}
__global__ void choose(RoutedWork* work, const float* bias, size_t stride) {
  work = batch_row(work, blockIdx.x, stride);
  // Only the selection includes the additive bias. IDs break exact ties deterministically.
  float selection[128];
  for (int i = 0; i < 128; ++i) {
    work->scores[i] = sigmoid(work->scores[i]);
    selection[i] = work->scores[i] + bias[i];
  }
  float cutoff = 0;
  for (int i = 0; i < 8; ++i) {
    int best = 0;
    for (int j = 1; j < 128; ++j)
      if (selection[j] > selection[best]) best = j;
    cutoff = selection[best];
    selection[best] = -CUDART_INF_F;
  }
  // Preserve the compact replay's unsorted top-k order for the FP32 sums:
  // scores strictly above the threshold first, followed by threshold ties.
  int slot = 0;
  for (int ties = 0; ties < 2; ++ties)
    for (int j = 0; j < 128 && slot < 8; ++j) {
      float s = work->scores[j] + bias[j];
      if (ties ? s == cutoff : s > cutoff) work->ids[slot++] = j;
    }
  float sums[8];
  for (int i = 0; i < 8; ++i) sums[i] = work->weights[i] = work->scores[work->ids[i]];
  for (int n = 4; n; n /= 2)
    for (int i = 0; i < n; ++i) sums[i] += sums[i + n];
  for (int i = 0; i < 8; ++i) work->weights[i] = (work->weights[i] / (sums[0] + 1.e-20f)) * 8;
}
__device__ float e2m1(float value) {
  float a = fabsf(value);
  int code = (a > .25f) + (a >= .75f) + (a > 1.25f) + (a >= 1.75f) + (a > 2.5f) + (a >= 3.5f) + (a > 5.f);
  constexpr float table[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
  return copysignf(table[code], value);
}
__global__ void row_peak(const float* x, int width, float* peaks, size_t stride) {
  x = batch_row(x, blockIdx.z, stride);
  peaks = batch_row(peaks, blockIdx.z, stride);
  __shared__ float v[128];
  int t = threadIdx.x;
  float m = 0;
  for (int i = t; i < width; i += 128) m = fmaxf(m, fabsf(x[blockIdx.x * width + i]));
  v[t] = m;
  for (int n = 64; n; n /= 2) {
    __syncthreads();
    if (t < n) v[t] = fmaxf(v[t], v[t + n]);
  }
  if (t == 0) peaks[blockIdx.x] = v[0];
}
__global__ void quantize(const float* x, int width, const float* peaks, bool nv, float* out, size_t stride) {
  x = batch_row(x, blockIdx.z, stride);
  peaks = batch_row(peaks, blockIdx.z, stride);
  out = batch_row(out, blockIdx.z, stride);
  int group = nv ? 16 : 32, feature = blockIdx.x * blockDim.x + threadIdx.x;
  if (feature >= width) return;  // Width is a whole number of warps.
  int at = blockIdx.y * width + feature;
  float v = x[at], m = fabsf(v);
  for (int i = group / 2; i; i /= 2) m = fmaxf(m, __shfl_xor_sync(0xffffffff, m, i));
  float inner;
  if (nv) {
    float peak = peaks[blockIdx.y], enc = fminf(__fdiv_rn(1536.f, peak), FLT_MAX);
    float error[2], candidate[2];
    for (int c = 0; c < 2; ++c) {
      float scale = float(__nv_fp8_e4m3(fminf(448.f, m * (enc * (c ? .25f : 1.f / 6.f)))));
      float inv = fminf(FLT_MAX, __frcp_rn(scale * __frcp_rn(enc)));
      candidate[c] = e2m1(v * inv) * scale;
      float e = fabsf(__fsub_rn(__fmul_rn(candidate[c], peak * (1.f / 1536.f)), v));
      for (int mask = 1; mask < 16; mask *= 2) e += __shfl_xor_sync(0xffffffff, e, mask);
      error[c] = e;
    }
    inner = candidate[error[1] < error[0]];
  } else {
    float scale = exp2f(fmaxf(-127.f, ceilf(log2f(m / 448.f))));
    inner = float(__nv_fp8_e4m3(fminf(448.f, fmaxf(-448.f, v / scale)))) * scale;
  }
  out[at] = bf(inner);
}
// All eight states used by one MMA lane fit in the same two aligned words.
__device__ __forceinline__ void decode_lane8(uint32_t payload, int lane, uint32_t (&b)[4]) {
  const unsigned end = (lane + 1) * 24, last = (end - 1) / 32, shift = (-end) & 31;
  uint32_t lo = __shfl_sync(0xffffffff, payload, last);
  uint32_t hi = __shfl_sync(0xffffffff, payload, last == 0 ? 23 : last - 1);
  uint32_t window = __funnelshift_r(lo, hi, shift), prefix = hi >> shift;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    unsigned a = __funnelshift_r(window, prefix, 21 - 6 * j) & 65535;
    unsigned v = __funnelshift_r(window, prefix, 18 - 6 * j) & 65535;
    auto h = decode_3inst_2<2>(a, v);
    b[j] = uint32_t(__half_as_ushort(__low2half(h))) | (uint32_t(__half_as_ushort(__high2half(h))) << 16);
  }
}
template <bool single>
__device__ __forceinline__ int fixed_index(int row, int column) {
  // Each lane reads four consecutive values. Interleave the four column
  // planes so each H128 pass addresses 32 banks for a 32-lane read.
  if constexpr (single)
    column = (column % 4) * 32 + ((row / 4 + column / 4) % 32);
  return row * 129 + column;
}
// Reconstruct one 128 by 128 tile in shared memory, round at the same
// BF16 weight boundary as compact.py, then consume it in this same CTA.
template <bool single>
__device__ __forceinline__ void restore_tile(float* tile, const std::byte* codes, int ib, int ob, const half* suh,
                                             const half* svh, float factor) {
  auto fixed = reinterpret_cast<int32_t*>(tile);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  // A warp owns 16 output columns and loads each 16x16 packed tile exactly once.
  // In the tensor-core swizzle each adjacent pair covers two input features.
  for (int tile_row = 0; tile_row < 8; ++tile_row) {
    const size_t index = size_t(ib / 16 + tile_row) * (2304 / 16) + ob / 16 + warp;
    auto words = reinterpret_cast<const uint32_t*>(codes) + index * 24;
    uint32_t word = lane < 24 ? words[lane] : 0;
    uint32_t decoded[4];
    if constexpr (single) decode_lane8(word, lane, decoded);
#pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
      const auto state = single ? half2_uint32(decoded[j / 2]).as_half2 : DecodeAdjacentStates<3>(word, lane * 8 + j);
      auto pair = __half22float2(state);
      int row = tile_row * 16 + (lane % 4) * 2 + (j & 2 ? 8 : 0);
      int col = warp * 16 + lane / 4 + (j & 4 ? 8 : 0);
      fixed[fixed_index<single>(row, col)] = __float2int_rn(pair.x * 0x1p17f);
      fixed[fixed_index<single>(row + 1, col)] = __float2int_rn(pair.y * 0x1p17f);
    }
  }
  __syncwarp();
  for (int column = warp * 16; column < (warp + 1) * 16; ++column) {
    int a[4];
    for (int j = 0; j < 4; ++j) a[j] = fixed[fixed_index<single>(lane * 4 + j, column)];
    H128Butterfly(a);
    for (int j = 0; j < 4; ++j) fixed[fixed_index<single>(lane * 4 + j, column)] = a[j];
  }
  __syncthreads();
  for (int row = warp; row < 128; row += 8) {
    int column_sums[4];
    bool bounded = true;
    for (int j = 0; j < 4; ++j) {
      column_sums[j] = fixed[fixed_index<single>(row, lane * 4 + j)];
      bounded &= abs(column_sums[j]) < (1 << 24);
    }
    // With the swizzle, the dense BF16 stores may reuse another lane's input.
    if constexpr (single) __syncwarp();
    float row_scale = __half2float(suh[ib + row]);
    // The maximum absolute intermediate of a Sylvester transform is
    // bounded by the sum of absolute inputs. Use int32 whenever all 128
    // values are below 2^24, including the later butterfly stages.
    if (__all_sync(0xffffffff, bounded)) {
      H128Butterfly(column_sums);
      for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        // The product of two binary16 scales is exact in binary32.
        float sidecars = row_scale * __half2float(svh[ob + c]) * 0x1p-24f;
        // Scale an integer by the exact FP32 sidecar significand. The
        // magnitude fits in 55 bits. Scaling by its
        // power of two after RN conversion introduces no second rounding.
        unsigned bits = __float_as_uint(sidecars);
        int significand = int((bits & 0x7fffffU) | 0x800000U);
        if (bits >> 31) significand = -significand;
        float power = __uint_as_float((((bits >> 23) & 255U) - 23U) << 23);
        float restored = sidecars == 0 ? sidecars * float(column_sums[j])
                                       : __ll2float_rn(static_cast<long long>(column_sums[j]) * significand) * power;
        tile[row * 129 + c] = factor != 0 ? bf(restored * __frcp_rn(factor)) : 0;
      }
    } else {
      double wide[4];
      for (int j = 0; j < 4; ++j) wide[j] = column_sums[j];
      H128Butterfly(wide);
      for (int j = 0; j < 4; ++j) {
        int c = lane * 4 + j;
        float sidecars = row_scale * __half2float(svh[ob + c]) * 0x1p-24f;
        float restored = float(wide[j] * double(sidecars));
        tile[row * 129 + c] = factor != 0 ? bf(restored * __frcp_rn(factor)) : 0;
      }
    }
  }
  __syncthreads();
}
// One block per expert compacts matching (row, top-8 slot) pairs in input order.
// Group offsets are independent of scheduling and stay entirely on the device.
__global__ void collect_routes(const RoutedWork* work, size_t stride, int rows, ExpertRoutes* routes) {
  int expert = blockIdx.x, tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  __shared__ int hits[4], count;
  if (!tid) count = 0;
  __syncthreads();
  for (int base = 0; base < rows; base += 128) {
    int r = base + tid, slot = -1;
    if (r < rows)
      for (int k = 0; k < 8; ++k)
        if (batch_row(work, r, stride)->ids[k] == expert) slot = k;
    unsigned mask = __ballot_sync(0xffffffff, slot >= 0);
    if (!lane) hits[warp] = __popc(mask);
    __syncthreads();
    int dst = count + __popc(mask & ((1u << lane) - 1u));
    for (int w = 0; w < warp; ++w) dst += hits[w];
    if (slot >= 0) routes->pairs[expert][dst] = r * 8 + slot;
    __syncthreads();
    if (!tid) count += hits[0] + hits[1] + hits[2] + hits[3];
    __syncthreads();
  }
  if (!tid) routes->lengths[expert] = count;
}
template <int width>
__global__ void group_routes(ExpertRoutes* routes) {
  __shared__ int counts[128];
  int expert = threadIdx.x, count = routes->lengths[expert];
  counts[expert] = (count + width - 1) / width;
  __syncthreads();
  int offset = 0;
  for (int i = 0; i < expert; ++i) offset += counts[i];
  for (int i = 0; i < count; i += width) {
    int group = offset + i / width;
    routes->expert[group] = expert;
    routes->first[group] = i;
    routes->count[group] = min(width, count - i);
  }
  if (expert == 127) routes->groups = offset + counts[expert];
}
template <int Rows>
__global__ void k3_tile(K3 w, int inputs, RoutedWork* work, size_t stride, const ExpertRoutes* routes, bool down) {
  extern __shared__ float tile[];
  int group = blockIdx.y, expert, count;
  const float* values[Rows];
  float* outputs[Rows];
  float peak[Rows];
  if constexpr (Rows == 1) {
    expert = work->ids[group];
    count = 1;
    values[0] = work->features + (down ? group * inputs : 0);
    outputs[0] = work->projected + group * 2304;
    peak[0] = work->peaks[down ? group : 0];
  } else {
    if (group >= routes->groups) return;
    expert = routes->expert[group];
    count = routes->count[group];
    for (int j = 0; j < count; ++j) {
      int pair = routes->pairs[expert][routes->first[group] + j];
      auto item = batch_row(work, pair / 8, stride);
      values[j] = item->features + (down ? (pair % 8) * inputs : 0);
      outputs[j] = item->projected + (pair % 8) * 2304;
      peak[j] = item->peaks[down ? pair % 8 : 0];
    }
  }
  auto codes = w.codes + size_t(expert) * inputs * 2304 * 3 / 8;
  auto suh = static_cast<const half*>(w.suh) + expert * inputs;
  auto svh = static_cast<const half*>(w.svh) + expert * 2304;
  float factor = w.maxima ? w.maxima[expert] / w.denominator[0] : 1;
  int ob = blockIdx.x * 128, col = threadIdx.x % 128;
  float accum[Rows][8]{};
  for (int ib = 0; ib < inputs; ib += 128) {
    restore_tile<Rows == 1>(tile, codes, ib, ob, suh, svh, factor);
#pragma unroll
    for (int row = 0; row < Rows; ++row) {
      if (row >= count) break;
      auto& sums = accum[row];
      auto in = values[row] + ib;
      for (int j = 0; j < 8; ++j) {
        int lane16 = threadIdx.x / 128 + 2 * j;
        for (int i = lane16; i < 128; i += 16) sums[j] = fmaf(in[i], tile[i * 129 + col], sums[j]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int row = 0; row < Rows; ++row) {
    if (row >= count) break;
    auto& sums = accum[row];
    float* partial = outputs[row];
    for (int j = 0; j < 8; ++j) tile[(threadIdx.x / 128 + 2 * j) * 129 + col] = sums[j];
    __syncthreads();
    if (threadIdx.x < 128) {
      float lanes[16];
      for (int i = 0; i < 16; ++i) lanes[i] = tile[i * 129 + col];
      for (int n = 8; n; n /= 2)
        for (int i = 0; i < n; ++i) lanes[i] += lanes[i + n];
      float raw = bf(lanes[0]);
      if (w.maxima) raw *= ((peak[row] * w.maxima[expert]) * __frcp_rn(1536.f * w.denominator[0]));
      partial[ob + col] = down ? raw : bf(raw);
    }
    __syncthreads();
  }
}
// Explicit experimental contraction in the orthogonal K3 basis. The strict
// scalar kernel retains the checkpoint's dense per-weight BF16 rounding.
__global__ void rotate_input(K3 w, int inputs, RoutedWork* work, size_t stride, const ExpertRoutes* routes,
                             uint4* packed, bool down) {
  int group = blockIdx.y, ib = blockIdx.x * 128;
  if (group >= routes->groups) return;
  __shared__ uint32_t tile[expert_group_width][65];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  int expert = routes->expert[group], used = routes->count[group];
  const half* su = static_cast<const half*>(w.suh) + expert * inputs + ib;
  for (int r = warp; r < expert_group_width; r += 8) {
    float a[4]{};
    if (r < used) {
      int pair = routes->pairs[expert][routes->first[group] + r];
      auto f = batch_row(work, pair / 8, stride);
      const float* x = f->features + (down ? pair % 8 * inputs : 0) + ib;
      for (int j = 0; j < 4; ++j) a[j] = x[lane * 4 + j] * float(su[lane * 4 + j]);
      H128Butterfly(a);
    }
    for (int j = 0; j < 2; ++j) {
      unsigned lo = __half_as_ushort(__float2half_rn(a[j * 2] * 0.08838834764831845f));
      unsigned hi = __half_as_ushort(__float2half_rn(a[j * 2 + 1] * 0.08838834764831845f));
      tile[r][lane * 2 + j] = lo | (hi << 16);
    }
  }
  __syncthreads();
  for (int j = 0; j < expert_group_width / 16; ++j) {
    int r = j * 16 + lane / 4, c = warp * 8 + lane % 4;
    packed[(((group * (inputs / 16) + ib / 16 + warp) * (expert_group_width / 16) + j) * 32) + lane] =
        make_uint4(tile[r][c], tile[r + 8][c], tile[r][c + 4], tile[r + 8][c + 4]);
  }
}
__device__ __forceinline__ void f16_mma(float (&out)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                        uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
      : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__global__ void rotated_expert(K3 w, int inputs, RoutedWork* work, size_t stride, const ExpertRoutes* routes,
                               uint4* packed, bool down) {
  const int group = blockIdx.y;
  if (group >= routes->groups) return;
  const int expert = routes->expert[group], used = routes->count[group], ob = blockIdx.x * 128;
  constexpr int m = expert_group_width;

  __shared__ float* dst[m];
  __shared__ float peaks[m], tmp[m][128];
  int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
  if (tid < m) {
    if (tid < used) {
      int pair = routes->pairs[expert][routes->first[group] + tid];
      auto f = batch_row(work, pair / 8, stride);

      dst[tid] = f->projected + pair % 8 * 2304;
      peaks[tid] = f->peaks[down ? pair % 8 : 0];
    }
  }
  __syncthreads();
  auto words = reinterpret_cast<const uint32_t*>(w.codes + size_t(expert) * inputs * 2304 * 3 / 8);
  float accum[m / 16][2][4]{};
#pragma unroll 4
  for (int k = 0; k < inputs; k += 16) {
    size_t tile = (k / 16) * (2304 / 16) + (ob / 16) + warp;
    uint32_t bits = lane < 24 ? words[tile * 24 + lane] : 0;
    uint32_t b[4];
    decode_lane8(bits, lane, b);
#pragma unroll
    for (int j = 0; j < m / 16; ++j) {
      uint4 av = packed[(((group * (inputs / 16) + k / 16) * (expert_group_width / 16) + j) * 32) + lane];
      auto a0 = av.x, a1 = av.y, a2 = av.z, a3 = av.w;
      f16_mma(accum[j][0], a0, a1, a2, a3, b[0], b[1]);
      f16_mma(accum[j][1], a0, a1, a2, a3, b[2], b[3]);
    }
  }
  for (int j = 0; j < m / 16; ++j)
    for (int n = 0; n < 2; ++n)
      for (int z = 0; z < 4; ++z)
        tmp[j * 16 + lane / 4 + (z / 2) * 8][warp * 16 + n * 8 + (lane % 4) * 2 + z % 2] = accum[j][n][z];
  __syncthreads();
  const half* sv = static_cast<const half*>(w.svh) + expert * 2304 + ob;
  float factor = w.maxima ? w.maxima[expert] / w.denominator[0] : 1.f;
  for (int r = warp; r < used; r += 8) {
    float a[4];
    for (int j = 0; j < 4; ++j) a[j] = tmp[r][lane * 4 + j];
    H128Butterfly(a);
    for (int j = 0; j < 4; ++j) {
      int c = lane * 4 + j;
      float raw = factor != 0 ? bf(a[j] * 0.08838834764831845f * float(sv[c]) * __frcp_rn(factor)) : 0;
      if (w.maxima) raw *= ((peaks[r] * w.maxima[expert]) * __frcp_rn(1536.f * w.denominator[0]));
      dst[r][ob + c] = down ? raw : bf(raw);
    }
  }
}
// Round the transformed activation to FP16 and
// contract with the K3 codebook before restoring each output coordinate.
__global__ void rotate_decode_input(K3 w, int inputs, const RoutedWork* work, half* packed, bool down) {
  const int slot = blockIdx.y, expert = work->ids[slot];
  const int start = blockIdx.x * 128 + threadIdx.x * 4;
  const float* value = work->features + (down ? slot * inputs : 0) + start;
  const half* scales = static_cast<const half*>(w.suh) + expert * inputs + start;
  float a[4];
  for (int j = 0; j < 4; ++j) a[j] = value[j] * float(scales[j]);
  H128Butterfly(a);
  for (int j = 0; j < 4; ++j)
    packed[slot * inputs + start + j] = __float2half_rn(a[j] * 0.08838834764831845f);
}
__global__ void rotated_decode_expert(K3 w, int inputs, RoutedWork* work, const half* packed, bool down) {
  const int slot = blockIdx.y, expert = work->ids[slot], ob = blockIdx.x * 128;
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, inner = lane % 4 * 2;
  const auto* words = reinterpret_cast<const uint32_t*>(w.codes + size_t(expert) * inputs * 2304 * 3 / 8);
  const auto* x = reinterpret_cast<const half2*>(packed + slot * inputs + inner);
  float sum0 = 0.f, sum1 = 0.f;
#pragma unroll 4
  for (int k = 0; k < inputs; k += 16) {
    size_t tile = (k / 16) * (2304 / 16) + (ob / 16) + warp;
    uint32_t bits = lane < 24 ? words[tile * 24 + lane] : 0;
    uint32_t b[4];
    decode_lane8(bits, lane, b);
    const float2 a0 = __half22float2(x[k / 2]), a1 = __half22float2(x[k / 2 + 4]);
    const float2 b0 = __half22float2(half2_uint32(b[0]).as_half2);
    const float2 b1 = __half22float2(half2_uint32(b[1]).as_half2);
    const float2 b2 = __half22float2(half2_uint32(b[2]).as_half2);
    const float2 b3 = __half22float2(half2_uint32(b[3]).as_half2);
    sum0 = fmaf(a0.x, b0.x, sum0);
    sum0 = fmaf(a0.y, b0.y, sum0);
    sum0 = fmaf(a1.x, b1.x, sum0);
    sum0 = fmaf(a1.y, b1.y, sum0);
    sum1 = fmaf(a0.x, b2.x, sum1);
    sum1 = fmaf(a0.y, b2.y, sum1);
    sum1 = fmaf(a1.x, b3.x, sum1);
    sum1 = fmaf(a1.y, b3.y, sum1);
  }
  for (int mask = 2; mask; mask /= 2) {
    sum0 += __shfl_xor_sync(0xffffffff, sum0, mask);
    sum1 += __shfl_xor_sync(0xffffffff, sum1, mask);
  }
  __shared__ float transformed[128];
  if (!(lane % 4)) {
    transformed[warp * 16 + lane / 4] = sum0;
    transformed[warp * 16 + lane / 4 + 8] = sum1;
  }
  __syncthreads();
  if (warp != 0) return;
  float a[4];
  for (int j = 0; j < 4; ++j) a[j] = transformed[lane * 4 + j];
  H128Butterfly(a);
  const half* sv = static_cast<const half*>(w.svh) + expert * 2304 + ob;
  const float factor = w.maxima ? w.maxima[expert] / w.denominator[0] : 1.f;
  const float peak = work->peaks[down ? slot : 0];
  for (int j = 0; j < 4; ++j) {
    int c = lane * 4 + j;
    float raw = factor != 0 ? bf(a[j] * 0.08838834764831845f * float(sv[c]) * __frcp_rn(factor)) : 0;
    if (w.maxima) raw *= ((peak * w.maxima[expert]) * __frcp_rn(1536.f * w.denominator[0]));
    work->projected[slot * 2304 + ob + c] = down ? raw : bf(raw);
  }
}
__global__ void activate(RoutedWork* w, size_t stride) {
  w = batch_row(w, blockIdx.z, stride);
  int i = blockIdx.x * 128 + threadIdx.x, s = blockIdx.y;
  auto p = w->projected + s * 2304;
  w->features[s * 1152 + i] = bf(4 * tanhf(p[i] / 4) * sigmoid(p[i]) * (25 * tanhf(p[i + 1152] / 25)) * w->weights[s]);
}
__global__ void combine(RoutedWork* w, float* y, size_t stride) {
  w = batch_row(w, blockIdx.z, stride);
  y = batch_row(y, blockIdx.z, stride);
  int i = blockIdx.x * 128 + threadIdx.x;
  float sum = 0;
  for (int j = 0; j < 4; ++j) sum += w->projected[j * 2304 + i] + w->projected[(j + 4) * 2304 + i];
  y[i] = bf(sum);
}
constexpr size_t shared_bytes = 128 * 129 * sizeof(float);
}  // namespace
const void* Bindings::tensor(const std::string& name) const { return gpu.weights.data + model.tensors.at(name).offset; }
Matrix Bindings::matrix(const std::string& name) const {
  const auto& t = model.tensors.at(name);
  if (t.shape.size() != 2) throw std::runtime_error("expected matrix: " + name);
  Matrix w{tensor(name), nullptr, int(t.shape[0]), int(t.shape[1])};
  if (t.dtype == "F8_E4M3") {
    w.type = Matrix::FP8;
    w.scales = tensor(name + ".row_scale");
  } else if (t.dtype == "F32")
    w.type = Matrix::F32;
  else if (t.dtype != "BF16")
    throw std::runtime_error("invalid matrix dtype: " + name);
  return w;
}
Routed::Routed(const Bindings& b, int layer) {
  std::string prefix = "model.llm.layers." + std::to_string(layer) + ".mlp.";
  router = b.matrix(prefix + "gate.weight");
  bias = static_cast<const float*>(b.tensor(prefix + "gate.bias"));
  char shard[16];
  std::snprintf(shard, sizeof(shard), "layer-%02d.", layer);
  auto bind = [&](std::string family, std::string tag) {
    auto name = shard + family + ".";
    K3 w{static_cast<const std::byte*>(b.tensor(name + "codes")), b.tensor(name + "suh"), b.tensor(name + "svh"),
         nullptr, nullptr};
    if (layer < 20) {
      auto source = prefix + "experts." + tag + "_weight";
      w.maxima = static_cast<const float*>(b.tensor(source + "_amax"));
      w.denominator = static_cast<const float*>(b.tensor(source + "_outer_scale_denominator"));
    }
    return w;
  };
  gate = bind("gate_up", "w13");
  down = bind("down", "w2");
}
void initialize_operators() {
  check_cuda(cudaFuncSetAttribute(k3_tile<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
  check_cuda(cudaFuncSetAttribute(k3_tile<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
}
void project_forget_gain(Matrix forget, Matrix gain, const float* x, float* f, float* g, cudaStream_t stream) {
  if (forget.type != Matrix::BF16 || gain.type != Matrix::BF16 || forget.cols != 64 || gain.cols != 64 ||
      forget.rows != gain.rows)
    throw std::runtime_error("unsupported Inkling controller shape");
  project_forget_gain_kernel<<<(forget.rows + 31) / 32, 256, 0, stream>>>(forget, gain, x, f, g);
}
void project_controller_down(const Matrix (&weights)[3], const float* x, float* rank, cudaStream_t stream) {
  const ControllerDownWeights matrices{{controller_down_data(weights[0]), controller_down_data(weights[1]),
                                          controller_down_data(weights[2])}};
  project_controller_down_kernel<<<dim3(32, 3), 64, 0, stream>>>(matrices, x, rank);
}
void project_controller_down(Matrix weights, const float* x, float* rank, cudaStream_t stream) {
  const ControllerDownWeights matrices{{controller_down_data(weights), nullptr, nullptr}};
  project_controller_down_kernel<<<32, 64, 0, stream>>>(matrices, x, rank);
}
void project_controller_down_prefill(std::span<const Matrix> weights, const void* packed_input, float* rank, int rows,
                                     size_t stride, cudaStream_t stream) {
  if (weights.size() != 1 && weights.size() != 3)
    throw std::runtime_error("unsupported Inkling controller group");
  ControllerDownWeights matrices{};
  bool aligned = true;
  for (size_t i = 0; i < weights.size(); ++i) {
    matrices.data[i] = controller_down_data(weights[i]);
    aligned &= reinterpret_cast<uintptr_t>(matrices.data[i]) % alignof(uint4) == 0;
  }
  const auto* input = static_cast<const __nv_bfloat16*>(packed_input);
  auto launch = [&]<int tile_rows>() {
    const dim3 grid((rows + tile_rows - 1) / tile_rows, weights.size());
    if (aligned)
      controller_down_prefill<tile_rows, true><<<grid, 128, 0, stream>>>(matrices, input, rank, rows, stride);
    else
      controller_down_prefill<tile_rows, false><<<grid, 128, 0, stream>>>(matrices, input, rank, rows, stride);
  };
  // With only the FFN matrix, split the prompt into more independent blocks.
  if (weights.size() == 1)
    launch.template operator()<16>();
  else
    launch.template operator()<32>();
}
void project(Matrix w, const float* x, float* y, bool round_output, int rows, size_t stride, cudaStream_t stream,
             bool tensor, const void* packed_input) {
  if (tensor && rows >= 16 && w.rows >= 64 && w.type != Matrix::F32) {
    if (w.cols % 32) throw std::runtime_error("unaligned Inkling Tensor Core projection width");
    auto grid = dim3((w.rows + 127) / 128, (rows + 63) / 64);
    if (w.type == Matrix::FP8 && reinterpret_cast<uintptr_t>(w.data) % alignof(uint4) == 0) {
      if (packed_input)
        dense_prefill<true, true, true><<<grid, 256, 0, stream>>>(
            w, x, y, round_output, rows, stride, static_cast<const __nv_bfloat16*>(packed_input));
      else
        dense_prefill<true, true><<<grid, 256, 0, stream>>>(w, x, y, round_output, rows, stride, nullptr);
    } else if (w.type == Matrix::FP8)
      dense_prefill<true><<<grid, 256, 0, stream>>>(w, x, y, round_output, rows, stride, nullptr);
    else
      dense_prefill<false><<<grid, 256, 0, stream>>>(w, x, y, round_output, rows, stride, nullptr);
    return;
  }

  int lanes = w.rows >= 1024 ? (w.cols == 64 ? 8 : 16) : 32;
  project_kernel<<<dim3((w.rows * lanes + 255) / 256, rows), 256, 0, stream>>>(w, x, y, round_output, lanes, stride);
}
void project_vocab(Matrix w, const float* x, float* y, cudaStream_t stream) {
  if (w.type == Matrix::FP8 && w.cols == 2304 && reinterpret_cast<uintptr_t>(w.data) % alignof(uint32_t) == 0)
    project_fp8_head<<<(w.rows + 15) / 16, 256, 0, stream>>>(w, x, y);
  else
    project(w, x, y, true, 1, 0, stream);
}
void routed(const Routed& weights, const float* x, RoutedWork* work, float* y, RoutedCapture capture) {
  routed_batch(weights, x, work, y, 1, 0, nullptr, nullptr, false, nullptr, &capture);
}
void routed_batch(const Routed& weights, const float* x, RoutedWork* work, float* y, int tokens, size_t stride,
                  ExpertRoutes* routes, cudaStream_t stream, bool tensor, uint4* packed, const RoutedCapture* capture,
                  bool direct) {
  // The top-eight decision is discontinuous. Keep the reference FP32
  // reduction order on the stored router weights for every prefill backend.
  project(weights.router, x, work->scores, false, tokens, stride, stream);
  choose<<<tokens, 1, 0, stream>>>(work, weights.bias, stride);
  if (tokens > 1) {
    collect_routes<<<128, 128, 0, stream>>>(work, stride, tokens, routes);
    if (tensor)
      group_routes<expert_group_width><<<1, 128, 0, stream>>>(routes);
    else
      group_routes<4><<<1, 128, 0, stream>>>(routes);
  }
  auto apply = [&](K3 w, int inputs, const float* value, bool down) {
    int rows = down ? 8 : 1;
    bool nv = w.maxima != nullptr;
    row_peak<<<dim3(rows, 1, tokens), 128, 0, stream>>>(value, inputs, work->peaks, stride);
    quantize<<<dim3((inputs + 255) / 256, rows, tokens), 256, 0, stream>>>(value, inputs, work->peaks, nv,
                                                                           work->features, stride);
    if (tokens == 1 && direct) {
      // The route arena is idle for a single token and is rebuilt by the next batch.
      static_assert(sizeof(ExpertRoutes) >= 8 * 2304 * sizeof(half));
      auto* one_token = reinterpret_cast<half*>(routes);
      rotate_decode_input<<<dim3(inputs / 128, 8), 32, 0, stream>>>(w, inputs, work, one_token, down);
      rotated_decode_expert<<<dim3(18, 8), 256, 0, stream>>>(w, inputs, work, one_token, down);
    } else if (tokens == 1)
      k3_tile<1><<<dim3(18, 8), 256, shared_bytes, stream>>>(w, inputs, work, stride, nullptr, down);
    else if (tensor) {
      int groups = std::min(tokens * 8, 128 + tokens * 8 / expert_group_width);
      rotate_input<<<dim3(inputs / 128, groups), 256, 0, stream>>>(w, inputs, work, stride, routes, packed, down);
      rotated_expert<<<dim3(18, groups), 256, 0, stream>>>(w, inputs, work, stride, routes, packed, down);
    } else {
      int groups = std::min(tokens * 8, 128 + tokens * 2);
      k3_tile<4><<<dim3(18, groups), 256, shared_bytes, stream>>>(w, inputs, work, stride, routes, down);
    }
  };
  apply(weights.gate, 2304, x, false);
  if (capture)
    check_cuda(
        cudaMemcpyAsync(capture->gate, work->projected, sizeof(work->projected), cudaMemcpyDeviceToDevice, stream));
  activate<<<dim3(9, 8, tokens), 128, 0, stream>>>(work, stride);
  if (capture)
    check_cuda(
        cudaMemcpyAsync(capture->activated, work->features, sizeof(work->features), cudaMemcpyDeviceToDevice, stream));
  apply(weights.down, 1152, work->features, true);
  combine<<<dim3(18, 1, tokens), 128, 0, stream>>>(work, y, stride);
  check_cuda(cudaGetLastError());
}
}  // namespace inkling
