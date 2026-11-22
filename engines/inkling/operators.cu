#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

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
  int lane = threadIdx.x, group = nv ? 16 : 32;
  // A full warp participates even for a 16-value NVFP4 group.
  int at = blockIdx.y * width + blockIdx.x * group + lane % group;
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
  if (lane < group) out[at] = bf(inner);
}
// Reconstruct one 128 by 128 tile in shared memory, round at the same
// BF16 weight boundary as compact.py, then consume it in this same CTA.
__device__ __forceinline__ void restore_tile(float* tile, const std::byte* codes, int ib, int ob,
                                             const half* suh, const half* svh, float factor) {
  auto fixed = reinterpret_cast<int32_t*>(tile);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  // A warp owns 16 output columns and loads each 16x16 packed tile exactly once.
  // In the tensor-core swizzle each adjacent pair covers two input features.
  for (int tile_row = 0; tile_row < 8; ++tile_row) {
    const size_t index = size_t(ib / 16 + tile_row) * (2304 / 16) + ob / 16 + warp;
    auto words = reinterpret_cast<const uint32_t*>(codes) + index * 24;
    uint32_t word = lane < 24 ? words[lane] : 0;
#pragma unroll
    for (unsigned j = 0; j < 8; j += 2) {
      auto pair = __half22float2(DecodeAdjacentStates<3>(word, lane * 8 + j));
      int row = tile_row * 16 + (lane % 4) * 2 + (j & 2 ? 8 : 0);
      int col = warp * 16 + lane / 4 + (j & 4 ? 8 : 0);
      fixed[row * 129 + col] = __float2int_rn(pair.x * 0x1p17f);
      fixed[(row + 1) * 129 + col] = __float2int_rn(pair.y * 0x1p17f);
    }
  }
  __syncwarp();
  for (int column = warp * 16; column < (warp + 1) * 16; ++column) {
    int a[4];
    for (int j = 0; j < 4; ++j) a[j] = fixed[(lane * 4 + j) * 129 + column];
    H128Butterfly(a);
    for (int j = 0; j < 4; ++j) fixed[(lane * 4 + j) * 129 + column] = a[j];
  }
  __syncthreads();
  for (int row = warp; row < 128; row += 8) {
    int column_sums[4];
    bool bounded = true;
    for (int j = 0; j < 4; ++j) {
      column_sums[j] = fixed[row * 129 + lane * 4 + j];
      bounded &= abs(column_sums[j]) < (1 << 24);
    }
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
// One thread per expert builds a stable list of (row, top-8 slot) pairs.
// Group offsets are independent of scheduling and stay entirely on the device.
__global__ void group_routes(const RoutedWork* work, size_t stride, int rows, ExpertRoutes* routes) {
  __shared__ int counts[128];
  int expert = threadIdx.x, count = 0;
  for (int row = 0; row < rows; ++row) {
    auto ids = batch_row(work, row, stride)->ids;
    for (int slot = 0; slot < 8; ++slot)
      if (ids[slot] == expert) routes->pairs[expert][count++] = row * 8 + slot;
  }
  counts[expert] = (count + 3) / 4;
  __syncthreads();
  int offset = 0;
  for (int i = 0; i < expert; ++i) offset += counts[i];
  for (int i = 0; i < count; i += 4) {
    int group = offset + i / 4;
    routes->expert[group] = expert;
    routes->first[group] = i;
    routes->count[group] = min(4, count - i);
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
    values[0] = work->input + (down ? group * inputs : 0);
    outputs[0] = (down ? work->down : work->gate_up) + group * 2304;
    peak[0] = work->peaks[down ? group : 0];
  } else {
    if (group >= routes->groups) return;
    expert = routes->expert[group];
    count = routes->count[group];
    for (int j = 0; j < count; ++j) {
      int pair = routes->pairs[expert][routes->first[group] + j];
      auto item = batch_row(work, pair / 8, stride);
      values[j] = item->input + (down ? (pair % 8) * inputs : 0);
      outputs[j] = (down ? item->down : item->gate_up) + (pair % 8) * 2304;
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
    restore_tile(tile, codes, ib, ob, suh, svh, factor);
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
__global__ void activate(RoutedWork* w, size_t stride) {
  w = batch_row(w, blockIdx.z, stride);
  int i = blockIdx.x * 128 + threadIdx.x, s = blockIdx.y;
  auto p = w->gate_up + s * 2304;
  w->activated[s * 1152 + i] = bf(4 * tanhf(p[i] / 4) * sigmoid(p[i]) * (25 * tanhf(p[i + 1152] / 25)) * w->weights[s]);
}
__global__ void combine(RoutedWork* w, float* y, size_t stride) {
  w = batch_row(w, blockIdx.z, stride);
  y = batch_row(y, blockIdx.z, stride);
  int i = blockIdx.x * 128 + threadIdx.x;
  float sum = 0;
  for (int j = 0; j < 4; ++j) sum += w->down[j * 2304 + i] + w->down[(j + 4) * 2304 + i];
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
void project(Matrix w, const float* x, float* y, bool round_output, int rows, size_t stride, cudaStream_t stream) {
  int lanes = w.rows >= 1024 ? (w.cols == 64 ? 8 : 16) : 32;
  project_kernel<<<dim3((w.rows * lanes + 255) / 256, rows), 256, 0, stream>>>(w, x, y, round_output, lanes, stride);
}
void routed(const Routed& weights, const float* x, RoutedWork* work, float* y) {
  routed_batch(weights, x, work, y, 1, 0, nullptr);
}
void routed_batch(const Routed& weights, const float* x, RoutedWork* work, float* y, int tokens, size_t stride,
                  ExpertRoutes* routes, cudaStream_t stream) {
  project(weights.router, x, work->scores, false, tokens, stride, stream);
  choose<<<tokens, 1, 0, stream>>>(work, weights.bias, stride);
  if (tokens > 1) group_routes<<<1, 128, 0, stream>>>(work, stride, tokens, routes);
  auto apply = [&](K3 w, int inputs, const float* value, bool down) {
    int rows = down ? 8 : 1;
    bool nv = w.maxima != nullptr;
    row_peak<<<dim3(rows, 1, tokens), 128, 0, stream>>>(value, inputs, work->peaks, stride);
    quantize<<<dim3(inputs / (nv ? 16 : 32), rows, tokens), 32, 0, stream>>>(value, inputs, work->peaks, nv,
                                                                             work->input, stride);
    if (tokens == 1)
      k3_tile<1><<<dim3(18, 8), 256, shared_bytes, stream>>>(w, inputs, work, stride, nullptr, down);
    else {
      int groups = std::min(tokens * 8, 128 + tokens * 2);
      k3_tile<4><<<dim3(18, groups), 256, shared_bytes, stream>>>(w, inputs, work, stride, routes, down);
    }
  };
  apply(weights.gate, 2304, x, false);
  activate<<<dim3(9, 8, tokens), 128, 0, stream>>>(work, stride);
  apply(weights.down, 1152, work->activated, true);
  combine<<<dim3(18, 1, tokens), 128, 0, stream>>>(work, y, stride);
  check_cuda(cudaGetLastError());
}
}  // namespace inkling
