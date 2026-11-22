// Normalized 128-point Walsh-Hadamard transform. Each warp lane owns four
// contiguous values, so the local H4 resolves bits [1:0] and the shuffle
// stages resolve bits [6:2]. The transform is self-inverse after applying the
// 1/sqrt(128) normalization on both sides.
#include "cuda/trellis35/detail/h128_butterfly.cuh"

__device__ __forceinline__ void H128Warp(float (&values)[4]) {
  H128Butterfly(values);
#pragma unroll
  for (unsigned element = 0U; element < 4U; ++element) {
    values[element] *= kHadamardScale;
  }
}

__global__ void H128WarpDiagnosticKernel(const float* input, float* output,
                                         std::uint64_t vectors) {
  const unsigned warp = threadIdx.x >> 5U;
  const unsigned lane = threadIdx.x & 31U;
  const std::uint64_t vector =
      static_cast<std::uint64_t>(blockIdx.x) * 8U + warp;
  if (vector >= vectors) return;
  const std::uint64_t base = vector * 128U + lane * 4U;
  float values[4];
#pragma unroll
  for (unsigned element = 0U; element < 4U; ++element) {
    values[element] = input[base + element];
  }
  H128Warp(values);
#pragma unroll
  for (unsigned element = 0U; element < 4U; ++element) {
    output[base + element] = values[element];
  }
}
