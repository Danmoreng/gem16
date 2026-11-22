#pragma once
#include <span>

#include "native_checkpoint.h"

namespace inkling {
// Views are bound once while constructing a session.
struct Matrix {
  const void* data = nullptr;
  const void* scales = nullptr;
  int rows = 0, cols = 0;
  enum Type { BF16, FP8, F32 } type = BF16;
};
struct Bindings {
  const Checkpoint& model;
  const Resident& gpu;
  const void* tensor(const std::string& name) const;
  Matrix matrix(const std::string& name) const;
};
struct K3 {
  const std::byte* codes;
  const void* suh;
  const void* svh;
  const float* maxima;
  const float* denominator;
};
struct Routed {
  Routed(const Bindings&, int layer);
  Matrix router;
  const float* bias;
  K3 gate, down;
};
struct alignas(16) RoutedWork {
  int ids[8];
  float scores[128], weights[8], peaks[8];
  // Each projection consumes the previous phase before reusing its output.
  // features holds one 2304-wide input or eight 1152-wide activated experts.
  float features[8 * 1152], projected[8 * 2304];
};
struct ExpertRoutes {
  int lengths[128];
  int pairs[128][prefill_rows];  // Each token selects an expert at most once.
  int first[128 + prefill_rows * 8 / expert_group_width], count[128 + prefill_rows * 8 / expert_group_width];
  int expert[128 + prefill_rows * 8 / expert_group_width], groups;
};
void initialize_operators();
void project_forget_gain(Matrix forget, Matrix gain, const float* x, float* f, float* g, cudaStream_t stream);
void project_controller_down(const Matrix (&weights)[3], const float* x, float* rank, cudaStream_t stream);
void project_controller_down(Matrix weights, const float* x, float* rank, cudaStream_t stream);
void project_controller_down_prefill(std::span<const Matrix> weights, const void* packed_input, float* rank, int rows,
                                     size_t stride, cudaStream_t stream);
// The optional BF16 input has contiguous rows of matrix.cols elements.
void project(Matrix matrix, const float* x, float* y, bool round_output = true, int rows = 1, size_t stride = 0,
             cudaStream_t stream = 0, bool tensor = false, const void* packed_input = nullptr);
void project_vocab(Matrix matrix, const float* x, float* y, cudaStream_t stream);
struct RoutedCapture {
  float* gate;
  float* activated;
};
void routed(const Routed&, const float* x, RoutedWork*, float* y, RoutedCapture);
void routed_batch(const Routed&, const float* x, RoutedWork*, float* y, int rows, size_t stride, ExpertRoutes*,
                  cudaStream_t stream = 0, bool tensor = false, uint4* packed = nullptr,
                  const RoutedCapture* capture = nullptr, bool direct = false);
}  // namespace inkling
