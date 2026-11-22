#pragma once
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
struct RoutedWork {
  alignas(16) uint16_t rotated[8 * 2304];
  int ids[8];
  float scores[128], weights[8], peaks[8];
  float input[8 * 2304], gate_up[8 * 2304], activated[8 * 1152], down[8 * 2304];
};
constexpr int expert_group_width = 32;
struct ExpertRoutes {
  int pairs[128][prefill_rows];  // Each token selects an expert at most once.
  int first[128 + prefill_rows * 8 / expert_group_width], count[128 + prefill_rows * 8 / expert_group_width];
  int expert[128 + prefill_rows * 8 / expert_group_width], groups;
};
void initialize_operators();
void project(Matrix matrix, const float* x, float* y, bool round_output = true, int rows = 1, size_t stride = 0,
             cudaStream_t stream = 0, bool tensor = false);
void routed(const Routed&, const float* x, RoutedWork*, float* y);
void routed_batch(const Routed&, const float* x, RoutedWork*, float* y, int rows, size_t stride, ExpertRoutes*,
                  cudaStream_t stream = 0, bool tensor = false);
}  // namespace inkling
