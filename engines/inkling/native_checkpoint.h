#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <cuda_runtime_api.h>

namespace inkling {
void check_cuda(cudaError_t status);
struct Tensor {
  size_t offset, bytes;
  std::vector<size_t> shape;
  std::string dtype;
};
struct Shard {
  std::unique_ptr<std::byte[]> data;
  size_t size, destination, payload_offset = 0;
};
std::string verified_tokenizer(const std::filesystem::path& directory);
struct Checkpoint {
  explicit Checkpoint(const std::filesystem::path& directory);
  std::vector<Shard> shards;
  std::map<std::string, Tensor> tensors;
  size_t weight_bytes = 0;
};
struct Visit {
  int layer, slots;
  size_t cache_offset;
};
enum class PrefillBackend { strict, tensor_k3 };
constexpr int prefill_rows = 1024;
constexpr int expert_group_width = 32;
constexpr int strict_prefill_rows = 64;
size_t prefill_frame_bytes(int capacity);
struct Plan {
  explicit Plan(int capacity, PrefillBackend backend = PrefillBackend::strict);
  int capacity, chunk_rows;
  PrefillBackend backend;
  std::array<Visit,48> visits;
  size_t cache_bytes = 0;
  // Three historical inputs for each of K, V and both post-sublayer convolutions.
  static constexpr size_t conv_bytes = 48 * 3 * (2*1024 + 2*2304) * sizeof(uint16_t);
  static constexpr size_t bank_per_row = 8 * 2304 * sizeof(float);
  size_t bank_bytes;
  size_t attention_partial_bytes() const { return ((size_t(capacity) + 127) / 128) * 3072 * sizeof(float); }
  size_t prefill_score_bytes() const {
    size_t row = size_t(capacity) * 24 * sizeof(float);
    return backend == PrefillBackend::strict ? row : std::max(size_t(32)<<20, row);
  }
  size_t prefill_partial_bytes() const {
    return backend == PrefillBackend::strict ? attention_partial_bytes() : std::max(size_t(32)<<20, attention_partial_bytes());
  }
  size_t packed_activation_bytes() const {
    if (backend == PrefillBackend::strict || chunk_rows == 1) return 0;
    int groups = std::min(chunk_rows * 8, 128 + chunk_rows * 8 / expert_group_width);
    return size_t(groups) * expert_group_width * 2304 * sizeof(uint16_t);
  }
  size_t work_bytes;
  static constexpr size_t desktop_reserve = 768 << 20;
  size_t state_bytes() const { return cache_bytes + conv_bytes + bank_bytes + work_bytes; }
};
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  DeviceBuffer(const DeviceBuffer&) = delete;
  ~DeviceBuffer() { if (data) cudaFree(data); }
  void allocate(size_t bytes);
  std::byte* data = nullptr;
};
struct Resident {
  Resident(Checkpoint& model, const Plan& plan);
  const Plan plan;
  DeviceBuffer weights, state;
  size_t free_before, free_after_weights, free_after_state;
};
}
