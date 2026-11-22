#pragma once
#include <span>
#include <string_view>

#include "gem16/sampling.h"
#include "native_checkpoint.h"

namespace inkling {
constexpr int hidden_size = 2304, vocabulary = 200058;
enum class DecodeBackend { restored_k3, direct_k3 };
constexpr std::string_view decode_backend_name(DecodeBackend backend) {
  return backend == DecodeBackend::direct_k3 ? "direct-k3" : "restored-k3";
}
struct StartupMemory {
  size_t free_before_weights, free_after_weights, free_after_state, free_when_ready;
};
// Diagnostic consumers copy each device row before returning. The stream owns the logits.
using LogitObserver = void (*)(void*, const float*, cudaStream_t);
using ProgressObserver = void (*)(const void*, int);
class Session {
 public:
  Session(Checkpoint&, int capacity, bool enable_sampling = false, PrefillBackend backend = PrefillBackend::strict,
          DecodeBackend decode_backend = DecodeBackend::restored_k3);
  ~Session();
  StartupMemory startup_memory() const;
  void reset();
  // Consume the entire span atomically with respect to input validation.
  // Only its final token needs vocabulary projection.
  void prefill(std::span<const int> ids);
  // Abort only between completed microbatches. An interrupted request is reset.
  bool prefill_interruptible(std::span<const int> ids, bool (*cancel)(const void*), const void* context,
                             ProgressObserver progress = nullptr);
  // Project all rows of a normal multi-token prefill, outside performance measurements.
  void replay(std::span<const int> ids, LogitObserver observer, void* context);
  int next_id() const;
  int sample(const gem16::SamplingOptions& options, uint64_t output_index);
  // Device views of the last token. The visit trace must be enabled before prefill.
  const float* logits() const;
  const float* visit_trace() const;
  void enable_trace(bool);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}  // namespace inkling
