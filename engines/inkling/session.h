#pragma once
#include <span>

#include "native_checkpoint.h"

namespace inkling {
constexpr int hidden_size = 2304, vocabulary = 200058;
struct StartupMemory {
  size_t free_before_weights, free_after_weights, free_after_state, free_when_ready;
};
class Session {
 public:
  Session(Checkpoint&, int capacity);
  ~Session();
  StartupMemory startup_memory() const;
  void reset();
  // Consume the entire span atomically with respect to input validation.
  // Only its final token needs vocabulary projection.
  void prefill(std::span<const int> ids);
  int next_id() const;
  // Device views of the last token. The visit trace must be enabled before prefill.
  const float* logits() const;
  const float* visit_trace() const;
  void enable_trace(bool);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}  // namespace inkling
