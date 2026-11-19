#pragma once

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

namespace sense {
inline constexpr int max_draft_tokens = 3;
inline constexpr int max_verify_rows = max_draft_tokens + 1;
inline constexpr int eos_message = 248044, eos_text = 248046;

inline bool is_eos(int token) { return token == eos_message || token == eos_text; }

struct GreedyRound {
  std::array<int, max_verify_rows> ids{};
  int emitted = 0, accepted = 0;
  bool eos = false;
};

// Adapted from Padra's MTP schedule (b1abeef, Apache-2.0). Each emitted
// token commits the verifier input that predicted it, including at EOS.
inline GreedyRound resolve_greedy_round(std::span<const int> proposed, std::span<const int> target,
                                       int remaining, bool suppress_eos) {
  if (proposed.size() > max_draft_tokens || target.size() != proposed.size() + 1 || remaining < 1)
    throw std::runtime_error("invalid SenseNova verifier shape or budget");
  GreedyRound result;
  for (size_t i = 0; i < target.size() && result.emitted < remaining; ++i) {
    int token = target[i];
    bool match = i < proposed.size() && token == proposed[i];
    result.ids[result.emitted++] = token;
    result.accepted += match;
    result.eos = !suppress_eos && is_eos(token);
    if (!match || result.eos) break;
  }
  return result;
}

inline int bound_draft_tokens(int depth, int remaining, int position, int capacity) {
  return std::max(0, std::min({depth, remaining - 1, capacity - position - 1}));
}
}  // namespace sense
