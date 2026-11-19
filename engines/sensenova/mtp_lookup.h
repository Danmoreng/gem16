#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace sense {
// A fixed-size index over the processed prompt and committed output. A lookup
// must match the two latest processed IDs, pending ID and first neural proposal.
class MtpLookup {
 public:
  explicit MtpLookup(int capacity)
      : tokens(capacity), previous(capacity, -1), heads(buckets, -1) {}

  void append(int token) {
    if (size >= int(tokens.size())) throw std::runtime_error("MTP lookup exceeds context capacity");
    tokens[size++] = token;
    if (size < 4) return;
    int end = size - 1;
    auto key = bucket(tokens[end - 3], tokens[end - 2], tokens[end - 1], tokens[end]);
    previous[end] = heads[key];
    heads[key] = end;
  }

  int propose(int pending, int first, std::span<int> output) const {
    if (size < 4 || output.empty()) return 0;
    int a = tokens[size - 2], b = tokens[size - 1];
    int earliest = std::max(3, size - lookback);
    for (int end = heads[bucket(a, b, pending, first)]; end >= earliest; end = previous[end]) {
      if (tokens[end - 3] != a || tokens[end - 2] != b || tokens[end - 1] != pending || tokens[end] != first)
        continue;
      int count = std::min(int(output.size()), size - end - 1);
      std::copy_n(tokens.data() + end + 1, count, output.data());
      return count;
    }
    return 0;
  }

 private:
  static constexpr int buckets = 1 << 15, lookback = 4096;
  static unsigned bucket(int a, int b, int c, int d) {
    uint64_t hash = uint64_t(a);
    for (int token : {b, c, d}) hash = (hash ^ uint64_t(token)) * 0x9e3779b185ebca87ULL;
    return unsigned(hash >> 49);
  }

  std::vector<int> tokens, previous, heads;
  int size = 0;
};
}  // namespace sense
