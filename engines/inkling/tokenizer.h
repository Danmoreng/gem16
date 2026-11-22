#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace inkling {
struct Message {
  std::string role, content, reasoning;
};
class Tokenizer {
 public:
  explicit Tokenizer(const std::filesystem::path& checkpoint);
  ~Tokenizer();
  std::vector<int> encode(std::string_view text) const;
  std::vector<int> chat(const std::vector<Message>& messages, std::string_view effort) const;
  std::string_view piece(int id) const;
  size_t max_piece_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl;
};
}  // namespace inkling
