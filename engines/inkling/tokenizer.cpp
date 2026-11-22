#define PCRE2_CODE_UNIT_WIDTH 8
#include "tokenizer.h"

#include <pcre2.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include "native_checkpoint.h"
#include "util/json.h"

namespace inkling {
namespace {
using Pcre = std::unique_ptr<pcre2_code, decltype(&pcre2_code_free)>;
using Match = std::unique_ptr<pcre2_match_data, decltype(&pcre2_match_data_free)>;
using Value = gem16::json::Value;
uint64_t pair_key(int left, int right) { return (uint64_t(left) << 32) | uint32_t(right); }
std::string raw_bytes(std::string_view spelling, const std::array<int, 512>& reverse) {
  std::string result;
  for (size_t i = 0; i < spelling.size();) {
    int cp = static_cast<unsigned char>(spelling[i++]);
    if (cp >= 128) {
      if (i == spelling.size() || cp >= 224) throw std::runtime_error("invalid byte alphabet");
      cp = ((cp & 31) << 6) | (spelling[i++] & 63);
    }
    if (cp >= int(reverse.size()) || reverse[cp] < 0) throw std::runtime_error("unknown byte alphabet");
    result.push_back(char(reverse[cp]));
  }
  return result;
}
struct Merge {
  int rank, id;
};
struct Node {
  int id, next, prev;
};
struct Entry {
  int rank, left, right, merged;
  bool operator<(const Entry& other) const { return rank != other.rank ? rank > other.rank : left > other.left; }
};
}  // namespace
struct Tokenizer::Impl {
  std::unordered_map<std::string, int> vocab, specials;
  std::unordered_map<uint64_t, Merge> merges;
  std::vector<std::string> pieces;
  size_t max_piece = 0;
  std::array<int, 256> single{};
  Pcre regex{nullptr, pcre2_code_free};
  Impl(const std::filesystem::path& checkpoint) : pieces(200058) {
    auto parsed = gem16::json::Parse(verified_tokenizer(checkpoint));
    if (!parsed.ok()) throw std::runtime_error("invalid pinned tokenizer JSON");
    const auto& root = parsed.value().as_object();
    const auto& model = root.at("model").as_object();
    const auto& vocabulary = model.at("vocab").as_object();
    const auto& pattern = root.at("pre_tokenizer")
                              .as_object()
                              .at("pretokenizers")
                              .as_array()[0]
                              .as_object()
                              .at("pattern")
                              .as_object()
                              .at("Regex")
                              .as_string();
    int error;
    PCRE2_SIZE where;
    regex.reset(pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.data()), pattern.size(), PCRE2_UTF | PCRE2_UCP,
                              &error, &where, nullptr));
    if (!regex) throw std::runtime_error("invalid pinned tokenizer expression");
    std::array<int, 512> reverse;
    reverse.fill(-1);
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
      bool literal = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
      reverse[literal ? b : extra++] = b;
    }
    vocab.reserve(vocabulary.size());
    for (auto& [word, id] : vocabulary) {
      auto raw = raw_bytes(word, reverse);
      int n = id.as_integer();
      max_piece = std::max(max_piece, raw.size());
      pieces.at(n) = raw;
      vocab.emplace(std::move(raw), n);
    }
    for (int b = 0; b < 256; ++b) single[b] = vocab.at(std::string(1, char(b)));
    const auto& pairs = model.at("merges").as_array();
    merges.reserve(pairs.size());
    int rank = 0;
    for (const auto& item : pairs) {
      const auto& pair = item.as_array();
      auto left = raw_bytes(pair[0].as_string(), reverse), right = raw_bytes(pair[1].as_string(), reverse);
      merges.emplace(pair_key(vocab.at(left), vocab.at(right)), Merge{rank++, vocab.at(left + right)});
    }
    for (const auto& item : root.at("added_tokens").as_array()) {
      const auto& obj = item.as_object();
      int id = obj.at("id").as_integer();
      auto word = obj.at("content").as_string();
      specials.emplace(word, id);
      pieces.at(id) = word;
    }
  }
  void bpe(std::string_view word, std::vector<int>& ids) const {
    auto direct = vocab.find(std::string(word));
    if (direct != vocab.end()) {
      ids.push_back(direct->second);
      return;
    }
    std::vector<Node> nodes(word.size());
    std::priority_queue<Entry> queue;
    for (int i = 0; i < int(nodes.size()); ++i)
      nodes[i] = {single[static_cast<unsigned char>(word[i])], i + 1 == int(nodes.size()) ? -1 : i + 1, i - 1};
    auto enqueue = [&](int l) {
      if (l < 0 || nodes[l].next < 0) return;
      int r = nodes[l].next;
      auto it = merges.find(pair_key(nodes[l].id, nodes[r].id));
      if (it != merges.end()) queue.push({it->second.rank, l, r, it->second.id});
    };
    for (int i = 0; i < int(nodes.size()); ++i) enqueue(i);
    while (!queue.empty()) {
      auto e = queue.top();
      queue.pop();
      auto& l = nodes[e.left];
      auto& r = nodes[e.right];
      if (l.next != e.right || l.id < 0 || r.id < 0) continue;
      auto it = merges.find(pair_key(l.id, r.id));
      if (it == merges.end() || it->second.rank != e.rank) continue;
      l.id = e.merged;
      l.next = r.next;
      r.id = -1;
      if (l.next >= 0) nodes[l.next].prev = e.left;
      enqueue(l.prev);
      enqueue(e.left);
    }
    for (int i = 0; i >= 0; i = nodes[i].next) ids.push_back(nodes[i].id);
  }
  void ordinary(std::string_view text, pcre2_match_data* match, std::vector<int>& ids) const {
    size_t offset = 0;
    while (offset < text.size()) {
      int n = pcre2_match(regex.get(), reinterpret_cast<PCRE2_SPTR>(text.data()), text.size(), offset,
                          PCRE2_ANCHORED | (offset ? PCRE2_NO_UTF_CHECK : 0), match, nullptr);
      if (n < 0) throw std::runtime_error("invalid UTF-8 or tokenizer match limit reached");
      auto span = pcre2_get_ovector_pointer(match);
      if (span[0] != offset || span[1] <= offset) throw std::runtime_error("incomplete tokenizer match");
      bpe(text.substr(offset, span[1] - offset), ids);
      offset = span[1];
    }
  }
};
Tokenizer::Tokenizer(const std::filesystem::path& p) : impl(std::make_unique<Impl>(p)) {}
Tokenizer::~Tokenizer() = default;
size_t Tokenizer::max_piece_bytes() const { return impl->max_piece; }
std::string_view Tokenizer::piece(int id) const { return impl->pieces.at(id); }
std::vector<int> Tokenizer::encode(std::string_view text) const {
  if (text.size() > (16u << 20)) throw std::runtime_error("tokenizer input exceeds 16 MiB");
  Match match{pcre2_match_data_create_from_pattern(impl->regex.get(), nullptr), pcre2_match_data_free};
  if (!match) throw std::bad_alloc();
  std::vector<int> ids;
  size_t start = 0, find = 0;
  while ((find = text.find("<|", find)) != text.npos) {
    auto window = text.substr(find, 40);
    auto end = window.find("|>", 2);
    if (end == window.npos) {
      find += 2;
      continue;
    }
    auto key = std::string(window.substr(0, end + 2));
    auto it = impl->specials.find(key);
    if (it == impl->specials.end()) {
      find += 2;
      continue;
    }
    impl->ordinary(text.substr(start, find - start), match.get(), ids);
    ids.push_back(it->second);
    start = find += key.size();
  }
  impl->ordinary(text.substr(start), match.get(), ids);
  return ids;
}
std::vector<int> Tokenizer::chat(const std::vector<Message>& messages, std::string_view effort) const {
  const std::map<std::string_view, std::string_view> levels = {{"none", "0"},     {"minimal", "0.1"}, {"low", "0.2"},
                                                               {"medium", "0.7"}, {"high", "0.9"},    {"xhigh", "0.99"},
                                                               {"max", "0.99"}};
  const auto level = levels.find(effort);
  if (level == levels.end() || messages.empty()) throw std::runtime_error("invalid effort or empty messages");
  std::string text;
  bool emitted = false;
  auto control = [&] {
    text += "<|message_system|><|content_text|>Thinking effort level: ";
    text += level->second;
    text += "<|end_message|>";
    emitted = true;
  };
  for (const auto& m : messages) {
    if (m.role != "system" && m.role != "user" && m.role != "assistant")
      throw std::runtime_error("unsupported Inkling text role");
    if (m.role != "system" && !emitted) control();
    const std::string role = m.role == "assistant" ? "<|message_model|>" : "<|message_" + m.role + "|>";
    if (m.role == "assistant" && !m.reasoning.empty())
      text += role + "<|content_thinking|>" + m.reasoning + "<|end_message|>";
    if (m.role != "assistant" || m.reasoning.empty() || !m.content.empty())
      text += role + "<|content_text|>" + m.content + "<|end_message|>";
    if (m.role == "assistant") text += "<|content_model_end_sampling|>";
  }
  if (!emitted) control();
  return encode(text);
}
}  // namespace inkling
