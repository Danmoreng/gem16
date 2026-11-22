#pragma once
#include <functional>
#include <optional>

#include "gem16/chat.h"
#include "session.h"
#include "tokenizer.h"

namespace inkling {
inline constexpr std::string_view profile_id = "inkling2-mini-k3";
bool selected(int argc, char** argv);
int chat_main(int argc, char** argv);
int server_main(int argc, char** argv);
struct Options {
  std::filesystem::path model;
  std::string name{profile_id}, host = "127.0.0.1", effort = "high";
  std::optional<std::string> message;
  int capacity = 65536, port = 8080, limit = 0;
  PrefillBackend prefill_backend = PrefillBackend::strict;
  DecodeBackend decode_backend = DecodeBackend::restored_k3;
  bool json = false, render_only = false;
  gem16::SamplingOptions sampling{.enabled = true, .penalties = {}};
};
Options parse_options(int argc, char** argv, bool server);
struct Request {
  std::vector<int> ids;
  int output;
  gem16::SamplingOptions sampling;
  bool stream = false, usage = false;
};
struct Runtime {
  explicit Runtime(const Options&);
  Request prepare(const std::vector<Message>&, std::string_view, int, gem16::SamplingOptions) const;
  Request parse(std::string_view body) const;
  gem16::ChatGenerationResponse generate(const Request&, const std::function<bool()>& cancelled,
                                         const std::function<bool(bool, std::string_view)>& emit);
  Options options;
  Tokenizer tokenizer;
  Checkpoint checkpoint;
  Session session;
};
}  // namespace inkling
