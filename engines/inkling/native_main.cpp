#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "session.h"
#include "tokenizer.h"
#include "util/json.h"

namespace {
int integer(std::string_view text) {
  int value;
  auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("invalid integer");
  return value;
}
}  // namespace
int main(int argc, char** argv) try {
  if (argc == 3 && std::string_view(argv[1]) == "tokenize") {
    // Bounded JSON-lines diagnostic for comparison with the pinned HF tokenizer.
    inkling::Tokenizer tokenizer(argv[2]);
    std::string line;
    for (char ch; std::cin.get(ch);) {
      if (ch != '\n') {
        if (line.size() >= (16u << 20)) throw std::runtime_error("input line too long");
        line.push_back(ch);
        continue;
      }
      auto input = gem16::json::Parse(line);
      if (!input.ok()) throw std::runtime_error("invalid JSON line");
      auto& data = input.value();
      std::vector<int> ids;
      if (data.is_string())
        ids = tokenizer.encode(data.as_string());
      else {
        std::vector<inkling::Message> messages;
        for (auto& m : data.as_object().at("messages").as_array()) {
          auto reasoning = m.find("reasoning_content");
          messages.push_back({m.as_object().at("role").as_string(), m.as_object().at("content").as_string(),
                              reasoning ? reasoning->as_string() : ""});
        }
        auto effort = data.find("reasoning_effort");
        ids = tokenizer.chat(messages, effort ? effort->as_string() : "high");
      }
      std::cout << '[';
      for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
      std::cout << "]\n";
      line.clear();
    }
    if (!line.empty() || !std::cin.eof()) throw std::runtime_error("incomplete JSON line");
    return 0;
  }
  bool tensor = false;
  auto decode = inkling::DecodeBackend::restored_k3;
  while (argc > 3) {
    const std::string_view flag = argv[argc - 1];
    if (flag == "--tensor-prefill" && !tensor)
      tensor = true;
    else if (flag == "--direct-k3-decode" && decode == inkling::DecodeBackend::restored_k3)
      decode = inkling::DecodeBackend::direct_k3;
    else
      break;
    --argc;
  }
  auto backend = tensor ? inkling::PrefillBackend::tensor_k3 : inkling::PrefillBackend::strict;
  if (argc < 4)
    throw std::runtime_error(
        "usage: inkling-run inspect|load CHECKPOINT CAPACITY\n"
        "       inkling-run generate CHECKPOINT CAPACITY NEW_TOKENS ID [ID ...] [--tensor-prefill] "
        "[--direct-k3-decode]");
  std::string_view mode = argv[1];
  int capacity = integer(argv[3]);
  inkling::Plan plan(capacity, backend);
  std::vector<int> ids;
  int steps = 0;
  if (mode == "generate") {
    if (argc < 6) throw std::runtime_error("generation needs a nonempty prompt");
    steps = integer(argv[4]);
    if (steps < 1 || steps > capacity) throw std::runtime_error("generation exceeds capacity");
    int budget = capacity - steps + 1;
    auto append = [&](int id) {
      if (id < 0 || id >= inkling::vocabulary) throw std::runtime_error("invalid Inkling token ID");
      if (ids.size() == size_t(budget)) throw std::runtime_error("generation exceeds capacity");
      ids.push_back(id);
    };
    if (argc == 6 && std::string_view(argv[5]) == "-") {
      for (;;) {
        std::cin >> std::ws;
        if (std::cin.eof()) break;
        int id;
        if (!(std::cin >> id)) throw std::runtime_error("malformed prompt token ID");
        append(id);
      }
    } else {
      for (int i = 5; i < argc; ++i) append(integer(argv[i]));
    }
    if (ids.empty()) throw std::runtime_error("empty Inkling prompt");
  } else if ((mode != "inspect" && mode != "load") || argc != 4)
    throw std::runtime_error("invalid mode or arguments");
  inkling::Checkpoint model(argv[2]);
  if (mode == "generate") {
    inkling::Session session(model, capacity, false, backend, decode);
    session.prefill(ids);
    for (int i = 0; i < steps; ++i) {
      int id = session.next_id();
      std::cout << id << '\n';
      if (id == 200006 || i + 1 == steps) break;
      session.prefill(std::span(&id, 1));
    }
    return 0;
  }
  std::cout << "tensors=" << model.tensors.size() << " weight_bytes=" << model.weight_bytes
            << " visits=" << plan.visits.size() << " int8_kv_bytes=" << plan.cache_bytes
            << " conv_bytes=" << plan.conv_bytes << " bank_bytes=" << plan.bank_bytes
            << " workspace_bytes=" << plan.work_bytes << " desktop_reserve_bytes=" << plan.desktop_reserve
            << " decode_backend=" << inkling::decode_backend_name(decode) << '\n';
  if (mode == "load") {
    inkling::Session session(model, capacity, false, backend, decode);
    auto memory = session.startup_memory();
    std::cout << "free_before=" << memory.free_before_weights << " free_after_weights=" << memory.free_after_weights
              << " free_after_state=" << memory.free_after_state << " free_when_ready=" << memory.free_when_ready
              << '\n';
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
