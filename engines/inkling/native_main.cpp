#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "session.h"

namespace {
int integer(std::string_view text) {
  int value;
  auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (ec != std::errc{} || end != text.data() + text.size()) throw std::runtime_error("invalid integer");
  return value;
}
}  // namespace
int main(int argc, char** argv) try {
  if (argc < 4)
    throw std::runtime_error(
        "usage: inkling-run inspect|load CHECKPOINT CAPACITY\n"
        "       inkling-run generate CHECKPOINT CAPACITY NEW_TOKENS ID [ID ...]");
  std::string_view mode = argv[1];
  int capacity = integer(argv[3]);
  inkling::Plan plan(capacity);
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
    inkling::Session session(model, capacity);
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
            << " workspace_bytes=" << plan.work_bytes << " desktop_reserve_bytes=" << plan.desktop_reserve << '\n';
  if (mode == "load") {
    inkling::Session session(model, capacity);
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
