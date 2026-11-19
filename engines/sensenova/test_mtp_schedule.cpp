#include "mtp_schedule.h"
#include "mtp_lookup.h"

#include <iostream>

int main() try {
  using namespace sense;
  for (int depth = 0; depth <= max_draft_tokens; ++depth) {
    for (int reject = 0; reject <= depth; ++reject) {
      for (int terminal = -1; terminal <= depth; ++terminal) {
        for (int eos : {eos_message, eos_text}) {
          for (bool masked : {false, true}) {
            std::array<int, max_verify_rows> target{17, 21, 49, 99};
            auto proposed = target;
            if (terminal >= 0 && !masked) proposed[terminal] = target[terminal] = eos;
            if (reject < depth) proposed[reject] = 100 + reject;
            for (int budget = 1; budget <= max_verify_rows; ++budget) {
              auto result = resolve_greedy_round(std::span(proposed).first(depth),
                                                 std::span(target).first(depth + 1), budget, masked);
              int expected = std::min(budget, reject + 1);
              if (terminal >= 0 && !masked) expected = std::min(expected, terminal + 1);
              if (result.emitted != expected || result.accepted != std::min(expected, reject) ||
                  !std::equal(target.begin(), target.begin() + expected, result.ids.begin()) ||
                  result.eos != (!masked && terminal == expected - 1))
                throw std::runtime_error("greedy round differs from ordinary emission");
            }
          }
        }
      }
    }
    for (int free = 0; free <= 5; ++free) {
      for (int remaining = 1; remaining <= 5; ++remaining) {
        int proposals = bound_draft_tokens(depth, remaining, 128 - free, 128);
        if (proposals != std::max(0, std::min({depth, remaining - 1, free - 1})))
          throw std::runtime_error("draft budget or context boundary differs");
      }
    }
  }
  MtpLookup lookup(16);
  for (int token : {10, 20, 30, 40, 50, 60, 10, 20}) lookup.append(token);
  std::array<int, 2> continuation{};
  if (lookup.propose(30, 41, continuation) != 0 ||
      lookup.propose(30, 40, continuation) != 2 || continuation != std::array{50, 60})
    throw std::runtime_error("MTP lookup did not match the pending ID and first proposal");
  lookup.append(30);
  lookup.append(40);
  lookup.append(70);
  lookup.append(10);
  lookup.append(20);
  if (lookup.propose(30, 40, continuation) != 2 || continuation != std::array{70, 10})
    throw std::runtime_error("MTP lookup did not select the latest committed match");
  MtpLookup expired(4104);
  for (int token : {10, 20, 30, 40, 50, 60}) expired.append(token);
  for (int i = 0; i < 4096; ++i) expired.append(100);
  expired.append(10);
  expired.append(20);
  if (expired.propose(30, 40, continuation))
    throw std::runtime_error("MTP lookup read past its history window");
  std::cout << "Greedy MTP prefix, both EOS IDs, output limits and context limits passed for D0-D3.\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
