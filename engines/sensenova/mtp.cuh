#pragma once

#include <chrono>
#include <iostream>

#include "draft.cuh"
#include "target_verify.cuh"

namespace sense {
inline int consume_mtp_option(int& argc, char**& argv, Precision precision) {
  if (argc < 2 || std::string_view(argv[1]) != "--mtp-draft-tokens") return 0;
  std::string_view mode = argc >= 3 ? argv[2] : "";
  if (mode.size() != 1 || mode[0] < '0' || mode[0] > '0' + max_draft_tokens)
    throw std::runtime_error("expected --mtp-draft-tokens 0, 1, 2 or 3");
  int depth = mode[0] - '0';
  argc -= 2;
  argv += 2;
  if (depth && precision != Precision::W4A8) throw std::runtime_error("SenseNova MTP requires W4A8");
  return depth;
}

struct MtpSession {
  using Clock = std::chrono::steady_clock;
  Session& target;
  Storage memory;
  DraftSession draft;
  TargetVerifier verifier;
  BF* prefill_hidden;
  const BF* pending_hidden = nullptr;
  double priming_ms = 0, draft_ms = 0, verify_ms = 0, commit_ms = 0, draft_winner_wait_ms = 0;
  int rounds = 0, full = 0, verify_rows = 0, round_ids = 0, corrected = 0, bonus = 0, tails = 0;
  int replay_rounds = 0, replay_rows = 0;
  std::array<int, max_draft_tokens> proposed{}, reached{}, accepted{}, rejected{};

  MtpSession(Session& target, int width)
      : target(target), draft(target.model, target.capacity, target.decode_attention), verifier(target, width, true),
        prefill_hidden(memory.reserve<BF>(target.row_capacity * hidden)) {}

  static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
  }

  void prime_prompt_rows(std::span<const int> prompt, int offset, int count) {
    bool last = offset + count == int(prompt.size());
    check(cudaDeviceSynchronize());
    auto start = Clock::now();
    target.capture_target_hidden(prefill_hidden, count);
    // The complete prompt is available, so the first ID of the next chunk can
    // be paired with the final hidden of this chunk before scratch is reused.
    draft.prime(prompt.subspan(offset + 1, count - int(last)), prefill_hidden);
    pending_hidden = prefill_hidden + (count - 1) * hidden;
    check(cudaDeviceSynchronize());
    priming_ms += elapsed(start, Clock::now());
  }

  // Draft KV is one shifted row behind target KV at each confirmed boundary.
  void commit_draft(const GreedyRound& group) {
    draft.pos = verifier.first;
    draft.prime(std::span(group.ids).first(group.emitted - 1), verifier.states);
    pending_hidden = verifier.states + (group.emitted - 1) * hidden;
  }

  GreedyRound round(int pending, int depth, int remaining) {
    if (!pending_hidden || draft.pos != target.pos - 1)
      throw std::runtime_error("SenseNova draft is not aligned with the confirmed target prefix");
    std::array<int, max_draft_tokens> proposals{};
    auto start = Clock::now();
    int token = pending, count = 0;
    const BF* previous_hidden = pending_hidden;
    while (count < depth) {
      draft.step(token, previous_hidden, target.suppress_eos);
      auto wait = Clock::now();
      check(cudaMemcpy(&token, draft.winner, sizeof(token), cudaMemcpyDeviceToHost));
      draft_winner_wait_ms += elapsed(wait, Clock::now());
      proposals[count++] = token;
      if (!target.suppress_eos && is_eos(token)) break;
      previous_hidden = draft.normalized;
    }
    auto verified = Clock::now();
    draft_ms += elapsed(start, verified);
    verifier.run(pending, std::span(proposals).first(count));
    auto commit = Clock::now();
    verify_ms += elapsed(verified, commit);
    GreedyRound group = verifier.commit(remaining);
    commit_draft(group);
    check(cudaDeviceSynchronize());
    commit_ms += elapsed(commit, Clock::now());

    ++rounds;
    verify_rows += count + 1;
    round_ids += group.emitted;
    if (group.emitted < count + 1) {
      ++replay_rounds;
      replay_rows += group.emitted;
    }
    for (int i = 0; i < count; ++i) {
      ++proposed[i];
      if (i < group.emitted) ++reached[i];
      if (i < group.accepted) ++accepted[i];
    }
    if (group.accepted == count) ++full;
    if (group.emitted > group.accepted) {
      if (group.accepted == count) {
        ++bonus;
      } else {
        ++corrected;
        ++rejected[group.accepted];
      }
    }
    return group;
  }

  void report(int depth) const {
    std::cerr << "mtp_rounds=" << rounds << " full=" << full << " verify_rows=" << verify_rows
              << " round_ids=" << round_ids << " correction_ids=" << corrected << " bonus_ids=" << bonus
              << " ordinary_tail_ids=" << tails
              << " emitted_per_round=" << (rounds ? double(round_ids) / rounds : 0);
    for (int i = 0; i < depth; ++i)
      std::cerr << " proposed_d" << i + 1 << '=' << proposed[i] << " accepted_d" << i + 1 << '=' << accepted[i]
                << " rejected_d" << i + 1 << '=' << rejected[i]
                << " reached_d" << i + 1 << '=' << reached[i]
                << " acceptance_given_reached_d" << i + 1 << '=' << (reached[i] ? double(accepted[i]) / reached[i] : 0);
    std::cerr << "\nmtp_priming_ms=" << priming_ms << " draft_ms=" << draft_ms << " verify_ms=" << verify_ms
              << " commit_ms=" << commit_ms << " draft_winner_wait_ms=" << draft_winner_wait_ms << '\n';
    std::cerr << "mtp_record_bytes=" << TargetReplay::record_row_bytes * gdn_visits * verify_rows
              << " replay_rounds=" << replay_rounds << " replay_rows=" << replay_rows
              << " replay_state_read_write_bytes=" << 2ULL * gdn_visits * gdn_recurrence_elements * sizeof(float) * replay_rounds
              << '\n';
  }
};
}  // namespace sense
