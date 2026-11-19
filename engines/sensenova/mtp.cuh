#pragma once

#include <chrono>
#include <iostream>

#include "draft.cuh"
#include "mtp_lookup.h"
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

inline bool consume_mtp_lookup_option(int& argc, char**& argv, int depth) {
  if (argc < 2 || std::string_view(argv[1]) != "--mtp-text-lookup") return false;
  if (depth < 2) throw std::runtime_error("--mtp-text-lookup requires MTP depth 2 or 3");
  --argc;
  ++argv;
  return true;
}

struct MtpSession {
  using Clock = std::chrono::steady_clock;
  Session& target;
  Storage memory;
  DraftSession draft;
  TargetVerifier verifier;
  std::optional<MtpLookup> lookup;
  BF* prefill_hidden;
  int* proposal_ids;
  const BF* pending_hidden = nullptr;
  double priming_ms = 0, draft_ms = 0, verify_ms = 0, commit_ms = 0, draft_winner_wait_ms = 0;
  int rounds = 0, full = 0, verify_rows = 0, round_ids = 0, corrected = 0, bonus = 0, tails = 0;
  int replay_rounds = 0, replay_rows = 0, discarded_after_draft_eos = 0;
  int lookup_proposed = 0, lookup_accepted = 0;
  std::array<int, max_draft_tokens> proposed{}, reached{}, accepted{}, rejected{};

  MtpSession(Session& target, int width, bool text_lookup = false)
      : target(target), draft(target.model, target.capacity, target.decode_attention), verifier(target, width, true),
        prefill_hidden(memory.reserve<BF>(target.row_capacity * hidden)), proposal_ids(memory.reserve<int>(width - 1)) {
    if (text_lookup) lookup.emplace(target.capacity);
  }

  static double elapsed(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
  }

  void prime_prompt_rows(std::span<const int> prompt, int offset, int count) {
    bool last = offset + count == int(prompt.size());
    check(cudaDeviceSynchronize());
    auto start = Clock::now();
    if (lookup)
      for (int id : prompt.subspan(offset, count)) lookup->append(id);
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
    if (depth < 1 || depth >= verifier.width || depth >= target.capacity - target.pos)
      throw std::runtime_error("SenseNova draft depth exceeds the reserved verification span");
    std::array<int, max_draft_tokens> proposals{};
    auto start = Clock::now();
    int neural = lookup ? 1 : depth;
    draft.step(pending, pending_hidden, target.suppress_eos, proposal_ids);
    for (int i = 1; i < neural; ++i)
      draft.step_from_device(proposal_ids + i - 1, target.suppress_eos, proposal_ids + i);
    auto wait = Clock::now();
    check(cudaMemcpy(proposals.data(), proposal_ids, neural * sizeof(int), cudaMemcpyDeviceToHost));
    draft_winner_wait_ms += elapsed(wait, Clock::now());
    int count = neural;
    if (lookup && (target.suppress_eos || !is_eos(proposals[0])))
      count += lookup->propose(pending, proposals[0], std::span(proposals).subspan(1, depth - 1));
    // Only the prefix through the first draft EOS may reach verification.
    // Commit reconstructs the confirmed shifted K/V even if extra draft rows ran.
    if (!target.suppress_eos) {
      auto eos = std::find_if(proposals.begin(), proposals.begin() + count, is_eos);
      if (eos != proposals.begin() + count) count = int(eos - proposals.begin()) + 1;
    }
    discarded_after_draft_eos += std::max(0, neural - count);
    auto verified = Clock::now();
    draft_ms += elapsed(start, verified);
    verifier.run(pending, std::span(proposals).first(count));
    auto commit = Clock::now();
    verify_ms += elapsed(verified, commit);
    GreedyRound group = verifier.commit(remaining);
    commit_draft(group);
    if (lookup) {
      lookup->append(pending);
      for (int id : std::span(group.ids).first(group.emitted - 1)) lookup->append(id);
      lookup_proposed += count - neural;
      lookup_accepted += std::max(0, group.accepted - neural);
    }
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
              << " discarded_after_draft_eos=" << discarded_after_draft_eos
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
    if (lookup)
      std::cerr << "mtp_lookup_proposed=" << lookup_proposed << " lookup_accepted=" << lookup_accepted << '\n';
  }
};
}  // namespace sense
