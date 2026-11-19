#pragma once

#include "mtp_schedule.h"
#include "session.cuh"

namespace sense {
struct TargetCheckpoint {
  float* recurrence;
  BF* history;

  explicit TargetCheckpoint(Storage& memory)
      : recurrence(memory.reserve<float>(gdn_visits * gdn_recurrence_elements)),
        history(memory.reserve<BF>(gdn_visits * gdn_history_elements)) {}

  void transfer(Session& target, bool restore) const {
    int offset = 0;
    for (const auto& visit : target.visits) {
      if (!visit.recurrence) continue;
      auto copy = [restore](auto* live, auto* saved, size_t elements) {
        check(cudaMemcpyAsync(restore ? live : saved, restore ? saved : live, elements * sizeof(*live),
                              cudaMemcpyDeviceToDevice));
      };
      copy(visit.recurrence, recurrence + offset * gdn_recurrence_elements, gdn_recurrence_elements);
      copy(visit.history, history + offset * gdn_history_elements, gdn_history_elements);
      ++offset;
    }
  }
};

// NInfer ReplaySSM (9005987, Apache-2.0) describes folding native transitions.
// SenseNova's tentative and live buffers swap on full acceptance. Both are owned
// by the Target arena, including when a verifier is destroyed after a swap.
struct TargetReplay {
  std::array<GdnReplaySlot, 56> slots{};
  static constexpr size_t record_row_bytes = (8192 + hidden) * sizeof(BF) + (2048 + 2 * 32) * sizeof(float);

  TargetReplay(Session& target, Storage& memory, int width) {
    auto* states = target.memory.reserve<float>(gdn_visits * gdn_recurrence_elements);
    const int rows = gdn_visits * width;
    auto* raw = memory.reserve<BF>(rows * 8192);
    auto* values = memory.reserve<BF>(rows * hidden);
    auto* keys = memory.reserve<float>(rows * 2048);
    auto* decay = memory.reserve<float>(rows * 32);
    auto* beta = memory.reserve<float>(rows * 32);
    int gdn = 0;
    for (size_t i = 0; i < target.visits.size(); ++i) {
      if (!target.visits[i].recurrence) continue;
      int row = gdn * width;
      slots[i] = {states + gdn * gdn_recurrence_elements,
                  {raw + row * 8192, values + row * hidden, keys + row * 2048,
                   decay + row * 32, beta + row * 32}};
      ++gdn;
    }
  }

  void commit(Session& target, int confirmed, int verified) {
    for (size_t i = 0; i < target.visits.size(); ++i) {
      auto& visit = target.visits[i];
      if (!visit.recurrence) continue;
      auto& slot = slots[i];
      if (confirmed == verified)
        std::swap(visit.recurrence, slot.tentative);
      else
        replay_gdn<<<1024, 128>>>(slot.record, visit.recurrence, confirmed);
      commit_convolution<<<32, 256>>>(slot.record.raw, visit.history, confirmed);
    }
    check(cudaGetLastError());
  }
};

struct TargetVerifier {
  Session& target;
  Storage memory;
  std::optional<TargetCheckpoint> checkpoint;
  std::optional<TargetReplay> replay;
  int width;
  BF *states, *logits;
  int* winners;
  HeadPeak* head_peaks;
  std::array<int, max_verify_rows> inputs{}, selected{};
  int first = 0, rows = 0;

  TargetVerifier(Session& target, int reserved_rows, bool use_replay = false)
      : target(target),
        width(checked_width(target, reserved_rows)),
        states(memory.reserve<BF>(width * hidden)), logits(memory.reserve<BF>(width * vocab)),
        winners(memory.reserve<int>(width)),
        head_peaks(use_replay ? memory.reserve<HeadPeak>(width * head_tiles) : nullptr) {
    if (use_replay) replay.emplace(target, memory, width);
    else checkpoint.emplace(memory);
  }

  static int checked_width(const Session& target, int width) {
    if (width < 2 || width > target.verify_rows) throw std::runtime_error("invalid verifier reservation");
    return width;
  }

  void run(int pending, std::span<const int> proposals, bool serial = false) {
    rows = 1 + int(proposals.size());
    first = target.pos;
    if (rows < 2 || rows > width || rows > target.capacity - first)
      throw std::runtime_error("verify round exceeds its reserved width or context");
    inputs[0] = pending;
    std::copy(proposals.begin(), proposals.end(), inputs.begin() + 1);
    if (checkpoint) checkpoint->transfer(target, false);
    if (serial) {
      if (!checkpoint) throw std::runtime_error("serial verification requires a full checkpoint");
      for (int row = 0; row < rows; ++row) {
        target.step(inputs[row], true);
        check(cudaMemcpyAsync(states + row * hidden, target.normalized, hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(logits + row * vocab, target.logits, vocab * sizeof(BF), cudaMemcpyDeviceToDevice));
        check(cudaMemcpyAsync(winners + row, target.winner, sizeof(int), cudaMemcpyDeviceToDevice));
      }
    } else {
      target.verify(std::span(inputs).first(rows), states, logits, winners,
                    replay ? replay->slots.data() : nullptr, head_peaks);
    }
    check(cudaMemcpy(selected.data(), winners, rows * sizeof(int), cudaMemcpyDeviceToHost));
  }

  GreedyRound commit(int remaining) {
    auto result = resolve_greedy_round(std::span(inputs).subspan(1, rows - 1),
                                       std::span(selected).first(rows), remaining, target.suppress_eos);
    if (replay) {
      replay->commit(target, result.emitted, rows);
      target.pos = first + result.emitted;
    } else if (result.emitted < rows) {
      // KV appends beyond this length are invisible and overwritten on reuse.
      // The recurrent state and convolution history must be restored explicitly.
      checkpoint->transfer(target, true);
      target.pos = first;
      for (int row = 0; row < result.emitted; ++row) target.step(inputs[row], false);
    }
    return result;
  }
};
}  // namespace sense
