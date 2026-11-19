#pragma once

#include "draft.cuh"
#include "session.cuh"

namespace sense {
inline int read_winner(const int* device) {
  int id;
  check(cudaMemcpy(&id, device, sizeof(id), cudaMemcpyDeviceToHost));
  return id;
}

inline void check_draft_priming(const Model& model) {
  constexpr std::array<int, 11> ids{12, 412, 6991, 135, 2413, 6173, 631, 241, 7569, 201, 197};
  Storage scratch;
  BF* capture = scratch.reserve<BF>(ids.size() * hidden);
  Session target(model, ids.size(), Precision::W4A8, ids.size());
  DraftSession whole(model, ids.size() + 2, DecodeAttention::Reference);
  DraftSession chunked(model, ids.size() + 2, DecodeAttention::Reference);

  target.prefill(ids, true);
  int current = read_winner(target.winner);
  target.capture_target_hidden(capture, ids.size());
  whole.prime(std::span(ids).subspan(1), capture);
  whole.step(current, capture + (ids.size() - 1) * hidden, true);

  int offset = 0;
  Session chunk_target(model, ids.size(), Precision::W4A8, ids.size());
  for (int count : {3, 1, 5, 2}) {
    bool last = offset + count == int(ids.size());
    if (count == 1) chunk_target.prompt_step(ids[offset], last);
    else chunk_target.prefill(std::span(ids).subspan(offset, count), last);
    chunk_target.capture_target_hidden(capture, count);
    chunked.prime(std::span(ids).subspan(offset + 1, count - int(last)), capture);
    if (last) chunked.step(read_winner(chunk_target.winner), capture + (count - 1) * hidden, true);
    offset += count;
  }

  auto equal = [](const BF* a, const BF* b, size_t size) {
    std::vector<BF> x(size), y(size);
    check(cudaMemcpy(x.data(), a, size * sizeof(BF), cudaMemcpyDeviceToHost));
    check(cudaMemcpy(y.data(), b, size * sizeof(BF), cudaMemcpyDeviceToHost));
    return x == y;
  };
  auto compare_drafts = [&](int position) {
    if (chunked.pos != position || whole.pos != position ||
        read_winner(whole.winner) != read_winner(chunked.winner) ||
        !equal(whole.key, chunked.key, position * 1024) || !equal(whole.value, chunked.value, position * 1024) ||
        !equal(whole.normalized, chunked.normalized, hidden) || !equal(whole.logits, chunked.logits, vocab))
      throw std::runtime_error("SenseNova MTP priming or device draft differs");
  };
  if (current != read_winner(chunk_target.winner)) throw std::runtime_error("MTP prompt winners differ");
  compare_drafts(ids.size());
  std::cout << "Exact draft K/V, final hidden and logits after full and unequal-chunk priming.\n";
  for (int i = 1; i <= 2; ++i) {
    whole.step(read_winner(whole.winner), whole.normalized, true);
    chunked.step_from_device(chunked.winner, true, chunked.winner);
    compare_drafts(ids.size() + i);
  }
  std::cout << "Device ID chain matches the host chain through the third proposal.\n";
}

// Binary trace for the independent CPU oracle. Each row starts with seven int32s,
// followed by the BF16 tensors in the order below.
inline void dump_draft_trace(const Model& model) {
  constexpr std::array<int, 4> ids{12, 412, 6991, 135};
  Session target(model, ids.size(), Precision::W4A8);
  constexpr int trace_rows = ids.size() + 2;
  DraftSession draft(model, trace_rows, DecodeAttention::Reference);
  Storage scratch;
  BF* target_capture = scratch.reserve<BF>(hidden);
  BF* draft_capture = scratch.reserve<BF>(hidden);
  int current = 0, target_next = 0;
  std::vector<BF> host(vocab);
  auto dump = [&](const BF* tensor, int count) {
    check(cudaMemcpy(host.data(), tensor, count * sizeof(BF), cudaMemcpyDeviceToHost));
    std::cout.write(reinterpret_cast<const char*>(host.data()), count * sizeof(BF));
  };
  for (int row = 0; row < trace_rows; ++row) {
    bool from_target = row < int(ids.size());
    if (from_target) {
      target.step(ids[row], true);
      target.capture_target_hidden(target_capture, 1);
      target_next = read_winner(target.winner);
      current = row + 1 < int(ids.size()) ? ids[row + 1] : target_next;
    }
    int pos = draft.pos;
    if (!from_target)
      check(cudaMemcpyAsync(draft_capture, draft.normalized, hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
    const auto* input_hidden = from_target ? target_capture : draft_capture;
    // Cache the FC result before step reuses the residual buffer.
    draft.project_kv(std::span(&current, 1), input_hidden);
    check(cudaMemcpy(host.data(), draft.state, hidden * sizeof(BF), cudaMemcpyDeviceToHost));
    std::array<BF, hidden> fc;
    std::copy_n(host.data(), hidden, fc.begin());
    draft.step(current, input_hidden, true);
    int proposal = read_winner(draft.winner);
    std::array<int, 7> header{from_target ? ids[row] : -1, from_target ? target_next : -1, current,
                              pos, 0, draft.pos - 1, proposal};
    std::cout.write(reinterpret_cast<const char*>(header.data()), sizeof(header));
    dump(target.left, hidden);
    dump(target_capture, hidden);
    dump(draft.pair, 2 * hidden);
    std::cout.write(reinterpret_cast<const char*>(fc.data()), sizeof(fc));
    dump(draft.query_gate, 2 * hidden);
    dump(draft.query, hidden);
    dump(draft.key_projection, 1024);
    dump(draft.key + pos * 1024, 1024);
    dump(draft.value + pos * 1024, 1024);
    dump(draft.context, hidden);
    dump(draft.normalized, hidden);
    dump(draft.logits, vocab);
    current = proposal;
  }
}
}  // namespace sense
