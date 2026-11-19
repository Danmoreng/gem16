#pragma once

#include <algorithm>
#include <span>

#include "decode_attention.cuh"
#include "head_selection.cuh"

namespace sense {
__global__ void gather_draft_embedding(const BF* embeddings, const int* token, BF* row) {
  int column = blockIdx.x * blockDim.x + threadIdx.x;
  row[column] = embeddings[size_t(*token) * hidden + column];
}

// The pinned SGLang MTP forward uses post-norm hidden states. At RoPE position p
// the draft pairs target hidden[p] with the next known token, token[p + 1].
struct DraftSession {
  static constexpr int prime_rows = 32;
  const Model& model;
  const DraftWeights& weights;
  Storage memory;
  BF *embedding, *pair, *state, *normalized, *key_projection;
  BF *key, *value, *query_gate, *query, *context, *projected, *gate, *up, *logits;
  HeadPeak* head_peaks;
  int* winner;
  float* scores_buffer;
  DecodeAttentionPartial* partial;
  int pos = 0, capacity;
  DecodeAttention attention;

  DraftSession(const Model& model, int capacity, DecodeAttention attention)
      : model(model), weights(require_weights(model)), capacity(capacity), attention(attention) {
    if (capacity < 1 || capacity > max_context) throw std::runtime_error("invalid MTP capacity");
    int rows = std::min(capacity, prime_rows);
    embedding = memory.reserve<BF>(rows * hidden);
    pair = memory.reserve<BF>(rows * 2 * hidden);
    state = memory.reserve<BF>(rows * hidden);
    normalized = memory.reserve<BF>(rows * hidden);
    key_projection = memory.reserve<BF>(rows * 1024);
    key = memory.reserve<BF>(capacity * 1024);
    value = memory.reserve<BF>(capacity * 1024);
    query_gate = memory.reserve<BF>(2 * hidden);
    query = memory.reserve<BF>(hidden);
    context = memory.reserve<BF>(hidden);
    projected = memory.reserve<BF>(hidden);
    gate = memory.reserve<BF>(inner);
    up = memory.reserve<BF>(inner);
    logits = memory.reserve<BF>(vocab);
    head_peaks = memory.reserve<HeadPeak>(head_tiles);
    winner = memory.reserve<int>(1);
    scores_buffer = attention == DecodeAttention::Reference ? memory.reserve<float>(16 * capacity) : nullptr;
    partial = attention == DecodeAttention::SplitKv
        ? memory.reserve<DecodeAttentionPartial>(16 * decode_splits(capacity, decode_tile)) : nullptr;
  }

  static const DraftWeights& require_weights(const Model& model) {
    if (!model.draft) throw std::runtime_error("SenseNova MTP requires the pinned BF16 draft tensors");
    return *model.draft;
  }

  template <int Width = hidden>
  static void linear(const BF* w, const BF* x, BF* y, int out, int rows = 1) {
    if (rows == 1)
      bf16_linear<Width><<<out / 4, 128>>>(w, x, y, out);
    else
      bf16_linear<Width, 4><<<dim3(out / 4, (rows + 3) / 4), 128>>>(w, x, y, out, rows);
  }

  // Only the key and value projections persist across positions of this one-layer head.
  // Known prompt rows can therefore prime K/V without attention, the MLP or the LM head.
  void project_kv(std::span<const int> next_ids, const BF* previous_hidden) {
    int rows = int(next_ids.size());
    for (int i = 0; i < rows; ++i) {
      int token = next_ids[i];
      if (token < 0 || token >= vocab) throw std::runtime_error("invalid MTP token");
      check(cudaMemcpyAsync(embedding + i * hidden, model.embed + size_t(token) * hidden,
                            hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
    }
    project_embedded_kv(rows, previous_hidden);
  }

  void project_embedded_kv(int rows, const BF* previous_hidden) {
    rms<<<rows, 128>>>(embedding, weights.embed_norm, pair, hidden, hidden, 2 * hidden);
    rms<<<rows, 128>>>(previous_hidden, weights.hidden_norm, pair + hidden, hidden, hidden, 2 * hidden);
    linear<2 * hidden>(weights.fc, pair, state, hidden, rows);
    rms<<<rows, 128>>>(state, weights.input_norm, normalized, hidden, hidden);
    linear(weights.k, normalized, key_projection, 1024, rows);
    linear(weights.v, normalized, value + pos * 1024, 1024, rows);
    BF* new_key = key + pos * 1024;
    rms<<<4 * rows, 128>>>(key_projection, weights.k_norm, new_key, 256, 256);
    rope<<<dim3(4, rows), 32>>>(new_key, pos);
  }

  void prime(std::span<const int> next_ids, const BF* previous_hidden) {
    if (next_ids.size() > size_t(capacity - pos)) throw std::runtime_error("MTP priming exceeds capacity");
    for (size_t offset = 0; offset < next_ids.size();) {
      size_t rows = std::min(size_t(prime_rows), next_ids.size() - offset);
      project_kv(next_ids.subspan(offset, rows), previous_hidden + offset * hidden);
      pos += int(rows);
      offset += rows;
    }
    check(cudaGetLastError());
  }

  // normalized becomes the post-norm draft hidden for the next proposal. The
  // next call may consume it as previous_hidden before overwriting this buffer.
  void step(int token, const BF* previous_hidden, bool suppress_eos, int* output = nullptr) {
    if (pos >= capacity) throw std::runtime_error("MTP position exceeds capacity");
    project_kv(std::span(&token, 1), previous_hidden);
    finish_step(suppress_eos, output ? output : winner);
  }

  void step_from_device(const int* token, bool suppress_eos, int* output) {
    if (pos >= capacity) throw std::runtime_error("MTP position exceeds capacity");
    gather_draft_embedding<<<hidden / 256, 256>>>(model.embed, token, embedding);
    project_embedded_kv(1, normalized);
    finish_step(suppress_eos, output);
  }

  void finish_step(bool suppress_eos, int* output) {
    linear(weights.q, normalized, query_gate, 2 * hidden);
    rms<<<16, 128>>>(query_gate, weights.q_norm, query, 256, 512);
    rope<<<16, 32>>>(query, pos);
    int length = pos + 1;
    if (attention == DecodeAttention::SplitKv) {
      launch_split_decode_attention(query, key, value, query_gate, context, partial, length);
    } else {
      scores<<<dim3(length, 16), 128>>>(query, key, scores_buffer, length);
      softmax<<<16, 128>>>(scores_buffer, length);
      attention_values<<<16, 256>>>(scores_buffer, value, query_gate, context, length);
    }
    linear(weights.out, context, projected, hidden);
    add_residual<<<16, 256>>>(state, projected);
    rms<<<1, 128>>>(state, weights.ffn_norm, normalized, hidden, hidden);
    linear(weights.gate, normalized, gate, inner);
    linear(weights.up, normalized, up, inner);
    swiglu<<<inner / 256, 256>>>(gate, up);
    linear<inner>(weights.down, up, projected, hidden);
    add_residual<<<16, 256>>>(state, projected);
    rms<<<1, 128>>>(state, weights.norm, normalized, hidden, hidden);
    linear(model.head, normalized, logits, vocab);
    select_head(logits, head_peaks, output, 1, suppress_eos);
    check(cudaGetLastError());
    ++pos;
  }
};
}  // namespace sense
