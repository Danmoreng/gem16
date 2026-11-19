#pragma once
#include <span>

#include "cuda/nvfp4/reference.h"
#include "cuda/nvfp4/sm120.h"
#include "decode_attention.cuh"
#include "head_selection.cuh"
#include "fused_attention.h"
#include "mtp_schedule.h"
#include "prefill.cuh"
#include "prefill_projection.h"
#include "recurrent_prefill.cuh"
#include "w4a4_prefill.h"
#include "w4a8.cuh"

namespace sense {
struct Visit {
  int physical;
  BF *key{}, *value{}, *history{};
  float* recurrence{};
};
struct Session {
  const Model& model;
  Precision precision;
  Precision decode_precision;
  PrefillAttention prefill_attention;
  PrefillProjection prefill_projection;
  DecodeAttention decode_attention;
  BF* scaled_scratch = nullptr;
  float* attention_accumulator = nullptr;
  DecodeAttentionPartial* decode_partials = nullptr;
  Storage memory;
  BF *left, *right, *branch, *normalized, *projected, *wide, *up, *z, *key, *value, *query, *context, *a, *b, *logits;
  float *routes, *qk, *decay, *beta, *attention_scores;
  uint8_t *packed, *scales;
  int* winner;
  std::array<Visit, 56> visits{};
  int pos = 0, capacity, row_capacity;
  int verify_rows;
  int cutlass_sm_count = 0;
  bool suppress_eos = false;

  Session(const Model& model, int capacity, Precision precision, int row_capacity = 1,
          PrefillAttention attention = PrefillAttention::Reference,
          PrefillProjection projection = PrefillProjection::MixedMma,
          DecodeAttention decode = DecodeAttention::Reference, int verify_rows = 0, bool w4a8_decode = false)
      : model(model),
        precision(precision),
        decode_precision(w4a8_decode ? Precision::W4A8 : precision),
        prefill_attention(attention),
        prefill_projection(projection),
        decode_attention(decode),
        capacity(capacity),
        row_capacity(std::max(row_capacity, verify_rows)),
        verify_rows(verify_rows) {
    if (capacity < 1 || capacity > max_context || row_capacity < 1 || row_capacity > capacity ||
        row_capacity > max_prefill_rows || verify_rows < 0 || verify_rows > max_verify_rows || verify_rows > capacity ||
        (verify_rows != 0 && decode_precision != Precision::W4A8))
      throw std::runtime_error("unsupported prefill shape or precision");
    if ((projection == PrefillProjection::CutlassFp4) != model.cutlass_fp4 ||
        (model.cutlass_fp4 && precision != Precision::W4A4) || (w4a8_decode && !model.cutlass_fp4))
      throw std::runtime_error("SenseNova CUTLASS W4A4 requires its resident weight layout and W4A4 precision");
    if (model.cutlass_fp4) cutlass_sm_count = prepare_cutlass_w4a4();
    size_t rows = this->row_capacity;
    auto small = [&] { return memory.reserve<BF>(rows * hidden); };
    left = small();
    right = small();
    branch = small();
    normalized = small();
    projected = small();
    wide = memory.reserve<BF>(rows * inner);
    up = memory.reserve<BF>(rows * inner);
    z = small();
    key = small();
    value = small();
    query = small();
    context = small();
    a = memory.reserve<BF>(rows * 32);
    b = memory.reserve<BF>(rows * 32);
    logits = memory.reserve<BF>(vocab);
    routes = memory.reserve<float>(rows * 8);
    qk = memory.reserve<float>(rows * 4096);
    decay = memory.reserve<float>(rows * 32);
    beta = memory.reserve<float>(rows * 32);
    if (attention == PrefillAttention::Fused) {
      prepare_fused_attention();
      if (rows > 1) attention_accumulator = memory.reserve<float>(rows * hidden);
      attention_scores = memory.reserve<float>(16 * capacity);
    } else {
      attention_scores = memory.reserve<float>(size_t(std::min(row_capacity, attention_query_batch)) * 16 * capacity);
    }
    if (decode_attention == DecodeAttention::SplitKv)
      decode_partials = memory.reserve<DecodeAttentionPartial>(
          std::max(1, verify_rows) * 16 * decode_splits(capacity, decode_tile));
    if (projection == PrefillProjection::ScaledFp16 || projection == PrefillProjection::PartialFp16) {
      if (precision != Precision::W4A8) throw std::runtime_error("scaled prefill requires W4A8");
      scaled_scratch = memory.reserve<BF>(rows * inner);
    }
    size_t packed_rows = scaled_scratch ? std::max(1, verify_rows) : rows;
    size_t packed_bytes = packed_rows * (precision == Precision::W4A8 ? inner : inner / 2);
    if (w4a8_decode) packed_bytes = std::max(packed_bytes, size_t(std::max(1, verify_rows)) * inner);
    packed = memory.reserve<uint8_t>(packed_bytes);
    scales = memory.reserve<uint8_t>((model.cutlass_fp4 ? w4a4_padded_rows(rows) : packed_rows) * inner / 16);
    winner = memory.reserve<int>(1);
    for (int i = 0; i < 56; ++i) {
      auto& visit = visits[i];
      visit.physical = i < 28 ? i : i - 24;
      if (visit.physical % 4 == 3) {
        visit.key = memory.reserve<BF>(capacity * 1024);
        visit.value = memory.reserve<BF>(capacity * 1024);
      } else {
        visit.history = memory.reserve<BF>(gdn_history_elements);
        visit.recurrence = memory.reserve<float>(gdn_recurrence_elements);
        check(cudaMemset(visit.history, 0, gdn_history_elements * sizeof(BF)));
        check(cudaMemset(visit.recurrence, 0, gdn_recurrence_elements * sizeof(float)));
      }
    }
  }
  static void success(const gem16::Status& s) {
    if (!s.ok()) throw std::runtime_error(s.message());
  }
  static bool same_activation(const Matrix& a, const Matrix& b) {
    return a.cols == b.cols && a.activation_global_scale == b.activation_global_scale;
  }
  // Verify and W4A4 prefill can share the packed input for the same normalized
  // rows, input width and activation calibration.
  template <bool batched = false, bool verifying = false, bool prompt_row = false>
  void linear(const Matrix& m, const BF* x, BF* y, int n = 1, bool reuse_activation = false) {
    Precision arithmetic = !verifying && (batched || prompt_row) ? precision : decode_precision;
    if (arithmetic == Precision::W4A4) {
      if (model.cutlass_fp4) {
        if (!reuse_activation) quantize_cutlass_w4a4(x, packed, scales, n, m.cols, m.activation_divisor);
        launch_cutlass_w4a4(m, packed, scales, y, n, cutlass_sm_count);
      } else {
        if (!reuse_activation)
          success(gem16::internal::LaunchNvfp4ReferenceActivationQuantizationBf16(
              x, packed, scales, size_t(n) * m.cols, m.activation_divisor, nullptr));
        success(gem16::internal::LaunchNvfp4Sm120DirectProjectionBf16Batch(
            packed, scales, m.packed, m.blocks, y, n, m.rows, m.cols, m.activation_divisor, m.weight_divisor, nullptr));
      }
      return;
    }
    if constexpr (batched) {
      if (!verifying && scaled_scratch) {
        launch_scaled_projection(m, x, scaled_scratch, y, n, prefill_projection == PrefillProjection::PartialFp16);
        return;
      }
      if (!verifying || !reuse_activation)
        a8::quantize<<<n * m.cols / 128, 128>>>(x, packed, scales, m.activation_global_scale);
      if (model.cutlass_fp4)
        a8::project<4, true><<<dim3((n + 3) / 4, m.rows / 16), 32 * a8::warps>>>(m, packed, scales, y, n);
      else if (n >= 32)
        a8::project<32><<<dim3((n + 31) / 32, m.rows / 16), 32 * a8::warps>>>(m, packed, scales, y, n);
      else
        a8::project<4><<<dim3((n + 3) / 4, m.rows / 16), 32 * a8::warps>>>(m, packed, scales, y, n);
      check(cudaGetLastError());
      return;
    }
    a8::quantize<<<m.cols / 128, 128>>>(x, packed, scales, m.activation_global_scale);
    if (model.cutlass_fp4)
      a8::project<1, true><<<m.rows / 16, 32 * a8::warps>>>(m, packed, scales, y);
    else
      a8::project<<<m.rows / 16, 32 * a8::warps>>>(m, packed, scales, y);
    check(cudaGetLastError());
  }
  void route(const Router& router, int n) {
    router_logits<<<dim3(8, n), 128>>>(left, right, router, routes);
    sinkhorn<<<n, 1>>>(routes);
    read_streams<<<dim3(16, n), 256>>>(left, right, routes, branch);
  }
  template <bool batched, bool verifying, bool prompt_row>
  void full_attention(const Layer& l, const Visit& slot, int n, DecodeAttention decode) {
    bool reuse = verifying || (batched && precision == Precision::W4A4);
    linear<batched, verifying, prompt_row>(l.q, normalized, wide, n);
    linear<batched, verifying, prompt_row>(l.k, normalized, key, n, reuse && same_activation(l.q, l.k));
    linear<batched, verifying, prompt_row>(l.v, normalized, value, n, reuse && same_activation(l.k, l.v));
    rms<<<16 * n, 128>>>(wide, l.q_norm, query, 256, 512);
    BF* k = slot.key + pos * 1024;
    rms<<<4 * n, 128>>>(key, l.k_norm, k, 256, 256);
    rope<<<dim3(16, n), 32>>>(query, pos);
    rope<<<dim3(4, n), 32>>>(k, pos);
    check(cudaMemcpyAsync(slot.value + pos * 1024, value, n * 1024 * sizeof(BF), cudaMemcpyDeviceToDevice));
    if constexpr (verifying) {
      if (decode == DecodeAttention::SplitKv && pos + n <= 1024) {
        launch_verify_decode_attention<1>(query, slot.key, slot.value, wide, context, decode_partials, pos + 1, n);
      } else if (decode == DecodeAttention::SplitKv && n == 4 && pos + 1 >= 16384) {
        launch_verify_decode_attention<4>(query, slot.key, slot.value, wide, context, decode_partials, pos + 1, n);
      } else {
        for (int row = 0; row < n; ++row)
          decode_attention_row(slot, row, pos + row + 1, decode);
      }
    } else if constexpr (batched) {
      if (prefill_attention == PrefillAttention::Fused) {
        launch_fused_attention(query, slot.key, slot.value, wide, context, attention_accumulator, pos, n);
      } else
        for (int offset = 0; offset < n; offset += attention_query_batch) {
          int rows = std::min(attention_query_batch, n - offset);
          int prefix = pos + offset, stride = prefix + rows;
          int query_tiles = (rows + query_tile - 1) / query_tile;
          prefill_scores<<<dim3((stride + key_tile - 1) / key_tile, 4, query_tiles), 256>>>(
              query + offset * hidden, slot.key, attention_scores, prefix, rows);
          softmax<<<dim3(16, rows), 128>>>(attention_scores, stride, prefix);
          prefill_values<<<dim3(256 / value_channels, 16, query_tiles), 256>>>(
              attention_scores, slot.value, wide + offset * 8192, context + offset * hidden, prefix, rows);
        }
    } else {
      decode_attention_row(slot, 0, pos + 1, decode);
    }
    linear<batched, verifying, prompt_row>(l.out, context, projected, n);
  }
  void decode_attention_row(const Visit& slot, int row, int length, DecodeAttention mode) {
    auto* q = query + row * hidden;
    auto* gate = wide + row * 2 * hidden;
    auto* out = context + row * hidden;
    if (mode == DecodeAttention::SplitKv) {
      launch_split_decode_attention(q, slot.key, slot.value, gate, out, decode_partials, length);
    } else {
      scores<<<dim3(length, 16), 128>>>(q, slot.key, attention_scores, length);
      softmax<<<16, 128>>>(attention_scores, length);
      attention_values<<<16, 256>>>(attention_scores, slot.value, gate, out, length);
    }
  }
  template <bool batched, bool verifying, bool prompt_row>
  void gated_delta(const Layer& l, const Visit& slot, int n, const GdnReplaySlot* replay) {
    linear<batched, verifying, prompt_row>(l.qkv, normalized, wide, n);
    bool reuse = verifying || (batched && precision == Precision::W4A4);
    linear<batched, verifying, prompt_row>(l.z, normalized, z, n, reuse && same_activation(l.qkv, l.z));
    bf16_linear<<<dim3(8, n), 128>>>(l.a, normalized, a, 32);
    bf16_linear<<<dim3(8, n), 128>>>(l.b, normalized, b, 32);
    decay_beta<<<n, 32>>>(a, b, l.a_log, l.dt, decay, beta);
    if constexpr (batched) {
      prefill_convolution<<<dim3(32, n), 256>>>(wide, slot.history, l.conv, up);
      gdn_qk<<<dim3(32, n), 128>>>(up, qk);
      if (replay) {
        record_gdn_replay<<<dim3(32, n), 256>>>(replay->record, wide, up + 4096, qk, decay, beta);
      } else {
        commit_convolution<<<32, 256>>>(wide, slot.history, n);
      }
      prefill_delta<<<dim3(8, 32), 128>>>(qk, up + 4096, decay, beta, slot.recurrence,
                                         replay ? replay->tentative : slot.recurrence, context, n);
    } else {
      convolution<<<32, 256>>>(wide, slot.history, l.conv);
      gdn_qk<<<32, 128>>>(wide, qk);
      delta_rule<<<1024, 128>>>(qk, wide + 4096, decay, beta, slot.recurrence, context);
    }
    gated_norm<<<32 * n, 128>>>(context, z, l.gdn_norm);
    linear<batched, verifying, prompt_row>(l.out, context, projected, n);
  }
  void step(int token, bool output) {
    process_token(token, output, decode_attention);
  }
  void prompt_step(int token, bool output) {
    process_token<true>(token, output, DecodeAttention::Reference);
  }
  template <bool prompt_row = false>
  void process_token(int token, bool output, DecodeAttention decode) {
    if (pos >= capacity || token < 0 || token >= vocab) throw std::runtime_error("token or position out of range");
    check(cudaMemcpyAsync(left, model.embed + size_t(token) * hidden, hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
    advance<false, false, prompt_row>(1, output, decode);
  }
  void prefill(std::span<const int> tokens, bool output) {
    if (tokens.empty() || tokens.size() > size_t(row_capacity) ||
        tokens.size() > size_t(capacity - pos))
      throw std::runtime_error("invalid SenseNova prompt chunk");
    embed_rows(tokens);
    advance<true>(int(tokens.size()), output);
  }
  void embed_rows(std::span<const int> tokens) {
    for (size_t i = 0; i < tokens.size(); ++i) {
      int token = tokens[i];
      if (token < 0 || token >= vocab) throw std::runtime_error("invalid input token");
      check(cudaMemcpyAsync(left + i * hidden, model.embed + size_t(token) * hidden, hidden * sizeof(BF),
                            cudaMemcpyDeviceToDevice));
    }
  }
  // SGLang's SenseNova target captures the output of final_norm for MTP.
  void capture_target_hidden(BF* out, int rows) const {
    rms<<<rows, 128>>>(left, model.norm, out, hidden, hidden);
    check(cudaGetLastError());
  }
  void verify(std::span<const int> inputs, BF* states, BF* all_logits, int* winners,
              const GdnReplaySlot* replay = nullptr, HeadPeak* head_peaks = nullptr) {
    if (inputs.size() < 2 || inputs.size() > size_t(verify_rows) || inputs.size() > size_t(capacity - pos))
      throw std::runtime_error("invalid SenseNova target verify width");
    int n = int(inputs.size());
    embed_rows(inputs);
    advance<true, true>(n, false, decode_attention, replay);
    capture_target_hidden(states, n);
    bf16_linear<hidden, 4><<<vocab / 4, 128>>>(model.head, states, all_logits, vocab, n);
    if (head_peaks)
      select_head(all_logits, head_peaks, winners, n, suppress_eos);
    else
      argmax<<<n, 256>>>(all_logits, winners, suppress_eos);
    check(cudaGetLastError());
  }
  template <bool batched, bool verifying = false, bool prompt_row = false>
  void advance(int n, bool output, DecodeAttention decode = DecodeAttention::Reference,
               const GdnReplaySlot* replay = nullptr) {
    bool reuse = verifying || (batched && precision == Precision::W4A4);
    for (size_t visit_index = 0; visit_index < visits.size(); ++visit_index) {
      const auto& visit = visits[visit_index];
      int i = visit.physical;
      const auto& l = model.layers[i];
      bool routed = i >= 4 && i < 28;
      if (i == 4) check(cudaMemcpyAsync(right, left, n * hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
      if (routed) route(l.mhc_attn, n);
      rms<<<n, 128>>>(routed ? branch : left, l.input_norm, normalized, hidden, hidden);
      if (i % 4 == 3)
        full_attention<batched, verifying, prompt_row>(l, visit, n, decode);
      else
        gated_delta<batched, verifying, prompt_row>(l, visit, n, replay ? replay + visit_index : nullptr);
      if (routed) {
        merge_streams<<<dim3(16, n), 256>>>(left, right, routes, projected);
        route(l.mhc_ffn, n);
      } else
        add_residual<<<16 * n, 256>>>(left, projected);
      rms<<<n, 128>>>(routed ? branch : left, l.ffn_norm, normalized, hidden, hidden);
      linear<batched, verifying, prompt_row>(l.gate, normalized, wide, n);
      linear<batched, verifying, prompt_row>(l.up, normalized, up, n, reuse && same_activation(l.gate, l.up));
      swiglu<<<n * inner / 256, 256>>>(wide, up);
      linear<batched, verifying, prompt_row>(l.down, up, projected, n);
      if (routed)
        merge_streams<<<dim3(16, n), 256>>>(left, right, routes, projected);
      else
        add_residual<<<16 * n, 256>>>(left, projected);
      if (i == 27) mean_streams<<<16 * n, 256>>>(left, right);
    }
    if (output) {
      rms<<<1, 128>>>(left + (n - 1) * hidden, model.norm, normalized, hidden, hidden);
      bf16_linear<<<vocab / 4, 128>>>(model.head, normalized, logits, vocab);
      argmax<<<1, 256>>>(logits, winner, suppress_eos);
    }
    check(cudaGetLastError());
    pos += n;
  }
};
}  // namespace sense
