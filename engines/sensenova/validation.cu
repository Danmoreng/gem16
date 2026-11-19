// Test-only executable. Emit final-position raw BF16 logits for numerical comparison.
#include <algorithm>
#include <charconv>
#include <iostream>
#include <numeric>

#include "session.cuh"
#include "mtp.cuh"
#include "test_decode_attention.cuh"
#include "test_draft.cuh"
#include "test_head_selection.cuh"
#include "test_w4a4_prefill.cuh"
namespace {
__global__ void different_bytes(const unsigned char* a, const unsigned char* b, size_t count, int* mismatch) {
  for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x)
    if (a[i] != b[i]) {
      atomicExch(mismatch, 1);
      return;
    }
}

void check_greedy_ties() {
  using namespace sense;
  Storage test;
  auto* logits = test.reserve<BF>(2 * vocab);
  auto* winners = test.reserve<int>(2);
  std::vector<BF> host(2 * vocab);
  BF maximum = __bfloat16_as_ushort(__float2bfloat16_rn(2.f));
  for (int row = 0; row < 2; ++row) {
    host[row * vocab + 19] = maximum;
    host[row * vocab + 257] = maximum;
    host[row * vocab + (row == 0 ? eos_message : eos_text)] = __bfloat16_as_ushort(__float2bfloat16_rn(3.f));
  }
  check(cudaMemcpy(logits, host.data(), host.size() * sizeof(BF), cudaMemcpyHostToDevice));
  std::array<int, 2> got;
  for (bool mask : {false, true}) {
    argmax<<<2, 256>>>(logits, winners, mask);
    check(cudaMemcpy(got.data(), winners, sizeof(got), cudaMemcpyDeviceToHost));
    if (got != (mask ? std::array{19, 19} : std::array{eos_message, eos_text}))
      throw std::runtime_error("Target EOS mask or greedy tie rule differs");
  }
}

void check_verify(const sense::Model& model, sense::DecodeAttention attention) {
  using namespace sense;
  constexpr int capacity = 128;
  constexpr std::array<int, 5> prompt{12, 412, 6991, 135, 2413};
  constexpr auto prefill_attention = PrefillAttention::Fused;
  bool hybrid = model.cutlass_fp4;
  auto precision = hybrid ? Precision::W4A4 : Precision::W4A8;
  auto projection = hybrid ? PrefillProjection::CutlassFp4 : PrefillProjection::PartialFp16;
  Session ordinary(model, capacity, precision, prompt.size(), prefill_attention, projection, attention, 0, hybrid);
  Session serial(model, capacity, precision, prompt.size(), prefill_attention, projection, attention, max_verify_rows, hybrid);
  Session batched(model, capacity, precision, prompt.size(), prefill_attention, projection, attention, max_verify_rows, hybrid);
  TargetVerifier diagnostic(serial, max_verify_rows);
  MtpSession mtp(batched, max_verify_rows);
  DraftSession rebuilt(model, capacity, attention);
  Storage scratch;
  auto* flag = scratch.reserve<int>(1);
  auto* hidden_history = scratch.reserve<BF>(capacity * hidden);
  std::vector<int> history(prompt.begin(), prompt.end());
  for (auto* session : {&ordinary, &serial, &batched}) {
    session->suppress_eos = true;
    session->prefill(prompt, true);
  }
  auto compare = [&](const void* expected, const void* actual, size_t bytes) {
    different_bytes<<<128, 256>>>(static_cast<const unsigned char*>(expected),
                                  static_cast<const unsigned char*>(actual), bytes, flag);
  };
  auto assert_equal = [&](std::string_view field) {
    int mismatch = 0;
    check(cudaMemcpy(&mismatch, flag, sizeof(mismatch), cudaMemcpyDeviceToHost));
    if (mismatch) throw std::runtime_error(std::string("verify differs in ") + std::string(field));
  };
  auto compare_visits = [&](const Session& tested, int length) {
    for (size_t i = 0; i < ordinary.visits.size(); ++i) {
      const auto& a = ordinary.visits[i];
      const auto& b = tested.visits[i];
      if (a.key) {
        compare(a.key, b.key, length * 1024 * sizeof(BF));
        compare(a.value, b.value, length * 1024 * sizeof(BF));
      } else {
        compare(a.history, b.history, gdn_history_elements * sizeof(BF));
        compare(a.recurrence, b.recurrence, gdn_recurrence_elements * sizeof(float));
      }
    }
  };
  ordinary.capture_target_hidden(hidden_history, prompt.size());
  mtp.prime_prompt_rows(prompt, 0, prompt.size());
  int pending = read_winner(ordinary.winner);
  int groups = 0;
  // A full-accept round at each width follows all possible reject locations.
  for (int depth = 1; depth <= max_draft_tokens; ++depth) {
    for (int reject = 0; reject <= depth; ++reject) {
      std::array<int, max_draft_tokens> proposals{7001, 8013, 9019};
      std::array<int, max_verify_rows> expected{};
      int count = reject + 1, next = pending;
      for (int i = 0; i < count; ++i) {
        history.push_back(next);
        ordinary.step(next, true);
        check(cudaMemcpyAsync(hidden_history + (ordinary.pos - 1) * hidden, ordinary.normalized,
                              hidden * sizeof(BF), cudaMemcpyDeviceToDevice));
        next = expected[i] = read_winner(ordinary.winner);
        if (i < depth) proposals[i] = i == reject ? (next + 1) % vocab : next;
      }
      const auto injected = std::span(proposals).first(depth);
      const BF* hidden_input = mtp.pending_hidden;
      for (int i = 0; i < depth; ++i) {
        mtp.draft.step(i ? proposals[i - 1] : pending, hidden_input, true);
        hidden_input = mtp.draft.normalized;
      }
      diagnostic.run(pending, injected, true);
      mtp.verifier.run(pending, injected);
      if (mtp.verifier.selected != diagnostic.selected) throw std::runtime_error("verification winners differ");
      check(cudaMemset(flag, 0, sizeof(int)));
      compare(diagnostic.states, mtp.verifier.states, (depth + 1) * hidden * sizeof(BF));
      compare(diagnostic.logits, mtp.verifier.logits, (depth + 1) * vocab * sizeof(BF));
      assert_equal("provisional Target rows");
      auto expected_group = diagnostic.commit(depth + 1);
      auto group = mtp.verifier.commit(depth + 1);
      mtp.commit_draft(group);
      if (group.emitted != count || group.accepted != reject || expected_group.ids != group.ids ||
          expected != group.ids || serial.pos != ordinary.pos || batched.pos != ordinary.pos)
        throw std::runtime_error("verify acceptance or position differs from ordinary");

      rebuilt.pos = 0;
      rebuilt.prime(std::span(history).subspan(1), hidden_history);
      if (rebuilt.pos != mtp.draft.pos || rebuilt.pos != ordinary.pos - 1)
        throw std::runtime_error("draft commit position differs");
      check(cudaMemset(flag, 0, sizeof(int)));
      compare_visits(serial, ordinary.pos);
      compare_visits(batched, ordinary.pos);
      assert_equal("committed Target KV, GDN or convolution history");
      compare(rebuilt.key, mtp.draft.key, rebuilt.pos * 1024 * sizeof(BF));
      compare(rebuilt.value, mtp.draft.value, rebuilt.pos * 1024 * sizeof(BF));
      compare(hidden_history + (ordinary.pos - 1) * hidden, mtp.pending_hidden, hidden * sizeof(BF));
      assert_equal("committed Draft KV or shifted Target hidden");
      pending = next;
      ++groups;
    }
  }
  std::cout << "Exact provisional logits and committed Target/Draft state versus snapshot and ordinary across " << groups
            << " forced D1-D3 rounds, attention="
            << (attention == DecodeAttention::Reference ? "reference" : "split-kv") << ".\n";
}

// Exercise partial MMA tiles, a full chunk, appends and the transition to decode.
// Compare live recurrent histories and both copies of each looped layer's KV.
void check_prefill(sense::Model& model, sense::Precision precision, sense::PrefillProjection projection,
                   bool w4a8_decode) {
  using namespace sense;
  constexpr std::array chunks = {3, 4, 17, 64, 63, 2, 129, 65, 255, 1, 1};
  constexpr int capacity = std::accumulate(chunks.begin(), chunks.end(), 0);
  Session serial(model, capacity, precision, 1, PrefillAttention::Reference, projection,
                 DecodeAttention::Reference, 0, w4a8_decode);
  Session batch(model, capacity, precision, 255, PrefillAttention::Reference, projection,
                DecodeAttention::Reference, 0, w4a8_decode);
  Storage scratch;
  int* flags = scratch.reserve<int>(1 + 2 * serial.visits.size());
  std::array<int, 1 + 2 * 56> host{};
  auto compare = [&](int field, const void* a, const void* b, size_t bytes) {
    different_bytes<<<128, 256>>>(static_cast<const unsigned char*>(a), static_cast<const unsigned char*>(b), bytes,
                                  flags + field);
  };
  for (int count : chunks) {
    std::vector<int> ids(count);
    for (int i = 0; i < count; ++i) ids[i] = 100 + (1777 * (serial.pos + i)) % 60001;
    if (count == 1) {
      serial.step(ids[0], true);
      batch.step(ids[0], true);
    } else {
      for (int i = 0; i < count; ++i) serial.prompt_step(ids[i], i + 1 == count);
      batch.prefill(ids, true);
    }
    check(cudaMemset(flags, 0, sizeof(host)));
    compare(0, serial.logits, batch.logits, vocab * sizeof(BF));
    for (size_t i = 0; i < serial.visits.size(); ++i) {
      const auto& a = serial.visits[i];
      const auto& b = batch.visits[i];
      if (a.key) {
        compare(1 + 2 * i, a.key, b.key, serial.pos * 1024 * sizeof(BF));
        compare(2 + 2 * i, a.value, b.value, serial.pos * 1024 * sizeof(BF));
      } else {
        compare(1 + 2 * i, a.history, b.history, 3 * 8192 * sizeof(BF));
        compare(2 + 2 * i, a.recurrence, b.recurrence, 32 * 128 * 128 * sizeof(float));
      }
    }
    check(cudaMemcpy(host.data(), flags, sizeof(host), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < host.size(); ++i)
      if (host[i]) std::cerr << "position " << serial.pos << " mismatched field " << i << '\n';
    if (std::any_of(host.begin(), host.end(), [](int v) { return v != 0; }))
      throw std::runtime_error("prefill parity failed");
  }
  std::cout << "Exact logits, BF16 KV, convolution history and FP32 state through " << serial.pos << " positions.\n";
}
// Cover every calibrated matrix and both scaled GEMM shapes, including masked tails.
void check_prefill_projections(sense::Model& model, bool partial) {
  using namespace sense;
  constexpr int max_rows = 129;
  Storage scratch;
  auto input = scratch.reserve<BF>(max_rows * inner), actual = scratch.reserve<BF>(max_rows * inner);
  auto expected = scratch.reserve<BF>(max_rows * inner), expanded = scratch.reserve<BF>(max_rows * inner);
  auto values = scratch.reserve<uint8_t>(max_rows * inner), scales = scratch.reserve<uint8_t>(max_rows * inner / 16);
  int count = 0;
  double worst = 0;
  for (const auto& l : model.layers) {
    for (const auto& w : {l.gate, l.up, l.down, l.qkv, l.z, l.q, l.k, l.v, l.out}) {
      if (!w.packed) continue;
      int rows = count % 2 ? 33 : max_rows;
      std::vector<BF> x(rows * w.cols), a(rows * w.rows), b(rows * w.rows);
      for (size_t i = 0; i < x.size(); ++i) {
        // Include zero-scale blocks, tiny values and values around the calibration range.
        int v = int((i * 719 + count * 61) % 2047) - 1023;
        float factor = (i / 16 % 7 == 0) ? 0.f : (i / 16 % 5 == 0 ? .001f : .625f);
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(v * factor / w.activation_divisor));
      }
      check(cudaMemcpy(input, x.data(), x.size() * sizeof(BF), cudaMemcpyHostToDevice));
      a8::quantize<<<rows * w.cols / 128, 128>>>(input, values, scales, w.activation_global_scale);
      a8::project<32><<<dim3((rows + 31) / 32, w.rows / 16), 256>>>(w, values, scales, expected, rows);
      launch_scaled_projection(w, input, expanded, actual, rows, partial);
      check(cudaMemcpy(a.data(), expected, a.size() * sizeof(BF), cudaMemcpyDeviceToHost));
      check(cudaMemcpy(b.data(), actual, b.size() * sizeof(BF), cudaMemcpyDeviceToHost));
      double energy = 0, error = 0;
      for (size_t i = 0; i < a.size(); ++i) {
        double ref = as_float(a[i]), delta = as_float(b[i]) - ref;
        energy += ref * ref;
        error += delta * delta;
      }
      double rel = std::sqrt(error / energy);
      if (!(rel < .001)) throw std::runtime_error("scaled projection relative L2 failed at matrix " + std::to_string(count));
      worst = std::max(worst, rel);
      ++count;
    }
  }
  if (count != 200) throw std::runtime_error("incomplete scaled projection coverage");
  std::cout << "matrices=" << count << " worst_relative_l2=" << worst << '\n';
}
void projection_samples(sense::Model& model, sense::Precision precision) {
  using namespace sense;
  Session s(model, 1, precision);
  size_t count = 0;
  for (auto& l : model.layers) {
    for (auto& m : {l.gate, l.up, l.down, l.qkv, l.z, l.q, l.k, l.v, l.out}) {
      if (!m.packed) continue;
      std::vector<BF> x(m.cols), y(m.rows);
      // Deterministic inputs spanning each projection's activation calibration range.
      for (int j = 0; j < m.cols; ++j)
        x[j] = __bfloat16_as_ushort(
            __float2bfloat16_rn(float(int((j * 719 + count * 61) % 2047) - 1023) * .625f / m.activation_divisor));
      check(cudaMemcpy(s.up, x.data(), m.cols * 2, cudaMemcpyHostToDevice));
      s.linear(m, s.up, s.wide);
      check(cudaMemcpy(y.data(), s.wide, m.rows * 2, cudaMemcpyDeviceToHost));
      std::cout.write(reinterpret_cast<const char*>(x.data()), x.size() * sizeof(BF));
      std::cout.write(reinterpret_cast<const char*>(y.data()), y.size() * sizeof(BF));
      ++count;
    }
  }
  if (count != 200 || !std::cout) throw std::runtime_error("incomplete projection samples");
}
}  // namespace
int main(int argc, char** argv) try {
  using namespace sense;
  auto precision = consume_precision_option(argc, argv);
  bool requested_chunk = argc > 1 && std::string_view(argv[1]) == "--prefill-chunk";
  int chunk = consume_prefill_option(argc, argv, precision);
  auto attention = consume_attention_option(argc, argv, chunk);
  auto projection = consume_projection_option(argc, argv, precision, chunk);
  auto decode = consume_decode_attention_option(argc, argv);
  bool w4a8_decode = consume_w4a8_decode_option(argc, argv, precision, projection);
  if (argc == 2 && std::string_view(argv[1]) == "--check-fused-attention") {
    check_fused_attention();
    return 0;
  }
  if (argc == 2 && (std::string_view(argv[1]) == "--check-head-selection" ||
                    std::string_view(argv[1]) == "--bench-head-selection")) {
    check_head_selection(std::string_view(argv[1]) == "--bench-head-selection");
    return 0;
  }
  if (argc == 2 && (std::string_view(argv[1]) == "--check-verify-attention" ||
                    std::string_view(argv[1]) == "--bench-verify-attention")) {
    check_verify_attention(std::string_view(argv[1]) == "--bench-verify-attention");
    return 0;
  }
  if (argc == 2 && (std::string_view(argv[1]) == "--check-decode-attention" ||
                    std::string_view(argv[1]) == "--bench-decode-attention")) {
    check_decode_attention(std::string_view(argv[1]) == "--bench-decode-attention");
    return 0;
  }
  if (argc < 3 || argc > max_context + 2) throw std::runtime_error("expected checkpoint and token IDs");
  if (argc == 3 && std::string_view(argv[2]) == "--check-verify") {
    check_greedy_ties();
    Model model(argv[1], true, w4a8_decode);
    check_verify(model, decode);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--check-draft-priming") {
    Model model(argv[1], true);
    check_draft_priming(model);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--draft-trace") {
    Model model(argv[1], true);
    dump_draft_trace(model);
    return std::cout ? 0 : 1;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--check-prefill") {
    Model model(argv[1], false, projection == PrefillProjection::CutlassFp4);
    check_prefill(model, precision,
                  projection == PrefillProjection::CutlassFp4 ? projection : PrefillProjection::MixedMma, w4a8_decode);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--check-prefill-projections") {
    Model model(argv[1], false, projection == PrefillProjection::CutlassFp4);
    if (w4a8_decode) check_w4a8_decode_layout(model);
    else if (model.cutlass_fp4) check_cutlass_w4a4(model);
    else check_prefill_projections(model, projection == PrefillProjection::PartialFp16);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--projections") {
    Model model(argv[1]);
    projection_samples(model, precision);
    return 0;
  }
  bool sequence = std::string_view(argv[2]) == "--sequence";
  if (sequence && (attention == PrefillAttention::Fused || projection == PrefillProjection::ScaledFp16 ||
                   projection == PrefillProjection::PartialFp16))
    throw std::runtime_error("--sequence requires scalar operators");
  if (sequence && requested_chunk && chunk != 1) throw std::runtime_error("--sequence requires scalar outputs");
  int first_id = sequence ? 3 : 2;
  if (argc == first_id || (sequence && argc - first_id > 64))
    throw std::runtime_error("--sequence requires between one and 64 token IDs");
  std::vector<int> ids;
  for (int i = first_id; i < argc; ++i) {
    std::string_view text = argv[i];
    int id = 0;
    auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), id);
    if (error != std::errc{} || end != text.data() + text.size() || id < 0 || id >= vocab)
      throw std::runtime_error("invalid token");
    ids.push_back(id);
  }
  Model model(argv[1], false, projection == PrefillProjection::CutlassFp4);
  int rows = sequence ? 1 : std::min(chunk, int(ids.size()));
  Session session(model, ids.size(), precision, rows, attention, projection, decode, 0, w4a8_decode);
  std::vector<BF> result(vocab);
  for (size_t i = 0; i < ids.size();) {
    size_t n = std::min(size_t(rows), ids.size() - i);
    bool output = sequence || i + n == ids.size();
    if (sequence)
      session.step(ids[i], output);
    else if (n == 1)
      session.prompt_step(ids[i], output);
    else
      session.prefill(std::span(ids).subspan(i, n), output);
    i += n;
    if (output) {
      check(cudaMemcpy(result.data(), session.logits, vocab * sizeof(BF), cudaMemcpyDeviceToHost));
      std::cout.write(reinterpret_cast<const char*>(result.data()), result.size() * sizeof(BF));
    }
  }
  return std::cout ? 0 : 1;
} catch (const std::exception& error) {
  std::cerr << error.what() << '\n';
  return 1;
}
