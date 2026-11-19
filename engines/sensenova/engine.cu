#include <charconv>
#include <chrono>
#include <iostream>
#include <string_view>

#include "mtp.cuh"

namespace sense {
int integer(std::string_view s) {
  int v;
  auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), v);
  if (error != std::errc{} || end != s.data() + s.size()) throw std::runtime_error("invalid integer");
  return v;
}
}  // namespace sense

int main(int argc, char** argv) try {
  using namespace sense;
  const int initial_argc = argc;
  auto precision = consume_precision_option(argc, argv);
  int chunk = consume_prefill_option(argc, argv, precision);
  auto attention = consume_attention_option(argc, argv, chunk);
  auto projection = consume_projection_option(argc, argv, precision, chunk);
  auto decode = consume_decode_attention_option(argc, argv);
  bool w4a8_decode = consume_w4a8_decode_option(argc, argv, precision, projection);
  // Explicit arithmetic flags keep the defaults used by the diagnostic profiles.
  if (argc == initial_argc) {
    precision = Precision::W4A4;
    chunk = 2048;
    attention = PrefillAttention::Fused;
    projection = PrefillProjection::CutlassFp4;
    decode = DecodeAttention::SplitKv;
    w4a8_decode = true;
  }
  int depth = consume_mtp_option(argc, argv, w4a8_decode ? Precision::W4A8 : precision);
  bool text_lookup = consume_mtp_lookup_option(argc, argv, depth);
  bool benchmark = argc > 1 && std::string_view(argv[1]) == "--fixed-output-benchmark";
  if (benchmark) {
    --argc;
    ++argv;
  }
  if (argc < 4 || argc > max_context + 3)
    throw std::runtime_error(
        "usage: sensenova-run [--precision w4a4|w4a8] [--prefill-chunk N] [--prefill-attention reference|fused] "
        "[--prefill-projection mixed|scaled-fp16|partial-fp16|cutlass-fp4] "
        "[--decode-attention reference|split-kv] "
        "[--decode-precision w4a8] "
        "[--mtp-draft-tokens 0|1|2|3] [--mtp-text-lookup] "
        "[--fixed-output-benchmark] model.safetensors "
        "max_new_tokens token_id [...]\n"
        "default profile: W4A4 CUTLASS prefill (2048 rows, fused attention), "
        "W4A8 decode (split-KV attention)");
  int limit = integer(argv[2]), prompt = argc - 3;
  if (limit < 1 || limit > max_context || prompt + limit > max_context)
    throw std::runtime_error("prompt and output budget must fit in 17519 tokens");
  std::vector<int> tokens;
  for (int i = 3; i < argc; ++i) {
    int id = integer(argv[i]);
    if (id < 0 || id >= vocab) throw std::runtime_error("invalid input token");
    tokens.push_back(id);
  }
  cudaDeviceProp gpu{};
  check(cudaGetDeviceProperties(&gpu, 0));
  if (gpu.major != 12 || gpu.minor != 0) throw std::runtime_error("this build requires SM120");
  Model model(argv[1], depth != 0, projection == PrefillProjection::CutlassFp4);
  int width = depth ? std::clamp(limit - 1, 2, depth + 1) : 0;
  Session session(model, prompt + limit, precision, std::min(chunk, prompt), attention, projection, decode, width,
                  w4a8_decode);
  session.suppress_eos = benchmark;
  std::optional<MtpSession> mtp;
  if (depth) mtp.emplace(session, width, text_lookup);
  check(cudaDeviceSynchronize());
  std::cerr << "SenseNova Preview | " << gpu.name
            << " | prefill " << (precision == Precision::W4A8 ? "W4A8" : "W4A4")
            << " | prefill chunk " << chunk << " | prefill attention "
            << (attention == PrefillAttention::Fused ? "fused BF16 tensor core" : "reference")
            << " | prefill projection "
            << (projection == PrefillProjection::PartialFp16 ? "W4A8 FP16 MMA with K32 FP16 partials" :
                projection == PrefillProjection::ScaledFp16 ? "W4A8 FP16 MMA with FP32 accumulators" :
                model.cutlass_fp4 ? "CUTLASS NVFP4 block-scaled MMA with resident layout" :
                precision == Precision::W4A4 ? "direct NVFP4 block-scaled MMA" : "checkpoint mixed MMA")
            << " | decode projection " << (session.decode_precision == Precision::W4A8 ? "W4A8 mixed MMA" :
                model.cutlass_fp4 ? "CUTLASS NVFP4 block-scaled MMA" : "direct NVFP4 block-scaled MMA")
            << " | decode attention "
            << (decode == DecodeAttention::SplitKv ? "experimental split-kv BF16 KV and FP32 partials" : "reference")
            << " | MTP depth " << depth
            << " | 200 resident FP4 matrices | 56 visits | BF16 KV, FP32 recurrent state and mHC | text, greedy\n";
  if (mtp) {
    std::cerr << "mtp_capacity=" << session.capacity << " verify=batched-mixed-w4a8/gdn-replay"
              << " head_selection=segmented-bf16"
              << " verify_attention=" << (decode == DecodeAttention::SplitKv ? "grouped-short/shared-kv-r4-16k" : "reference")
              << " draft_chain=device-ids"
              << " proposal_source=" << (text_lookup ? "bf16+text-lookup" : "bf16")
              << " mixed_weight_loads=" << (model.cutlass_fp4 ? "vector-row-major" : "row8")
              << " reserved_verify_rows=" << session.verify_rows
              << " weights_bytes=" << model.storage.bytes << " target_arena_bytes=" << session.memory.bytes
              << " draft_arena_bytes=" << mtp->draft.memory.bytes << " verify_arena_bytes=" << mtp->verifier.memory.bytes
              << " priming_scratch_bytes=" << mtp->memory.bytes << '\n';
  }
  using Clock = std::chrono::steady_clock;
  auto start = Clock::now();
  for (int offset = 0; offset < prompt;) {
    int n = std::min(chunk, prompt - offset);
    bool last = offset + n == prompt;
    if (n == 1)
      session.prompt_step(tokens[offset], last);
    else
      session.prefill(std::span(tokens).subspan(offset, n), last);
    if (mtp && limit > 2) mtp->prime_prompt_rows(tokens, offset, n);
    offset += n;
    if (benchmark && offset % 2048 == 0 && !last) {
      check(cudaDeviceSynchronize());
      std::cerr << "prefill_position=" << offset
                << " elapsed_s=" << std::chrono::duration<double>(Clock::now() - start).count() << '\n';
    }
  }
  int token;
  auto read = [&] { check(cudaMemcpy(&token, session.winner, sizeof(token), cudaMemcpyDeviceToHost)); };
  read();
  auto first = Clock::now();
  if (benchmark) std::cerr << "first_token_s=" << std::chrono::duration<double>(first - start).count() << '\n';
  int steps = 0;
  std::cout << token << '\n';
  while (steps + 1 < limit && !is_eos(token)) {
    int remaining = limit - steps - 1;
    int draft_tokens = bound_draft_tokens(depth, remaining, session.pos, session.capacity);
    if (draft_tokens) {
      auto group = mtp->round(token, draft_tokens, remaining);
      for (int i = 0; i < group.emitted; ++i) std::cout << group.ids[i] << '\n';
      steps += group.emitted;
      token = group.ids[group.emitted - 1];
    } else {
      session.step(token, true);
      read();
      std::cout << token << '\n';
      ++steps;
      if (mtp) ++mtp->tails;
    }
  }
  auto stop = Clock::now();
  std::cerr << "prompt_tokens=" << prompt
            << " prefill_and_first_ms=" << std::chrono::duration<double, std::milli>(first - start).count()
            << " decode_steps=" << steps
            << " decode_ms=" << std::chrono::duration<double, std::milli>(stop - first).count() << "\n";
  if (mtp) mtp->report(depth);
  return 0;
} catch (const std::exception& error) {
  std::cerr << "sensenova: " << error.what() << '\n';
  return 1;
}
