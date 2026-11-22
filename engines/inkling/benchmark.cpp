#include <cuda_profiler_api.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

#include "session.h"

namespace {
using Clock = std::chrono::steady_clock;
using namespace inkling;
enum class Profile { none, both, prefill, decode };

int positive(std::string_view text, int limit) {
  int value = 0;
  auto [end, ec] = std::from_chars(text.begin(), text.end(), value);
  if (ec != std::errc{} || end != text.end() || value <= 0 || value > limit)
    throw std::runtime_error("invalid benchmark argument");
  return value;
}

std::vector<int> read_ids(int limit) {
  std::vector<int> ids;
  for (;;) {
    std::cin >> std::ws;
    if (std::cin.eof()) break;
    int id;
    if (!(std::cin >> id)) throw std::runtime_error("malformed token ID");
    if (id < 0 || id >= vocabulary || ids.size() >= static_cast<size_t>(limit))
      throw std::runtime_error("input IDs exceed vocabulary or context");
    ids.push_back(id);
  }
  if (!std::cin.eof() || ids.empty()) throw std::runtime_error("invalid or empty prompt");
  return ids;
}

double seconds(Clock::time_point start, Clock::time_point end) {
  return std::chrono::duration<double>(end - start).count();
}

// Diagnostic only. Stream every teacher-forced position for an independent comparison.
void replay(Session& session, std::span<const int> ids, const char* path, size_t chunk, bool all, bool decode) {
  if (decode && chunk >= ids.size()) throw std::invalid_argument("decode replay needs a prompt and continuation");
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::vector<float> row(vocabulary);
  struct Output {
    std::vector<float>& row;
    std::ofstream& file;
  } output{row, file};
  auto observe = [](void* data, const float* logits, cudaStream_t stream) {
    auto& [row, file] = *static_cast<Output*>(data);
    check_cuda(cudaMemcpyAsync(row.data(), logits, row.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    check_cuda(cudaStreamSynchronize(stream));
    file.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
  };
  while (!ids.empty()) {
    size_t take = std::min(chunk, ids.size());
    if (all)
      session.replay(ids.first(take), observe, &output);
    else {
      session.prefill(ids.first(take));
      observe(&output, session.logits(), nullptr);
    }
    ids = ids.subspan(take);
    // Use the ordinary one-token graph after the initial batched prefix.
    if (decode) chunk = 1;
  }
  file.close();
}
}  // namespace

int main(int argc, char** argv) try {
  using namespace inkling;
  if (argc < 5)
    throw std::runtime_error(
        "usage: inkling-bench time MODEL CAPACITY OUTPUT REPEATS [--tensor-prefill] [--direct-k3-decode] "
        "[--profile|--profile-prefill|--profile-decode] [--progress] "
        "[--fill-final] [--warmup-prompt TOKENS]\n"
        "       inkling-bench replay|replay-all MODEL CAPACITY LOGITS [CHUNK] [--tensor-prefill]\n"
        "       inkling-bench replay-decode MODEL CAPACITY LOGITS PREFIX [--tensor-prefill] [--direct-k3-decode]; "
        "token IDs on stdin");
  const std::string_view mode = argv[1];
  bool all = mode == "replay-all", decode = mode == "replay-decode", diagnostic = all || decode || mode == "replay";
  bool fill_final = false, progress = false, tensor = false;
  DecodeBackend decode_backend = DecodeBackend::restored_k3;
  Profile profile = Profile::none;
  if (!diagnostic && (mode != "time" || argc < 6)) throw std::invalid_argument("invalid benchmark mode");
  size_t chunk = 1;
  int warmup_prompt = 0;
  int opt = diagnostic ? 5 : 6;
  if (diagnostic && argc > 5 && !std::string_view(argv[5]).starts_with("--")) {
    chunk = positive(argv[5], 1048576);
    ++opt;
  } else if (decode)
    throw std::invalid_argument("missing decode replay prefix length");
  for (; opt < argc; ++opt) {
    std::string_view flag = argv[opt];
    if (flag == "--tensor-prefill")
      tensor = true;
    else if (flag == "--direct-k3-decode")
      decode_backend = DecodeBackend::direct_k3;
    else if (!diagnostic && flag == "--warmup-prompt" && !warmup_prompt && opt + 1 < argc)
      warmup_prompt = positive(argv[++opt], 1048576);
    else if (!diagnostic && flag == "--progress")
      progress = true;
    else if (!diagnostic && flag == "--fill-final")
      fill_final = true;
    else if (!diagnostic && profile == Profile::none && flag == "--profile")
      profile = Profile::both;
    else if (!diagnostic && profile == Profile::none && flag == "--profile-prefill")
      profile = Profile::prefill;
    else if (!diagnostic && profile == Profile::none && flag == "--profile-decode")
      profile = Profile::decode;
    else
      throw std::invalid_argument("unknown benchmark flag");
  }
  int capacity = positive(argv[3], 1048576);
  int outputs = diagnostic ? 1 : positive(argv[4], capacity);
  int repeats = diagnostic ? 1 : positive(argv[5], 1000);
  auto ids = read_ids(capacity - outputs + (fill_final ? 0 : 1));
  Checkpoint model(argv[2]);
  Session session(model, capacity, false, tensor ? PrefillBackend::tensor_k3 : PrefillBackend::strict, decode_backend);
  if (diagnostic) {
    replay(session, ids, argv[4], chunk, all, decode);
    return 0;
  }
  int warmup_outputs = 0;
  if (warmup_prompt) {
    // Prime the same session using a short prefix and its ordinary decode graph.
    warmup_prompt = std::min(warmup_prompt, int(ids.size()));
    warmup_outputs = std::min(4, capacity - warmup_prompt + 1);
    session.prefill(std::span(ids).first(warmup_prompt));
    int token = session.next_id();
    for (int n = 1; n < warmup_outputs; ++n) {
      session.prefill(std::span(&token, 1));
      token = session.next_id();
    }
  }
  std::vector<int> generated(outputs);
  std::vector<Clock::time_point> available(outputs);
  for (int r = 0; r < repeats; ++r) {
    session.reset();
    const bool prefill_profile = profile == Profile::prefill && r == repeats - 1;
    const bool decode_profile = profile == Profile::decode && r == repeats - 1;
    if (profile == Profile::both || prefill_profile) check_cuda(cudaProfilerStart());
    auto start = Clock::now();
    struct Progress {
      Clock::time_point start;
      size_t total;
    } state{start, ids.size()};
    auto report = [](const void* data, int position) {
      const auto& state = *static_cast<const Progress*>(data);
      double elapsed = seconds(state.start, Clock::now());
      std::cerr << "prefill_completed=" << position << " prompt_tokens=" << state.total << " elapsed_s=" << elapsed
                << " prompt_tokens_per_s=" << position / elapsed << '\n';
    };
    session.prefill_interruptible(ids, nullptr, &state, progress ? +report : nullptr);
    check_cuda(cudaDeviceSynchronize());
    auto prompt_end = Clock::now();
    if (prefill_profile) check_cuda(cudaProfilerStop());
    generated[0] = session.next_id();
    available[0] = Clock::now();
    if (decode_profile) check_cuda(cudaProfilerStart());
    for (int n = 1; n < outputs; ++n) {
      session.prefill(std::span(&generated[n - 1], 1));
      generated[n] = session.next_id();
      available[n] = Clock::now();
      if (progress && (n + 1) % 128 == 0) std::cerr << "generated=" << n + 1 << '\n';
    }
    if (profile == Profile::both || decode_profile) check_cuda(cudaProfilerStop());
    // A fixed-length fill measures generation through EOS. Consume the last
    // emitted ID separately so all requested physical K/V positions are written.
    if (fill_final) {
      session.prefill(std::span(&generated.back(), 1));
      session.next_id();
    }
    size_t free, total;
    check_cuda(cudaMemGetInfo(&free, &total));
    std::cout.precision(10);
    std::cout << "{\"sample\":" << r << ",\"capacity\":" << capacity << ",\"prompt_tokens\":" << ids.size()
              << ",\"prefill_backend\":\"" << (tensor ? "tensor-k3" : "strict")
              << "\",\"decode_backend\":\"" << decode_backend_name(decode_backend)
              << "\",\"progress_sync\":" << (progress ? "true" : "false")
              << ",\"filled_positions\":" << ids.size() + outputs - (fill_final ? 0 : 1)
              << ",\"warmup_prompt_tokens\":" << warmup_prompt
              << ",\"warmup_output_tokens\":" << warmup_outputs
              << ",\"output_tokens\":" << outputs << ",\"prefill_s\":" << seconds(start, prompt_end)
              << ",\"ttft_s\":" << seconds(start, available.front())
              << ",\"decode_s\":" << seconds(available.front(), available.back())
              << ",\"free_ready_bytes\":" << session.startup_memory().free_when_ready << ",\"free_end_bytes\":" << free
              << ",\"total_bytes\":" << total << ",\"decode_token_ms\":[";
    for (int i = 1; i < outputs; ++i)
      std::cout << (i > 1 ? "," : "") << 1000 * seconds(available[i - 1], available[i]);
    std::cout << "],\"ids\":[";
    for (int i = 0; i < outputs; ++i) std::cout << (i ? "," : "") << generated[i];
    std::cout << "]}" << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
