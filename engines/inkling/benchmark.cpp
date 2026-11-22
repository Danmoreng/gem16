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
void replay(Session& session, std::span<const int> ids, const char* path, size_t chunk) {
  std::ofstream file(path, std::ios::binary);
  file.exceptions(std::ios::failbit | std::ios::badbit);
  std::vector<float> row(vocabulary);
  while (!ids.empty()) {
    size_t take = std::min(chunk, ids.size());
    session.prefill(ids.first(take));
    ids = ids.subspan(take);
    check_cuda(cudaMemcpy(row.data(), session.logits(), row.size() * sizeof(float), cudaMemcpyDeviceToHost));
    file.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
  }
  file.close();
}
}  // namespace

int main(int argc, char** argv) try {
  using namespace inkling;
  if (argc < 5)
    throw std::runtime_error(
        "inkling-bench time MODEL CAPACITY OUTPUT REPEATS [--profile] or replay MODEL CAPACITY LOGITS [CHUNK]; prompt "
        "IDs on "
        "stdin");
  bool diagnostic = std::string_view(argv[1]) == "replay";
  bool fill_final = argc == 7 && std::string_view(argv[6]) == "--fill-final";
  bool profile = argc == 7 && std::string_view(argv[6]) == "--profile";
  if (diagnostic ? (argc != 5 && argc != 6)
                 : (std::string_view(argv[1]) != "time" || (argc != 6 && !profile && !fill_final)))
    throw std::runtime_error("invalid benchmark mode or arguments");
  int capacity = positive(argv[3], 1048576);
  int outputs = diagnostic ? 1 : positive(argv[4], capacity);
  int repeats = diagnostic ? 1 : positive(argv[5], 1000);
  auto ids = read_ids(capacity - outputs + (fill_final ? 0 : 1));
  Checkpoint model(argv[2]);
  Session session(model, capacity);
  if (diagnostic) {
    replay(session, ids, argv[4], argc == 6 ? positive(argv[5], capacity) : 1);
    return 0;
  }
  std::vector<int> generated(outputs);
  for (int r = 0; r < repeats; ++r) {
    session.reset();
    if (profile) check_cuda(cudaProfilerStart());
    auto start = Clock::now();
    session.prefill(ids);
    check_cuda(cudaDeviceSynchronize());
    auto prompt_end = Clock::now();
    generated[0] = session.next_id();
    auto first = Clock::now();
    for (int n = 1; n < outputs; ++n) {
      session.prefill(std::span(&generated[n - 1], 1));
      generated[n] = session.next_id();
    }
    auto end = Clock::now();
    if (profile) check_cuda(cudaProfilerStop());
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
              << ",\"filled_positions\":" << ids.size() + outputs - (fill_final ? 0 : 1)
              << ",\"output_tokens\":" << outputs << ",\"prefill_s\":" << seconds(start, prompt_end)
              << ",\"ttft_s\":" << seconds(start, first) << ",\"decode_s\":" << seconds(first, end)
              << ",\"free_ready_bytes\":" << session.startup_memory().free_when_ready << ",\"free_end_bytes\":" << free
              << ",\"total_bytes\":" << total << ",\"ids\":[";
    for (int i = 0; i < outputs; ++i) std::cout << (i ? "," : "") << generated[i];
    std::cout << "]}" << std::endl;
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
