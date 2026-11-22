#include <cuda_profiler_api.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <new>
#include <stdexcept>
#include <vector>

#include "session.h"

namespace {
std::atomic<size_t> allocations{0};
thread_local bool count_allocations = false;
}  // namespace
void* operator new(size_t bytes) {
  if (count_allocations) ++allocations;
  if (void* p = std::malloc(std::max<size_t>(bytes, 1))) return p;
  throw std::bad_alloc();
}
void* operator new[](size_t bytes) { return ::operator new(bytes); }
void* operator new(size_t bytes, std::align_val_t align) {
  if (count_allocations) ++allocations;
  void* p = nullptr;
  if (!posix_memalign(&p, size_t(align), std::max<size_t>(bytes, 1))) return p;
  throw std::bad_alloc();
}
void* operator new[](size_t bytes, std::align_val_t align) { return ::operator new(bytes, align); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, size_t, std::align_val_t) noexcept { std::free(p); }
namespace {
using namespace inkling;
std::vector<float> reference(const std::filesystem::path& p, size_t n) {
  std::vector<float> v(n);
  std::ifstream f(p, std::ios::binary);
  if (!f.read(reinterpret_cast<char*>(v.data()), n * sizeof(float)) || f.peek() != EOF)
    throw std::runtime_error("invalid fixture: " + p.string());
  return v;
}
double relative(const float* y, const float* x, int n) {
  double e = 0, s = 0;
  for (int i = 0; i < n; ++i) {
    double d = y[i] - x[i];
    e += d * d;
    s += double(x[i]) * x[i];
  }
  return std::sqrt(e / std::max(s, 1.e-30));
}
bool same_bits(std::span<const float> a, std::span<const float> b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size_bytes()) == 0;
}
template <class F>
void require_rejection(F operation) {
  try {
    operation();
  } catch (const std::runtime_error&) {
    return;
  }
  throw std::logic_error("invalid session operation was accepted");
}
void check_sampling(Checkpoint& model) {
  Session session(model, 128, true);
  const int ids[] = {371, 151451, 149879, 151194, 149884, 152717, 13, 371};
  std::vector<float> before(vocabulary), after(vocabulary);
  session.prefill(ids);
  int greedy = session.next_id();
  check_cuda(cudaMemcpy(before.data(), session.logits(), before.size() * sizeof(float), cudaMemcpyDeviceToHost));
  gem16::SamplingOptions options{.enabled = true, .top_k = 1, .seed = 372};
  allocations.store(0);
  count_allocations = true;
  int top = session.sample(options, 0);
  count_allocations = false;
  if (top != greedy || allocations.load()) throw std::runtime_error("top-k=1 or allocation boundary failed");
  check_cuda(cudaMemcpy(after.data(), session.logits(), after.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (!same_bits(before, after)) throw std::runtime_error("sampling changed source logits");
  options.top_k = 0;
  options.top_p = .9f;
  options.penalties = {.frequency = .3f, .presence = .2f};
  std::array<int, 8> baseline{};
  for (int pass = 0; pass < 2; ++pass) {
    session.reset();
    session.prefill(ids);
    for (size_t i = 0; i < baseline.size(); ++i) {
      int id = session.sample(options, i);
      if (id < 0 || id >= vocabulary || (pass && id != baseline[i]))
        throw std::runtime_error("seeded sampling or reset failed");
      baseline[i] = id;
      session.prefill(std::span(&id, 1));
    }
  }
  session.reset();
  std::array<int, 70> long_ids{};
  int polls = 0;
  struct Abort {
    int* count;
  };
  Abort cancel{&polls};
  bool completed = session.prefill_interruptible(
      long_ids, [](const void* p) { return ++*static_cast<const Abort*>(p)->count >= 3; }, &cancel);
  if (completed) throw std::runtime_error("prefill cancellation was ignored");
  require_rejection([&] { session.next_id(); });
  session.prefill(ids);
  if (session.next_id() != greedy) throw std::runtime_error("cancelled prefix survived reset");
  std::cout
      << "top_k_1=greedy source_logits=unchanged sampled_new_calls=0 seeded_reset=identical prefill_cancel=reset\n";
}
// Exercise each graph on both sides of its length boundary against eager dispatch.
void check_graphs(Checkpoint& model, DecodeBackend decode = DecodeBackend::restored_k3, bool long_attention = false) {
  constexpr int ring_stops[] = {1022, 1023, 1024, 1025, 2046, 2047, 2048, 2049};
  constexpr int long_stops[] = {49152, 49153, 49154, 63999, 64000, 64001};
  const auto stops = long_attention ? std::span<const int>(long_stops) : std::span<const int>(ring_stops);
  const int capacity = stops.back();
  std::vector<int> ids(capacity);
  for (int i = 0; i < capacity; ++i) ids[i] = (371 + i * 1993) % vocabulary;
  const auto prefill =
      long_attention || decode == DecodeBackend::direct_k3 ? PrefillBackend::tensor_k3 : PrefillBackend::strict;
  Session session(model, capacity, false, prefill, decode);
  std::vector<float> expected(std::size(stops) * vocabulary), actual(vocabulary);
  for (bool eager : {true, false}) {
    session.reset();
    int position = 0, index = 0;
    for (int stop : stops) {
      session.enable_trace(false);
      if (stop - position > 1) session.prefill(std::span(ids).subspan(position, stop - position - 1));
      session.enable_trace(eager);
      session.prefill(std::span(&ids[stop - 1], 1));
      auto baseline = std::span(expected).subspan(index * vocabulary, vocabulary);
      auto dest = eager ? baseline : std::span(actual);
      check_cuda(cudaMemcpy(dest.data(), session.logits(), dest.size_bytes(), cudaMemcpyDeviceToHost));
      if (!eager && !same_bits(baseline, actual))
        throw std::runtime_error("graph and eager logits differ at " + std::to_string(stop));
      if (!eager) std::cout << "length=" << stop << " graph_logits=identical" << std::endl;
      position = stop;
      ++index;
    }
  }
}
void check_wrap(Checkpoint& model) {
  constexpr int capacity = 1031;
  std::array<int, capacity - 1> ids{};
  constexpr int probes[] = {371, 151451, 149879, 151194, 149884, 152717, 13, 68014};
  uint32_t random = 7;
  for (auto& id : ids) {
    random = random * 1664525u + 1013904223u;
    id = probes[random >> 29];
  }
  Session session(model, capacity);
  std::vector<float> baseline(vocabulary), last(vocabulary);
  int prediction = -1;
  for (int chunk : {int(ids.size()), 97}) {
    session.reset();
    for (size_t i = 0; i < ids.size(); i += chunk) {
      session.prefill(std::span(ids).subspan(i, std::min<size_t>(chunk, ids.size() - i)));
    }
    int next = session.next_id();
    if (prediction >= 0 && prediction != next) throw std::runtime_error("ring wrap changed next token");
    prediction = next;
    session.prefill(std::span(&next, 1));
    check_cuda(cudaMemcpy(last.data(), session.logits(), last.size() * 4, cudaMemcpyDeviceToHost));
    if (!std::all_of(last.begin(), last.end(), [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("nonfinite post-wrap logits");
    if (chunk == int(ids.size()))
      baseline = last;
    else if (!same_bits(baseline, last))
      throw std::runtime_error("post-wrap logits changed across reset and chunked prefill");
    std::cout << "positions=" << capacity << " chunk=" << chunk << " generated=" << prediction
              << " next=" << session.next_id() << std::endl;
  }
}
}  // namespace
int main(int argc, char** argv) try {
  using namespace inkling;
  if (argc != 3 && argc != 4)
    throw std::runtime_error("usage: inkling-validate-session CHECKPOINT FIXTURES [--profile] or CHECKPOINT --wrap");
  Checkpoint model(argv[1]);
  if (argc == 3 && std::string_view(argv[2]) == "--sampling") {
    check_sampling(model);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--graphs") {
    check_graphs(model);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--direct-graphs") {
    check_graphs(model, DecodeBackend::direct_k3);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--long-attention-graphs") {
    check_graphs(model, DecodeBackend::direct_k3, true);
    return 0;
  }
  if (argc == 3 && std::string_view(argv[2]) == "--wrap") {
    check_wrap(model);
    return 0;
  }
  bool profile = argc == 4;
  if (profile && std::string_view(argv[3]) != "--profile") throw std::runtime_error("unknown validation mode");
  constexpr int tokens[] = {371, 151451, 149879, 151194, 149884, 152717, 13, 371};
  constexpr int n = std::size(tokens);
  std::filesystem::path fixtures = argv[2];
  auto logits = reference(fixtures / "int8.f32", n * vocabulary);
  auto visits = reference(fixtures / "visits.f32", 48 * n * hidden_size);
  std::vector<float> output(vocabulary), last(vocabulary), trace(48 * hidden_size);
  Session session(model, n);
  session.enable_trace(true);
  bool good = true;
  int matched = 0;
  for (int t = 0; t < n; ++t) {
    session.prefill(std::span(tokens + t, 1));
    int top = session.next_id();
    check_cuda(cudaMemcpy(output.data(), session.logits(), output.size() * 4, cudaMemcpyDeviceToHost));
    check_cuda(cudaMemcpy(trace.data(), session.visit_trace(), trace.size() * 4, cudaMemcpyDeviceToHost));
    auto expected = logits.data() + t * vocabulary;
    int gold = std::max_element(expected, expected + vocabulary) - expected;
    double delta = relative(output.data(), expected, vocabulary);
    double max_visit = 0;
    int exact_visits = 0;
    for (int i = 0; i < 48; ++i) {
      auto e = relative(trace.data() + i * hidden_size, visits.data() + (i * n + t) * hidden_size, hidden_size);
      max_visit = std::max(max_visit, e);
      exact_visits += same_bits(std::span(trace).subspan(i * hidden_size, hidden_size),
                                std::span(visits).subspan((i * n + t) * hidden_size, hidden_size));
      good &= e < .12;
    }
    std::cout << "position=" << t << " top=" << top << " reference=" << gold << " logits_relative_l2=" << delta
              << " max_visit_relative_l2=" << max_visit << " exact_visits=" << exact_visits << '\n';
    good &= delta < .055;
    matched += top == gold;
  }
  last = output;
  session.enable_trace(false);
  if (profile) check_cuda(cudaProfilerStart());
  session.reset();
  allocations.store(0);
  count_allocations = true;
  session.prefill(std::span(tokens, 5));
  int generated = session.next_id();
  session.prefill(std::span(&generated, 1));
  session.next_id();
  count_allocations = false;
  if (profile) check_cuda(cudaProfilerStop());
  if (allocations.load()) throw std::runtime_error("recurring C++ heap allocation");
  std::cout << "recurring_new_calls=" << allocations << '\n';
  for (int chunk : {n, 3}) {
    session.reset();
    for (int i = 0; i < n; i += chunk) session.prefill(std::span(tokens + i, std::min(chunk, n - i)));
    check_cuda(cudaMemcpy(output.data(), session.logits(), output.size() * 4, cudaMemcpyDeviceToHost));
    if (!same_bits(last, output)) throw std::runtime_error("partition or reset altered final logits");
  }
  require_rejection([&] { session.prefill(std::span(tokens, 1)); });
  session.reset();
  require_rejection([&] { session.next_id(); });
  require_rejection([&] { session.logits(); });
  session.prefill(std::span(tokens, 1));
  int first = session.next_id();
  const int invalid[] = {tokens[1], vocabulary};
  require_rejection([&] { session.prefill(invalid); });
  session.enable_trace(true);
  require_rejection([&] { session.visit_trace(); });
  if (first != session.next_id()) throw std::runtime_error("invalid input changed prediction");
  session.prefill(std::span(tokens + 1, n - 1));
  check_cuda(cudaMemcpy(output.data(), session.logits(), output.size() * sizeof(float), cudaMemcpyDeviceToHost));
  if (!same_bits(last, output)) throw std::runtime_error("invalid input advanced session state");
  if (!good || matched != n) throw std::runtime_error("session reference mismatch");
  std::cout << "top1=" << matched << "/" << n << " whole_chunk_single_reset=identical\n";
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
