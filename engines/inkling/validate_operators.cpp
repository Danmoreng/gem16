#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

#include "operators.h"

namespace {
using namespace inkling;
std::vector<float> read(const std::filesystem::path& p, size_t count) {
  std::vector<float> values(count);
  std::ifstream file(p, std::ios::binary);
  if (!file.read(reinterpret_cast<char*>(values.data()), count * 4) || file.peek() != EOF)
    throw std::runtime_error("invalid reference: " + p.string());
  return values;
}
std::vector<float> copy(const float* data, size_t n) {
  std::vector<float> v(n);
  check_cuda(cudaMemcpy(v.data(), data, n * 4, cudaMemcpyDeviceToHost));
  return v;
}
void compare(const std::filesystem::path& prefix, std::string name, const float* device, size_t width, float limit,
             const std::vector<int>& permutation = {0}) {
  auto expected = read(prefix.string() + name + ".f32", width * permutation.size());
  auto actual = copy(device, expected.size());
  double error = 0, norm = 0, peak = 0;
  for (size_t slot = 0; slot < permutation.size(); ++slot)
    for (size_t i = 0; i < width; ++i) {
      double e = expected[permutation[slot] * width + i];
      double delta = actual[slot * width + i] - e;
      error += delta * delta;
      norm += e * e;
      peak = std::max(peak, std::abs(delta));
    }
  double rel = std::sqrt(error / std::max(1.e-30, norm));
  std::cout << name << " relative_l2=" << rel << " max_abs=" << peak << '\n';
  if (!(rel <= limit)) throw std::runtime_error(name + " failed relative L2");
}
}  // namespace
int main(int argc, char** argv) try {
  using namespace inkling;
  if (argc != 3) throw std::runtime_error("usage: inkling-validate-operators CHECKPOINT FIXTURES");
  Checkpoint model(argv[1]);
  Plan plan(5);
  Resident gpu(model, plan);
  initialize_operators();
  Bindings bind{model, gpu};
  auto work = reinterpret_cast<RoutedWork*>(gpu.state.data);
  auto x = reinterpret_cast<float*>(work + 1);
  auto out = x + 2304;
  DeviceBuffer capture_buffer;
  capture_buffer.allocate((8 * 2304 + 8 * 1152) * sizeof(float));
  auto gate = reinterpret_cast<float*>(capture_buffer.data);
  RoutedCapture capture{gate, gate + 8 * 2304};
  for (int layer : {6, 20}) {
    std::cout << "layer=" << layer << '\n';
    auto p = std::filesystem::path(argv[2]) / ("layer-" + std::to_string(layer) + "-");
    auto input = read(p.string() + "x.f32", 2304);
    check_cuda(cudaMemcpy(x, input.data(), 2304 * 4, cudaMemcpyHostToDevice));
    project(bind.matrix("model.llm.layers." + std::to_string(layer) + ".attn.wq_du.weight"), x, out);
    compare(p, "q", out, 3072, 0);
    routed(Routed(bind, layer), x, work, out, capture);
    int selected[8];
    check_cuda(cudaMemcpy(selected, work->ids, sizeof(selected), cudaMemcpyDeviceToHost));
    auto ids = read(p.string() + "ids.f32", 8);
    if (!std::is_permutation(std::begin(selected), std::end(selected), ids.begin(), ids.end()))
      throw std::runtime_error("router selected different experts");
    std::vector<int> permutation;
    for (int expert : selected) {
      auto it = std::find(ids.begin(), ids.end(), expert);
      permutation.push_back(it - ids.begin());
    }
    compare(p, "weights", work->weights, 1, 1.e-6, permutation);
    compare(p, "gate", capture.gate, 2304, 0, permutation);
    compare(p, "activated", capture.activated, 1152, 0, permutation);
    compare(p, "down", work->projected, 2304, 0, permutation);
    compare(p, "out", out, 2304, 0);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
