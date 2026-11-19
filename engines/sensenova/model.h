#pragma once
#include <cuda_runtime_api.h>

#include <array>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace sense {
inline constexpr int hidden = 4096, inner = 12288, vocab = 248320;
inline constexpr int max_context = 17519;
using BF = std::uint16_t;

inline void check(cudaError_t result) {
  if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
}

// All allocations are made during loading or session setup. Pointers survive every visit.
struct Storage {
  Storage() = default;
  Storage(const Storage&) = delete;
  Storage& operator=(const Storage&) = delete;
  ~Storage() {
    for (auto ptr : owned) cudaFree(ptr);
  }
  template <typename T>
  T* reserve(size_t elements) {
    owned.push_back(nullptr);
    size_t requested = elements * sizeof(T);
    auto error = cudaMalloc(&owned.back(), requested);
    if (error == cudaErrorMemoryAllocation)
      throw std::runtime_error("insufficient CUDA memory to reserve " + std::to_string(requested) + " bytes");
    check(error);
    bytes += requested;
    return static_cast<T*>(owned.back());
  }
  std::vector<void*> owned;
  size_t bytes = 0;
};
enum class Precision { W4A4, W4A8 };
inline Precision consume_precision_option(int& argc, char**& argv) {
  if (argc < 2 || std::string_view(argv[1]) != "--precision") return Precision::W4A8;
  if (argc < 3) throw std::runtime_error("missing precision");
  std::string_view value = argv[2];
  argc -= 2;
  argv += 2;
  if (value == "w4a4") return Precision::W4A4;
  if (value == "w4a8") return Precision::W4A8;
  throw std::runtime_error("expected --precision w4a4 or w4a8");
}
inline constexpr int max_prefill_rows = 8192;
inline int consume_prefill_option(int& argc, char**& argv, Precision precision) {
  if (argc < 2 || std::string_view(argv[1]) != "--prefill-chunk") return precision == Precision::W4A8 ? 1024 : 1;
  if (argc < 3) throw std::runtime_error("missing prefill chunk size");
  int rows = 0;
  std::string_view arg = argv[2];
  auto [end, ec] = std::from_chars(arg.data(), arg.data() + arg.size(), rows);
  if (ec != std::errc{} || end != arg.data() + arg.size() || rows < 1 || rows > max_prefill_rows)
    throw std::runtime_error("prefill chunk must be 1..8192");
  argc -= 2;
  argv += 2;
  return rows;
}
enum class PrefillAttention { Reference, Fused };
inline PrefillAttention consume_attention_option(int& argc, char**& argv, int chunk) {
  if (argc < 2 || std::string_view(argv[1]) != "--prefill-attention") return PrefillAttention::Reference;
  if (argc < 3) throw std::runtime_error("missing prefill attention mode");
  std::string_view mode = argv[2];
  argc -= 2;
  argv += 2;
  if (mode == "reference") return PrefillAttention::Reference;
  if (mode == "fused" && chunk > 1) return PrefillAttention::Fused;
  throw std::runtime_error("expected reference or fused (fused requires prefill chunk > 1)");
}
enum class PrefillProjection { MixedMma, ScaledFp16, PartialFp16, CutlassFp4 };
inline PrefillProjection consume_projection_option(int& argc, char**& argv, Precision precision, int chunk) {
  if (argc < 2 || std::string_view(argv[1]) != "--prefill-projection") return PrefillProjection::MixedMma;
  if (argc < 3) throw std::runtime_error("missing prefill projection mode");
  std::string_view mode = argv[2];
  argc -= 2;
  argv += 2;
  if (mode == "mixed") return PrefillProjection::MixedMma;
  if (mode == "cutlass-fp4" && precision == Precision::W4A4) return PrefillProjection::CutlassFp4;
  if (mode == "scaled-fp16" && precision == Precision::W4A8 && chunk > 1) return PrefillProjection::ScaledFp16;
  if (mode == "partial-fp16" && precision == Precision::W4A8 && chunk > 1) return PrefillProjection::PartialFp16;
  throw std::runtime_error("expected mixed, scaled-fp16 or partial-fp16 (W4A8 with chunk > 1), or cutlass-fp4 (W4A4)");
}
enum class DecodeAttention { Reference, SplitKv };
inline DecodeAttention consume_decode_attention_option(int& argc, char**& argv) {
  if (argc < 2 || std::string_view(argv[1]) != "--decode-attention") return DecodeAttention::Reference;
  if (argc < 3) throw std::runtime_error("missing decode attention mode");
  std::string_view mode = argv[2];
  argc -= 2;
  argv += 2;
  if (mode == "reference") return DecodeAttention::Reference;
  if (mode == "split-kv") return DecodeAttention::SplitKv;
  throw std::runtime_error("expected --decode-attention reference or split-kv");
}
inline bool consume_w4a8_decode_option(int& argc, char**& argv, Precision precision, PrefillProjection projection) {
  if (argc < 2 || std::string_view(argv[1]) != "--decode-precision") return false;
  if (argc < 3 || std::string_view(argv[2]) != "w4a8" ||
      precision != Precision::W4A4 || projection != PrefillProjection::CutlassFp4)
    throw std::runtime_error("--decode-precision w4a8 requires W4A4 with cutlass-fp4 prefill");
  argc -= 2;
  argv += 2;
  return true;
}
struct Matrix {
  int rows, cols;
  const uint8_t *packed, *blocks;
  float activation_divisor, weight_divisor;
  float activation_global_scale;
};
struct Router {
  const float *weight, *bias;
};
struct Layer {
  const BF *input_norm, *ffn_norm;
  Matrix up, gate, down, qkv, z, q, k, v, out;
  const BF *q_norm, *k_norm, *conv, *a, *b, *a_log, *dt, *gdn_norm;
  Router mhc_attn, mhc_ffn;
};
struct DraftWeights {
  const BF *embed_norm, *hidden_norm, *fc, *norm;
  const BF *input_norm, *ffn_norm, *q_norm, *k_norm;
  const BF *q, *k, *v, *out, *gate, *up, *down;
};
struct Model {
  Storage storage;
  const bool cutlass_fp4;
  const BF *embed, *head, *norm;
  std::array<Layer, 32> layers{};
  std::optional<DraftWeights> draft;
  explicit Model(const std::filesystem::path& path, bool load_draft = false, bool cutlass_fp4 = false);
};
}  // namespace sense
