#include <openssl/sha.h>

#include <cmath>
#include <cstring>
#include <map>
#include <span>

#include "cuda/nvfp4/sm120_layout.h"
#include "model.h"
#include "model/safetensors.h"
#include "platform/mapped_file.h"
#include "w4a4_prefill.h"

namespace sense {
namespace {
template <class T>
T checked(gem16::Result<T> result) {
  if (!result.ok()) throw std::runtime_error(result.status().message());
  return std::move(result.value());
}
using namespace gem16::internal;
struct Loader {
  MappedFile file;
  std::map<std::string, StoredTensor> fields;
  Storage& storage;
  bool cutlass_fp4;
  Loader(const std::filesystem::path& path, Storage& storage, bool cutlass_fp4)
      : storage(storage), cutlass_fp4(cutlass_fp4) {
    auto tensors = checked(LoadSafetensorsFile(path));
    file = checked(MappedFile::Open(path));
    if (file.size() != 9382671592ULL) throw std::runtime_error("wrong checkpoint size");
    unsigned char digest[SHA256_DIGEST_LENGTH];
    SHA256(reinterpret_cast<const unsigned char*>(file.data()), file.size(), digest);
    constexpr char hex[] = "0123456789abcdef";
    std::string hash;
    for (auto v : digest) {
      hash += hex[v >> 4];
      hash += hex[v & 15];
    }
    if (hash != "1e420ea69111b7bb3c7c529cdbbb4ff4e6ebb531c0cd2be5c634cd88cd40eaca")
      throw std::runtime_error("expected gitcommit90 Preview 8edc128, SHA-256 mismatch");
    for (const auto& t : tensors) fields.emplace(t.name, t);
  }
  std::span<const uint8_t> bytes(const std::string& key, std::string_view type, const std::vector<uint64_t>& shape) {
    const auto found = fields.find(key);
    if (found == fields.end()) throw std::runtime_error("missing tensor " + key);
    const auto& t = found->second;
    if (t.dtype != type || t.shape != shape || t.absolute_offset > file.size() ||
        t.length > file.size() - t.absolute_offset)
      throw std::runtime_error("invalid tensor " + key);
    return {reinterpret_cast<const uint8_t*>(file.data()) + t.absolute_offset, t.length};
  }
  template <class T>
  const T* upload(std::span<const uint8_t> data) {
    auto* dest = storage.reserve<T>(data.size() / sizeof(T));
    check(cudaMemcpy(dest, data.data(), data.size(), cudaMemcpyHostToDevice));
    return dest;
  }
  const BF* bf(const std::string& key, const std::vector<uint64_t>& shape) {
    return upload<BF>(bytes(key, "BF16", shape));
  }
  float multiplier(const std::string& key) {
    float value;
    std::memcpy(&value, bytes(key, "F32", {}).data(), sizeof(value));
    if (!(value > 0 && std::isfinite(value) && std::isfinite(1 / value)))
      throw std::runtime_error("invalid scale " + key);
    return value;
  }
  Matrix matrix(const std::string& key, unsigned n, unsigned k) {
    auto weights = bytes(key + ".weight", "U8", {n, k / 2});
    auto scales = bytes(key + ".weight_scale", "F8_E4M3", {n, k / 16});
    float activation = multiplier(key + ".input_scale");
    float weight_divisor = 1 / multiplier(key + ".weight_scale_2");
    const uint8_t *packed, *blocks;
    if (cutlass_fp4) {
      if (n % w4a4_scale_tile_rows || k % 128) throw std::runtime_error("invalid CUTLASS W4A4 matrix shape");
      std::vector<uint8_t> interleaved(scales.size());
      int groups = k / 16;
      for (unsigned row = 0; row < n; ++row)
        for (int column = 0; column < groups; column += 4)
          std::memcpy(interleaved.data() + w4a4_scale_offset(row, column, groups),
                      scales.data() + size_t(row) * groups + column, 4);
      packed = upload<uint8_t>(weights);
      blocks = upload<uint8_t>(interleaved);
    } else {
      auto layout = checked(PlanSm120Nvfp4SourceLayout(n, k));
      packed = upload<uint8_t>(checked(TileSm120Nvfp4Weights(layout, weights)));
      blocks = upload<uint8_t>(checked(TileSm120Nvfp4WeightScales(layout, scales)));
    }
    return {static_cast<int>(n),
            static_cast<int>(k),
            packed,
            blocks,
            1 / activation,
            weight_divisor,
            activation};
  }
  Router router(const std::string& key) {
    return {upload<float>(bytes(key + ".weight", "F32", {8, 8192})), upload<float>(bytes(key + ".bias", "F32", {8}))};
  }
};
}  // namespace
Model::Model(const std::filesystem::path& path, bool load_draft, bool cutlass_fp4) : cutlass_fp4(cutlass_fp4) {
  Loader load(path, storage, cutlass_fp4);
  embed = load.bf("model.language_model.embed_tokens.weight", {vocab, hidden});
  head = load.bf("lm_head.weight", {vocab, hidden});
  norm = load.bf("model.language_model.norm.weight", {hidden});
  for (int i = 0; i < 32; ++i) {
    auto& l = layers[i];
    const auto p = "model.language_model.layers." + std::to_string(i) + ".";
    l.input_norm = load.bf(p + "input_layernorm.weight", {hidden});
    l.ffn_norm = load.bf(p + "post_attention_layernorm.weight", {hidden});
    l.gate = load.matrix(p + "mlp.gate_proj", inner, hidden);
    l.up = load.matrix(p + "mlp.up_proj", inner, hidden);
    l.down = load.matrix(p + "mlp.down_proj", hidden, inner);
    if (i % 4 == 3) {
      auto attn = p + "self_attn.";
      l.q = load.matrix(attn + "q_proj", 8192, hidden);
      l.k = load.matrix(attn + "k_proj", 1024, hidden);
      l.v = load.matrix(attn + "v_proj", 1024, hidden);
      l.out = load.matrix(attn + "o_proj", hidden, hidden);
      l.q_norm = load.bf(attn + "q_norm.weight", {256});
      l.k_norm = load.bf(attn + "k_norm.weight", {256});
    } else {
      auto gdn = p + "linear_attn.";
      l.qkv = load.matrix(gdn + "in_proj_qkv", 8192, hidden);
      l.z = load.matrix(gdn + "in_proj_z", hidden, hidden);
      l.out = load.matrix(gdn + "out_proj", hidden, hidden);
      l.a = load.bf(gdn + "in_proj_a.weight", {32, hidden});
      l.b = load.bf(gdn + "in_proj_b.weight", {32, hidden});
      l.conv = load.bf(gdn + "conv1d.weight", {8192, 1, 4});
      l.a_log = load.bf(gdn + "A_log", {32});
      l.dt = load.bf(gdn + "dt_bias", {32});
      l.gdn_norm = load.bf(gdn + "norm.weight", {128});
    }
    if (i >= 4 && i < 28) {
      l.mhc_attn = load.router(p + "mhc_attn");
      l.mhc_ffn = load.router(p + "mhc_ffn");
    }
  }
  if (load_draft) {
    const std::string p = "mtp.layers.0.";
    const auto attn = p + "self_attn.", mlp = p + "mlp.";
    draft = DraftWeights{
        .embed_norm = load.bf("mtp.pre_fc_norm_embedding.weight", {hidden}),
        .hidden_norm = load.bf("mtp.pre_fc_norm_hidden.weight", {hidden}),
        .fc = load.bf("mtp.fc.weight", {hidden, 2 * hidden}),
        .norm = load.bf("mtp.norm.weight", {hidden}),
        .input_norm = load.bf(p + "input_layernorm.weight", {hidden}),
        .ffn_norm = load.bf(p + "post_attention_layernorm.weight", {hidden}),
        .q_norm = load.bf(attn + "q_norm.weight", {256}),
        .k_norm = load.bf(attn + "k_norm.weight", {256}),
        .q = load.bf(attn + "q_proj.weight", {2 * hidden, hidden}),
        .k = load.bf(attn + "k_proj.weight", {1024, hidden}),
        .v = load.bf(attn + "v_proj.weight", {1024, hidden}),
        .out = load.bf(attn + "o_proj.weight", {hidden, hidden}),
        .gate = load.bf(mlp + "gate_proj.weight", {inner, hidden}),
        .up = load.bf(mlp + "up_proj.weight", {inner, hidden}),
        .down = load.bf(mlp + "down_proj.weight", {hidden, inner}),
    };
  }
}
}  // namespace sense
