#include "native_checkpoint.h"
#include "util/json.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <openssl/sha.h>
#include <stdexcept>
#include <sys/stat.h>
#include <unistd.h>

namespace inkling {
namespace {
using gem16::json::Value;
constexpr char manifest_hash[] = "443ab8c9310d041fef4967c7418a43c22d6ca650387d95bac27d466122be1af5";
struct Fd {
  int fd;
  ~Fd() { if (fd >= 0) close(fd); }
};
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}
size_t align256(size_t n) { return (n + 255) & ~size_t(255); }
Shard snapshot(int dir, const std::string& name, size_t expected, const std::string& digest) {
  require(!name.empty() && name.find('/') == name.npos && name != "..", "invalid checkpoint filename");
  Fd file{openat(dir, name.c_str(), O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC)};
  struct stat st{};
  require(file.fd >= 0 && fstat(file.fd, &st) == 0 && S_ISREG(st.st_mode) &&
          st.st_size > 0 && size_t(st.st_size) == expected, "invalid file or size: " + name);
  Shard result{std::make_unique_for_overwrite<std::byte[]>(expected), expected, 0};
  size_t at = 0;
  while (at < expected) {
    auto n = read(file.fd, result.data.get()+at, expected-at);
    if (n < 0 && errno == EINTR) continue;
    require(n > 0, "short read: " + name);
    at += n;
  }
  unsigned char out[SHA256_DIGEST_LENGTH];
  SHA256(reinterpret_cast<const unsigned char*>(result.data.get()), expected, out);
  std::string hex;
  for (auto b : out) {
    constexpr char digits[] = "0123456789abcdef";
    hex += digits[b >> 4];
    hex += digits[b & 15];
  }
  require(hex == digest, "SHA-256 mismatch: " + name);
  return result;
}
Value parse(const std::byte* data, size_t n) {
  auto parsed = gem16::json::Parse({reinterpret_cast<const char*>(data),n},
                                   {.max_depth=32,.max_values=100000,.max_string_bytes=1<<20});
  require(parsed.ok(), "invalid checkpoint JSON");
  return std::move(parsed).value();
}
void index_shard(Checkpoint& model, Shard shard, const std::string& prefix) {
  // Both header and payload belong to the same immutable, authenticated snapshot.
  uint64_t n;
  std::memcpy(&n, shard.data.get(), sizeof(n));
  require(n >= 2 && n <= (1<<20) && n <= shard.size-8, "invalid tensor header");
  auto header = parse(shard.data.get()+8,n);
  auto base = 8+n;
  auto payload = shard.size-base;
  // Align the payload rather than its variable-length JSON header on device.
  shard.destination = align256(model.weight_bytes);
  std::vector<std::pair<size_t,size_t>> ranges;
  for (const auto& [name, value] : header.as_object()) {
    if (name == "__metadata__") continue;
    const auto& obj = value.as_object();
    auto dtype = obj.at("dtype").as_string();
    size_t width = 0;
    if (dtype=="BF16" || dtype=="F16") width=2;
    if (dtype=="U8" || dtype=="F8_E4M3") width=1;
    if (dtype=="F32") width=4;
    require(width>0, "unsupported dtype: " + name);
    std::vector<size_t> shape;
    size_t bytes = width;
    for (auto& dim : obj.at("shape").as_array()) {
      auto d = dim.as_integer();
      require(d > 0 && size_t(d) <= payload/bytes, "invalid shape: " + name);
      bytes *= d;
      shape.push_back(d);
    }
    const auto& span = obj.at("data_offsets").as_array();
    require(span.size()==2, "invalid span: " + name);
    size_t lo=span[0].as_integer(), hi=span[1].as_integer();
    require(lo<=hi && hi<=payload && hi-lo==bytes && lo%width==0, "invalid extent: " + name);
    ranges.emplace_back(lo,hi);
    require(model.tensors.emplace(prefix+name, Tensor{shard.destination+lo,bytes,shape,dtype}).second,
            "duplicate tensor: " + name);
  }
  std::sort(ranges.begin(),ranges.end());
  size_t end=0;
  for (auto [lo,hi] : ranges) { require(lo==end,"overlap or hole"); end=hi; }
  require(end==payload, "incomplete tensor storage");
  shard.payload_offset = base;
  model.weight_bytes = shard.destination + payload;
  model.shards.push_back(std::move(shard));
}
}
std::string verified_tokenizer(const std::filesystem::path& path) {
  Fd root{open(path.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)};
  require(root.fd>=0, "cannot open checkpoint directory");
  auto raw = snapshot(root.fd,"checkpoint.json",5931,manifest_hash);
  auto manifest = parse(raw.data.get(),raw.size);
  const auto& meta = manifest.as_object().at("files").as_object().at("tokenizer.json").as_object();
  auto data = snapshot(root.fd,"tokenizer.json",meta.at("size").as_integer(),meta.at("sha256").as_string());
  return {reinterpret_cast<const char*>(data.data.get()),data.size};
}
Checkpoint::Checkpoint(const std::filesystem::path& path) {
  Fd root{open(path.c_str(),O_RDONLY|O_DIRECTORY|O_NOFOLLOW|O_CLOEXEC)};
  require(root.fd>=0, "cannot open checkpoint directory");
  auto raw = snapshot(root.fd,"checkpoint.json",5931,manifest_hash);
  auto manifest = parse(raw.data.get(),raw.size);
  const auto& files = manifest.as_object().at("files").as_object();
  for (const auto& [name,meta] : files) {
    auto size = meta.as_object().at("size").as_integer();
    require(size>0 && size < (2LL<<30), "file too large");
    auto shard = snapshot(root.fd,name,size,meta.as_object().at("sha256").as_string());
    if (name.ends_with(".safetensors")) {
      auto prefix = name=="text.safetensors" ? "" : name.substr(0,8)+".";
      index_shard(*this,std::move(shard),prefix);
    }
  }
  require(shards.size()==25 && tensors.size()==1016,"invalid v1 inventory");
}
Plan::Plan(int capacity, PrefillBackend backend)
    : capacity(capacity),
      chunk_rows(std::min(capacity, backend == PrefillBackend::strict ? strict_prefill_rows : prefill_rows)),
      backend(backend) {
  require(capacity > 0 && capacity <= 1048576, "capacity outside 1..1048576");
  bank_bytes = chunk_rows * bank_per_row;
  work_bytes = (size_t(8)<<20) + prefill_score_bytes() + prefill_frame_bytes(chunk_rows) + prefill_partial_bytes() + packed_activation_bytes();
  for (int i=0;i<48;++i) {
    int layer = i<6 ? i : i<42 ? 6+(i-6)%12 : i-24;
    int slots = layer%6==5 ? capacity : std::min(capacity,1024);
    visits[i]={layer,slots,cache_bytes};
    // Two INT8 vectors, each with one binary16 scale per 64 signed values.
    cache_bytes += size_t(slots)*2*(1024+16*sizeof(uint16_t));
  }
}
void check_cuda(cudaError_t status) {
  if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void DeviceBuffer::allocate(size_t n) {
  require(data==nullptr && n>0,"invalid repeated or empty device allocation");
  check_cuda(cudaMalloc(reinterpret_cast<void**>(&data),n));
}
Resident::Resident(Checkpoint& model, const Plan& plan) : plan(plan) {
  require(!model.shards.empty(),"checkpoint snapshots already uploaded");
  int device;
  cudaDeviceProp properties{};
  check_cuda(cudaGetDevice(&device));
  check_cuda(cudaGetDeviceProperties(&properties,device));
  require(properties.major==12 && properties.minor==0,"Inkling v1 requires the SM120 CUDA backend");
  size_t total;
  check_cuda(cudaMemGetInfo(&free_before,&total));
  require(model.weight_bytes + plan.state_bytes() + plan.desktop_reserve <= free_before,
          "weights, session and desktop reserve exceed available VRAM");
  weights.allocate(model.weight_bytes);
  for (auto& s : model.shards) {
    check_cuda(cudaMemcpy(weights.data+s.destination,s.data.get()+s.payload_offset,
                          s.size-s.payload_offset,cudaMemcpyHostToDevice));
  }
  check_cuda(cudaMemGetInfo(&free_after_weights,&total));
  state.allocate(plan.state_bytes());
  check_cuda(cudaMemGetInfo(&free_after_state,&total));
  require(free_after_state >= plan.desktop_reserve, "desktop reserve exhausted");
  model.shards.clear();
}
}
