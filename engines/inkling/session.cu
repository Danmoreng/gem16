#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "cuda/sampling/sampling.h"
#include "operators.h"
#include "session.h"

namespace inkling {
namespace {
constexpr int H = hidden_size;
#include "attention.cuh"

struct DecodeStep {
  int token, position;
  float tau;
};
__global__ void set_step(DecodeStep* step, DecodeStep value) { *step = value; }
__global__ void embed(Matrix m, int id, float* x, const DecodeStep* step) {
  if (step) id = step->token;
  int i = blockIdx.x * 128 + threadIdx.x;
  auto w = static_cast<const __nv_fp8_e4m3*>(m.data);
  x[i] = bf(float(w[size_t(id) * H + i]) * float(static_cast<const BFloat*>(m.scales)[id]));
}
__device__ float inverse_rms(const float* x, float* scratch) {
  float sums[4]{};
  for (int i = threadIdx.x * 4; i < H; i += blockDim.x * 4) {
    for (int j = 0; j < 4; ++j) sums[j] += __fmul_rn(x[i + j], x[i + j]);
  }
  float sum = block_sum(((sums[0] + sums[1]) + sums[2]) + sums[3], scratch);
  return rsqrtf(__fadd_rn(__fmul_rn(sum, 1.f / H), 1.e-6f));
}
__global__ void rms(const float* x, const BFloat* weight, float* y, bool rounded) {
  __shared__ float scratch[512];
  float scale = inverse_rms(x, scratch);
  for (int i = threadIdx.x; i < H; i += blockDim.x) {
    float v = x[i] * scale * (weight ? float(weight[i]) : 1.f);
    y[i] = rounded ? bf(v) : v;
  }
}
__global__ void head_norm(float* x, const BFloat* weight, int dim, float threshold, float log_scale,
                          const float* dynamic_scale = nullptr) {
  if (dynamic_scale) log_scale = *dynamic_scale;
  __shared__ float scratch[128];
  int i = threadIdx.x, j = blockIdx.x * dim + i;
  float v = i < dim ? x[j] * (weight ? float(weight[j]) : 1.f) : 0;
  float sum = block_sum(v * v, scratch);
  if (i < dim) {
    float factor = threshold == 0 ? rsqrtf(sum / dim + 1.e-6f) : fminf(1.f, threshold / (sqrtf(sum) + 1.e-6f));
    x[j] = bf(bf(v * factor) * log_scale);
  }
}
struct Stack {
  const float* states[6];
  int count = 0;
};
__global__ void normalize_stack(Stack raw, float* normalized) {
  __shared__ float scratch[512];
  const float* x = raw.states[blockIdx.x];
  float scale = inverse_rms(x, scratch);
  for (int i = threadIdx.x; i < H; i += blockDim.x) normalized[blockIdx.x * H + i] = x[i] * scale;
}
// Single-query FP32 dot products follow the compact reference reduction:
// nine 256-element partials, two independently rounded products per lane.
__global__ void bank_dot(const float* normalized, const float* query, float* parts) {
  __shared__ float scratch[128];
  int i = blockIdx.x * 256 + 2 * threadIdx.x;
  auto x = normalized + blockIdx.y * H;
  float pair = __fmul_rn(x[i], query[i]) + __fmul_rn(x[i + 1], query[i + 1]);
  float value = block_sum(pair, scratch);
  if (!threadIdx.x) parts[blockIdx.y * 9 + blockIdx.x] = value;
}
__global__ void bank_logits(const float* parts, float* logits) {
  const float* p = parts + threadIdx.x * 9;
  float s = ((p[0] + p[4]) + p[8]) + (p[1] + p[5]);
  logits[threadIdx.x] = (s + (p[2] + p[6])) + (p[3] + p[7]);
}
__global__ void bank_output(const float* normalized, const float* probabilities, float* out, int states) {
  int i = blockIdx.x * 128 + threadIdx.x, j = blockIdx.y;
  float sum = 0;
  for (int k = 0; k < states; ++k) sum = fmaf(normalized[k * H + i], probabilities[j * states + k], sum);
  out[j * H + i] = sum;
}
__global__ void bank_probabilities(float* values, int count) {
  int lane = threadIdx.x;
  float* row = values + blockIdx.x * count;
  float score = lane < count ? row[lane] * (1.f / 48.f) : -INFINITY;
  float peak = score;
  for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
  float numerator = expf(score - peak), sum = numerator;
  for (int d = 16; d; d /= 2) sum += __shfl_xor_sync(0xffffffff, sum, d);
  if (lane < count) row[lane] = numerator / sum;
}
void check_blas(cublasStatus_t status) {
  if (status != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(cublasGetStatusString(status));
}
struct Blas {
  cublasHandle_t handle = nullptr;
  Blas() { check_blas(cublasCreate(&handle)); }
  ~Blas() { cublasDestroy(handle); }
};
__global__ void gate_mix(float* x, const float* msg, const float* forget, const float* gain) {
  int i = blockIdx.x * 128 + threadIdx.x;
  x[i] = __fmul_rn(1.f - tanhf(forget[i]), x[i]) + __fmul_rn(tanhf(gain[i]), msg[i]);
}
__global__ void short_conv(float* x, BFloat* history, int width, int pos, const BFloat* weights, const float* dyn,
                           const int* dynamic_pos) {
  if (dynamic_pos) pos = *dynamic_pos;
  int i = blockIdx.x * 128 + threadIdx.x;
  auto v = x[i];
  float sum = 0;
  for (int lag = 0; lag < 4; ++lag) {
    float sample = lag == 0 ? v : (pos >= lag ? float(history[((pos - lag) % 3) * width + i]) : 0);
    float w = dyn ? float(weights[lag * width + i]) + dyn[(i / 128) * 4 + lag] : float(weights[i * 4 + 3 - lag]);
    sum = fmaf(sample, w, sum);
  }
  history[(pos % 3) * width + i] = __float2bfloat16_rn(v);
  x[i] = bf((v + sum) / (dyn ? 3.f : sqrtf(5.f)));
}
__global__ void residual(const float* left, const float* right, float* y, bool rounded) {
  int i = blockIdx.x * 128 + threadIdx.x;
  float val = left ? left[i] + right[i] : right[i];
  y[i] = rounded ? bf(val) : val;
}
__global__ void cap_logits(float* logits) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < vocabulary) logits[i] = 30.f * tanhf(logits[i] / 30.f);
}
__global__ void argmax(const float* logits, int* result) {
  __shared__ int ids[256];
  int best = threadIdx.x;
  for (int i = threadIdx.x + 256; i < vocabulary; i += 256)
    if (logits[i] > logits[best]) best = i;
  ids[threadIdx.x] = best;
  for (int n = 128; n; n /= 2) {
    __syncthreads();
    if (threadIdx.x < n) {
      int a = ids[threadIdx.x], b = ids[threadIdx.x + n];
      if (logits[b] > logits[a] || (logits[b] == logits[a] && b < a)) ids[threadIdx.x] = b;
    }
  }
  if (!threadIdx.x) *result = ids[0];
}
struct GateWeights {
  Matrix down, forget, gain;
};
struct Layer {
  Routed moe;
  Matrix q, k, v, rel, gate, out, sink, kdyn, vdyn;
  const BFloat *kn, *vn, *post_attn, *post_mlp, *rel_table, *qclip, *rclip, *norms[3], *mlp_norm;
  const float *query = nullptr, *mlp_query, *query_mlp_messages = nullptr, *kv_messages = nullptr;
  GateWeights control[4];
  Layer(const Bindings& bind, int layer) : moe(bind, layer) {
    auto prefix = "model.llm.layers." + std::to_string(layer) + ".";
    auto matrix = [&](std::string name) { return bind.matrix(prefix + name); };
    auto data = [&](std::string name) { return static_cast<const BFloat*>(bind.tensor(prefix + name)); };
    bool full = layer % 6 == 5;
    q = matrix("attn.wq_du.weight");
    k = matrix("attn.wk_dv.weight");
    v = matrix("attn.wv_dv.weight");
    rel = matrix("attn.wr_du.weight");
    gate = matrix("attn.gate_attn.weight");
    out = matrix("attn.wo_ud.weight");
    sink = matrix("attn.attn_sink_proj.weight");
    auto family = full ? ".static_w" : ".weight";
    kn = data(std::string("attn.k_sconv") + family);
    vn = data(std::string("attn.v_sconv") + family);
    if (full) {
      kdyn = matrix("attn.k_sconv.weight_proj");
      vdyn = matrix("attn.v_sconv.weight_proj");
    }
    post_attn = data("attn_sconv.weight");
    post_mlp = data("mlp_sconv.weight");
    mlp_norm = data("mlp_norm.weight");
    rel_table = data("attn.rel_logits_proj.proj");
    qclip = data("attn.q_l2_clip.scale");
    rclip = data("attn.rel_l2_clip.scale");
    for (int j = 0; j < 3; ++j) {
      constexpr const char* names[] = {"q_input_norm.weight", "k_input_norm.weight", "v_input_norm.weight"};
      norms[j] = data(full ? names[j] : "attn_norm.weight");
    }
    auto floats = [&](std::string name) { return static_cast<const float*>(bind.tensor("model.llm." + name)); };
    if (layer) query = floats("attn_res.attn_queries." + std::to_string(layer - 1));
    mlp_query = floats("attn_res.mlp_queries." + std::to_string(layer));
    if (layer >= 6 && layer < 18) {
      query_mlp_messages = floats("middle_cycle_cross_pass_queries") + 2 * (layer - 6) * H;
      kv_messages = floats("middle_cycle_cross_pass_kv_queries") + 2 * (layer - 6) * H;
      for (int j = 0; j < 4; ++j) {
        constexpr const char* names[] = {"attn", "k", "v", "mlp"};
        auto ctrl = std::string("controllers.") + names[j] + ".";
        control[j] = {matrix(ctrl + "down_weight"), matrix(ctrl + "forget_weight"), matrix(ctrl + "gain_weight")};
      }
    }
  }
};
struct Banks {
  float history[5][H], pre[H], previous[2][H];
};
// Row-private activations survive a visit boundary. The cuBLAS workspace,
// scores, trace and vocabulary projection are shared across the prompt.
struct Frame {
  RoutedWork moe;
  float h[H], residual[H], sub[H], input[4][H], msg[4][H];
  float q[3072], k[1024], v[1024], relative[384], sinks[24], gate[3072];
};
struct Work {
  alignas(256) char blas_workspace[1 << 20];
  ExpertRoutes routes;
  float dot_parts[6 * 9], probabilities[24], normalized[6][H];
  float concat[2 * H], rank[64], forget[H], gain[H], attended[3072], dyn[32];
  float trace[48][H], logits[vocabulary];
  DecodeStep step;
  int next;
};
static_assert(sizeof(Banks) == Plan::bank_per_row);
static_assert(sizeof(Work) <= 8U << 20);
struct Stream {
  cudaStream_t handle{};
  Stream() { check_cuda(cudaStreamCreate(&handle)); }
  ~Stream() { cudaStreamDestroy(handle); }
  operator cudaStream_t() const { return handle; }
};
struct Graph {
  cudaGraphExec_t exec{};
  ~Graph() {
    if (exec) cudaGraphExecDestroy(exec);
  }
};
}  // namespace
size_t prefill_frame_bytes(int capacity) { return sizeof(Frame) * std::min(prefill_rows, capacity); }
struct Session::Impl {
  Resident resident;
  const Plan& plan;
  size_t free_when_ready = 0;
  int position = 0;
  bool failed = false;
  bool trace = false;
  bool trace_ready = false;
  std::vector<Layer> layers;
  Matrix embedding, head;
  const BFloat *embed_norm, *final_norm;
  const float* final_query;
  std::byte* cache;
  BFloat* conv;
  Frame* frames;
  Banks* banks;
  Work* w;
  float *scores, *attention_partials;
  int* host_id = nullptr;
  Stream stream;
  Blas blas;
  Graph graphs[3];
  const DecodeStep* capture_step = nullptr;
  // Preallocated sampling inputs and CUB scratch for the exact output vocabulary.
  DeviceBuffer sampling_buffer;
  float *adjusted = nullptr, *sorted_logits = nullptr;
  double* cdf = nullptr;
  uint32_t *token_ids = nullptr, *sorted_ids = nullptr, *mask = nullptr, *counts = nullptr, *selected = nullptr;
  size_t cub_bytes = 0;
  static constexpr size_t mask_words = (vocabulary + 31) / 32;
  void initialize_sampling() {
    auto bytes = gem16::internal::SamplingWorkspaceBytes(vocabulary, stream);
    if (!bytes.ok()) throw std::runtime_error(bytes.status().message());
    cub_bytes = (bytes.value() + 255) & ~size_t(255);
    sampling_buffer.allocate(cub_bytes + sizeof(double) * vocabulary +
                             sizeof(uint32_t) * (5 * vocabulary + mask_words + 1));
    cdf = reinterpret_cast<double*>(sampling_buffer.data + cub_bytes);
    adjusted = reinterpret_cast<float*>(cdf + vocabulary);
    sorted_logits = adjusted + vocabulary;
    token_ids = reinterpret_cast<uint32_t*>(sorted_logits + vocabulary);
    sorted_ids = token_ids + vocabulary;
    counts = sorted_ids + vocabulary;
    mask = counts + vocabulary;
    selected = mask + mask_words;
  }
  void copy_hidden(float* dst, const float* src) {
    check_cuda(cudaMemcpyAsync(dst, src, H * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  }
  void project(Matrix m, const float* x, float* y, bool rounded = true, int rows = 1, size_t stride = 0) {
    inkling::project(m, x, y, rounded, rows, stride, stream);
  }
  Impl(Checkpoint& model, int capacity) : resident(model, Plan(capacity)), plan(resident.plan) {
    const Bindings b{model, resident};
    const auto& p = plan;
    for (int i = 0; i < 24; ++i) layers.emplace_back(b, i);
    embedding = b.matrix("model.llm.embed.weight");
    head = b.matrix("model.llm.unembed.weight");
    head.rows = vocabulary;
    embed_norm = static_cast<const BFloat*>(b.tensor("model.llm.embed_norm.weight"));
    final_norm = static_cast<const BFloat*>(b.tensor("model.llm.norm.weight"));
    final_query = static_cast<const float*>(b.tensor("model.llm.attn_res.output_query"));
    cache = b.gpu.state.data;
    conv = reinterpret_cast<BFloat*>(cache + p.cache_bytes);
    banks = reinterpret_cast<Banks*>(cache + p.cache_bytes + p.conv_bytes);
    size_t workspace_offset = p.cache_bytes + p.conv_bytes + p.bank_bytes;
    size_t padding = (-workspace_offset) & 255;
    w = reinterpret_cast<Work*>(cache + workspace_offset + padding);
    frames = reinterpret_cast<Frame*>(w + 1);
    scores = reinterpret_cast<float*>(frames + std::min(prefill_rows, capacity));
    attention_partials = scores + size_t(capacity) * 24;
    if (padding + p.attention_partial_bytes() + sizeof(Work) + prefill_frame_bytes(capacity) +
            size_t(capacity) * 24 * sizeof(float) >
        p.work_bytes)
      throw std::runtime_error("attention workspace too small");
    initialize_operators();
    check_blas(cublasSetStream(blas.handle, stream));
    check_blas(cublasSetWorkspace(blas.handle, w->blas_workspace, sizeof(w->blas_workspace)));
    check_cuda(cudaMallocHost(&host_id, sizeof(int)));
  }
  ~Impl() {
    if (host_id) cudaFreeHost(host_id);
  }
  void read_bank(Stack stack, const float* query, float* out, int queries = 1) {
    int width = stack.count >= 4 ? 128 : stack.count >= 2 ? 256 : 512;
    normalize_stack<<<stack.count, width, 0, stream>>>(stack, w->normalized[0]);
    const float one = 1, zero = 0;
    if (queries == 1) {
      bank_dot<<<dim3(9, stack.count), 128, 0, stream>>>(w->normalized[0], query, w->dot_parts);
      bank_logits<<<1, stack.count, 0, stream>>>(w->dot_parts, w->probabilities);
    } else {
      check_blas(cublasSgemm(blas.handle, CUBLAS_OP_T, CUBLAS_OP_N, stack.count, queries, H, &one, w->normalized[0], H,
                             query, H, &zero, w->probabilities, stack.count));
    }
    bank_probabilities<<<queries, 32, 0, stream>>>(w->probabilities, stack.count);
    if (queries == 1)
      bank_output<<<18, 128, 0, stream>>>(w->normalized[0], w->probabilities, out, stack.count);
    else
      check_blas(cublasSgemm(blas.handle, CUBLAS_OP_N, CUBLAS_OP_N, H, queries, stack.count, &one, w->normalized[0], H,
                             w->probabilities, stack.count, &zero, out, H));
  }
  void mix(GateWeights control, float* input, const float* msg) {
    rms<<<1, 512, 0, stream>>>(input, nullptr, w->concat, true);
    rms<<<1, 512, 0, stream>>>(msg, nullptr, w->concat + H, true);
    project(control.down, w->concat, w->rank);
    project(control.forget, w->rank, w->forget, false);
    project(control.gain, w->rank, w->gain, false);
    gate_mix<<<18, 128, 0, stream>>>(input, msg, w->forget, w->gain);
  }
  void project_attention(const Layer& layer, int rows) {
    auto f = frames;
    project(layer.q, f->input[0], f->q, true, rows, sizeof(Frame));
    project(layer.rel, f->input[0], f->relative, true, rows, sizeof(Frame));
    project(layer.sink, f->input[0], f->sinks, true, rows, sizeof(Frame));
    project(layer.gate, f->input[0], f->gate, true, rows, sizeof(Frame));
    project(layer.k, f->input[1], f->k, true, rows, sizeof(Frame));
    project(layer.v, f->input[2], f->v, true, rows, sizeof(Frame));
  }
  void attention(const Visit& visit, int index, const Layer& layer, Frame* f, int pos) {
    const bool full = visit.layer % 6 == 5;
    auto hist = conv + index * 3 * (2 * 1024 + 2 * H);
    const int* device_pos = capture_step ? &capture_step->position : nullptr;
    float tau = full ? 1.f + .1f * std::log(std::max(1.f, (pos + 1) / 8192.f)) : 1.f;
    head_norm<<<24, 128, 0, stream>>>(f->q, layer.qclip, 128, 22.627416998f, tau,
                                      full && capture_step ? &capture_step->tau : nullptr);
    head_norm<<<24, 128, 0, stream>>>(f->relative, layer.rclip, 16, 8.f, tau,
                                      full && capture_step ? &capture_step->tau : nullptr);
    if (full) project(layer.kdyn, f->input[1], w->dyn);
    short_conv<<<8, 128, 0, stream>>>(f->k, hist, 1024, pos, layer.kn, full ? w->dyn : nullptr, device_pos);
    if (full) project(layer.vdyn, f->input[2], w->dyn);
    short_conv<<<8, 128, 0, stream>>>(f->v, hist + 3 * 1024, 1024, pos, layer.vn, full ? w->dyn : nullptr, device_pos);
    head_norm<<<8, 128, 0, stream>>>(f->k, nullptr, 128, 22.627416998f, 1.f);
    head_norm<<<8, 128, 0, stream>>>(f->v, nullptr, 128, 0.f, 1.f);
    auto rows = reinterpret_cast<KvRow*>(cache + visit.cache_offset);
    int count = std::min(pos + 1, visit.slots);
    write_kv<<<dim3(16, 2), 64, 0, stream>>>(capture_step ? rows : rows + pos % visit.slots, f->k, f->v, device_pos,
                                             visit.slots);
    if (full && count >= 2048) {
      split_attention(rows, count, f->q, f->relative, layer.rel_table, scores, f->sinks, f->gate, attention_partials,
                      w->attended, stream, device_pos);
    } else {
      attention_scores<<<dim3((count + 7) / 8, 24), 256, 0, stream>>>(rows, visit.slots, pos, count, f->q, f->relative,
                                                                      layer.rel_table, scores, device_pos);
      const int softmax_threads = count < 1024 ? 32 : 256;
      attention_softmax<<<24, softmax_threads, 0, stream>>>(scores, f->sinks, count, device_pos, visit.slots);
      attention_values<<<24, 128, 0, stream>>>(rows, visit.slots, pos, count, scores, f->gate, w->attended, device_pos);
    }
    project(layer.out, w->attended, f->sub);
    short_conv<<<18, 128, 0, stream>>>(f->sub, hist + 6 * 1024, H, pos, layer.post_attn, nullptr, device_pos);
  }
  void prepare_visit(int index, const Layer& layer, Frame* f, int depth) {
    auto bank = banks + (f - frames);
    if (index == 6) copy_hidden(bank->pre, f->h);
    if (index == 18 || index == 30) {
      copy_hidden(bank->previous[0], bank->history[2]);
      copy_hidden(bank->previous[1], f->h);
      copy_hidden(f->h, bank->pre);
    }
    bool messages = index >= 18 && index < 42;
    bool full = plan.visits[index].layer % 6 == 5;
    Stack stack{};
    for (int j = 0; j < depth; ++j) stack.states[stack.count++] = bank->history[j];
    stack.states[stack.count++] = f->h;
    if (layer.query)
      read_bank(stack, layer.query, f->input[0], full ? 3 : 1);
    else
      copy_hidden(f->input[0], f->h);
    if (!full) {
      copy_hidden(f->input[1], f->input[0]);
      copy_hidden(f->input[2], f->input[0]);
    }
    if (messages) {
      // The checkpoint holds consecutive query/MLP and key/value pairs.
      // Read both pairs in place and move only the retrieved activation.
      Stack previous{{bank->previous[0], bank->previous[1]}, 2};
      read_bank(previous, layer.query_mlp_messages, f->msg[0], 2);
      copy_hidden(f->msg[3], f->msg[1]);
      read_bank(previous, layer.kv_messages, f->msg[1], 2);
    }
    for (int j = 0; j < 3; ++j) {
      if (messages) mix(layer.control[j], f->input[j], f->msg[j]);
      rms<<<1, 512, 0, stream>>>(f->input[j], layer.norms[j], f->input[j], true);
    }
  }
  void prepare_mlp(const Visit& visit, int index, const Layer& layer, Frame* f, int depth) {
    auto bank = banks + (f - frames);
    bool messages = index >= 18 && index < 42;
    bool boundary = visit.layer % 6 == 0;
    if (boundary) copy_hidden(bank->history[depth++], f->h);
    residual<<<18, 128, 0, stream>>>(boundary ? nullptr : f->h, f->sub, f->residual, false);
    Stack stack{};
    stack.count = depth;
    for (int j = 0; j < depth; ++j) stack.states[j] = bank->history[j];
    stack.states[stack.count++] = f->residual;
    read_bank(stack, layer.mlp_query, f->input[3]);
    if (messages) mix(layer.control[3], f->input[3], f->msg[3]);
    rms<<<1, 512, 0, stream>>>(f->input[3], layer.mlp_norm, f->input[3], true);
  }
  void finish_visit(int index, const Layer& layer, Frame* f, int pos, bool record) {
    auto hist = conv + index * 3 * (2 * 1024 + 2 * H) + 3 * (2 * 1024 + H);
    short_conv<<<18, 128, 0, stream>>>(f->sub, hist, H, pos, layer.post_mlp, nullptr,
                                       capture_step ? &capture_step->position : nullptr);
    residual<<<18, 128, 0, stream>>>(f->residual, f->sub, f->h, true);
    if (record) copy_hidden(w->trace[index], f->h);
  }
  void output_head(Frame* f, int depth) {
    auto bank = banks + (f - frames);
    Stack stack{};
    for (int i = 0; i < depth; ++i) stack.states[stack.count++] = bank->history[i];
    stack.states[stack.count++] = f->h;
    read_bank(stack, final_query, f->sub);
    rms<<<1, 512, 0, stream>>>(f->sub, final_norm, f->input[0], true);
    project(head, f->input[0], w->logits);
    cap_logits<<<(vocabulary + 255) / 256, 256, 0, stream>>>(w->logits);
    argmax<<<1, 256, 0, stream>>>(w->logits, &w->next);
  }
  void chunk(std::span<const int> ids, bool output) {
    const int rows = static_cast<int>(ids.size());
    for (int row = 0; row < rows; ++row) {
      embed<<<18, 128, 0, stream>>>(embedding, ids[row], frames[row].h, capture_step);
      rms<<<1, 512, 0, stream>>>(frames[row].h, embed_norm, frames[row].h, true);
    }
    int depth = 0;
    for (int index = 0; index < 48; ++index) {
      const auto& visit = plan.visits[index];
      const auto& layer = layers[visit.layer];
      if (index == 18 || index == 30) depth = 1;
      for (int row = 0; row < rows; ++row) prepare_visit(index, layer, frames + row, depth);
      project_attention(layer, rows);
      // Chronological updates keep each visit's K/V ring and short convolutions causal.
      for (int row = 0; row < rows; ++row) {
        attention(visit, index, layer, frames + row, position + row);
        prepare_mlp(visit, index, layer, frames + row, depth);
      }
      if (visit.layer % 6 == 0) ++depth;
      routed_batch(layer.moe, frames->input[3], &frames->moe, frames->sub, rows, sizeof(Frame), &w->routes, stream);
      for (int row = 0; row < rows; ++row)
        finish_visit(index, layer, frames + row, position + row, trace && output && row == rows - 1);
    }
    if (output) output_head(frames + rows - 1, depth);
    check_cuda(cudaGetLastError());
    position += rows;
    trace_ready = trace && output;
  }
  void capture_graphs() {
    const int positions[] = {std::min(255, plan.capacity - 1), 1023, std::min(8191, plan.capacity - 1)};
    const int modes = 1 + (plan.capacity >= 1024) + (plan.capacity >= 2048);
    capture_step = &w->step;
    for (int i = 0; i < modes; ++i) {
      position = positions[i];
      const int token = 0;
      cudaGraph_t graph{};
      check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        chunk(std::span(&token, 1), true);
      } catch (...) {
        cudaStreamEndCapture(stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
      }
      check_cuda(cudaStreamEndCapture(stream, &graph));
      auto status = cudaGraphInstantiate(&graphs[i].exec, graph, 0);
      cudaGraphDestroy(graph);
      check_cuda(status);
      check_cuda(cudaGraphUpload(graphs[i].exec, stream));
    }
    capture_step = nullptr;
    check_cuda(cudaStreamSynchronize(stream));
  }
  void decode(int id) {
    int length = position + 1;
    DecodeStep step{id, position, 1.f + .1f * std::log(std::max(1.f, length / 8192.f))};
    set_step<<<1, 1, 0, stream>>>(&w->step, step);
    check_cuda(cudaGraphLaunch(graphs[(length >= 1024) + (length >= 2048)].exec, stream));
    ++position;
    trace_ready = false;
  }
};
Session::Session(Checkpoint& model, int capacity, bool enable_sampling)
    : impl(std::make_unique<Impl>(model, capacity)) {
  // Prime the fixed CUDA/cuBLAS dispatch before exposing a request-ready session.
  const int warm = 0;
  impl->chunk(std::span(&warm, 1), true);
  check_cuda(cudaDeviceSynchronize());
  impl->capture_graphs();
  if (enable_sampling) {
    impl->initialize_sampling();
    check_cuda(cudaMemsetAsync(impl->counts, 0, (vocabulary + Impl::mask_words) * sizeof(uint32_t), impl->stream));
    sample(gem16::SamplingOptions{.enabled = true}, 0);
  }
  size_t total;
  check_cuda(cudaMemGetInfo(&impl->free_when_ready, &total));
  if (impl->free_when_ready < Plan::desktop_reserve)
    throw std::runtime_error("initialized session exhausted desktop reserve");
  reset();
}
Session::~Session() = default;
StartupMemory Session::startup_memory() const {
  const auto& gpu = impl->resident;
  return {gpu.free_before, gpu.free_after_weights, gpu.free_after_state, impl->free_when_ready};
}
void Session::reset() {
  if (impl->failed) throw std::runtime_error("failed CUDA session must be recreated");
  // Reads always intersect the new request's length, including the three conv taps.
  if (impl->counts)
    check_cuda(cudaMemsetAsync(impl->counts, 0, (vocabulary + Impl::mask_words) * sizeof(uint32_t), impl->stream));
  impl->position = 0;
  impl->trace_ready = false;
}
void Session::prefill(std::span<const int> ids) { prefill_interruptible(ids, nullptr, nullptr); }
bool Session::prefill_interruptible(std::span<const int> ids, bool (*cancel)(const void*), const void* context) {
  if (impl->failed) throw std::runtime_error("failed CUDA session must be recreated");
  if (ids.empty() || ids.size() > size_t(impl->plan.capacity - impl->position))
    throw std::runtime_error("invalid prompt length or session capacity exceeded");
  for (int id : ids)
    if (id < 0 || id >= vocabulary) throw std::runtime_error("invalid Inkling token ID");
  try {
    if (cancel && cancel(context)) {
      reset();
      return false;
    }
    if (ids.size() == 1 && !impl->trace) {
      impl->decode(ids[0]);
      return true;
    }
    while (!ids.empty()) {
      if (cancel && cancel(context)) {
        reset();
        return false;
      }
      auto n = std::min(ids.size(), size_t(prefill_rows));
      impl->chunk(ids.first(n), n == ids.size());
      ids = ids.subspan(n);
      if (cancel) check_cuda(cudaStreamSynchronize(impl->stream));
    }
    return true;
  } catch (...) {
    impl->failed = true;
    throw;
  }
}
int Session::next_id() const {
  if (impl->failed || !impl->position) throw std::runtime_error("empty or failed Inkling session");
  auto status = cudaMemcpyAsync(impl->host_id, &impl->w->next, sizeof(int), cudaMemcpyDeviceToHost, impl->stream);
  if (status == cudaSuccess) status = cudaStreamSynchronize(impl->stream);
  if (status != cudaSuccess) {
    impl->failed = true;
    check_cuda(status);
  }
  return *impl->host_id;
}
int Session::sample(const gem16::SamplingOptions& opts, uint64_t step) {
  if (!opts.enabled) return next_id();
  if (impl->failed || !impl->position || !impl->counts) throw std::runtime_error("sampling session unavailable");
  if (opts.repetition_penalty != 1.f) throw std::invalid_argument("Inkling repetition penalty is unsupported");
  auto launched = gem16::internal::LaunchSampleTokenFromLogits(
      impl->w->logits, impl->sorted_logits, impl->adjusted, impl->cdf, impl->token_ids, impl->sorted_ids, impl->mask,
      nullptr, 0, vocabulary, opts, step, nullptr, impl->selected, impl->sampling_buffer.data, impl->cub_bytes,
      impl->stream, {.counts = impl->counts});
  if (!launched.ok()) {
    impl->failed = true;
    throw std::runtime_error(launched.message());
  }
  try {
    check_cuda(cudaMemcpyAsync(impl->host_id, impl->selected, sizeof(int), cudaMemcpyDeviceToHost, impl->stream));
    check_cuda(cudaStreamSynchronize(impl->stream));
  } catch (...) {
    impl->failed = true;
    throw;
  }
  return *impl->host_id;
}
const float* Session::logits() const {
  if (impl->failed || !impl->position) throw std::runtime_error("empty or failed Inkling session");
  check_cuda(cudaStreamSynchronize(impl->stream));
  return impl->w->logits;
}
const float* Session::visit_trace() const {
  if (!impl->trace_ready || impl->failed) throw std::runtime_error("no active Inkling visit trace");
  check_cuda(cudaStreamSynchronize(impl->stream));
  return impl->w->trace[0];
}
void Session::enable_trace(bool trace) {
  impl->trace = trace;
  if (!trace) impl->trace_ready = false;
}
}  // namespace inkling
