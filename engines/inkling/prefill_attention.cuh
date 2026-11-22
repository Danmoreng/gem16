__device__ const KvRow& prompt_key(const KvRow* history, const KvRow* fresh, int base, int at, int slots) {
  if (at >= base) return fresh[at - base];
  return history[base <= slots ? at : slots == 1024 ? at & 1023 : at % slots];
}
// Four consecutive INT8 codes share a binary16 scale. Each scaled product
// is exact in FP32 before the model's BF16 attention operand boundary.
__device__ __forceinline__ void unpack4(const KvRow& row, int kind, int channel, BFloat* dst) {
  auto codes = *reinterpret_cast<const char4*>(row.codes[kind] + channel);
  float scale = float(row.scales[kind][channel / 64]);
  auto out = reinterpret_cast<__nv_bfloat162*>(dst);
  out[0] = __floats2bfloat162_rn(float(codes.x) * scale, float(codes.y) * scale);
  out[1] = __floats2bfloat162_rn(float(codes.z) * scale, float(codes.w) * scale);
}
__global__ void prompt_softmax(BFloat* scores, const Frame* frames, int first, int base, int slots, int pitch, int h0) {
  int row = first + blockIdx.z, count = min(base + row + 1, slots);
  softmax_row(scores + size_t(blockIdx.z) * pitch, frames[row].sinks + h0, count);
}
__global__ void prompt_merge(const float* parts, Frame* frames, int first, int max_tiles, int heads, int h0) {
  int row = first + blockIdx.z, i = blockIdx.x * 128 + threadIdx.x;
  parts += size_t(blockIdx.z) * max_tiles * heads * 128;
  float sum = 0;
  for (int t = 0; t < max_tiles; ++t) sum += parts[t * heads * 128 + i];
  frames[row].attended[h0 * 128 + i] = bf(bf(sum) / (1.f + expf(-frames[row].gate[h0 * 128 + i])));
}
constexpr int prefill_value_span = 512;
// Global visits stage one INT8 tile for all three query heads of a KV head.
template <int Q, int G>
__global__ void tiled_prompt_scores(const KvRow* history, const KvRow* fresh, int slots, int base, int first, int take,
                                    int pitch, const Frame* frames, const BFloat* profile, BFloat* scores, int h0) {
  using namespace nvcuda;
  int h = h0 + blockIdx.y * G, q = first + blockIdx.x * Q, left = max(0, base + q - slots + 1),
      key = left + blockIdx.z * 64;
  int last = base + min(q + Q - 1, first + take - 1);
  if (key > last) return;
  __shared__ __align__(32) float shared[(G * Q * 128 + 64 * 128) / 2];
  auto queries = reinterpret_cast<BFloat*>(shared), keys = queries + G * Q * 128;
  for (int i = threadIdx.x; i < G * Q * 128; i += blockDim.x) {
    int g = i / (Q * 128), r = (i / 128) % Q;
    queries[i] = __float2bfloat16_rn(q + r < first + take ? frames[q + r].q[(h + g) * 128 + i % 128] : 0);
  }
  for (int i = threadIdx.x; i < 64 * 128 / 4; i += blockDim.x) {
    int r = i / 32, c = (i % 32) * 4, at = key + r;
    if (at <= last)
      unpack4(prompt_key(history, fresh, base, at, slots), 0, h / 3 * 128 + c, keys + r * 128 + c);
    else
      *reinterpret_cast<unsigned long long*>(keys + r * 128 + c) = 0;
  }
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[G];
  for (auto& v : acc) wmma::fill_fragment(v, 0.f);
  int warp = threadIdx.x / 32, rm = (warp / 4) * 16, cn = (warp % 4) * 16;
  for (int k = 0; k < 128; k += 16) {
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::col_major> b;
    wmma::load_matrix_sync(b, keys + cn * 128 + k, 128);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
      wmma::load_matrix_sync(a, queries + (g * Q + rm) * 128 + k, 128);
      wmma::mma_sync(acc[g], a, b, acc[g]);
    }
  }
  __syncthreads();
  for (int g = 0; g < G; ++g) wmma::store_matrix_sync(shared + (g * Q + rm) * 64 + cn, acc[g], 64, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < G * Q * 64; i += blockDim.x) {
    int g = i / (Q * 64), r = (i / 64) % Q, t = key + i % 64, row = q + r, distance = base + row - t,
        count = min(base + row + 1, slots);
    if (row >= first + take || distance < 0 || distance >= count) continue;
    float bias = 0;
    if (distance < 1024) {
      float parts[16];
#pragma unroll
      for (int u = 0; u < 16; ++u)
        parts[u] = frames[row].relative[(h + g) * 16 + u] * float(profile[u * 1024 + distance]);
#pragma unroll
      for (int n = 8; n; n /= 2)
        for (int u = 0; u < n; ++u) parts[u] += parts[u + n];
      bias = parts[0];
    }
    scores[size_t(row - first) * pitch + (h + g - h0) * count + count - 1 - distance] =
        __float2bfloat16_rn(bf(bf(shared[i]) * 0.08838834764831845f) + bf(bias));
  }
}
template <int Q, int G>
__global__ void tiled_prompt_values(const KvRow* history, const KvRow* fresh, int slots, int base, int first, int take,
                                    int pitch, int max_tiles, const BFloat* scores, float* partial, int heads, int h0) {
  using namespace nvcuda;
  int h = h0 + (blockIdx.y / 2) * G, dim = (blockIdx.y % 2) * 64, q = first + blockIdx.x * Q;
  int left = max(0, base + q - slots + 1), start = left + blockIdx.z * prefill_value_span;
  int last = min(base + min(q + Q - 1, first + take - 1), start + prefill_value_span - 1);
  __shared__ __align__(
      32) float shared[(G * Q * 64 > (G * Q * 32 + 32 * 64) / 2) ? G * Q * 64 : (G * Q * 32 + 32 * 64) / 2];
  auto prob = reinterpret_cast<BFloat*>(shared), values = prob + G * Q * 32;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[G];
  for (auto& v : acc) wmma::fill_fragment(v, 0.f);
  int warp = threadIdx.x / 32, rm = (warp / 4) * 16, cn = (warp % 4) * 16;
  for (int k = start; k <= last; k += 32) {
    for (int i = threadIdx.x; i < G * Q * 32; i += blockDim.x) {
      int g = i / (Q * 32), row = q + (i / 32) % Q, dist = base + row - k - i % 32, count = min(base + row + 1, slots);
      prob[i] = (row < first + take && dist >= 0 && dist < count)
                    ? scores[size_t(row - first) * pitch + (h + g - h0) * count + count - 1 - dist]
                    : __float2bfloat16_rn(0);
    }
    for (int i = threadIdx.x; i < 32 * 64 / 4; i += blockDim.x) {
      int r = i / 16, c = (i % 16) * 4, at = k + r;
      if (at <= last)
        unpack4(prompt_key(history, fresh, base, at, slots), 1, h / 3 * 128 + dim + c, values + r * 64 + c);
      else
        *reinterpret_cast<unsigned long long*>(values + r * 64 + c) = 0;
    }
    __syncthreads();
    for (int u = 0; u < 32; u += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::row_major> b;
      wmma::load_matrix_sync(b, values + u * 64 + cn, 64);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
        wmma::load_matrix_sync(a, prob + (g * Q + rm) * 32 + u, 32);
        wmma::mma_sync(acc[g], a, b, acc[g]);
      }
    }
    __syncthreads();
  }
  for (int g = 0; g < G; ++g) wmma::store_matrix_sync(shared + (g * Q + rm) * 64 + cn, acc[g], 64, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < G * Q * 64; i += blockDim.x) {
    int g = i / (Q * 64), row = q + (i / 64) % Q - first;
    if (row < take)
      partial[(size_t(row) * max_tiles + blockIdx.z) * heads * 128 + (h + g - h0) * 128 + dim + i % 64] = shared[i];
  }
}
// Each consecutive group of queries shares a key tile. Band offsets are
// relative to the current prompt chunk, while base is the absolute cache position.
template <int Queries>
void launch_prompt_band(KvRow* history, const KvRow* fresh, int slots, int base, int first, int take, int pitch,
                        int tiles, Frame* f, const BFloat* profile, float* scores, float* partials, cudaStream_t stream,
                        int heads = 24, int h0 = 0) {
  constexpr int group = Queries == 32 ? 3 : 1;
  auto rounded_scores = reinterpret_cast<BFloat*>(scores);
  const int max_count = pitch / heads;
  const int threads = std::min(base + first + 1, slots) < 1024 ? 32 : 256;
  tiled_prompt_scores<Queries, group>
      <<<dim3((take + Queries - 1) / Queries, heads / group, (max_count + Queries - 1 + 63) / 64), 8 * Queries, 0,
         stream>>>(history, fresh, slots, base, first, take, pitch, f, profile, rounded_scores, h0);
  prompt_softmax<<<dim3(heads, 1, take), threads, 0, stream>>>(rounded_scores, f, first, base, slots, pitch, h0);
  tiled_prompt_values<Queries, group>
      <<<dim3((take + Queries - 1) / Queries, heads / group * 2, tiles), 8 * Queries, 0, stream>>>(
          history, fresh, slots, base, first, take, pitch, tiles, rounded_scores, partials, heads, h0);
  prompt_merge<<<dim3(heads, 1, take), 128, 0, stream>>>(partials, f, first, tiles, heads, h0);
}
