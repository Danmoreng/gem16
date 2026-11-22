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
// Long rows are divided over independent blocks. The fixed-order merge includes
// the learned sink once in the normalization and excludes it from V.
__global__ void tile_normalizer(const BFloat* scores, int first, int slots, int base, int pitch, int heads,
                                float2* workspace) {
  int row = first + blockIdx.z, head = blockIdx.y, n = min(slots, base + row + 1), k = blockIdx.x * 1024 + threadIdx.x;
  scores += size_t(blockIdx.z) * pitch + head * n;
  __shared__ float reduction[256], peak;
  float v[4], hi = -INFINITY;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    int t = k + 256 * i;
    v[i] = t < n ? float(scores[t]) : -INFINITY;
    hi = fmaxf(hi, v[i]);
  }
  reduction[threadIdx.x] = hi;
  for (int step = 128; step; step /= 2) {
    __syncthreads();
    if (threadIdx.x < step) reduction[threadIdx.x] = fmaxf(reduction[threadIdx.x], reduction[threadIdx.x + step]);
  }
  if (threadIdx.x == 0) peak = isfinite(reduction[0]) ? reduction[0] : 0.f;
  __syncthreads();
  float sum = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) sum += expf(v[i] - peak);
  sum = block_sum(sum, reduction);
  if (threadIdx.x == 0) workspace[(blockIdx.z * heads + head) * gridDim.x + blockIdx.x] = make_float2(peak, sum);
}
__global__ void merge_normalizer(const float2* workspace, Frame* f, int first, int heads, int h0, int blocks) {
  int row = blockIdx.z, h = blockIdx.x;
  workspace += (row * heads + h) * blocks;
  __shared__ float reduce[256], peak;
  float sink = f[first + row].sinks[h0 + h], hi = sink;
  for (int t = threadIdx.x; t < blocks; t += 256)
    if (workspace[t].y != 0) hi = fmaxf(hi, workspace[t].x);
  reduce[threadIdx.x] = hi;
  for (int step = 128; step; step /= 2) {
    __syncthreads();
    if (threadIdx.x < step) reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + step]);
  }
  if (!threadIdx.x) peak = reduce[0];
  __syncthreads();
  float sum = !threadIdx.x ? expf(sink - peak) : 0;
  for (int t = threadIdx.x; t < blocks; t += 256)
    if (workspace[t].y != 0) sum += workspace[t].y * expf(workspace[t].x - peak);
  sum = block_sum(sum, reduce);
  if (!threadIdx.x) f[first + row].attention_norm[h0 + h] = make_float2(peak, sum);
}
__global__ void prompt_merge(const float* parts, Frame* frames, int first, int max_tiles, int heads, int h0) {
  int row = first + blockIdx.z, i = blockIdx.x * 128 + threadIdx.x;
  parts += size_t(blockIdx.z) * max_tiles * heads * 128;
  float sum = 0;
  for (int t = 0; t < max_tiles; ++t) sum += parts[t * heads * 128 + i];
  frames[row].attended[h0 * 128 + i] = bf(bf(sum) / (1.f + expf(-frames[row].gate[h0 * 128 + i])));
}
constexpr int prefill_value_span = 512;
// Precompute the native BF16 matrix-A fragment for a 16-row query tile.
// Eight warps cover the 128 Q channels. The same fragment is used by every key tile.
__global__ void pack_prompt_queries(const Frame* frames, int rows, uint4* dst) {
  int tile = blockIdx.x, head = blockIdx.y, k = threadIdx.x / 32, lane = threadIdx.x % 32;
  int row = tile * 16 + lane / 4, col = k * 16 + (lane % 4) * 2;
  unsigned regs[4]{};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int r = row + (j & 1) * 8, c = col + (j / 2) * 8;
    if (r < rows) {
      auto x = *reinterpret_cast<const float2*>(frames[r].q + head * 128 + c);
      auto pair = __float22bfloat162_rn(x);
      regs[j] = __bfloat16_as_ushort(pair.x) | (unsigned(__bfloat16_as_ushort(pair.y)) << 16);
    }
  }
  dst[((tile * 24 + head) * 8 + k) * 32 + lane] = make_uint4(regs[0], regs[1], regs[2], regs[3]);
}
// Grouped visits stage one INT8 tile for all three query heads of a KV head.
template <int Q, int G>
__global__ void tiled_prompt_scores(const KvRow* history, const KvRow* fresh, int slots, int base, int first, int take,
                                    int pitch, const Frame* frames, const BFloat* profile, BFloat* scores, int h0,
                                    const uint4* packed) {
  using namespace nvcuda;
  int h = h0 + blockIdx.y * G, q = first + blockIdx.x * Q, left = max(0, base + q - slots + 1),
      key = left + blockIdx.z * 64;
  int last = base + min(q + Q - 1, first + take - 1);
  if (key > last) return;
  constexpr bool packed_queries = G == 3;
  constexpr int stride = packed_queries ? 136 : 128;
  constexpr int query_elements = packed_queries ? 0 : Q * stride;
  constexpr int operand_words = (query_elements + 64 * stride) / 2;
  constexpr int result_words = G * Q * 64;
  __shared__ __align__(32) float shared[operand_words > result_words ? operand_words : result_words];
  auto queries = reinterpret_cast<BFloat*>(shared), keys = queries + query_elements;
  if constexpr (!packed_queries) {
    for (int i = threadIdx.x; i < Q * 128; i += blockDim.x) {
      int row = q + i / 128;
      queries[i] = __float2bfloat16_rn(row < first + take ? frames[row].q[h * 128 + i % 128] : 0.f);
    }
  }
  for (int i = threadIdx.x; i < 64 * 128 / 4; i += blockDim.x) {
    int r = i / 32, c = (i % 32) * 4, at = key + r;
    if (at <= last)
      unpack4(prompt_key(history, fresh, base, at, slots), 0, h / 3 * 128 + c, keys + r * stride + c);
    else
      *reinterpret_cast<unsigned long long*>(keys + r * stride + c) = 0;
  }
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[G];
  for (auto& v : acc) wmma::fill_fragment(v, 0.f);
  int warp = threadIdx.x / 32, rm = (warp / 4) * 16, cn = (warp % 4) * 16;
  for (int k = 0; k < 128; k += 16) {
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::col_major> b;
    wmma::load_matrix_sync(b, keys + cn * stride + k, stride);
#pragma unroll
    for (int g = 0; g < G; ++g) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
      if constexpr (packed_queries) {
        size_t tile = ((q - first + rm) / 16 * 24 + h + g) * 8 + k / 16;
        // A missing second half of a query tile contributes only masked rows.
        uint4 av = q + rm < first + take ? packed[tile * 32 + threadIdx.x % 32] : make_uint4(0, 0, 0, 0);
        static_assert(sizeof(a.x) == sizeof(av));
        memcpy(a.x, &av, sizeof(av));
      } else {
        wmma::load_matrix_sync(a, queries + rm * stride + k, stride);
      }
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
                                    int pitch, int max_tiles, const BFloat* scores, float* partial, int heads, int h0,
                                    const Frame* frames) {
  using namespace nvcuda;
  constexpr bool long_band = Q == 32;
  constexpr int columns = long_band ? 128 : 64, halves = columns / 64, blocks_per_head = 128 / columns;
  int h = h0 + (blockIdx.y / blocks_per_head) * G, dim = (blockIdx.y % blocks_per_head) * columns,
      q = first + blockIdx.x * Q;
  int left = max(0, base + q - slots + 1), start = left + blockIdx.z * prefill_value_span;
  int last = min(base + min(q + Q - 1, first + take - 1), start + prefill_value_span - 1);
  constexpr int pstride = long_band ? 40 : 32, vstride = long_band ? 136 : 64;
  constexpr int operand_words = (G * Q * pstride + 32 * vstride) / 2;
  constexpr int result_words = G * Q * 64;
  __shared__ __align__(32) float shared[operand_words > result_words ? operand_words : result_words];
  auto prob = reinterpret_cast<BFloat*>(shared), values = prob + G * Q * pstride;
  __shared__ float2 norms[G * Q];
  if constexpr (long_band) {
    int i = threadIdx.x;
    if (i < G * Q && q + i % Q < first + take) norms[i] = frames[q + i % Q].attention_norm[h + i / Q];
    __syncthreads();
  }
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[G][halves];
  for (auto& pair : acc)
    for (auto& v : pair) wmma::fill_fragment(v, 0.f);
  int warp = threadIdx.x / 32, rm = (warp / 4) * 16, cn = (warp % 4) * 16;
  for (int k = start; k <= last; k += 32) {
    for (int i = threadIdx.x; i < G * Q * 32; i += blockDim.x) {
      int g = i / (Q * 32), row = q + (i / 32) % Q, dist = base + row - k - i % 32, count = min(base + row + 1, slots);
      BFloat p = __float2bfloat16_rn(0);
      if (row < first + take && dist >= 0 && dist < count) {
        p = scores[size_t(row - first) * pitch + (h + g - h0) * count + count - 1 - dist];
        if constexpr (long_band) {
          float2 norm = norms[i / 32];
          p = __float2bfloat16_rn(expf(float(p) - norm.x) / norm.y);
        }
      }
      prob[(i / 32) * pstride + i % 32] = p;
    }
    for (int i = threadIdx.x; i < 32 * columns / 4; i += blockDim.x) {
      int r = i / (columns / 4), c = (i % (columns / 4)) * 4, at = k + r;
      if (at <= last)
        unpack4(prompt_key(history, fresh, base, at, slots), 1, h / 3 * 128 + dim + c, values + r * vstride + c);
      else
        *reinterpret_cast<unsigned long long*>(values + r * vstride + c) = 0;
    }
    __syncthreads();
    for (int u = 0; u < 32; u += 16) {
      wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::row_major> b[halves];
#pragma unroll
      for (int part = 0; part < halves; ++part)
        wmma::load_matrix_sync(b[part], values + u * vstride + part * 64 + cn, vstride);
#pragma unroll
      for (int g = 0; g < G; ++g) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
        wmma::load_matrix_sync(a, prob + (g * Q + rm) * pstride + u, pstride);
#pragma unroll
        for (int part = 0; part < halves; ++part) wmma::mma_sync(acc[g][part], a, b[part], acc[g][part]);
      }
    }
    __syncthreads();
  }
  for (int part = 0; part < halves; ++part) {
    for (int g = 0; g < G; ++g)
      wmma::store_matrix_sync(shared + (g * Q + rm) * 64 + cn, acc[g][part], 64, wmma::mem_row_major);
    __syncthreads();
    for (int i = threadIdx.x; i < G * Q * 64; i += blockDim.x) {
      int g = i / (Q * 64), row = q + (i / 64) % Q - first;
      if (row < take)
        partial[(size_t(row) * max_tiles + blockIdx.z) * heads * 128 + (h + g - h0) * 128 + dim + part * 64 + i % 64] =
            shared[i];
    }
    if constexpr (halves > 1) __syncthreads();
  }
}
// Each consecutive group of queries shares a key tile. Band offsets are
// relative to the current prompt chunk, while base is the absolute cache position.
template <int Queries, int Group = (Queries == 32 ? 3 : 1)>
void launch_prompt_band(KvRow* history, const KvRow* fresh, int slots, int base, int first, int take, int pitch,
                        int tiles, Frame* f, const BFloat* profile, float* scores, float* partials, cudaStream_t stream,
                        int heads, int h0, const uint4* packed) {
  auto rounded_scores = reinterpret_cast<BFloat*>(scores);
  const int max_count = pitch / heads;
  const int threads = std::min(base + first + 1, slots) < 1024 ? 32 : 256;
  tiled_prompt_scores<Queries, Group>
      <<<dim3((take + Queries - 1) / Queries, heads / Group, (max_count + Queries - 1 + 63) / 64), 8 * Queries, 0,
         stream>>>(history, fresh, slots, base, first, take, pitch, f, profile, rounded_scores, h0, packed);
  if constexpr (Queries == 32) {
    int blocks = (max_count + 1023) / 1024;
    auto stats = reinterpret_cast<float2*>(partials);
    tile_normalizer<<<dim3(blocks, heads, take), 256, 0, stream>>>(rounded_scores, first, slots, base, pitch, heads,
                                                                   stats);
    merge_normalizer<<<dim3(heads, 1, take), 256, 0, stream>>>(stats, f, first, heads, h0, blocks);
  } else {
    prompt_softmax<<<dim3(heads, 1, take), threads, 0, stream>>>(rounded_scores, f, first, base, slots, pitch, h0);
  }
  tiled_prompt_values<Queries, Group>
      <<<dim3((take + Queries - 1) / Queries, heads / Group * (Queries == 32 ? 1 : 2), tiles), 8 * Queries, 0, stream>>>(
          history, fresh, slots, base, first, take, pitch, tiles, rounded_scores, partials, heads, h0, f);
  prompt_merge<<<dim3(heads, 1, take), 128, 0, stream>>>(partials, f, first, tiles, heads, h0);
}
