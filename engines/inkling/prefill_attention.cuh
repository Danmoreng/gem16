__device__ const KvRow& prompt_key(const KvRow* history, const KvRow* fresh, int base, int at, int slots) {
  return at >= base ? fresh[at - base] : history[at % slots];
}
__global__ void prompt_softmax(float* scores, const Frame* frames, int first, int base, int slots, int pitch, int h0) {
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
__global__ void tiled_prompt_scores(const KvRow* history, const KvRow* fresh, int slots, int base, int first, int take,
                                    int pitch, const Frame* frames, const BFloat* profile, float* scores, int h0) {
  using namespace nvcuda;
  int h = h0 + blockIdx.y, qrow = first + blockIdx.z * 16;
  int left = max(0, base + qrow - slots + 1), key = left + blockIdx.x * 64;
  int last = base + min(qrow + 15, first + take - 1);
  if (key > last) return;
  __shared__ __align__(32) BFloat queries[16][128], keys[64][128];
  __shared__ __align__(32) float dots[16][64];
  for (int i = threadIdx.x; i < 16 * 128; i += blockDim.x) {
    int row = qrow + i / 128;
    queries[i / 128][i % 128] =
        row < first + take ? __float2bfloat16_rn(frames[row].q[h * 128 + i % 128]) : __float2bfloat16_rn(0);
  }
  for (int i = threadIdx.x; i < 64 * 128; i += blockDim.x) {
    int at = key + i / 128;
    keys[i / 128][i % 128] =
        at <= last ? __float2bfloat16_rn(unpack(prompt_key(history, fresh, base, at, slots), 0, h / 3 * 128 + i % 128))
                   : __float2bfloat16_rn(0);
  }
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  int warp = threadIdx.x / 32;
  for (int k = 0; k < 128; k += 16) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::col_major> b;
    wmma::load_matrix_sync(a, &queries[0][k], 128);
    wmma::load_matrix_sync(b, &keys[16 * warp][k], 128);
    wmma::mma_sync(acc, a, b, acc);
  }
  wmma::store_matrix_sync(&dots[0][16 * warp], acc, 64, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * 64; i += blockDim.x) {
    int r = i / 64, row = qrow + r, t = key + i % 64, distance = base + row - t, count = min(base + row + 1, slots);
    if (row >= first + take || distance < 0 || distance >= count) continue;
    float bias = 0;
    if (distance < 1024) {
      float parts[16];
#pragma unroll
      for (int u = 0; u < 16; ++u) parts[u] = frames[row].relative[h * 16 + u] * float(profile[u * 1024 + distance]);
#pragma unroll
      for (int n = 8; n; n /= 2)
        for (int u = 0; u < n; ++u) parts[u] += parts[u + n];
      bias = parts[0];
    }
    scores[size_t(row - first) * pitch + (h - h0) * count + count - 1 - distance] =
        bf(bf(bf(dots[r][i % 64]) * 0.08838834764831845f) + bf(bias));
  }
}
__global__ void tiled_prompt_values(const KvRow* history, const KvRow* fresh, int slots, int base, int first, int take,
                                    int pitch, int max_tiles, const float* scores, float* partial, int heads, int h0) {
  using namespace nvcuda;
  int h = h0 + blockIdx.y / 2, dim = (blockIdx.y % 2) * 64, qrow = first + blockIdx.z * 16;
  int left = max(0, base + qrow - slots + 1), start = left + blockIdx.x * prefill_value_span;
  int last = min(base + min(qrow + 15, first + take - 1), start + prefill_value_span - 1);
  __shared__ __align__(32) BFloat prob[16][32], values[32][64];
  __shared__ __align__(32) float result[16][64];
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
  wmma::fill_fragment(acc, 0.f);
  int warp = threadIdx.x / 32;
  for (int k = start; k <= last; k += 32) {
    for (int i = threadIdx.x; i < 16 * 32; i += blockDim.x) {
      int row = qrow + i / 32, distance = base + row - k - i % 32, count = min(base + row + 1, slots);
      bool valid = row < first + take && distance >= 0 && distance < count;
      prob[i / 32][i % 32] = __float2bfloat16_rn(
          valid ? scores[size_t(row - first) * pitch + (h - h0) * count + count - 1 - distance] : 0);
    }
    for (int i = threadIdx.x; i < 32 * 64; i += blockDim.x) {
      int at = k + i / 64;
      float v = at <= last ? unpack(prompt_key(history, fresh, base, at, slots), 1, h / 3 * 128 + dim + i % 64) : 0;
      values[i / 64][i % 64] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    for (int u = 0; u < 32; u += 16) {
      wmma::fragment<wmma::matrix_a, 16, 16, 16, BFloat, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, BFloat, wmma::row_major> b;
      wmma::load_matrix_sync(a, &prob[0][u], 32);
      wmma::load_matrix_sync(b, &values[u][16 * warp], 64);
      wmma::mma_sync(acc, a, b, acc);
    }
    __syncthreads();
  }
  wmma::store_matrix_sync(&result[0][16 * warp], acc, 64, wmma::mem_row_major);
  __syncthreads();
  for (int i = threadIdx.x; i < 16 * 64; i += blockDim.x) {
    int row = qrow + i / 64 - first;
    if (row < take)
      partial[(size_t(row) * max_tiles + blockIdx.x) * heads * 128 + (h - h0) * 128 + dim + i % 64] =
          result[i / 64][i % 64];
  }
}
// Each consecutive group of sixteen queries shares a key tile. Band offsets are
// relative to the current prompt chunk, while base is the absolute cache position.
void launch_prompt_band(KvRow* history, const KvRow* fresh, int slots, int base, int first, int take, int pitch,
                        int tiles, Frame* f, const BFloat* profile, float* scores, float* partials, cudaStream_t stream,
                        int heads = 24, int h0 = 0) {
  const int max_count = pitch / heads;
  const int threads = std::min(base + first + 1, slots) < 1024 ? 32 : 256;
  tiled_prompt_scores<<<dim3((max_count + 15 + 63) / 64, heads, (take + 15) / 16), 128, 0, stream>>>(
      history, fresh, slots, base, first, take, pitch, f, profile, scores, h0);
  prompt_softmax<<<dim3(heads, 1, take), threads, 0, stream>>>(scores, f, first, base, slots, pitch, h0);
  tiled_prompt_values<<<dim3(tiles, heads * 2, (take + 15) / 16), 128, 0, stream>>>(
      history, fresh, slots, base, first, take, pitch, tiles, scores, partials, heads, h0);
  prompt_merge<<<dim3(heads, 1, take), 128, 0, stream>>>(partials, f, first, tiles, heads, h0);
}
