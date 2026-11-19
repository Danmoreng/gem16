#pragma once

#include "mtp_schedule.h"
#include "operators.cuh"

namespace sense {
inline constexpr int head_tile = 2048;
inline constexpr int head_tiles = (vocab + head_tile - 1) / head_tile;
inline constexpr int head_threads = 256;
static_assert(head_tiles <= head_threads);

struct HeadPeak {
  float score;
  int id;
};

__device__ inline HeadPeak better_peak(HeadPeak a, HeadPeak b) {
  return b.score > a.score || (b.score == a.score && b.id < a.id) ? b : a;
}

__device__ inline HeadPeak warp_peak(HeadPeak best) {
  for (int offset = 16; offset; offset /= 2) {
    HeadPeak other{__shfl_down_sync(0xffffffff, best.score, offset),
                   __shfl_down_sync(0xffffffff, best.id, offset)};
    best = better_peak(best, other);
  }
  return best;
}

__device__ inline HeadPeak block_peak(HeadPeak best) {
  constexpr int warps = head_threads / 32;
  __shared__ HeadPeak partial[warps];
  best = warp_peak(best);
  if (threadIdx.x % 32 == 0) partial[threadIdx.x / 32] = best;
  __syncthreads();
  if (threadIdx.x < 32)
    best = warp_peak(threadIdx.x < warps ? partial[threadIdx.x] : HeadPeak{-INFINITY, vocab});
  return best;
}

__global__ void head_local_peaks(const BF* logits, HeadPeak* peaks, bool suppress_eos) {
  logits += size_t(blockIdx.y) * vocab;
  int begin = blockIdx.x * head_tile;
  HeadPeak best{-INFINITY, vocab};
  for (int id = begin + threadIdx.x; id < min(begin + head_tile, vocab); id += head_threads)
    if (!suppress_eos || (id != eos_message && id != eos_text))
      best = better_peak(best, {fp(logits[id]), id});
  best = block_peak(best);
  if (threadIdx.x == 0) peaks[blockIdx.y * head_tiles + blockIdx.x] = best;
}

__global__ void head_final_peak(const HeadPeak* peaks, int* winners) {
  HeadPeak best = threadIdx.x < head_tiles
      ? peaks[blockIdx.x * head_tiles + threadIdx.x]
      : HeadPeak{-INFINITY, vocab};
  best = block_peak(best);
  if (threadIdx.x == 0) winners[blockIdx.x] = best.id < vocab ? best.id : 0;
}

inline void select_head(const BF* logits, HeadPeak* scratch, int* winners, int rows, bool suppress_eos) {
  head_local_peaks<<<dim3(head_tiles, rows), head_threads>>>(logits, scratch, suppress_eos);
  head_final_peak<<<rows, head_threads>>>(scratch, winners);
}
}  // namespace sense
