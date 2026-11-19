#pragma once

#include "model.h"

namespace sense {
inline constexpr int w4a4_scale_tile_rows = 128;
inline constexpr int w4a4_padded_rows(int rows) {
  return (rows + w4a4_scale_tile_rows - 1) / w4a4_scale_tile_rows * w4a4_scale_tile_rows;
}

// CUTLASS SM120's 128-row, four-scale block interleave.
__host__ __device__ inline size_t w4a4_scale_offset(int row, int column, int columns) {
  return (size_t(row / w4a4_scale_tile_rows) * (columns / 4) + column / 4) * 512 +
         row % 32 * 16 + row % w4a4_scale_tile_rows / 32 * 4 + column % 4;
}

void quantize_cutlass_w4a4(const BF* input, uint8_t* packed, uint8_t* scales,
                          int rows, int columns, float divisor);
int prepare_cutlass_w4a4();
void launch_cutlass_w4a4(const Matrix& matrix, const uint8_t* packed, const uint8_t* scales,
                        BF* output, int rows, int sm_count);
}  // namespace sense
