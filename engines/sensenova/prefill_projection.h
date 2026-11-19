#pragma once
#include "model.h"

namespace sense {
// FP16 scratch holds exactly representable products of two E4M3 values after a power-of-two shift.
void launch_scaled_projection(const Matrix& matrix, const BF* input, BF* scratch, BF* output, int rows,
                              bool partial = false);
}  // namespace sense
