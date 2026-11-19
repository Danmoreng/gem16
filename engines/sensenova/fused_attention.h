#pragma once
#include "model.h"

namespace sense {
void prepare_fused_attention();
void launch_fused_attention(BF* query, BF* key, BF* value, const BF* gates, BF* context, float* accumulator, int prefix,
                            int rows);
}  // namespace sense
