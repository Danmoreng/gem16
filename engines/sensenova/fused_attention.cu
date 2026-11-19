#include "fused_attention.h"
#include "kernel_forward.h"

namespace sense {
namespace {
// One logical batch per KV head, with four contiguous query heads each. This
// also keeps CUTLASS's single-query tail optimization inside its own KV group.
// Its FP32 partial-output buffer is group-major; model outputs are token-major.
struct GroupedHeads {
  template <class Params>
  CUTLASS_DEVICE static bool advance_to_batch(Params& p, int64_t&, int64_t&) {
    const int group = blockIdx.z;
    p.query_ptr += group * 1024;
    p.output_ptr += group * 1024;
    p.output_accum_ptr += group * p.num_queries * 1024;
    p.key_ptr += group * 256;
    p.value_ptr += group * 256;
    return true;
  }
};
using Element = cutlass::bfloat16_t;
using Kernel = AttentionKernel<Element, cutlass::arch::Sm80, true, 64, 64, 256, false, false, GroupedHeads>;

__global__ void attention_gate(const BF* gates, BF* context) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const float gate = __bfloat162float(__ushort_as_bfloat16(gates[(i / 256) * 512 + 256 + i % 256]));
  const auto weight = __float2bfloat16_rn(1.f / (1.f + expf(-gate)));
  context[i] = __bfloat16_as_ushort(
      __float2bfloat16_rn(__bfloat162float(__ushort_as_bfloat16(context[i])) * __bfloat162float(weight)));
}
}  // namespace

void prepare_fused_attention() {
  check(cudaFuncSetAttribute(attention_kernel_batched_impl<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             sizeof(Kernel::SharedStorage)));
}

void launch_fused_attention(BF* query, BF* key, BF* value, const BF* gates, BF* context, float* accumulator, int prefix,
                            int rows) {
  Kernel::Params p{};
  p.query_ptr = reinterpret_cast<Element*>(query);
  p.key_ptr = reinterpret_cast<Element*>(key);
  p.value_ptr = reinterpret_cast<Element*>(value);
  p.output_ptr = reinterpret_cast<Element*>(context);
  p.output_accum_ptr = accumulator;
  p.num_heads = 4;
  p.num_batches = 4;
  p.num_queries = rows;
  p.num_keys = prefix + rows;
  p.head_dim = p.head_dim_value = 256;
  p.q_strideM = p.o_strideM = hidden;
  p.k_strideM = p.v_strideM = 1024;
  p.q_strideH = 256;
  p.scale = 1.f / 16.f;
  p.custom_mask_type = Kernel::CausalFromBottomRight;
  attention_kernel_batched_impl<Kernel><<<p.getBlocksGrid(), p.getThreadsGrid(), sizeof(Kernel::SharedStorage)>>>(p);
  check(cudaGetLastError());
  attention_gate<<<rows*(hidden / 256), 256>>>(gates, context);
  check(cudaGetLastError());
}
}  // namespace sense
