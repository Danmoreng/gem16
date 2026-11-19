#include "w4a4_prefill.h"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace sense {
namespace {
__device__ float reciprocal(float x) {
  float result;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(result) : "f"(x));
  return result;
}

// Use the scalar W4A4 quantizer's operations and write CUTLASS scale layout
// directly. Invalid TMA rows have zero scale and no activation payload.
__global__ void cutlass_w4a4_quantize(const BF* input, uint8_t* packed, uint8_t* scales,
                                      int rows, int groups, float divisor) {
  int block = blockIdx.x * blockDim.x + threadIdx.x;
  int row = block / groups;
  size_t offset = w4a4_scale_offset(row, block % groups, groups);
  if (row >= rows) {
    scales[offset] = 0;
    return;
  }
  input += block * 16;
  uint4 low = *reinterpret_cast<const uint4*>(input);
  uint4 high = *reinterpret_cast<const uint4*>(input + 8);
  const auto* lo = reinterpret_cast<const BF*>(&low);
  const auto* hi = reinterpret_cast<const BF*>(&high);
  float x[16], peak = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    x[i] = __bfloat162float(__ushort_as_bfloat16(lo[i]));
    x[i + 8] = __bfloat162float(__ushort_as_bfloat16(hi[i]));
    peak = fmaxf(peak, fmaxf(fabsf(x[i]), fabsf(x[i + 8])));
  }
  __nv_fp8_e4m3 scale((peak * reciprocal(6.f)) * divisor);
  scales[offset] = scale.__x;
  float scale_value = float(scale);
  float inverse = scale_value == 0.f ? 0.f : reciprocal(scale_value * reciprocal(divisor));
  uint64_t result = 0;
#pragma unroll
  for (int pair = 0; pair < 8; ++pair) {
    __nv_fp4x2_e2m1 value(make_float2(x[2 * pair] * inverse, x[2 * pair + 1] * inverse));
    result |= uint64_t(value.__x) << (8 * pair);
  }
  reinterpret_cast<uint64_t*>(packed)[block] = result;
}

// SM120 block-scaled schedule from Gem16's NVFP4 CUTLASS path. SenseNova binds
// resident row-major weights and interleaved scales directly, before any request.
using namespace cute;
using Element = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
using Output = cutlass::bfloat16_t;
using Arch = cutlass::arch::Sm120;
using Operator = cutlass::arch::OpClassBlockScaledTensorOp;
using Tile = Shape<_128, _128, _128>;
using Cluster = Shape<_1, _1, _1>;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    Arch, Operator, Tile, Cluster, cutlass::epilogue::collective::EpilogueTileAuto,
    float, float, void, cutlass::layout::RowMajor, 1, Output, cutlass::layout::RowMajor, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    Arch, Operator, Element, cutlass::layout::RowMajor, 32, Element, cutlass::layout::ColumnMajor, 32,
    float, Tile, Cluster, cutlass::gemm::collective::StageCountAutoCarveout<sizeof(Epilogue::SharedStorage)>,
    cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<
    Shape<int, int, int, int>, Mainloop, Epilogue, cutlass::gemm::StaticPersistentScheduler>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;

void check_cutlass(cutlass::Status status) {
  if (status != cutlass::Status::kSuccess)
    throw std::runtime_error(std::string("SenseNova CUTLASS W4A4: ") + cutlass::cutlassGetStatusString(status));
}
}  // namespace

void quantize_cutlass_w4a4(const BF* input, uint8_t* packed, uint8_t* scales,
                          int rows, int columns, float divisor) {
  // Even the shortest padded batch occupies a multiple of 128 scale bytes.
  cutlass_w4a4_quantize<<<w4a4_padded_rows(rows) * (columns / 16) / 128, 128>>>(
      input, packed, scales, rows, columns / 16, divisor);
  check(cudaGetLastError());
}

int prepare_cutlass_w4a4() {
  int device, sm_count;
  check(cudaGetDevice(&device));
  check(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));
  check(cudaFuncSetAttribute(cutlass::device_kernel<Kernel>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                             Kernel::SharedStorageSize));
  return sm_count;
}

void launch_cutlass_w4a4(const Matrix& matrix, const uint8_t* packed, const uint8_t* scales,
                        BF* output, int rows, int sm_count) {
  int n = matrix.rows, k = matrix.cols;
  auto shape = make_shape(rows, n, k, 1);
  auto a = cutlass::make_cute_packed_stride(Kernel::StrideA{}, {rows, k, 1});
  auto b = cutlass::make_cute_packed_stride(Kernel::StrideB{}, {n, k, 1});
  auto d = cutlass::make_cute_packed_stride(Kernel::StrideD{}, {rows, n, 1});
  using Scale = Mainloop::Sm1xxBlkScaledConfig;
  Gemm::Arguments args{
      cutlass::gemm::GemmUniversalMode::kGemm,
      shape,
      {reinterpret_cast<const cutlass::float_e2m1_t*>(packed), a,
       reinterpret_cast<const cutlass::float_e2m1_t*>(matrix.packed), b,
       reinterpret_cast<const cutlass::float_ue4m3_t*>(scales), Scale::tile_atom_to_shape_SFA(shape),
       reinterpret_cast<const cutlass::float_ue4m3_t*>(matrix.blocks), Scale::tile_atom_to_shape_SFB(shape)},
      {{1.f / (matrix.activation_divisor * matrix.weight_divisor), 0.f},
       nullptr, d, reinterpret_cast<Output*>(output), d}};
  args.hw_info.sm_count = sm_count;
  if (Gemm::get_workspace_size(args) != 0)
    throw std::runtime_error("SenseNova CUTLASS W4A4 requires unexpected workspace");
  check_cutlass(Gemm::can_implement(args));
  auto params = Kernel::to_underlying_arguments(args, nullptr);
  check_cutlass(Gemm::run(params));
}
}  // namespace sense
