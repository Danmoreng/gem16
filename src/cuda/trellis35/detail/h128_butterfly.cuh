// Unnormalized Sylvester H128. Each lane holds four contiguous values.
template <typename T>
__device__ __forceinline__ void H128Butterfly(T (&values)[4]) {
  const T sum01 = values[0] + values[1];
  const T difference01 = values[0] - values[1];
  const T sum23 = values[2] + values[3];
  const T difference23 = values[2] - values[3];
  values[0] = sum01 + sum23;
  values[1] = difference01 + difference23;
  values[2] = sum01 - sum23;
  values[3] = difference01 - difference23;

  const unsigned lane = threadIdx.x & 31U;
#pragma unroll
  for (unsigned mask = 1U; mask < 32U; mask <<= 1U) {
#pragma unroll
    for (unsigned element = 0U; element < 4U; ++element) {
      const T partner =
          __shfl_xor_sync(0xffffffffU, values[element], mask);
      values[element] =
          (lane & mask) == 0U ? values[element] + partner
                              : partner - values[element];
    }
  }
}
