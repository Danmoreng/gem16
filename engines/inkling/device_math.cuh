using BFloat=__nv_bfloat16;
__device__ float bf(float x) { return float(__float2bfloat16_rn(x)); }
__device__ float warp_sum(float v) {
  for(int n=16;n;n/=2) v+=__shfl_down_sync(0xffffffff,v,n);
  return v;
}
// All threads in the block participate. Each caller reads a uniform result.
__device__ float block_sum(float x,float* scratch) {
  scratch[threadIdx.x]=x;
  for(int n=blockDim.x/2;n;n/=2) {
    __syncthreads();
    if(threadIdx.x<n) scratch[threadIdx.x]+=scratch[threadIdx.x+n];
  }
  __syncthreads();
  float result=scratch[0];
  __syncthreads();
  return result;
}
