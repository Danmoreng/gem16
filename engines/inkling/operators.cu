#include "operators.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cfloat>
#include <math_constants.h>
#include <stdexcept>
#include "gem16/status.h"
#include "exllamav3_quant/util.cuh"
#include "exllamav3_quant/quant/codebook.cuh"

namespace inkling {
namespace {
using gem16::Status;
using gem16::StatusCode;
constexpr float kHadamardScale = 0.08838834764831845F;
#include "cuda/trellis35/detail/codec.cuh"
#include "cuda/trellis35/detail/h128_warp.cuh"

__device__ float bf(float v) { return float(__float2bfloat16_rn(v)); }
__device__ float sigmoid(float x) { return 1.f/(1.f+expf(-x)); }
__device__ float sum_warp(float v) {
  for (int i=16;i;i/=2) v+=__shfl_down_sync(0xffffffff,v,i);
  return v;
}
__global__ void project_kernel(Matrix w,const float* x,float* y,bool round_output) {
  int row=blockIdx.x*8+threadIdx.x/32;
  if (row>=w.rows) return;
  auto start=size_t(row)*w.cols;
  int lane=threadIdx.x%32;
  float scale=w.scales ? float(static_cast<const __nv_bfloat16*>(w.scales)[row]) : 1;
  float sum=0;
  for(int i=lane;i<w.cols;i+=32) {
    float v;
    if(w.type==Matrix::FP8) v=bf(float(static_cast<const __nv_fp8_e4m3*>(w.data)[start+i])*scale);
    else if(w.type==Matrix::BF16) v=float(static_cast<const __nv_bfloat16*>(w.data)[start+i]);
    else v=static_cast<const float*>(w.data)[start+i];
    sum=fmaf(x[i],v,sum);
  }
  sum=sum_warp(sum);
  if(!lane) y[row]=round_output ? bf(sum) : sum;
}
__global__ void choose(RoutedWork* work,const float* bias) {
  // Only the selection includes the additive bias. IDs break exact ties deterministically.
  float selection[128];
  for(int i=0;i<128;++i) {
    work->scores[i]=sigmoid(work->scores[i]);
    selection[i]=work->scores[i]+bias[i];
  }
  float total=0;
  for(int i=0;i<8;++i) {
    int best=0;
    for(int j=1;j<128;++j) if(selection[j]>selection[best]) best=j;
    selection[best]=-CUDART_INF_F;
    work->ids[i]=best;
    work->weights[i]=work->scores[best];
    total+=work->weights[i];
  }
  for(int i=0;i<8;++i) work->weights[i]=(work->weights[i]/(total+1.e-20f))*8;
}
__device__ float e2m1(float value) {
  float a=fabsf(value);
  int code=(a>.25f)+(a>=.75f)+(a>1.25f)+(a>=1.75f)+(a>2.5f)+(a>=3.5f)+(a>5.f);
  constexpr float table[]={0,.5f,1,1.5f,2,3,4,6};
  return copysignf(table[code],value);
}
__global__ void row_peak(const float* x,int width,float* peaks) {
  __shared__ float v[128];
  int t=threadIdx.x;
  float m=0;
  for(int i=t;i<width;i+=128) m=fmaxf(m,fabsf(x[blockIdx.x*width+i]));
  v[t]=m;
  for(int n=64;n;n/=2) { __syncthreads(); if(t<n) v[t]=fmaxf(v[t],v[t+n]); }
  if(t==0) peaks[blockIdx.x]=v[0];
}
__global__ void quantize(const float* x,int width,const float* peaks,bool nv,float* out) {
  int lane=threadIdx.x, group=nv?16:32;
  // A full warp participates even for a 16-value NVFP4 group.
  int at=blockIdx.y*width+blockIdx.x*group+lane%group;
  float v=x[at], m=fabsf(v);
  for(int i=group/2;i;i/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,i));
  float inner;
  if(nv) {
    float peak=peaks[blockIdx.y], enc=fminf(__fdiv_rn(1536.f,peak),FLT_MAX);
    float error[2], candidate[2];
    for(int c=0;c<2;++c) {
      float scale=float(__nv_fp8_e4m3(fminf(448.f,m*(enc*(c?.25f:1.f/6.f)))));
      float inv=fminf(FLT_MAX,__frcp_rn(scale*__frcp_rn(enc)));
      candidate[c]=e2m1(v*inv)*scale;
      float e=fabsf(__fsub_rn(__fmul_rn(candidate[c],peak*(1.f/1536.f)),v));
      for(int mask=1;mask<16;mask*=2) e+=__shfl_xor_sync(0xffffffff,e,mask);
      error[c]=e;
    }
    inner=candidate[error[1]<error[0]];
  } else {
    float scale=exp2f(fmaxf(-127.f,ceilf(log2f(m/448.f))));
    inner=float(__nv_fp8_e4m3(fminf(448.f,fmaxf(-448.f,v/scale))))*scale;
  }
  if(lane<group) out[at]=bf(inner);
}
// Reconstruct one 128 by 128 tile in shared memory, round at the same
// BF16 weight boundary as compact.py, then consume it in this same CTA.
__global__ void k3_tile(K3 w,int inputs,const float* x,const int* ids,float* partial,bool down) {
  extern __shared__ float tile[];
  int slot=blockIdx.z, expert=ids[slot], ib=blockIdx.y*128, ob=blockIdx.x*128;
  auto codes=w.codes+size_t(expert)*inputs*2304*3/8;
  auto suh=static_cast<const half*>(w.suh)+expert*inputs;
  auto svh=static_cast<const half*>(w.svh)+expert*2304;
  int lane=threadIdx.x%32, warp=threadIdx.x/32;
  for(int col=warp;col<128;col+=8) {
    float a[4];
    for(int j=0;j<4;++j) a[j]=__half2float(DecodeWeight<3>(codes,0,inputs,2304,ib+lane*4+j,ob+col));
    H128Warp(a);
    for(int j=0;j<4;++j) tile[(lane*4+j)*129+col]=a[j];
  }
  __syncthreads();
  float factor=w.maxima ? w.maxima[expert]/w.denominator[0] : 1;
  for(int row=warp;row<128;row+=8) {
    float a[4];
    for(int j=0;j<4;++j) a[j]=tile[row*129+lane*4+j];
    H128Warp(a);
    for(int j=0;j<4;++j) {
      int c=lane*4+j;
      float restored=a[j]*__half2float(suh[ib+row])*__half2float(svh[ob+c]);
      tile[row*129+c]=factor!=0 ? bf(restored/factor) : 0;
    }
  }
  __syncthreads();
  if(threadIdx.x<128) {
    float sum=0;
    const float* in=x+(down ? slot*inputs : 0)+ib;
    for(int j=0;j<128;++j) sum=fmaf(in[j],tile[j*129+threadIdx.x],sum);
    partial[(slot*(inputs/128)+blockIdx.y)*2304+ob+threadIdx.x]=sum;
  }
}
__global__ void finish(K3 w,int inputs,RoutedWork* work,bool down) {
  int col=blockIdx.x*128+threadIdx.x, slot=blockIdx.y, expert=work->ids[slot];
  float sum=0;
  for(int i=0;i<inputs/128;++i) sum+=work->partial[(slot*(inputs/128)+i)*2304+col];
  float raw=bf(sum);
  if(w.maxima) raw*=((work->peaks[down?slot:0]*w.maxima[expert])*__frcp_rn(1536.f*w.denominator[0]));
  if(down) work->down[slot*2304+col]=raw;
  else work->gate_up[slot*2304+col]=bf(raw);
}
__global__ void activate(RoutedWork* w) {
  int i=blockIdx.x*128+threadIdx.x,s=blockIdx.y;
  auto p=w->gate_up+s*2304;
  w->activated[s*1152+i]=bf(4*tanhf(p[i]/4)*sigmoid(p[i])*(25*tanhf(p[i+1152]/25))*w->weights[s]);
}
__global__ void combine(RoutedWork* w,float* y) {
  int i=blockIdx.x*128+threadIdx.x;
  float s=0;
  for(int j=0;j<8;++j) s+=w->down[j*2304+i];
  y[i]=bf(s);
}
constexpr size_t shared_bytes=128*129*sizeof(float);
}
const void* Bindings::tensor(const std::string& name) const {
  return gpu.weights.data+model.tensors.at(name).offset;
}
Matrix Bindings::matrix(const std::string& name) const {
  const auto& t=model.tensors.at(name);
  if(t.shape.size()!=2) throw std::runtime_error("expected matrix: "+name);
  Matrix w{tensor(name),nullptr,int(t.shape[0]),int(t.shape[1])};
  if(t.dtype=="F8_E4M3") { w.type=Matrix::FP8; w.scales=tensor(name+".row_scale"); }
  else if(t.dtype=="F32") w.type=Matrix::F32;
  else if(t.dtype!="BF16") throw std::runtime_error("invalid matrix dtype: "+name);
  return w;
}
Routed::Routed(const Bindings& b,int layer) {
  std::string prefix="model.llm.layers."+std::to_string(layer)+".mlp.";
  router=b.matrix(prefix+"gate.weight");
  bias=static_cast<const float*>(b.tensor(prefix+"gate.bias"));
  char shard[16];
  std::snprintf(shard,sizeof(shard),"layer-%02d.",layer);
  auto bind=[&](std::string family,std::string tag) {
    auto name=shard+family+".";
    K3 w{static_cast<const std::byte*>(b.tensor(name+"codes")),b.tensor(name+"suh"),b.tensor(name+"svh"),nullptr,nullptr};
    if(layer<20) {
      auto source=prefix+"experts."+tag+"_weight";
      w.maxima=static_cast<const float*>(b.tensor(source+"_amax"));
      w.denominator=static_cast<const float*>(b.tensor(source+"_outer_scale_denominator"));
    }
    return w;
  };
  gate=bind("gate_up","w13");
  down=bind("down","w2");
}
void initialize_operators() {
  check_cuda(cudaFuncSetAttribute(k3_tile,cudaFuncAttributeMaxDynamicSharedMemorySize,shared_bytes));
}
void project(Matrix w,const float* x,float* y,bool round_output) {
  project_kernel<<<(w.rows+7)/8,256>>>(w,x,y,round_output);
}
void routed(const Routed& weights,const float* x,RoutedWork* work,float* y) {
  project(weights.router,x,work->scores,false);
  choose<<<1,1>>>(work,weights.bias);
  auto apply=[&](K3 w,int inputs,const float* value,bool down) {
    int rows=down?8:1;
    bool nv=w.maxima!=nullptr;
    row_peak<<<rows,128>>>(value,inputs,work->peaks);
    quantize<<<dim3(inputs/(nv?16:32),rows),32>>>(value,inputs,work->peaks,nv,work->input);
    k3_tile<<<dim3(18,inputs/128,8),256,shared_bytes>>>(w,inputs,work->input,work->ids,work->partial,down);
    finish<<<dim3(18,8),128>>>(w,inputs,work,down);
  };
  apply(weights.gate,2304,x,false);
  activate<<<dim3(9,8),128>>>(work);
  apply(weights.down,1152,work->activated,true);
  combine<<<18,128>>>(work,y);
  check_cuda(cudaGetLastError());
}
}
