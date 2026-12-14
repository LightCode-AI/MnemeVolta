// SPDX-License-Identifier: Apache-2.0
// Preserve the SM70 TIR reduction trees and both FP16 round-trip points.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mlc::llm::gguf_native {
namespace {
__device__ __forceinline__ half sigmoid_half(half x) {
  const half one=__float2half_rn(1.f);
  return __hdiv(one,__hadd_rn(one,hexp(-x)));
}

__global__ void GatedRms(const float* __restrict__ state_out,const half* __restrict__ scale,
                         const half* __restrict__ z,half* __restrict__ out) {
  __shared__ float sums[4];
  const int i=threadIdx.x, h=blockIdx.x*128+i;
  const half val=__float2half_rn(state_out[h]);
  const half gate=sigmoid_half(z[h]);
  const float x=__half2float(val), w=__half2float(scale[i]);
  float ss=__fmul_rn(x,x);
#pragma unroll
  for(int d=16;d;d>>=1) ss=__fadd_rn(ss,__shfl_down_sync(0xffffffff,ss,d));
  if(!(i&31)) sums[i>>5]=ss;
  __syncthreads();
  const float total=__fadd_rn(__fadd_rn(sums[0],sums[2]),__fadd_rn(sums[1],sums[3]));
  const float inv=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(total*(1.f/128),1e-6f)));
  const half norm=__float2half_rn(__fmul_rn(__fmul_rn(inv,x),w));
  out[h]=__hmul_rn(norm,gate);
}

__device__ __forceinline__ half reduce_warp(half x) {
#pragma unroll
  for(int k=16;k;k>>=1) x=__hadd_rn(x,__shfl_down_sync(0xffffffff,x,k));
  return x;
}

// Each CTA handles one sequence, matching the gate GEMV's 1024-lane
// partials. Use its reduction latency to load and combine routed experts.
template<bool Fma>
__global__ __launch_bounds__(1024) void Combine(const half* __restrict__ x,const half* __restrict__ w,
                 const half* __restrict__ shared,const half* __restrict__ routed,
                 const half* __restrict__ scores,half* __restrict__ out) {
  __shared__ half partial[32];
  __shared__ half gate;
  const int i=threadIdx.x, b=blockIdx.x, j=2048*b+i;
  half v=__hmul_rn(x[j],w[i]);
  v=Fma ? __hfma(x[j+1024],w[i+1024],v) : __hadd_rn(v,__hmul_rn(x[j+1024],w[i+1024]));
  v=reduce_warp(v);
  if(!(i&31))partial[i/32]=v;
  const half sh0=shared[j],sh1=shared[j+1024];
  __syncthreads();
  if(i<32){
    half sum=reduce_warp(partial[i]);
    if(!i) gate=sigmoid_half(sum);
  }
  float a=0.f,c=0.f;
#pragma unroll
  for(int r=0;r<8;++r){
    const int k=(8*b+r)*2048+i;
    const float weight=__half2float(scores[8*b+r]);
    a=__fmaf_rn(__half2float(routed[k]),weight,a);
    c=__fmaf_rn(__half2float(routed[k+1024]),weight,c);
  }
  __syncthreads();
  half a0=__float2half_rn(a),a1=__float2half_rn(c);
  out[j]=Fma ? __hfma(gate,sh0,a0) : __hadd_rn(a0,__hmul_rn(gate,sh0));
  out[j+1024]=Fma ? __hfma(gate,sh1,a1) : __hadd_rn(a1,__hmul_rn(gate,sh1));
}
}

cudaError_t gdn_tail(const float* x,const half* scale,const half* z,half* out,int b,cudaStream_t stream) {
  if(!x||!scale||!z||!out||(b!=1&&b!=2))return cudaErrorInvalidValue;
  GatedRms<<<16*b,128,0,stream>>>(x,scale,z,out);
  return cudaGetLastError();
}
cudaError_t moe_tail(const half* x,const half* w,const half* sh,const half* expert,const half* scores,
                     half* out,int b,cudaStream_t stream,bool fma) {
  if(!x||!w||!sh||!expert||!scores||!out||(b!=1&&b!=2))return cudaErrorInvalidValue;
  auto kernel=fma?Combine<true>:Combine<false>;
  kernel<<<b,1024,0,stream>>>(x,w,sh,expert,scores,out);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
