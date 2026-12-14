// SPDX-License-Identifier: Apache-2.0
// Two independent input rows consume a single load of each immutable Q8_0
// code and scale. Match q8fast's 32 chains, then the logical 16/8/4/2/1 tree.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
namespace {
template <int Lanes, int Depth>
__global__ void PairQ8(const half* __restrict__ x, const int8_t* __restrict__ q,
                       const uint2* __restrict__ d, half* out, int n) {
  constexpr int W=32/Lanes;
  const int r=(blockIdx.x*blockDim.x+threadIdx.x)/Lanes;
  const int t=threadIdx.x%Lanes;
  float a[2][W]={};
#pragma unroll 1
  for(int j=0;j<64;j+=Depth){
#pragma unroll
    for(int z=0;z<Depth;z+=4){
      uint2 s=d[r*16+(j+z)/4];
#pragma unroll
      for(int b=0;b<4;++b){
        const float scale=__half2float(__ushort_as_half((b<2?s.x:s.y)>>(16*(b&1))));
        const int off=32*(j+z+b)+t*W;
        if constexpr(W==1){
          const float w=scale*q[r*2048+off];
#pragma unroll
          for(int i=0;i<2;i++) a[i][0]=__fmaf_rn(w,__half2float(x[i*2048+off]),a[i][0]);
        }else{
          const unsigned raw=*reinterpret_cast<const uint16_t*>(q+r*2048+off);
          const float w0=scale*int8_t(raw),w1=scale*int8_t(raw>>8);
#pragma unroll
          for(int i=0;i<2;i++){
            float2 h=__half22float2(*reinterpret_cast<const half2*>(x+i*2048+off));
            a[i][0]=__fmaf_rn(w0,h.x,a[i][0]);a[i][1]=__fmaf_rn(w1,h.y,a[i][1]);
          }
        }
      }
    }
  }
#pragma unroll
  for(int k=Lanes/2;k;k>>=1){
#pragma unroll
    for(int i=0;i<2;i++){
#pragma unroll
      for(int h=0;h<W;h++)a[i][h]=__fadd_rn(a[i][h],__shfl_down_sync(0xffffffff,a[i][h],k,Lanes));
    }
  }
  if(!t){
#pragma unroll
    for(int i=0;i<2;i++){
      float y=a[i][0];
      if constexpr(W==2)y=__fadd_rn(y,a[i][1]);
      out[i*n+r]=__float2half_rn(y);
    }
  }
}
// Read aligned, adjacent quant bytes, then write aligned half2 pairs to the
// same cuBLAS staging buffer. Preserve FP32 scaling then round once to half.
__global__ void Expand(const uint32_t* __restrict__ q,const half* __restrict__ scales,half2* dest){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  uint32_t codes=q[i];
  float d=__half2float(scales[i/8]);
  dest[i*2]=__floats2half2_rn(d*int8_t(codes),d*int8_t(codes>>8));
  dest[i*2+1]=__floats2half2_rn(d*int8_t(codes>>16),d*int8_t(codes>>24));
}
}
cudaError_t pair_q8(const half* x,const uint8_t* q,int n,half* out,cudaStream_t s){
  if(n!=2048&&n!=6176&&n!=124160&&n!=4608)return cudaErrorInvalidValue;
  auto scales=reinterpret_cast<const uint2*>(q+n*2048);
  auto bytes=reinterpret_cast<const int8_t*>(q);
  if(n==2048) PairQ8<32,8><<<n/4,128,0,s>>>(x,bytes,scales,out,n);
  else PairQ8<16,8><<<n/8,128,0,s>>>(x,bytes,scales,out,n);
  return cudaGetLastError();
}
cudaError_t expand_q8(const uint8_t* q,int n,half* out,cudaStream_t s){
  if(n!=2048&&n!=6176&&n!=4608)return cudaErrorInvalidValue;
  Expand<<<n*2,256,0,s>>>(reinterpret_cast<const uint32_t*>(q),
                           reinterpret_cast<const half*>(q+n*2048),reinterpret_cast<half2*>(out));
  return cudaGetLastError();
}
}
