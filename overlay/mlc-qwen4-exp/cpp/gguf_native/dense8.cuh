// SPDX-License-Identifier: Apache-2.0
// Eight independent FP32 reductions per output row. Preserve the 32-column
// chains and the exact 16,8,4,2,1 addition order used for ordinary decode.
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace mlc::llm::gguf_native::decode8 {
template<int C>
__device__ __forceinline__ float finish(float (&s)[C]) {
  constexpr int W=32/C;
#pragma unroll
  for(int d=W/2;d;d>>=1) {
#pragma unroll
    for(int c=0;c<C;++c)
      s[c]=__fadd_rn(s[c],__shfl_down_sync(0xffffffff,s[c],d,W));
  }
#pragma unroll
  for(int d=C/2;d;d>>=1) {
#pragma unroll
    for(int c=0;c<d;++c) s[c]=__fadd_rn(s[c],s[c+d]);
  }
  return s[0];
}

// Direct GGUF blocks or lossless code/scale planes. For packed data the
// descriptor is checked for every output, even when shapes suggest Q8.
template<int Width,int Batch,int Channels,int Unroll,int Threads,bool Plane,bool Stage,class Slow=void>
__global__ void Dense(const __half* __restrict__ x,const uint8_t* __restrict__ w,
                      const int2* __restrict__ rows, __half* __restrict__ out,int n) {
  constexpr int K=2048, L=32/Width;
  static_assert(Width==2 || Width==4);
  static_assert(Threads%32==0 && 64%Unroll==0);
  const int lane=threadIdx.x&(L-1);
  const int row=(blockIdx.x*Threads+threadIdx.x)/L*Channels;
  x+=blockIdx.y*Batch*K;
  out+=blockIdx.y*Batch*n;
  const uint8_t* p[Channels];
  bool ok[Channels];
#pragma unroll
  for(int r=0;r<Channels;++r) {
    if constexpr(Plane) {
      ok[r]=true; p[r]=w+(row+r)*K;
    } else {
      const int2 desc=rows[row+r];
      ok[r]=desc.x>=0 && desc.y==8 && desc.x<=2176*(n-1) && !(desc.x&1);
      p[r]=w+(ok[r]?desc.x:0);
    }
  }
  bool whole=true;
  if constexpr(!Plane) {
#pragma unroll
    for(int j=0;j<Channels;++j) whole &= ok[j];
    whole=__all_sync(0xffffffffu,whole);
  }
  float acc[Channels][Batch][Width]={};
  constexpr int Staged=Stage ? 16 : 64;
  __shared__ float2 tile[Stage ? Batch*Staged*16 : 1];
#pragma unroll 1
  for(int base=0;base<64;base+=Staged) {
    if constexpr(Stage) {
      if(base) __syncthreads();
#pragma unroll
      for(int j=threadIdx.x;j<Batch*Staged*16;j+=Threads) {
        const int b=j/(Staged*16), c=j%(Staged*16);
        tile[j]=__half22float2(reinterpret_cast<const __half2*>(x)[b*1024+base*16+c]);
      }
      __syncthreads();
    }
#pragma unroll 1
    for(int it=0; it<Staged; it+=Unroll) {
#pragma unroll
      for(int t=0;t<Unroll;++t) {
        int g=base+it+t;
        float a[Batch][Width];
#pragma unroll
        for(int i=0;i<Batch;++i) {
#pragma unroll
          for(int c=0;c<Width;c+=2) {
            const int off=lane*(Width/2)+c/2;
            float2 v;
            if constexpr(Stage) v=tile[(i*Staged+it+t)*16+off];
            else v=__half22float2(reinterpret_cast<const __half2*>(x)[i*1024+g*16+off]);
            a[i][c]=v.x; a[i][c+1]=v.y;
          }
        }
#pragma unroll
        for(int r=0;r<Channels;++r) {
          const auto* q=p[r]+g*(Plane ? 32:34);
          const auto* scale=Plane ? w+n*K+((row+r)*64+g)*2 : q;
          const float d=__half2float(*reinterpret_cast<const __half*>(scale));
          q+=(Plane ? 0:2)+lane*Width;
#pragma unroll
          for(int c=0;c<Width;c+=2) {
            const int v=*reinterpret_cast<const int16_t*>(q+c);
            const float wx=__fmul_rn(d,float(int8_t(v))), wy=__fmul_rn(d,float(v>>8));
#pragma unroll
            for(int i=0;i<Batch;++i) {
              acc[r][i][c]=__fmaf_rn(wx,a[i][c],acc[r][i][c]);
              acc[r][i][c+1]=__fmaf_rn(wy,a[i][c+1],acc[r][i][c+1]);
            }
          }
        }
      }
    }
  }
#pragma unroll
  for(int r=0;r<Channels;++r) {
#pragma unroll
    for(int i=0;i<Batch;++i) {
      const float value=finish(acc[r][i]);
      if(!lane && whole) out[i*n+row+r]=__float2half_rn(value);
    }
  }
  // Every lane has passed the CTA barriers. A warp with any exceptional
  // descriptor recomputes its complete output using the general decoder.
  if constexpr(!Plane) {
    if (!whole) {
      const int first=(blockIdx.x*Threads/32+threadIdx.x/32)*Width*Channels;
      Slow::template Run<Batch,Width*Channels>(x,w,rows,out,n,first);
    }
  }
}
}  // namespace mlc::llm::gguf_native::decode8
