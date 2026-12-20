// SPDX-License-Identifier: Apache-2.0
// Eight-token direct BF16 projection for PLE and the attention indexer.
// BF16-to-float conversion is an exact shift, including subnormals and zeros.
#pragma once
// Include after dense8.cuh.
namespace mlc::llm::gguf_native::decode8 {
template<int B,int Rows,int T,int U,bool Shared,class Slow>
__global__ void BFloat(const __half* __restrict__ x,const uint8_t* __restrict__ w,
                       const int2* __restrict__ rows,__half* __restrict__ out,int n) {
  constexpr int Groups=Shared?16:64;
  static_assert(8%B==0 && T%32==0 && Groups%U==0);
  const int lane=threadIdx.x&15, row=(blockIdx.x*T+threadIdx.x)/16*Rows;
  x+=blockIdx.y*B*2048;
  out+=blockIdx.y*B*n;
  const unsigned* start[Rows];
  bool valid=true;
#pragma unroll
  for(int j=0;j<Rows;++j){
    const auto d=rows[row+j];
    valid &= d.x>=0 && d.x<=(n-1)*4096 && !(d.x&3) && d.y==30;
    start[j]=reinterpret_cast<const unsigned*>(w+(valid?d.x:0));
  }
  valid=__all_sync(0xffffffffu,valid);
  __shared__ float2 tmp[Shared?B*Groups*16:1];
  float acc[Rows][B][2]={};
#pragma unroll 1
  for(int base=0;base<64;base+=Groups){
    if constexpr(Shared){
      if(base)__syncthreads();
#pragma unroll
      for(int j=threadIdx.x;j<B*Groups*16;j+=T){
        const int b=j/(Groups*16), c=j%(Groups*16);
        tmp[j]=__half22float2(reinterpret_cast<const __half2*>(x)[b*1024+base*16+c]);
      }
      __syncthreads();
    }
#pragma unroll 1
    for(int first=0;first<Groups;first+=U){
#pragma unroll
      for(int j=0;j<U;++j){
        const int g=base+first+j;
        float2 a[B];
#pragma unroll
        for(int b=0;b<B;++b) {
          if constexpr(Shared) a[b]=tmp[(b*Groups+first+j)*16+lane];
          else a[b]=__half22float2(reinterpret_cast<const __half2*>(x)[b*1024+g*16+lane]);
        }
#pragma unroll
        for(int r=0;r<Rows;++r) {
          const unsigned bits=start[r][g*16+lane];
          const float u=__uint_as_float(bits<<16),v=__uint_as_float(bits&0xffff0000u);
#pragma unroll
          for(int b=0;b<B;++b) {
            acc[r][b][0]=__fmaf_rn(u,a[b].x,acc[r][b][0]);
            acc[r][b][1]=__fmaf_rn(v,a[b].y,acc[r][b][1]);
          }
        }
      }
    }
  }
  if(!valid){
    const int first=(blockIdx.x*T/32+threadIdx.x/32)*2*Rows;
    Slow::template Run<B,2*Rows>(x,w,rows,out,n,first);
    return;
  }
#pragma unroll
  for(int r=0;r<Rows;++r){
#pragma unroll
    for(int b=0;b<B;++b){
      const float s=finish(acc[r][b]);
      if(!lane)out[b*n+row+r]=__float2half_rn(s);
    }
  }
}
}  // namespace mlc::llm::gguf_native::decode8
