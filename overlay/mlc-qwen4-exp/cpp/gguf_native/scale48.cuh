// SPDX-License-Identifier: Apache-2.0
// Include in the same scope as push_q8.cu's decode<> and K.
// Each 16-lane subwarp owns exactly one row, including the 16 uint2 scale
// words. Every iteration consumes four successive scales in original order.
template<int B, int NT, int D, bool Stage, int Scales, bool Magic>
__global__ void scale48(const __half* __restrict__ x, const uint16_t* __restrict__ q,
                        const uint2* __restrict__ ds, __half* __restrict__ y, int n) {
  static_assert(D==4 || D==8 || D==16 || D==32);
  static_assert(NT==64 || NT==128 || NT==256);
  const int row=(blockIdx.x*NT+threadIdx.x)/16, lane=threadIdx.x%16;
  const int idx=row*16+lane;
  // Striped and aligned, available before the CTA-wide activation conversion.
  uint2 mine{};
  if constexpr(Scales==1) mine=ds[idx];
  uint16_t first[D];
  #pragma unroll
  for(int z=0;z<D;++z) first[z]=q[(row*64+z)*16+lane];
  __shared__ float2 sx[Stage?B*K/2:1];
  if constexpr(Stage) {
    #pragma unroll
    for(int i=threadIdx.x;i<B*K/2;i+=NT)
      sx[i]=__half22float2(reinterpret_cast<const __half2*>(x)[i]);
    __syncthreads();
  }
  float2 acc[B]={};
  #pragma unroll 1
  for(int base=0;base<64;base+=D) {
    uint16_t next[D];
    if(base+D<64) {
      #pragma unroll
      for(int z=0;z<D;++z) next[z]=q[(row*64+base+D+z)*16+lane];
    }
    #pragma unroll
    for(int z=0;z<D;z+=4) {
      uint2 scale;
      if constexpr(Scales==1) {
        scale.x=__shfl_sync(0xffffffffu,mine.x,(base+z)/4,16);
        scale.y=__shfl_sync(0xffffffffu,mine.y,(base+z)/4,16);
      } else {
        scale=ds[row*16+(base+z)/4];
      }
      #pragma unroll
      for(int h=0;h<4;++h) {
        const float d=__half2float(__ushort_as_half((h<2?scale.x:scale.y)>>(16*(h&1))));
        unsigned code=first[z+h];
        float w[2];
        if constexpr(Magic) {
          code^=0x8080u;
          #pragma unroll
          for(int c=0;c<2;++c) {
            const float value=__uint_as_float(__byte_perm(code,0x47000000u,0x7604u+16*c));
            w[c]=__fmaf_rn(value,d,__fmul_rn(-32896.f,d));
          }
        } else {
          w[0]=d*static_cast<int8_t>(code);
          w[1]=d*static_cast<int8_t>(code>>8);
        }
        #pragma unroll
        for(int i=0;i<B;++i) {
          const int off=(i*64+base+z+h)*16+lane;
          float2 a;
          if constexpr(Stage) a=sx[off];
          else a=__half22float2(reinterpret_cast<const __half2*>(x)[off]);
          acc[i].x=__fmaf_rn(w[0],a.x,acc[i].x);
          acc[i].y=__fmaf_rn(w[1],a.y,acc[i].y);
        }
      }
    }
    if(base+D<64) {
      #pragma unroll
      for(int z=0;z<D;++z) first[z]=next[z];
    }
  }
  #pragma unroll
  for(int i=0;i<B;++i) {
    #pragma unroll
    for(int s=8;s;s>>=1) {
      acc[i].x=__fadd_rn(acc[i].x,__shfl_down_sync(0xffffffffu,acc[i].x,s,16));
      acc[i].y=__fadd_rn(acc[i].y,__shfl_down_sync(0xffffffffu,acc[i].y,s,16));
    }
    if(!lane) y[i*n+row]=__float2half_rn(__fadd_rn(acc[i].x,acc[i].y));
  }
}

template<int B>
cudaError_t launch48(const __half* x, const uint8_t* q, int n, __half* y, cudaStream_t st, int m) {
  auto* scales=reinterpret_cast<const uint2*>(q+n*K);
  auto* codes=reinterpret_cast<const uint16_t*>(q);
#define SCALE48(ID,T,D,S,C,M) case ID: scale48<B,T,D,S,C,M><<<n*16/T,T,0,st>>>(x,codes,scales,y,n); break
  switch(m) {
    SCALE48(21,128, 8,true, 1,true);
    SCALE48(22,128,16,true, 1,true);
    SCALE48(23,128,16,true, 0,true);
    SCALE48(24,256,16,true, 1,true);
    SCALE48(25,256,16,true, 0,true);
    SCALE48(26,128, 8,false,1,true);
    SCALE48(27,128,16,false,1,true);
    SCALE48(28,128,16,false,0,true);
    SCALE48(29,256, 8,false,1,true);
    SCALE48(30, 64, 8,false,1,true);
    SCALE48(31, 64,16,false,0,true);
    SCALE48(32,128, 4,false,1,true);
    SCALE48(33,128, 8,true, 1,false);
    SCALE48(34,256,16,true, 1,false);
    SCALE48(35,128,16,true, 0,false);
    SCALE48(36,128, 8,false,1,false);
    SCALE48(37,256,32,true, 1,true);
    SCALE48(38,128,32,true, 1,true);
    default: return cudaErrorInvalidValue;
  }
#undef SCALE48
  return cudaGetLastError();
}
