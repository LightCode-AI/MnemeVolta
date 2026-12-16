// SPDX-License-Identifier: Apache-2.0
// SM70: combine the two-device FP16 sum and four-stream residual update.
#include "tp2_exchange.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {
using Packet = unsigned long long;
struct alignas(128) RowBox { Packet data[2][2][1024]; };
static_assert(2 * sizeof(RowBox) == kExchangeBytes);

__device__ __forceinline__ half2 inject_value(half raw) {
  const half one = __float2half_rn(1.f);
  const half z = __hmul_rn(raw, __float2half_rn(0.25f));
  const half value = __hmul_rn(__hdiv(one, __hadd_rn(one, hexp(-z))), __float2half_rn(2.f));
  return __half2half2(value);
}

// Fast=1: post the entire row before issuing reads. Fast=2: move the CTA
// rendezvous ahead of the mapped stores so each warp can immediately issue
// its own read without waiting for the other warps' posted PCIe writes.
template<bool Fma, int Fast=0>
__global__ __launch_bounds__(1024) void SumWrite(volatile RowBox* io,int rank,
    const unsigned* __restrict__ input,const half2* __restrict__ skip,
    const half* __restrict__ raw,half2* __restrict__ out,unsigned* state) {
  const unsigned row=blockIdx.x, i=threadIdx.x, r=row*4096+i;
  state+=2*row;
  const unsigned prev=state[0], fault=state[1], e=fault ? 0 : prev+1;
  const unsigned local=input[row*1024+i];
  // Both state words must have been sampled by *all* threads before any
  // update, including a timeout. The next launch is on the same stream.
  // Peer readiness is per aligned 64-bit packet, never per warp or page.
  if constexpr (Fast==2) __syncthreads();
  if(e) io[row].data[rank][e&1][i]=(Packet(e)<<32)|local;
  if constexpr (Fast!=2) __syncthreads();
  if(i==0 && !fault){state[0]=e;if(!e) state[1]=1;}
  half2 s[4],a[4];
  const auto* src=&io[row].data[1-rank][e&1][i];
  Packet message=*src;
  if constexpr (Fast!=0) {
    // One scalar sigmoid instruction sequence per warp, rather than four.
    // Broadcast its FP16 bits (not a float approximation) while the first
    // mapped load is in flight. All lanes participate before any polling.
    const auto gate=inject_value(raw[4*row+(i&3)]);
    const unsigned bits=__half_as_ushort(gate.x);
#pragma unroll
    for(int j=0;j<4;j++) {
      s[j]=skip[r+j*1024];
      a[j]=__half2half2(__ushort_as_half(__shfl_sync(0xffffffffu,bits,j)));
    }
  } else {
#pragma unroll
    for(int j=0;j<4;j++) {
      s[j]=skip[r+j*1024];
      a[j]=inject_value(raw[4*row+j]);
    }
  }
  const auto start=clock64();
  unsigned spins=0;
  while(e && unsigned(message>>32)!=e){
    if((++spins & 255u)==0 && clock64()-start>1000000000ull){
      atomicExch(state+1,e);break;
    }
    message=*src;
  }
  const auto x=__halves2half2(__ushort_as_half(local),__ushort_as_half(local>>16));
  const auto y=__halves2half2(__ushort_as_half(message),__ushort_as_half(message>>16));
  const auto sum=(!e || unsigned(message>>32)!=e) ? __half2half2(__ushort_as_half(0x7e00)) :
                 rank ? __hadd2(y,x) : __hadd2(x,y);
#pragma unroll
  for(int j=0;j<4;++j) {
    out[r+j*1024]=Fma ? __hfma2(sum,a[j],s[j]) : __hadd2_rn(__hmul2_rn(sum,a[j]),s[j]);
  }
}
}
cudaError_t tp2_write(void* box,int rank,const half* x,const half* skip,const half* raw,
                      half* out,uint32_t* state,int b,cudaStream_t stream,bool fma) {
  if(!box||!x||!skip||!raw||!out||!state||(b!=1&&b!=2)||rank<0||rank>1||
     ((uintptr_t(x)|uintptr_t(skip)|uintptr_t(out))&3)) return cudaErrorInvalidValue;
  // Select at enqueue/capture; the protocol is identical across schedules.
  const char* mode=std::getenv("MV_WRITE_FAST");
  auto launch=fma ? SumWrite<true> : SumWrite<false>;
  if(mode && !std::strcmp(mode,"1")) launch=fma ? SumWrite<true,1> : SumWrite<false,1>;
  if(mode && !std::strcmp(mode,"2")) launch=fma ? SumWrite<true,2> : SumWrite<false,2>;
  launch<<<b,1024,0,stream>>>(static_cast<RowBox*>(box),rank,reinterpret_cast<const unsigned*>(x),
       reinterpret_cast<const half2*>(skip),raw,reinterpret_cast<half2*>(out),state);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
