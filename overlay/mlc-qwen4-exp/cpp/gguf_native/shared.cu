// SPDX-License-Identifier: Apache-2.0
#include "shared.h"

#include <cuda_runtime.h>
#include <mma.h>
#include <cstdlib>

namespace mlc::llm::gguf_native {
namespace {

// Each lane keeps one FP32 chain per token. Do not split K, round weights
// through half or commute the scale with x. Only code + scale are shared.
template <int B, int K, bool Aligned>
__device__ __forceinline__ void accumulate(const __half* x, const uint8_t* row,
                                           float (&sum)[B]) {
  const int lane = threadIdx.x & 31;
#pragma unroll (Aligned ? K / 32 : 4)
  for (int j = 0; j < K / 32; ++j) {
    const uint8_t* p = row + 34 * j;
    const __half d = Aligned ? *reinterpret_cast<const __half*>(p)
                             : __ushort_as_half(p[0] | (unsigned(p[1]) << 8));
    const float w = __half2float(d) * static_cast<int8_t>(p[2 + lane]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      sum[b] = __fmaf_rn(w, __half2float(x[b * K + 32 * j + lane]), sum[b]);
    }
  }
}

template <int B, int K>
__device__ __forceinline__ void dot(const __half* x, const uint8_t* packed,
                                    const int32_t* desc, __half (&value)[B]) {
  const int off = desc[0];
  // Entire warp takes the same path. Never leave a partner waiting at the CTA barrier.
  if ((off < 0) | (desc[1] != 8)) {
#pragma unroll
    for (int b = 0; b < B; ++b) value[b] = __ushort_as_half(0x7e00);
    return;
  }
  const uint8_t* row = packed + off;
  float sum[B] = {};
  if ((reinterpret_cast<uintptr_t>(row) & 1) == 0) {
    accumulate<B, K, true>(x, row, sum);
  } else {
    accumulate<B, K, false>(x, row, sum);
  }
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      sum[b] = __fadd_rn(sum[b], __shfl_down_sync(0xffffffffu, sum[b], delta));
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) value[b] = __float2half_rn(sum[b]);
}

// A CTA owns one output feature. Independent gate/up warps expose 512 rows
// even at B=1. Exchange just the rounded up scalar(s), not any partial dots.
template <int B>
__global__ __launch_bounds__(64, 6) void shared_gate_kernel(const __half* __restrict__ x,
                                   const uint8_t* __restrict__ packed,
                                   const int32_t* __restrict__ rows, __half* __restrict__ out) {
  __shared__ __half up[B];
  const int f = blockIdx.x;
  const int row = f + 256 * (threadIdx.x / 32);
  __half v[B];
  dot<B, 2048>(x, packed, rows + 2 * row, v);
  if (threadIdx.x == 32) {
#pragma unroll
    for (int b = 0; b < B; ++b) up[b] = v[b];
  }
  if (threadIdx.x == 0) {
    const __half one = __float2half_rn(1.f), zero = __float2half_rn(0.f);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      // Keep all the half-rounding boundaries of TIR's x * sigmoid(x).
      const __half s = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, v[b]))));
      v[b] = __hmul_rn(v[b], s);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) out[b * 256 + f] = __hmul_rn(v[b], up[b]);
  }
}

template <int B>
__global__ void shared_down_kernel(const __half* __restrict__ x,
                                   const uint8_t* __restrict__ packed,
                                   const int32_t* __restrict__ rows, __half* __restrict__ out) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  __half v[B];
  dot<B, 256>(x, packed, rows + 2 * row, v);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) out[b * 2048 + row] = v[b];
  }
}

}  // namespace

cudaError_t shared_gate(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream) {
  if (!x || !packed || !rows || !out || (batch != 1 && batch != 2)) return cudaErrorInvalidValue;
  if (batch == 1) shared_gate_kernel<1><<<256, 64, 0, stream>>>(x, packed, rows, out);
  else shared_gate_kernel<2><<<256, 64, 0, stream>>>(x, packed, rows, out);
  return cudaGetLastError();
}

cudaError_t shared_down(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream) {
  if (!x || !packed || !rows || !out || (batch != 1 && batch != 2)) return cudaErrorInvalidValue;
  if (batch == 1) shared_down_kernel<1><<<512, 128, 0, stream>>>(x, packed, rows, out);
  else shared_down_kernel<2><<<512, 128, 0, stream>>>(x, packed, rows, out);
  return cudaGetLastError();
}

// Keep the generator's four FP16 accumulator chains, then reduce lanes in the same order.
namespace {
template<bool FMA>
__device__ __forceinline__ half router_row(const half* x, const half* w) {
  const int lane = threadIdx.x & 31;
  half2 a=__float2half2_rn(0.f), b=a;
#pragma unroll
  for (int j=0; j<2048; j+=256) {
    const int off=j+lane*8;
    const uint4 px=*reinterpret_cast<const uint4*>(x+off);
    const uint4 pw=*reinterpret_cast<const uint4*>(w+off);
    const half2* y=reinterpret_cast<const half2*>(&px);
    const half2* z=reinterpret_cast<const half2*>(&pw);
#pragma unroll
    for (int k=0;k<4;k+=2) {
      a=FMA ? __hfma2(y[k],z[k],a) : __hadd2_rn(a,__hmul2_rn(y[k],z[k]));
      b=FMA ? __hfma2(y[k+1],z[k+1],b) : __hadd2_rn(b,__hmul2_rn(y[k+1],z[k+1]));
    }
  }
  half sum=__hadd_rn(__float2half_rn(0.f),a.x);
  sum=__hadd_rn(sum,a.y);sum=__hadd_rn(sum,b.x);sum=__hadd_rn(sum,b.y);
#pragma unroll
  for(int d=16;d;d>>=1)sum=__hadd_rn(sum,__shfl_down_sync(0xffffffff,sum,d));
  return sum;
}

// One feature per block. The independent router GEMV warp overlaps Q8 gate/up.
template<bool FMA>
__global__ void joint_gate(const half* x,const half* w,const uint8_t* packed,
                           const int32_t* rows,half* logits,half* shared_act) {
  x += blockIdx.y*2048;
  logits += blockIdx.y*256;
  shared_act += blockIdx.y*256;
  const int f=blockIdx.x;
  __shared__ half up;
  half h[1];
  if(threadIdx.x>=64){
    half v=router_row<FMA>(x,w+f*2048);
    if(threadIdx.x==64)logits[f]=v;
  } else {
    dot<1,2048>(x,packed,rows+2*(f+256*(threadIdx.x/32)),h);
    if(threadIdx.x==32)up=h[0];
    if(!threadIdx.x){
      half one=__float2half_rn(1.f);
      half g=__hdiv(one,__hadd_rn(one,hexp(__hsub_rn(__float2half_rn(0.f),h[0]))));
      h[0]=__hmul_rn(h[0],g);
    }
  }
  __syncthreads();
  if(!threadIdx.x)shared_act[f]=__hmul_rn(h[0],up);
}
// Both independent router outputs share a CTA with the Q8 gate and up
// projections. As in shared_gate_kernel<2>, decode each weight only once.
template<bool FMA>
__global__ void joint_pair_gate(const half* x, const half* w, const uint8_t* packed,
                                const int32_t* rows, half* logits, half* shared_act) {
  const int f = blockIdx.x;
  const int warp = threadIdx.x / 32;
  __shared__ half up[2];
  half h[2];
  if (warp >= 2) {
    const int token = warp - 2;
    const half v = router_row<FMA>(x + token * 2048, w + f * 2048);
    if (!(threadIdx.x & 31)) logits[token * 256 + f] = v;
  } else {
    dot<2,2048>(x, packed, rows + 2 * (f + 256 * warp), h);
    if (threadIdx.x == 32) {
      up[0] = h[0];
      up[1] = h[1];
    }
    if (threadIdx.x == 0) {
      const half one = __float2half_rn(1.f), zero = __float2half_rn(0.f);
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const half s = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, h[b]))));
        h[b] = __hmul_rn(h[b], s);
      }
    }
  }
  __syncthreads();
  if (!threadIdx.x) {
    shared_act[f] = __hmul_rn(h[0], up[0]);
    shared_act[256 + f] = __hmul_rn(h[1], up[1]);
  }
}

template<bool FMA>
__global__ void small_gate(const half* x,const half* w,half* out) {
  const int expert=blockIdx.x*4+threadIdx.x/32;
  half v=router_row<FMA>(x+blockIdx.y*2048,w+expert*2048);
  if(!(threadIdx.x&31))out[blockIdx.y*256+expert]=v;
}

// The original 128x128 prefill tile has only 8 CTAs on a V100. Split M,N
// without splitting K. Each warp owns 32x32, preserving all 128 HMMA steps.
__global__ void tile_gate(const half* x,const half* w,half* out,int m){
#if __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int r=blockIdx.x*32, c=blockIdx.y*32;
  wmma::fragment<wmma::accumulator,16,16,16,half> acc[2][2];
#pragma unroll
  for(int i=0;i<2;++i)for(int j=0;j<2;++j)wmma::fill_fragment(acc[i][j],0.f);
#pragma unroll 4
  for(int k=0;k<2048;k+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a[2];
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b[2];
#pragma unroll
    for(int i=0;i<2;++i){
      wmma::load_matrix_sync(a[i],x+(r+16*i)*2048+k,2048);
      wmma::load_matrix_sync(b[i],w+(c+16*i)*2048+k,2048);
    }
#pragma unroll
    for(int i=0;i<2;++i)for(int j=0;j<2;++j)wmma::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);
  }
#pragma unroll
  for(int i=0;i<2;++i)for(int j=0;j<2;++j){
    wmma::store_matrix_sync(out+(r+16*i)*256+c+16*j,acc[i][j],256,wmma::mem_row_major);
  }
#endif
}
__global__ void tail_gate(const half* x,const half* w,half* out,int m){
#if __CUDA_ARCH__ >= 700
  using namespace nvcuda;
  const int r=blockIdx.x*16, c=blockIdx.y*16;
  __shared__ __align__(32) half tmp[16][16];
  wmma::fragment<wmma::accumulator,16,16,16,half> acc;
  wmma::fill_fragment(acc,0.f);
  for(int k=0;k<2048;k+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,half,wmma::row_major> a;
    wmma::fragment<wmma::matrix_b,16,16,16,half,wmma::col_major> b;
    int i=threadIdx.x/2, j=(threadIdx.x%2)*8;
    *reinterpret_cast<uint4*>(&tmp[i][j])=r+i<m ? *reinterpret_cast<const uint4*>(x+(r+i)*2048+k+j) : make_uint4(0,0,0,0);
    __syncwarp();
    wmma::load_matrix_sync(a,&tmp[0][0],16);
    wmma::load_matrix_sync(b,w+c*2048+k,2048);
    wmma::mma_sync(acc,a,b,acc);
    __syncwarp();
  }
  wmma::store_matrix_sync(&tmp[0][0],acc,16,wmma::mem_row_major);__syncwarp();
  for(int i=threadIdx.x;i<256;i+=32)if(r+i/16<m)out[(r+i/16)*256+c+i%16]=tmp[i/16][i%16];
#endif
}
}
cudaError_t launch_parallel(const half* x,const half* w,const uint8_t* packed,
                            const int32_t* rows,half* logits,half* shared_act,cudaStream_t stream){
  const char* opt=std::getenv("MV_GATE_FMA");
  if(!opt||opt[0]=='1')joint_gate<true><<<256,96,0,stream>>>(x,w,packed,rows,logits,shared_act);
  else joint_gate<false><<<256,96,0,stream>>>(x,w,packed,rows,logits,shared_act);
  return cudaGetLastError();
}
cudaError_t gate56(const half* x, const half* w, const uint8_t* packed,
                    const int32_t* rows, half* logits, half* shared_act, cudaStream_t stream, int b) {
  if (b < 3 || b > 128) return cudaErrorInvalidValue;
  const char* opt=std::getenv("MV_GATE_FMA");
  auto kernel = !opt || opt[0]=='1' ? joint_gate<true> : joint_gate<false>;
  kernel<<<dim3(256,b),96,0,stream>>>(x,w,packed,rows,logits,shared_act);
  return cudaGetLastError();
}
cudaError_t launch_parallel_pair(const half* x, const half* w, const uint8_t* packed,
                                 const int32_t* rows, half* logits, half* shared_act,
                                 cudaStream_t stream) {
  const char* opt = std::getenv("MV_GATE_FMA");
  auto kernel = !opt || opt[0] == '1' ? joint_pair_gate<true> : joint_pair_gate<false>;
  kernel<<<256,128,0,stream>>>(x, w, packed, rows, logits, shared_act);
  return cudaGetLastError();
}

cudaError_t gate_pp(const half* x,const half* w,half* out,int m,cudaStream_t stream){
  if(m<=8)small_gate<true><<<dim3(64,m),128,0,stream>>>(x,w,out);
  else if(!(m%32))tile_gate<<<dim3(m/32,8),32,0,stream>>>(x,w,out,m);
  else tail_gate<<<dim3((m+15)/16,16),32,0,stream>>>(x,w,out,m);
  return cudaGetLastError();
}
}
