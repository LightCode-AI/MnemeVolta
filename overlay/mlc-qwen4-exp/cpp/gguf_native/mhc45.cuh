// SPDX-License-Identifier: Apache-2.0
// SM70 only. Row-major half X[512,8192], W[260,8192], Y[512,260].
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdint>

namespace mhc45 {
constexpr int M = 512, N = 260, K = 8192;

// PTX mma.m8n8k4 row.col: four independent 8x8 tiles, one per quad pair.
// Each lane supplies k...k+3 of one row of X and one row of W.
__device__ __forceinline__ void mma(float (&v)[8], unsigned a, unsigned b,
                                    unsigned c, unsigned d) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, "
               "{%0,%1,%2,%3,%4,%5,%6,%7};"
               : "+f"(v[0]), "+f"(v[1]), "+f"(v[2]), "+f"(v[3]),
                 "+f"(v[4]), "+f"(v[5]), "+f"(v[6]), "+f"(v[7])
               : "r"(a), "r"(b), "r"(c), "r"(d));
}

// BM,BN: CTA extent. WM,WN: count of 16x16 outputs per warp.
// BK: one stage, always traversed in ascending K. No partial results.
template<int BM, int BN, int BK, int WM=1, int WN=1>
struct Tile {
  static constexpr int XW = BM/(16*WM), WW = BN/(16*WN);
  static constexpr int Threads = XW*WW*32;
  static constexpr int V = BK/8, Stage = (BM+BN)*V;
  static constexpr int Loads = Stage/Threads;
  static_assert(M%BM == 0 && 256%BN == 0 && K%(2*BK) == 0);
  static_assert(BM == XW*16*WM && BN == WW*16*WN && V%8 == 0);
  static_assert(Threads%V == 0 && Stage%Threads == 0 && Stage*32 <= 49152);
  const uint4* src[Loads];
  uint4 reg[Loads];
  float sum[WM][WN][8];
  int mi, nj, xrow, wrow;

  __device__ __forceinline__ void init(const uint4* x, const uint4* w, int m0, int n0) {
    const int tid = threadIdx.x, lane = tid%32, warp = tid/32;
    mi = (warp/WW)*(16*WM) + (lane & 8);
    nj = (warp%WW)*(16*WN) + (lane & 4)*2;
    // Swap the two four-row halves in odd quads on both operands. This
    // makes the low 3 row bits distinct in each 8-lane LDS.128 transaction.
    int r = (lane & 3) | (((lane & 16)/4) ^ (lane & 4));
    xrow = mi + r;
    wrow = BM + nj + r;
#pragma unroll
    for (int i=0; i<Loads; ++i) {
      const int row = (tid + i*Threads)/V;
      src[i] = (row<BM ? x + (m0+row)*(K/8) : w + (n0+row-BM)*(K/8)) + tid%V;
    }
#pragma unroll
    for (int i=0; i<WM; ++i)
#pragma unroll
      for (int j=0; j<WN; ++j)
#pragma unroll
        for (int t=0; t<8; ++t) sum[i][j][t] = 0.f;
  }

  __device__ __forceinline__ void fetch(int k8) {
#pragma unroll
    for (int i=0; i<Loads; ++i) reg[i] = src[i][k8];
  }

  __device__ __forceinline__ void put(uint4* buf) const {
#pragma unroll
    for (int i=0; i<Loads; ++i) {
      const int idx = threadIdx.x + i*Threads;
      buf[idx ^ ((idx/V) & 7)] = reg[i];
    }
  }

  __device__ __forceinline__ void compute(const uint4* buf) {
#pragma unroll
    for (int c=0; c<V; ++c) {
      const int col = c ^ (xrow & 7);
      uint4 a[WM], b[WN];
#pragma unroll
      for (int i=0; i<WM; ++i) a[i] = buf[(xrow+i*16)*V+col];
#pragma unroll
      for (int j=0; j<WN; ++j) b[j] = buf[(wrow+j*16)*V+col];
#pragma unroll
      for (int i=0; i<WM; ++i)
#pragma unroll
        for (int j=0; j<WN; ++j) {
          mma(sum[i][j], a[i].x,a[i].y,b[j].x,b[j].y);
          mma(sum[i][j], a[i].z,a[i].w,b[j].z,b[j].w);
        }
    }
  }

  __device__ __forceinline__ void finish(__half* out, int m0, int n0, int first) const {
    const int lane = threadIdx.x%32;
    // Undo the input row swap in the PTX FP32 accumulator mapping.
    const int m = m0 + mi + (lane & 1) + (((lane & 16)/4) ^ (lane & 4));
    const int n = n0 + nj + (lane & 2);
#pragma unroll
    for (int i=0; i<WM; ++i)
#pragma unroll
      for (int j=0; j<WN; ++j)
#pragma unroll
        for (int t=0; t<8; t+=2) {
          const int row = m + i*16 + (t & 2);
          const int col = n + j*16 + ((t ^ lane) & 4);
          if (col >= first)
            *reinterpret_cast<__half2*>(out + row*N+col) =
                __floats2half2_rn(sum[i][j][t],sum[i][j][t+1]);
        }
  }
};

// The final tile reads rows [260-BN,260), so there is no speculative
// out-of-bounds access, and stores only the four previously unowned columns.
// For BM=32, BN=64 the 64 main CTAs + 16 fringe CTAs fill exactly 80 SMs.
template<int BM, int BN, int BK, int WM, int WN, bool TailOnly>
__global__ __launch_bounds__(Tile<BM,BN,BK,WM,WN>::Threads)
void project(const uint4* __restrict__ x, const uint4* __restrict__ w, __half* __restrict__ y) {
  using T = Tile<BM,BN,BK,WM,WN>;
  __shared__ uint4 sm[2*T::Stage];
  const int first = TailOnly ? 256 : int(blockIdx.x)*BN;
  const int n0 = first==256 ? N-BN : first;
  const int m0 = int(blockIdx.y)*BM;
  T tile;
  tile.init(x,w,m0,n0);
  tile.fetch(0);
  tile.put(sm);
  __syncthreads();
#pragma unroll 1
  for (int k=0; k<K-BK; k+=BK) {
    const int cur = (k/BK & 1)*T::Stage;
    tile.fetch((k+BK)/8);
    tile.compute(sm+cur);
    tile.put(sm+T::Stage-cur);
    __syncthreads();
  }
  tile.compute(sm+T::Stage);
  tile.finish(y,m0,n0,first);
}

template<int BM, int BN, int BK, int WM=1, int WN=1, bool TailOnly=false>
inline cudaError_t launch(const __half* x, const __half* w, __half* y, cudaStream_t stream) {
  const dim3 grid(TailOnly ? 1 : 256/BN+1,M/BM);
  constexpr int nt = Tile<BM,BN,BK,WM,WN>::Threads;
  project<BM,BN,BK,WM,WN,TailOnly><<<grid,nt,0,stream>>>(
      reinterpret_cast<const uint4*>(x),reinterpret_cast<const uint4*>(w),y);
  return cudaGetLastError();
}

inline bool eligible(const __half* x, const __half* w, const __half* y, int m, int n, int k) {
  return m==M && n==N && k==K && x && w && y &&
         !(reinterpret_cast<std::uintptr_t>(x)&15) &&
         !(reinterpret_cast<std::uintptr_t>(w)&15) && !(reinterpret_cast<std::uintptr_t>(y)&3);
}

// Candidate identifiers are shared by the standalone benchmark and the opt-in patch.
template<int Plan>
inline cudaError_t run(const __half* x, const __half* w, __half* y, cudaStream_t s) {
  static_assert(Plan>=1 && Plan<=8);
  if constexpr (Plan==1) return launch<32,64,64>(x,w,y,s);
  if constexpr (Plan==2) return launch<64,32,64>(x,w,y,s);
  if constexpr (Plan==3) return launch<32,32,128>(x,w,y,s);
  if constexpr (Plan==4) return launch<32,32,64>(x,w,y,s);
  if constexpr (Plan==5) return launch<32,64,128>(x,w,y,s);
  if constexpr (Plan==6) return launch<64,32,128>(x,w,y,s);
  if constexpr (Plan==7) return launch<32,64,64,1,2>(x,w,y,s);
  if constexpr (Plan==8) return launch<64,32,64,2,1>(x,w,y,s);
}
}  // namespace mhc45
