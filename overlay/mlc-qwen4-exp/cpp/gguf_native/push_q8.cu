// SPDX-License-Identifier: Apache-2.0
// Exact 32-chain dot product with the plane layout and reduction of q8fast.
#include "push_q8.h"
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace mlc::llm::gguf_native {
namespace {
constexpr int K = 2048;

// Bits 0x4700uu00 encode 32768 + uu. With uu = q ^ 128, subtract
// 32896 = 128 * 257 INSIDE the scale FMA. Unlike 8388736 * d, 32896 * d
// is EXACT for every finite half d (11+9 <= 24 significant bits).
// The final q*d is exact as well. One bias multiply serves W codes.
template<int W, bool Magic>
__device__ __forceinline__ void decode(const uint8_t* q, float d, float (&w)[W]) {
  unsigned u;
  if constexpr (W == 1) u = *q;
  if constexpr (W == 2) u = *reinterpret_cast<const uint16_t*>(q);
  if constexpr (W == 4) u = *reinterpret_cast<const unsigned*>(q);
  if constexpr (Magic) u ^= 0x80808080u;
#pragma unroll
  for (int i = 0; i < W; ++i) {
    if constexpr (Magic) {
      float z = __uint_as_float(__byte_perm(u, 0x47000000u, 0x7604u + i * 16));
      w[i] = __fmaf_rn(z, d, __fmul_rn(-32896.f, d));
    } else {
      w[i] = d * static_cast<int8_t>(u >> (8*i));
    }
  }
}

// R independent output channels per subgroup share x conversions in
// registers. Alternatively stage a CTA-wide FP32 copy of x once (Stage).
template<int B, int W, int R, int D, bool Magic, bool Stage, int NT>
__global__ void project_push(const __half* __restrict__ x, const uint8_t* __restrict__ q,
                             const uint2* __restrict__ ds, __half* __restrict__ y, int n) {
  x += blockIdx.y * B * K;
  y += blockIdx.y * B * n;
  constexpr int L = 32 / W;
  static_assert((NT / L * R) <= 32 && D % 4 == 0 && 64 % D == 0);
  [[maybe_unused]] __shared__ float2 sx[Stage ? B*K/2 : 1];
  if constexpr (Stage) {
#pragma unroll
    for (int i = threadIdx.x; i < B*K/2; i += NT)
      sx[i] = __half22float2(reinterpret_cast<const __half2*>(x)[i]);
    __syncthreads();
  }
  const int lane = threadIdx.x % L;
  const int row = (blockIdx.x * NT + threadIdx.x) / L * R;
  float acc[R][B][W] = {};
#pragma unroll 1
  for (int base = 0; base < 64; base += D) {
#pragma unroll
    for (int t = 0; t < D; t += 4) {
      uint2 scale[R];
#pragma unroll
      for (int r = 0; r < R; ++r) scale[r] = ds[(row+r)*16 + (base+t)/4];
#pragma unroll
      for (int b = 0; b < 4; ++b) {
        int k = (base+t+b)*32 + lane*W;
        float a[B][W];
#pragma unroll
        for (int i = 0; i < B; ++i) {
          const int ix = i*K+k;
          if constexpr (W == 1) {
            a[i][0] = __half2float(x[ix]);
          } else {
#pragma unroll
            for (int c = 0; c < W; c += 2) {
              float2 f;
              if constexpr (Stage) f = sx[(ix+c)/2];
              else f = __half22float2(*reinterpret_cast<const __half2*>(x+ix+c));
              a[i][c] = f.x;
              a[i][c+1] = f.y;
            }
          }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          unsigned v = b < 2 ? scale[r].x : scale[r].y;
          float d = __half2float(__ushort_as_half(v >> (16*(b&1))));
          float w[W];
          decode<W,Magic>(q+(row+r)*K+k, d, w);
#pragma unroll
          for (int i = 0; i < B; ++i) {
#pragma unroll
            for (int c = 0; c < W; ++c)
              acc[r][i][c] = __fmaf_rn(w[c], a[i][c], acc[r][i][c]);
          }
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int i = 0; i < B; ++i) {
      auto& s = acc[r][i];
#pragma unroll
      for (int delta = L/2; delta; delta /= 2) {
#pragma unroll
        for (int c = 0; c < W; ++c)
          s[c] = __fadd_rn(s[c], __shfl_down_sync(0xffffffffu, s[c], delta, L));
      }
      if (!lane) {
#pragma unroll
        for (int delta = W/2; delta; delta /= 2) {
#pragma unroll
          for (int c = 0; c < delta; ++c) s[c] = __fadd_rn(s[c], s[c+delta]);
        }
        y[i*n+row+r] = __float2half_rn(s[0]);
      }
    }
  }
}

#include "scale48.cuh"

template<int B>
cudaError_t launch(const __half* x, const uint8_t* q, int n, __half* y, cudaStream_t st, int m) {
  if (m>=21) return launch48<B>(x,q,n,y,st,m);
  auto ds = reinterpret_cast<const uint2*>(q+n*K);
#define RUN(W,R,D,M,S,T) project_push<B,W,R,D,M,S,T><<<n*32/(W*R*T),T,0,st>>>(x,q,ds,y,n)
  // W = adjacent codes, R = register-tiled rows, D = unroll,
  // M = permute+scale FMA, S = shared activation expansion, T = threads.
  switch (m) {
    case  1: RUN(1,2,8,false,false,128); break;
    case  2: RUN(2,2,4,false,false,128); break;
    case  3: RUN(2,2,4,true, false,128); break;
    case  4: RUN(2,1,8,true, false,128); break;
    case  5: RUN(4,1,4,false,false,128); break;
    case  6: RUN(4,1,4,true, false,128); break;
    case  7: RUN(2,1,8,false,true, 256); break;
    case  8: RUN(2,1,8,true, true, 256); break;
    case  9: RUN(4,1,4,true, true, 256); break;
    case 10: RUN(2,2,4,true, false, 64); break;
    case 11: RUN(2,1,4,true, false, 64); break;
    case 12: RUN(2,2,8,false,false,128); break;
    case 13: RUN(2,1,8,false,true, 128); break;
    case 14: RUN(2,1,8,true, true, 128); break;
    case 15: RUN(2,1,16,false,true,256); break;
    case 16: RUN(2,1,16,true,true,256); break;
    case 17: RUN(4,1,8,true, true, 256); break;
    case 18: RUN(4,1,8,false,true, 256); break;
    case 19: RUN(2,1,4,true, true, 256); break;
    case 20: RUN(2,1,4,false,true, 256); break;
    default: return cudaErrorInvalidValue;
  }
#undef RUN
  return cudaGetLastError();
}
}  // namespace

// SPDX-License-Identifier: Apache-2.0
// Rare, non-512 prefill tails still use the unmodified raw-block kernels.
// The temporary buffer is private to this worker and ordered on its stream.
namespace {
__global__ void UnpackBlocks8(const unsigned short* __restrict__ src,
                               unsigned short* __restrict__ dst, int blocks) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if (i>=blocks*16) return;
  const int g=i/16;
  dst[g*17+1+(i&15)]=src[i];
  if(!(i&15)) dst[g*17]=src[16*blocks+g];
}
}
cudaError_t unpack_blocks8(const uint8_t* src,uint8_t* dst,int n,cudaStream_t stream) {
  if(!src||!dst||src==dst||(n!=2048 && n!=6176)||((uintptr_t(src)|uintptr_t(dst))&1))
    return cudaErrorInvalidValue;
  UnpackBlocks8<<<n*4,256,0,stream>>>(reinterpret_cast<const unsigned short*>(src),
                                     reinterpret_cast<unsigned short*>(dst),n*64);
  return cudaGetLastError();
}

cudaError_t push_q8(const __half* x, const uint8_t* planes, int n, int batch,
                    __half* out, cudaStream_t stream, int mode) {
  if (batch > 2 && batch <= 128 && x && planes && out &&
      (n == 2048 || n == 6176 || n == 124160) && !((uintptr_t(x) | uintptr_t(planes)) & 7)) {
    // One weight load feeds eight ordered FP32 chains. Smaller full tiles
    // and a scalar residue handle widths not divisible by eight, with no padding.
    auto ds = reinterpret_cast<const uint2*>(planes+n*K);
    static const bool planes8=[] {
      const auto* s=std::getenv("MLC_DECODE8_DENSE");
      return !s || std::strcmp(s,"0");
    }();
    if(batch==8 && planes8) {
      if(n==2048) {
        project_push<4,2,2,8,true,true,256><<<dim3(n/32,2),256,0,stream>>>(x,planes,ds,out,n);
      } else {
        project_push<8,2,4,4,true,false,64><<<n/16,64,0,stream>>>(x,planes,ds,out,n);
      }
      return cudaGetLastError();
    }
    if (batch >= 8) {
      project_push<8,2,1,4,true,false,128><<<dim3(n/8,batch/8),128,0,stream>>>(x,planes,ds,out,n);
      auto status = cudaGetLastError();
      if (status != cudaSuccess) return status;
      const int done = batch / 8 * 8;
      x += done * K; out += done * n; batch -= done;
    }
    if (batch >= 2) {
      project_push<2,2,1,4,true,false,128><<<dim3(n/8,batch/2),128,0,stream>>>(x,planes,ds,out,n);
      auto status = cudaGetLastError();
      if (status != cudaSuccess) return status;
      const int done = batch / 2 * 2;
      x += done * K; out += done * n; batch -= done;
    }
    return batch ? launch<1>(x,planes,n,out,stream,4) : cudaSuccess;
  }
  if (!x || !planes || !out || (batch != 1 && batch != 2) ||
      (n != 2048 && n != 4608 && n != 6176 && n != 124160) ||
      ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(planes)) & 7))
    return cudaErrorInvalidValue;
  if (!mode) mode = n == 2048 ? 1 : (batch == 2 ? 3 : 4);
  return batch == 2 ? launch<2>(x,planes,n,out,stream,mode)
                    : launch<1>(x,planes,n,out,stream,mode);
}
}  // namespace mlc::llm::gguf_native
