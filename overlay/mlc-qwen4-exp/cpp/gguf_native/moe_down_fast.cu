// SPDX-License-Identifier: Apache-2.0
// GGML block formulas and IQ4 codebook adapted from gguf_kernels.cu, based on
// https://github.com/ggml-org/llama.cpp/tree/master/ggml/src.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "moe_down_fast.h"

#include <cuda_runtime.h>

#include <cstdlib>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kExperts = 256, kRoutes = 8, kN = 2048, kK = 256;
// V100 rotating-expert sweep: two adjacent FP32 lane chains per thread,
// eight complete rows per CTA; FP16 activations read directly from x.
constexpr int kDownWidth = 16, kDownThreads = 128;
constexpr bool kShareX = false;

__device__ __forceinline__ unsigned le16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float fp16(const uint8_t* p) {
  return __half2float(__ushort_as_half(le16(p)));
}

__device__ __forceinline__ int s8(uint8_t q) { return static_cast<int8_t>(q); }

// Byte-addressed path for odd rows, other GGML formats and bad descriptors.
// Each c is a storage column; the host delegates column gathers to moe_gemv.
__device__ __forceinline__ float decode_other(const uint8_t* p, int type, int c) {
  const int g = c >> 5, lane = c & 31;
  switch (type) {
    case kF16: return fp16(p + c * 2);
    case kBF16: return __uint_as_float(le16(p + c * 2) << 16);
    case kF32: return __uint_as_float(le16(p + c * 4) | (le16(p + c * 4 + 2) << 16));
    case kQ8_0: return fp16(p + g * 34) * s8(p[g * 34 + 2 + lane]);
    case kIQ4_XS: {
      const int lo = (p[4 + g / 2] >> (g % 2 * 4)) & 15;
      const int hi = (le16(p + 2) >> (g * 2)) & 3;
      const int q = (p[8 + g * 16 + lane % 16] >> (lane / 16 * 4)) & 15;
      const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
      const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
      return (fp16(p) * ((lo | (hi << 4)) - 32)) * s8(__byte_perm(a, b, q & 7));
    }
    case kQ4_K:
    case kQ5_K: {
      const bool q5 = type == kQ5_K;
      const uint8_t* s = p + 4;
      const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(q5 ? 48 : 16) + g / 2 * 32 + lane];
      const int hi = q5 ? p[16 + lane] : 0;
      const int q = ((lo >> (g % 2 * 4)) & 15) | (((hi >> g) & 1) << 4);
      return (fp16(p) * sc) * q - fp16(p + 2) * mn;
    }
    case kQ6_K: {
      const int lo = p[g / 4 * 64 + g % 2 * 32 + lane];
      const int hi = p[128 + g / 4 * 32 + lane];
      const int q = (((lo >> ((g & 2) * 2)) & 15) | (((hi >> (g % 4 * 2)) & 3) << 4)) - 32;
      return fp16(p + 208) * s8(p[192 + g * 2 + lane / 16]) * q;
    }
    default: return __int_as_float(0x7fc00000);
  }
}

template <int Values>
__device__ __forceinline__ unsigned quants(const uint8_t* p) {
  if constexpr (Values == 2) return *reinterpret_cast<const uint16_t*>(p);
  return *p;
}

// One superblock per output. Compute the eight (Q5) or sixteen (Q6) scale
// entries across lanes, not one serial scale decoder per lane. The 16-thread
// variant packs two adjacent quant bytes and keeps BOTH FP32 chains separate.
template <bool Q5, int Width, class T>
__device__ __forceinline__ void dot_k(const uint8_t* p, const T* x, int lane, unsigned mask,
                                      float (&acc)[32 / Width]) {
  constexpr int V = 32 / Width;
  const int c = V * lane;
  const float d = __half2float(*reinterpret_cast<const __half*>(p + (Q5 ? 0 : 208)));
  float sc, mn = 0.f;
  if constexpr (Q5) {
    const int a = p[4 + (lane & 3)], b = p[8 + (lane & 3)], h = p[12 + (lane & 3)];
    const float dm = __half2float(*reinterpret_cast<const __half*>(p + 2));
    sc = d * ((lane & 4) ? ((a >> 6) << 4) | (h & 15) : a & 63);
    mn = dm * ((lane & 4) ? ((b >> 6) << 4) | (h >> 4) : b & 63);
  } else {
    sc = d * s8(p[192 + (lane & 15)]);
  }
  const unsigned hi0 = quants<V>(p + (Q5 ? 16 : 128) + c);
  const unsigned hi1 = Q5 ? hi0 : quants<V>(p + 160 + c);
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int pair = Q5 ? g / 2 : g / 4 * 2 + g % 2;
    const int shift = Q5 ? (g % 2) * 4 : (g & 2) * 2;
    const unsigned lo = quants<V>(p + (Q5 ? 48 : 0) + pair * 32 + c);
    const unsigned hi = g < 4 ? hi0 : hi1;
    const unsigned bits = ((lo >> shift) & 0x0f0fu) |
        (((hi >> (Q5 ? g : g % 4 * 2)) & (Q5 ? 0x0101u : 0x0303u)) << 4);
    const float scale = __shfl_sync(mask, sc, Q5 ? g : 2 * g + c / 16, Width);
    const float minimum = Q5 ? __shfl_sync(mask, mn, g, Width) : 0.f;
    float a[V];
    if constexpr (V == 2 && sizeof(T) == 2) {
      const float2 v = __half22float2(*reinterpret_cast<const __half2*>(x + g * 32 + c));
      a[0] = v.x;
      a[1] = v.y;
    } else if constexpr (sizeof(T) == 2) {
      a[0] = __half2float(x[g * 32 + c]);
    } else {
#pragma unroll
      for (int j = 0; j < V; ++j) a[j] = x[g * 32 + c + j];
    }
#pragma unroll
    for (int j = 0; j < V; ++j) {
      const int q = static_cast<int>((bits >> (j * 8)) & 255) - (Q5 ? 0 : 32);
      const float w = Q5 ? scale * q - minimum : scale * q;
      acc[j] = __fmaf_rn(w, a[j], acc[j]);
    }
  }
}

template <int Width, bool ShareX = false>
__global__ void down(const __half* __restrict__ x, const int32_t* __restrict__ ids,
                     const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                     __half* __restrict__ out) {
  static_assert(Width == 32 || Width == 16);
  constexpr int V = 32 / Width;
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) / Width;
  const int route = blockIdx.y, expert = ids[route];
  const int lane = threadIdx.x % Width;
  const unsigned mask = Width == 32 ? 0xffffffffu : 0xffffu << (threadIdx.x & 16);
  x += route * kK;
  int2 desc = make_int2(-1, -1);
  if (static_cast<unsigned>(expert) < kExperts) desc = rows[expert * kN + r];
  // Optional CTA-wide FP16 -> FP32 conversion. Independent of the dependent
  // id -> descriptor -> packed weight fetch; a 128-thread block loads 2 halves
  // per thread, not eight loads per output row.
  __shared__ float a[ShareX ? kK : 1];
  if constexpr (ShareX) {
    for (int i = threadIdx.x; i < kK; i += blockDim.x) a[i] = __half2float(x[i]);
    __syncthreads();
  }
  const uint8_t* p = packed + max(0, desc.x);
  const int type = desc.x < 0 ? -1 : desc.y;
  const bool even = !(reinterpret_cast<uintptr_t>(p) & 1);
  float acc[V] = {};
  if (even && type == kQ5_K) {
    if constexpr (ShareX) dot_k<true, Width>(p, a, lane, mask, acc);
    else dot_k<true, Width>(p, x, lane, mask, acc);
  } else if (even && type == kQ6_K) {
    if constexpr (ShareX) dot_k<false, Width>(p, a, lane, mask, acc);
    else dot_k<false, Width>(p, x, lane, mask, acc);
  } else {
#pragma unroll 1
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const int c = g * 32 + V * lane + j;
        acc[j] = __fmaf_rn(decode_other(p, type, c), __half2float(x[c]), acc[j]);
      }
    }
  }
  // Physical stride d combines original lanes separated by V*d. For V=2
  // the last +1 edge is local, after the +16, +8, +4, +2 shuffle edges.
#pragma unroll
  for (int d = Width / 2; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < V; ++j) acc[j] += __shfl_down_sync(mask, acc[j], d, Width);
  }
  if constexpr (V == 2) acc[0] += acc[1];
  if (!lane) out[route * kN + r] = __float2half_rn(acc[0]);
}

template <int Width, bool ShareX = false>
cudaError_t launch(const __half* x, const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                   const int32_t* columns, int routes, int x_rows, int e, int n, int k,
                   __half* out, cudaStream_t stream, int threads) {
  if (columns || routes != kRoutes || x_rows != kRoutes || e != kExperts || n != kN || k != kK ||
      (reinterpret_cast<uintptr_t>(rows) & 7) || (Width == 16 && (reinterpret_cast<uintptr_t>(x) & 3))) {
    return moe_gemv(x, ids, packed, rows, columns, routes, x_rows, e, n, k, out, stream);
  }
  if (!x || !ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  const dim3 grid(kN * Width / threads, kRoutes);
  down<Width, ShareX><<<grid, threads, 0, stream>>>(x, ids, packed,
                                                   reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

// SPDX-License-Identifier: Apache-2.0
// Each octet owns one 256-column row; a thread emulates original lanes
// 2*l, 2*l+1, 2*l+16, 2*l+17. Both 210-byte Q6 and 176-byte Q5 rows
// are safe on 2-byte alignment. No cross-row loads or partially valid warps.
__device__ __forceinline__ unsigned stripe_bytes(const uint8_t* p) {
  return quants<2>(p) | (quants<2>(p + 16) << 16);
}

template <bool Q5>
__device__ __forceinline__ void stripe_dot(const uint8_t* p, const __half* x, int lane,
                                           unsigned mask, float (&acc)[4]) {
  const int c = 2 * lane;
  const float d = __half2float(*reinterpret_cast<const __half*>(p + (Q5 ? 0 : 208)));
  float s, z;
  if constexpr (Q5) {
    const int a = p[4 + (lane & 3)], b = p[8 + (lane & 3)], h = p[12 + (lane & 3)];
    const float dm = __half2float(*reinterpret_cast<const __half*>(p + 2));
    s = d * (lane < 4 ? a & 63 : ((a >> 6) << 4) | (h & 15));
    z = dm * (lane < 4 ? b & 63 : ((b >> 6) << 4) | (h >> 4));
  } else {
    const unsigned sc = quants<2>(p + 192 + c);
    s = d * int8_t(sc);
    z = d * int8_t(sc >> 8);
  }
  const unsigned h0 = stripe_bytes(p + (Q5 ? 16 : 128) + c);
  const unsigned h1 = Q5 ? h0 : stripe_bytes(p + 160 + c);
  #pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int pair = Q5 ? g / 2 : g / 4 * 2 + g % 2;
    const int shift = Q5 ? (g & 1) * 4 : (g & 2) * 2;
    const unsigned lo = stripe_bytes(p + (Q5 ? 48 : 0) + 32 * pair + c);
    const unsigned hi = g < 4 ? h0 : h1;
    const unsigned bits = ((lo >> shift) & 0x0f0f0f0fu) |
        (((hi >> (Q5 ? g : (g & 3) * 2)) & (Q5 ? 0x01010101u : 0x03030303u)) << 4);
    const float sc = __shfl_sync(mask, s, g, 8), other = __shfl_sync(mask, z, g, 8);
    const auto* v = reinterpret_cast<const __half2*>(x + 32 * g + c);
    const float2 ab = __half22float2(v[0]), cd = __half22float2(v[8]);
    const float a[4] = {ab.x, ab.y, cd.x, cd.y};
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      // The mantissa trick changes only byte -> float, not dequantization.
      const unsigned raw = __byte_perm(bits, 0x4b000000u, 0x7650 + j);
      const float q = __fsub_rn(__uint_as_float(raw), Q5 ? 8388608.f : 8388640.f);
      const float w = Q5 ? sc * q - other : (j < 2 ? sc : other) * q;
      acc[j] = __fmaf_rn(w, a[j], acc[j]);
    }
  }
}

__global__ void StripeDown(const __half* __restrict__ x, const int32_t* __restrict__ ids,
                           const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                           __half* __restrict__ out) {
  const int lane = threadIdx.x & 7, r = (blockIdx.x * blockDim.x + threadIdx.x) / 8;
  const unsigned mask = 0xffu << (threadIdx.x & 24);
  const int route = blockIdx.y, expert = ids[route];
  x += route * kK;
  int2 desc = make_int2(-1, -1);
  if (static_cast<unsigned>(expert) < kExperts) desc = rows[expert * kN + r];
  const auto* p = packed + max(0, desc.x);
  const int type = desc.x < 0 ? -1 : desc.y;
  const bool even = !(reinterpret_cast<uintptr_t>(p) & 1);
  float acc[4] = {};
  if (even && type == kQ5_K) {
    stripe_dot<true>(p, x, lane, mask, acc);
  } else if (even && type == kQ6_K) {
    stripe_dot<false>(p, x, lane, mask, acc);
  } else {
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32 * g + lane * 2 + (j & 1) + 16 * (j / 2);
        acc[j] = __fmaf_rn(decode_other(p, type, c), __half2float(x[c]), acc[j]);
      }
    }
  }
  // Distance 16 in registers; 8,4,2 via shuffle; 1 in registers.
  float a = acc[0] + acc[2], b = acc[1] + acc[3];
  #pragma unroll
  for (int d = 4; d; d >>= 1) {
    a += __shfl_down_sync(mask, a, d, 8);
    b += __shfl_down_sync(mask, b, d, 8);
  }
  if (!lane) out[route * kN + r] = __float2half_rn(a + b);
}

// Each octet reads its own activations, or all 16 octets in the CTA share
// one FP32 conversion of all 256 inputs via shared memory. In both cases
// Q5 reads a 16-byte header and five words/lane; Q6 has only 2-byte row
// alignment, so keep the two 16-bit loads per stripe for that format.
template <bool Q5, bool Stage>
__device__ __forceinline__ void tg_down_dot(const uint8_t* p, const __half* x,
                                            const float2* tile, int lane, unsigned mask,
                                            float (&acc)[4]) {
  const int c = lane * (Q5 ? 4 : 2);
  float s, z;
  if constexpr (Q5) {
    const uint4 h = *reinterpret_cast<const uint4*>(p);
    const int sh = (lane & 3)*8;
    const unsigned a = h.y >> sh, b = h.z >> sh, t = h.w >> sh;
    s = __half2float(__ushort_as_half(uint16_t(h.x))) *
        (lane < 4 ? a & 63 : ((a >> 2) & 48) | (t & 15));
    z = __half2float(__ushort_as_half(uint16_t(h.x >> 16))) *
        (lane < 4 ? b & 63 : ((b >> 2) & 48) | ((t >> 4) & 15));
  } else {
    const unsigned sc = quants<2>(p + 192 + c);
    const float d = __half2float(*reinterpret_cast<const __half*>(p + 208));
    s = d * int8_t(sc);
    z = d * int8_t(sc >> 8);
  }
  const unsigned h0 = Q5 ? *reinterpret_cast<const unsigned*>(p + 16 + c)
                         : stripe_bytes(p + 128 + c);
  const unsigned h1 = Q5 ? h0 : stripe_bytes(p + 160 + c);
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int pair = Q5 ? g/2 : g/4*2 + g%2;
    const unsigned lo = Q5 ? *reinterpret_cast<const unsigned*>(p + 48 + pair*32 + c)
                           : stripe_bytes(p + pair*32 + c);
    const unsigned hi = g < 4 ? h0 : h1;
    const unsigned bits = ((lo >> (Q5 ? 4*(g&1) : 2*(g&2))) & 0x0f0f0f0fu) |
        (((hi >> (Q5 ? g : 2*(g&3))) & (Q5 ? 0x01010101u : 0x03030303u)) << 4);
    const int i = 16*g + c/2, j = i + (Q5 ? 1 : 8);
    const auto* vx = reinterpret_cast<const __half2*>(x);
    const float2 ab = Stage ? tile[i] : __half22float2(vx[i]);
    const float2 cd = Stage ? tile[j] : __half22float2(vx[j]);
    const float a[4] = {ab.x, ab.y, cd.x, cd.y};
    const float sc = __shfl_sync(mask,s,g,8), other = __shfl_sync(mask,z,g,8);
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const unsigned raw = __byte_perm(bits, 0x4b000000u, 0x7650+t);
      const float q = __fsub_rn(__uint_as_float(raw), Q5 ? 8388608.f : 8388640.f);
      const float w = Q5 ? sc*q-other : (t < 2 ? sc : other)*q;
      acc[t] = __fmaf_rn(w, a[t], acc[t]);
    }
  }
}

template <bool Stage, bool Wide, bool Joint = false, bool Pair = false>
__global__ void tg_down(const __half* __restrict__ x, const int32_t* __restrict__ ids,
                        const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                        __half* __restrict__ out, const __half* sx=nullptr,
                        const uint8_t* sw=nullptr, const int2* sr=nullptr, __half* sy=nullptr) {
  static_assert(!Pair || (Joint && Wide && !Stage));
  const int lane = threadIdx.x & 7, route = blockIdx.y;
  const int r = (blockIdx.x * 128 + threadIdx.x) / 8;
  const unsigned mask = 0xffu << (threadIdx.x & 24);
  // The last grid row emits the shared Q8 projection. In the paired graph
  // both tokens consume the same weights, with independent ordered chains.
  if constexpr (Joint) {
    constexpr int batch = Pair ? 2 : 1;
    const int row0 = blockIdx.z * batch;
    x += row0 * kRoutes * kK;
    ids += row0 * kRoutes;
    out += row0 * kRoutes * kN;
    sx += row0 * kK;
    sy += row0 * kN;
    if (route == batch * kRoutes) {
      const int2 desc = sr[r];
      if (desc.x < 0 || desc.y != kQ8_0) {
        if (!lane) {
          for (int b = 0; b < batch; ++b) sy[b * kN + r] = __ushort_as_half(0x7e00);
        }
        return;
      }
      const uint8_t* row = sw + desc.x;
      float a[batch][4] = {};
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const uint8_t* p = row + 34 * g;
        const float scale = fp16(p);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const int c = lane * 4 + j;
          const float w = scale * int8_t(p[2 + c]);
#pragma unroll
          for (int b = 0; b < batch; ++b)
            a[b][j] = __fmaf_rn(w, __half2float(sx[b * kK + 32 * g + c]), a[b][j]);
        }
      }
      // Match shared_down's reduction: strides 16, 8, 4 across lanes, 2, 1 locally.
#pragma unroll
      for (int b = 0; b < batch; ++b) {
#pragma unroll
        for (int off = 4; off; off >>= 1) {
#pragma unroll
          for (int j = 0; j < 4; ++j)
            a[b][j] = __fadd_rn(a[b][j], __shfl_down_sync(mask, a[b][j], off, 8));
        }
        if (!lane) sy[b * kN + r] = __float2half_rn(__fadd_rn(
            __fadd_rn(a[b][0], a[b][2]), __fadd_rn(a[b][1], a[b][3])));
      }
      return;
    }
  }
  const int expert = ids[route];
  int2 desc = make_int2(-1,-1);
  if (unsigned(expert) < kExperts) desc = rows[expert*kN + r];
  x += route*kK;
  __shared__ float2 tile[Stage ? 128 : 1];
  if constexpr (Stage) {
    tile[threadIdx.x] = __half22float2(reinterpret_cast<const __half2*>(x)[threadIdx.x]);
    __syncthreads();
  }
  const uint8_t* p = packed + max(0, desc.x);
  const int type = desc.x < 0 ? -1 : desc.y;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  float acc[4] = {};
  if (Wide && type == kQ5_K && !(addr & 15)) {
    tg_down_dot<true,Stage>(p,x,tile,lane,mask,acc);
    // Four adjacent chains: distances 16,8,4 via shuffles, 2,1 locally.
#pragma unroll
    for (int d = 4; d; d >>= 1) {
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j] += __shfl_down_sync(mask,acc[j],d,8);
    }
    if (!lane) out[route*kN+r] = __float2half_rn((acc[0]+acc[2]) + (acc[1]+acc[3]));
    return;
  }
  if (type == kQ6_K && !(addr & 1)) tg_down_dot<false,Stage>(p,x,tile,lane,mask,acc);
  else if (type == kQ5_K && !(addr & 1)) stripe_dot<true>(p,x,lane,mask,acc);
  else {
#pragma unroll 1
    for (int g = 0; g < 8; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32*g + 2*lane + (j&1) + 16*(j/2);
        acc[j] = __fmaf_rn(decode_other(p,type,c), __half2float(x[c]), acc[j]);
      }
    }
  }
  float a = acc[0]+acc[2], b = acc[1]+acc[3];
#pragma unroll
  for (int d = 4; d; d >>= 1) {
    a += __shfl_down_sync(mask,a,d,8);
    b += __shfl_down_sync(mask,b,d,8);
  }
  if (!lane) out[route*kN+r] = __float2half_rn(a+b);
}

cudaError_t tg_down_launch(int mode, const __half* x, const int* ids, const uint8_t* packed,
                           const int* rows, __half* out, cudaStream_t stream) {
  const auto* r = reinterpret_cast<const int2*>(rows);
  const dim3 grid(kN/16,kRoutes);
  if (mode == 4) tg_down<true,true><<<grid,128,0,stream>>>(x,ids,packed,r,out);
  else if (mode == 8) tg_down<false,true><<<grid,128,0,stream>>>(x,ids,packed,r,out);
  else tg_down<true,false><<<grid,128,0,stream>>>(x,ids,packed,r,out);
  return cudaGetLastError();
}

}  // namespace

cudaError_t launch_parallel_down(const __half* x,const int* ids,const uint8_t* packed,const int* rows,
                                   const __half* sx,const uint8_t* sw,const int* sr,__half* out,__half* sy,
                                   cudaStream_t stream) {
  tg_down<false,true,true><<<dim3(kN/16,9),128,0,stream>>>(x,ids,packed,reinterpret_cast<const int2*>(rows),
      out,sx,sw,reinterpret_cast<const int2*>(sr),sy);
  return cudaGetLastError();
}

cudaError_t down56(const __half* x, const int* ids, const uint8_t* packed, const int* rows,
                    const __half* sx, const uint8_t* sw, const int* sr, __half* out, __half* sy,
                    cudaStream_t stream, int b) {
  if (b < 3 || b > 128) return cudaErrorInvalidValue;
  tg_down<false,true,true><<<dim3(kN/16,9,b),128,0,stream>>>(x,ids,packed,
      reinterpret_cast<const int2*>(rows),out,sx,sw,reinterpret_cast<const int2*>(sr),sy);
  return cudaGetLastError();
}

cudaError_t launch_parallel_down_pair(const __half* x, const int* ids, const uint8_t* packed, const int* rows,
                                      const __half* sx, const uint8_t* sw, const int* sr, __half* out, __half* sy,
                                      cudaStream_t stream) {
  const dim3 grid(kN / 16, 2 * kRoutes + 1);
  tg_down<false, true, true, true><<<grid, 128, 0, stream>>>(
      x, ids, packed, reinterpret_cast<const int2*>(rows), out, sx, sw, reinterpret_cast<const int2*>(sr), sy);
  return cudaGetLastError();
}

cudaError_t down_two(const __half* x, const int32_t* ids, const uint8_t* packed,
                     const int32_t* rows, __half* out, cudaStream_t stream) {
  StripeDown<<<dim3(kN*8/128,2*kRoutes),128,0,stream>>>(x,ids,packed,reinterpret_cast<const int2*>(rows),out);
  return cudaGetLastError();
}

cudaError_t moe_down_fast(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                          const int32_t* rows, const int32_t* columns, int routes, int x_rows,
                          int e, int n, int k, __half* out, cudaStream_t stream) {
  static const int mode = [] {
    const char* p = std::getenv("MV_BOOST_TG");
    if (!p || !*p) return 0;
    int v = 0;
    for (; *p; ++p) if (*p < '0' || *p > '9' || (v = 10*v + *p - '0') > 15) return 0;
    return v & 12;
  }();
  if (mode && !columns && routes == kRoutes && x_rows == kRoutes && e == kExperts &&
      n == kN && k == kK && x && expert_ids && packed && rows && out &&
      !(reinterpret_cast<uintptr_t>(rows) & 7) && !(reinterpret_cast<uintptr_t>(x) & 3))
    return tg_down_launch(mode, x, expert_ids, packed, rows, out, stream);
  // Bit 4 selects the validated eight-lane expert down projection.
  static const int tg = [] {
    const char* p = std::getenv("MLC_NEXT_TG");
    if (!p || !*p) return 0;
    int v = 0;
    for (; *p; ++p) {
      if (*p < '0' || *p > '9') return 0;
      v = 10 * v + (*p - '0');
      if (v > 62) return 0;
    }
    return v == 4 ? 4 : 0;
  }();
  if ((tg & 4) && !columns && routes == kRoutes && x_rows == kRoutes && e == kExperts &&
      n == kN && k == kK && !(reinterpret_cast<uintptr_t>(rows) & 7) &&
      !(reinterpret_cast<uintptr_t>(x) & 3)) {
    if (!x || !expert_ids || !packed || !rows || !out) return cudaErrorInvalidValue;
    const dim3 grid(kN * 8 / 128, kRoutes);
    StripeDown<<<grid, 128, 0, stream>>>(x, expert_ids, packed, reinterpret_cast<const int2*>(rows), out);
    return cudaGetLastError();
  }
  return launch<kDownWidth, kShareX>(x, expert_ids, packed, rows, columns, routes, x_rows, e, n, k,
                                    out, stream, kDownThreads);
}

}  // namespace mlc::llm::gguf_native
