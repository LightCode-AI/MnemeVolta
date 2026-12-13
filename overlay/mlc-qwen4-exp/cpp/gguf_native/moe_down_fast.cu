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

}  // namespace

cudaError_t moe_down_fast(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                          const int32_t* rows, const int32_t* columns, int routes, int x_rows,
                          int e, int n, int k, __half* out, cudaStream_t stream) {
  return launch<kDownWidth, kShareX>(x, expert_ids, packed, rows, columns, routes, x_rows, e, n, k,
                                    out, stream, kDownThreads);
}

}  // namespace mlc::llm::gguf_native
