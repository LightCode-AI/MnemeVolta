// SPDX-License-Identifier: Apache-2.0
// Native GGML layouts and IQ4 codebook adapted from gguf_routed_decode.cu
// and moe_down_fast.cu, based on llama.cpp's ggml-quants.c and ggml-common.h.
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

#include "route_pair.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {
namespace {

constexpr int kHidden = 2048, kFeatures = 256, kExperts = 256, kRoutes = 8;
// SM70 rotating-expert sweep: two gate/up pairs per warp, four independent
// FP32 lane chains per thread and two native superblocks per loop iteration.
constexpr int kWidth = 8, kUnroll = 2, kThreads = 128;

__device__ __forceinline__ float half_float(unsigned u) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(u)));
}

__device__ __forceinline__ unsigned le16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ int iq4_code(unsigned q) {
  const unsigned lo = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned hi = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return static_cast<int8_t>(__byte_perm(lo, hi, q & 7));
}

// The device descriptor can differ even between gate and up. Handle arbitrary
// byte offsets and infrequent types locally, never assuming the partner's type.
__device__ __forceinline__ float scalar_weight(const uint8_t* p, int type, int c) {
  const int lane = c & 31, g = (c >> 5) & 7, b = c >> 8;
  switch (type) {
    case kQ4_K:
    case kQ5_K: {
      const bool q5 = type == kQ5_K;
      p += b * (q5 ? 176 : 144);
      const uint8_t* s = p + 4;
      const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(q5 ? 48 : 16) + (g / 2) * 32 + lane];
      const int hi = q5 ? p[16 + lane] : 0;
      const int q = ((lo >> ((g & 1) * 4)) & 15) | (((hi >> g) & 1) << 4);
      return (half_float(le16(p)) * sc) * q - half_float(le16(p + 2)) * mn;
    }
    case kIQ4_XS: {
      p += b * 136;
      const int sc = ((p[4 + g / 2] >> ((g & 1) * 4)) & 15) |
                     (((le16(p + 2) >> (2 * g)) & 3) << 4);
      const int q = (p[8 + 16 * g + lane % 16] >> (lane / 16 * 4)) & 15;
      return (half_float(le16(p)) * (sc - 32)) * iq4_code(q);
    }
    case kQ6_K: {
      p += b * 210;
      const int lo = p[(g / 4) * 64 + (g % 2) * 32 + lane];
      const int hi = p[128 + (g / 4) * 32 + lane];
      const int q = ((lo >> ((g & 2) * 2)) & 15) | (((hi >> ((g % 4) * 2)) & 3) << 4);
      const int sc = static_cast<int8_t>(p[192 + 2 * g + lane / 16]);
      return (half_float(le16(p + 208)) * sc) * (q - 32);
    }
    case kQ8_0:
      p += (c / 32) * 34;
      return half_float(le16(p)) * static_cast<int8_t>(p[2 + lane]);
    case kF16: return half_float(le16(p + 2 * c));
    case kBF16: return __uint_as_float(le16(p + 2 * c) << 16);
    case kF32: return __uint_as_float(le16(p + 4 * c) | (le16(p + 4 * c + 2) << 16));
    default: return __int_as_float(0x7fc00000);
  }
}

template <int V>
__device__ __forceinline__ unsigned quants(const uint8_t* p) {
  if constexpr (V == 2) return *reinterpret_cast<const uint16_t*>(p);
  return *reinterpret_cast<const uint32_t*>(p);
}

template <int V>
__device__ __forceinline__ void activations(const __half* x, float (&a)[V]) {
  if constexpr (V == 2) {
    const float2 v = __half22float2(*reinterpret_cast<const __half2*>(x));
    a[0] = v.x;
    a[1] = v.y;
  } else {
    const uint2 v = *reinterpret_cast<const uint2*>(x);
    a[0] = half_float(v.x);
    a[1] = half_float(v.x >> 16);
    a[2] = half_float(v.y);
    a[3] = half_float(v.y >> 16);
  }
}

// Each subgroup traverses one native row. Compute one scale/min pair per
// lane, broadcast in g order. Factors stay FP32 (not half or half2).
template <bool Q5, int Unroll, int V>
__device__ __forceinline__ void dot_k(const uint8_t* p, const __half* x, int lane,
                                      unsigned mask, float (&acc)[V]) {
  constexpr int width = 32 / V;
  const int col = V * lane;
#pragma unroll Unroll
  for (int b = 0; b < kHidden / 256; ++b, p += Q5 ? 176 : 144, x += 256) {
    const uint4 h = *reinterpret_cast<const uint4*>(p);
    const int shift = (lane & 3) * 8;
    const unsigned a = (h.y >> shift) & 255, m = (h.z >> shift) & 255, t = h.w >> shift;
    const int sc = (lane & 4) ? ((a >> 6) << 4) | (t & 15) : a & 63;
    const int mn = (lane & 4) ? ((m >> 6) << 4) | ((t >> 4) & 15) : m & 63;
    const float scale = half_float(h.x) * sc, minimum = half_float(h.x >> 16) * mn;
    const unsigned hi = Q5 ? quants<V>(p + 16 + col) : 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const unsigned lo = quants<V>(p + (Q5 ? 48 : 16) + (g / 2) * 32 + col);
      const unsigned qs = ((lo >> ((g & 1) * 4)) & 0x0f0f0f0fu) |
                          (((hi >> g) & 0x01010101u) << 4);
      const float s = __shfl_sync(mask, scale, g, width);
      const float z = __shfl_sync(mask, minimum, g, width);
      float input[V];
      activations(x + 32 * g + col, input);
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const int q = (qs >> (j * 8)) & 255;
        const float w = s * q - z;
        acc[j] = __fmaf_rn(w, input[j], acc[j]);
      }
    }
  }
}

template <int Unroll, int V>
__device__ __forceinline__ void dot_iq(const uint8_t* p, const __half* x, int lane,
                                       unsigned mask, float (&acc)[V]) {
  constexpr int width = 32 / V;
  const int col = V * lane;
  // In a half warp the nonlinear codebook fits in one FP32 register per
  // lane. Low and high nibbles refer to columns 16 apart, not neighbors.
  const float code = iq4_code(lane);
#pragma unroll Unroll
  for (int b = 0; b < kHidden / 256; ++b, p += 136, x += 256) {
    const uint2 h = *reinterpret_cast<const uint2*>(p);
    const unsigned lo = (h.y >> ((lane & 7) * 4)) & 15;
    const unsigned hi = (h.x >> (16 + (lane & 7) * 2)) & 3;
    const float scale = half_float(h.x) * (static_cast<int>(lo | (hi << 4)) - 32);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const unsigned qs = quants<V>(p + 8 + g * 16 + col % 16) >> ((col / 16) * 4);
      const float s = __shfl_sync(mask, scale, g, width);
      float input[V];
      activations(x + 32 * g + col, input);
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const int q = (qs >> (8 * j)) & 15;
        const float value = width == 16 ? __shfl_sync(mask, code, q, width) : iq4_code(q);
        acc[j] = __fmaf_rn(s * value, input[j], acc[j]);
      }
    }
  }
}

template <int Width, int Unroll>
__global__ void paired_gate_up(const __half* __restrict__ x, const int32_t* __restrict__ ids,
                               const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                               __half* __restrict__ out) {
  static_assert(Width == 8 || Width == 16);
  constexpr int V = 32 / Width;
  const int lane = threadIdx.x % Width;
  const int branch = (threadIdx.x / Width) & 1;
  const int feature = (blockIdx.x * blockDim.x + threadIdx.x) / (2 * Width);
  const int route = blockIdx.y, expert = ids[route];
  const unsigned mask = (0xffffffffu >> (32 - Width)) << (threadIdx.x & (32 - Width));
  if (static_cast<unsigned>(expert) >= kExperts) {
    if (!branch && !lane) out[route * kFeatures + feature] = __float2half_rn(__int_as_float(0x7fc00000));
    return;
  }
  const int2 desc = rows[(expert * 2 + branch) * kFeatures + feature];
  const uint8_t* p = packed + max(0, desc.x);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  float acc[V] = {};
  if (desc.x < 0) {
    acc[0] = __int_as_float(0x7fc00000);
  } else if (desc.y == kQ4_K && !(addr & 15)) {
    dot_k<false, Unroll>(p, x, lane, mask, acc);
  } else if (desc.y == kQ5_K && !(addr & 15)) {
    dot_k<true, Unroll>(p, x, lane, mask, acc);
  } else if (desc.y == kIQ4_XS && !(addr & 7)) {
    dot_iq<Unroll>(p, x, lane, mask, acc);
  } else {
#pragma unroll 1
    for (int g = 0; g < kHidden / 32; ++g) {
#pragma unroll
      for (int j = 0; j < V; ++j) {
        const int c = g * 32 + V * lane + j;
        acc[j] = __fmaf_rn(scalar_weight(p, desc.y, c), __half2float(x[c]), acc[j]);
      }
    }
  }

  // acc[j] is the old warp's lane V*lane+j after exactly 64 ordered FMAs.
  // Cross-lane deltas V*d = 16,...,V; finish V/2,...,1 in registers.
#pragma unroll
  for (int d = Width / 2; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < V; ++j) acc[j] += __shfl_down_sync(mask, acc[j], d, Width);
  }
#pragma unroll
  for (int d = V / 2; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < d; ++j) acc[j] += acc[j + d];
  }
  // Paired subgroups exchange only the final projection. Both branches round
  // before the exact FP16 sigmoid, SiLU multiply and final multiply.
  const float partner = __shfl_xor_sync(0xffffffffu, acc[0], Width);
  if (!branch && !lane) {
    const __half gate = __float2half_rn(acc[0]), up = __float2half_rn(partner);
    const __half one = __float2half_rn(1.f), zero = __float2half_rn(0.f);
    const __half sigmoid = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, gate))));
    out[route * kFeatures + feature] = __hmul_rn(__hmul_rn(gate, sigmoid), up);
  }
}

template <int Width, int Unroll>
cudaError_t launch_pair(const __half* x, const int32_t* ids, const uint8_t* packed,
                        const int32_t* rows, const int32_t* columns, __half* out,
                        cudaStream_t stream, int threads) {
  if (!x || !ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns || (reinterpret_cast<uintptr_t>(x) & (2 * (32 / Width) - 1)) ||
      (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return moe_gate_up_swiglu(x, ids, packed, rows, columns, out, stream);
  }
  const dim3 grid(kFeatures * 2 * Width / threads, kRoutes);
  paired_gate_up<Width, Unroll><<<grid, threads, 0, stream>>>(
      x, ids, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

}  // namespace

#include "route_pair_v3.cuh"

cudaError_t route56(const __half* x, const int32_t* ids, const uint8_t* packed,
                     const int32_t* rows, __half* out, cudaStream_t stream, int b) {
  if (b < 3 || b > 128) return cudaErrorInvalidValue;
  const dim3 grid(kFeatures / 8, b * kRoutes);
  paired_gate_up_v3<128, 2, true, true, true, true><<<grid, 128, 0, stream>>>(
      x, ids, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

cudaError_t route_two(const __half* x, const int32_t* ids, const uint8_t* packed,
                      const int32_t* rows, __half* out, cudaStream_t stream) {
  const dim3 grid(kFeatures / 8, 2 * kRoutes);
  paired_gate_up_v3<128, 2, true, true, true, true><<<grid, 128, 0, stream>>>(
      x, ids, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

cudaError_t route_pair(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                       const int32_t* rows, const int32_t* columns, __half* out,
                       cudaStream_t stream) {
  static const bool split = [] {
    const char* value = std::getenv("MLC_NATIVE_ROUTE_PAIR_V3");
    return value && std::strcmp(value, "1") == 0;
  }();
  if (split) {
    return launch_pair_v3<128, 2, true, true, true, true>(x, expert_ids, packed, rows, columns, out, stream);
  }
  return launch_pair<kWidth, kUnroll>(x, expert_ids, packed, rows, columns, out, stream, kThreads);
}

}  // namespace mlc::llm::gguf_native
