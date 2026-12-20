// SPDX-License-Identifier: Apache-2.0
// The mixed-row fallback uses the formulas and IQ4 codebook from gguf_kernels.cu,
// based on llama.cpp's ggml-quants.c and ggml-common.h.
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

#include "mhc_mix_fast.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {
namespace {

constexpr int kHidden = 2048;
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ unsigned le16(const uint8_t* p) {
  return p[0] | (unsigned(p[1]) << 8);
}

__device__ __forceinline__ float fp16(const uint8_t* p) {
  return __half2float(__ushort_as_half(le16(p)));
}

// Keep the cold path out of the unrolled Q8 loop. In particular a Q8 descriptor
// with an odd byte offset is valid; it just can't use pairs of aligned bytes.
__device__ __forceinline__ float weight(const uint8_t* p, int type, int g, int l) {
  const int c = g * 32 + l;
  switch (type) {
    case kF16: return fp16(p + c * 2);
    case kBF16: return __uint_as_float(le16(p + c * 2) << 16);
    case kF32: return __uint_as_float(le16(p + c * 4) | (le16(p + c * 4 + 2) << 16));
    case kQ8_0: return fp16(p + g * 34) * int8_t(p[g * 34 + 2 + l]);
    case kQ4_K:
    case kQ5_K: {
      const auto* s = p + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(type == kQ5_K ? 48 : 16) + (g >> 1) * 32 + l];
      int q = (lo >> ((g & 1) * 4)) & 15;
      if (type == kQ5_K) q |= ((p[16 + l] >> g) & 1) << 4;
      return (fp16(p) * scale) * q - fp16(p + 2) * minimum;
    }
    case kQ6_K: {
      const int h = g >> 2, part = g & 3;
      const int lo = p[h * 64 + (part & 1) * 32 + l];
      const int hi = p[128 + h * 32 + l];
      const int q = (((lo >> ((part >> 1) * 4)) & 15) | (((hi >> (part * 2)) & 3) << 4)) - 32;
      return fp16(p + 208) * int8_t(p[192 + 2 * g + l / 16]) * q;
    }
    case kIQ4_XS: {
      const int lo = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
      const int hi = (le16(p + 2) >> (g * 2)) & 3;
      const int q = (p[8 + g * 16 + l % 16] >> ((l / 16) * 4)) & 15;
      const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
      const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
      return (fp16(p) * ((lo | (hi << 4)) - 32)) * int8_t(__byte_perm(a, b, q & 7));
    }
    default: return __int_as_float(0x7fc00000);
  }
}

__device__ __forceinline__ void mac_pair(float d, unsigned q, float2 x, float& a, float& b) {
  a = fmaf(d * int8_t(q), x.x, a);
  b = fmaf(d * int8_t(q >> 8), x.y, b);
}

// 16 lanes: each holds the original accumulators [2*l, 2*l+1]. With eight
// lanes, add either the pair at +16 (striped) or use [4*l ... 4*l+3]
// (vector). No FP16 products or horizontal sums in the 8-block FMA chain.
template <int Lanes, bool Vector>
__device__ __forceinline__ float project(const __half* act, const uint8_t* packed, int2 desc,
                                         int lane) {
  static_assert((Lanes == 16 && !Vector) || Lanes == 8);
  const int col = lane * (Vector ? 4 : 2);
  const auto* row = packed + (desc.x >= 0 ? desc.x : 0);
  float a = 0, b = 0, c = 0, d = 0;
  if (desc.y == kQ8_0 && desc.x >= 0 && !(reinterpret_cast<uintptr_t>(row) & (Vector ? 3 : 1))) {
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
      const auto* block = row + 34 * g;
      const float scale = __half2float(*reinterpret_cast<const __half*>(block));
      const auto* q = block + 2 + col;
      const auto* x = act + 32 * g + col;
      if constexpr (Vector) {
        // Block pairs span 68 B. Only the second quant array is 4-byte
        // aligned; never round a load down or read beyond a 34-byte block.
        unsigned qs;
        if (g & 1) {
          qs = *reinterpret_cast<const unsigned*>(q);
        } else {
          const auto* pair = reinterpret_cast<const uint16_t*>(q);
          qs = pair[0] | (unsigned(pair[1]) << 16);
        }
        const uint2 bits = *reinterpret_cast<const uint2*>(x);
        const float2 lo = make_float2(__half2float(__ushort_as_half(bits.x)),
                                      __half2float(__ushort_as_half(bits.x >> 16)));
        const float2 hi = make_float2(__half2float(__ushort_as_half(bits.y)),
                                      __half2float(__ushort_as_half(bits.y >> 16)));
        mac_pair(scale, qs, lo, a, b);
        mac_pair(scale, qs >> 16, hi, c, d);
      } else {
        mac_pair(scale, *reinterpret_cast<const uint16_t*>(q),
                 __half22float2(*reinterpret_cast<const __half2*>(x)), a, b);
        if constexpr (Lanes == 8) {
          mac_pair(scale, *reinterpret_cast<const uint16_t*>(q + 16),
                   __half22float2(*reinterpret_cast<const __half2*>(x + 16)), c, d);
        }
      }
    }
  } else if (desc.x >= 0) {
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      const auto* x = act + 32 * g + col;
      a = fmaf(weight(row, desc.y, g, col), __half2float(x[0]), a);
      b = fmaf(weight(row, desc.y, g, col + 1), __half2float(x[1]), b);
      if constexpr (Lanes == 8) {
        constexpr int j = Vector ? 2 : 16;
        c = fmaf(weight(row, desc.y, g, col + j), __half2float(x[j]), c);
        d = fmaf(weight(row, desc.y, g, col + j + 1), __half2float(x[j + 1]), d);
      }
    }
  } else {
    a = __int_as_float(0x7fc00000);
  }

  // Preserve original displacements 16,8,4,2,1. In striped-8 only the
  // first addition is local. In vector-8 the last two additions are local.
  if constexpr (Lanes == 8 && !Vector) {
    a += c;
    b += d;
  }
  #pragma unroll
  for (int delta = Lanes / 2; delta; delta >>= 1) {
    a += __shfl_down_sync(kMask, a, delta, Lanes);
    b += __shfl_down_sync(kMask, b, delta, Lanes);
    if constexpr (Vector) {
      c += __shfl_down_sync(kMask, c, delta, Lanes);
      d += __shfl_down_sync(kMask, d, delta, Lanes);
    }
  }
  if constexpr (Vector) {
    a += c;
    b += d;
  }
  return a + b;
}

__device__ __forceinline__ __half mix(unsigned p0, unsigned p1, unsigned p2, unsigned p3) {
  __half sum = __hmul(__ushort_as_half(p0), __ushort_as_half(p0 >> 16));
  sum = __hfma(__ushort_as_half(p1), __ushort_as_half(p1 >> 16), sum);
  sum = __hfma(__ushort_as_half(p2), __ushort_as_half(p2 >> 16), sum);
  sum = __hfma(__ushort_as_half(p3), __ushort_as_half(p3 >> 16), sum);
  return __hmul(sum, __float2half_rn(.25f));
}

template <int Lanes, bool Vector>
__global__ void UpMix(const __half* __restrict__ act, const __half* __restrict__ normed,
                      const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                      __half* __restrict__ out) {
  constexpr int kThreads = Lanes * 4;
  const int feature = blockIdx.x * (blockDim.x / kThreads) + threadIdx.x / kThreads;
  const int stream = threadIdx.x / Lanes % 4;
  const int lane = threadIdx.x % Lanes;
  const int r = stream * kHidden + feature;
  const int2 desc = rows[r];
  const __half norm = normed[r];  // issue in parallel with the descriptor load
  const float value = project<Lanes, Vector>(act, packed, desc, lane);
  unsigned pair = 0;
  if (!lane) {
    const __half one = __float2half_rn(1.f);
    const __half gate = one / (one + hexp(-__float2half_rn(value)));
    pair = __half_as_ushort(gate) | (unsigned(__half_as_ushort(norm)) << 16);
  }
  if constexpr (Lanes == 8) {
    // Each warp owns one feature. Only its four leaders exchange their
    // (gate, normed) pairs; no CTA barrier or post-projection global load.
    if (!lane) {
      constexpr unsigned leaders = 0x01010101u;
      const unsigned p1 = __shfl_sync(leaders, pair, 8);
      const unsigned p2 = __shfl_sync(leaders, pair, 16);
      const unsigned p3 = __shfl_sync(leaders, pair, 24);
      if (!stream) out[feature] = mix(pair, p1, p2, p3);
    }
  } else {
    // Two warps per feature. Let a single lane read both halves after
    // synchronization and do the same left-fold, not two partial sums.
    __shared__ unsigned pairs[16];  // up to 256 threads / 16 lanes
    const int i = threadIdx.x / Lanes;
    if (!lane) pairs[i] = pair;
    __syncthreads();
    if (!lane && !stream) out[feature] = mix(pairs[i], pairs[i + 1], pairs[i + 2], pairs[i + 3]);
  }
}

template <int Lanes, bool Vector = false>
cudaError_t launch(const __half* act, const __half* normed, const uint8_t* packed,
                   const int32_t* rows, const int32_t* columns, __half* out, cudaStream_t stream,
                   int threads) {
  if (!act || !normed || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns || (reinterpret_cast<uintptr_t>(act) & (Vector ? 7 : 3)) ||
      (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return mhc_up_mix(act, normed, packed, rows, columns, out, stream);
  }
  UpMix<Lanes, Vector><<<kHidden * (4 * Lanes) / threads, threads, 0, stream>>>(
      act, normed, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

#include "mhc_up_v3.cuh"

}  // namespace

cudaError_t mhc_mix_fast(const __half* act, const __half* normed, const uint8_t* packed,
                         const int32_t* rows, const int32_t* columns, __half* out,
                         cudaStream_t stream) {
  static const bool overlap = [] {
    const char* value = std::getenv("MLC_NATIVE_MHC_UP_V3");
    return value && std::strcmp(value, "1") == 0;
  }();
  if (overlap) return launch_up_v3(act, normed, packed, rows, columns, out, stream, 1);
  return launch<8, true>(act, normed, packed, rows, columns, out, stream, 128);
}

}  // namespace mlc::llm::gguf_native

#include "mhc_mix50.cuh"
