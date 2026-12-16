// SPDX-License-Identifier: Apache-2.0
// Mixed GGUF row formulas adapted from gguf_exact_q8.cu, based on llama.cpp:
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

#include "q8_direct_v2.h"

#include <cuda_runtime.h>

#include "gguf_decode_fast.h"
#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {
namespace {

constexpr unsigned kAll = 0xffffffffu;

__device__ __forceinline__ float fp16(unsigned bits) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ unsigned u16(const uint8_t* p) {
  return p[0] | (unsigned(p[1]) << 8);
}

__device__ __forceinline__ int s8(unsigned v) { return static_cast<int8_t>(v); }

// Byte loads here are intentional: the dispatch by byte count is not proof
// of row type, offset, alignment or order. Call this path for the whole warp
// when any of its rows is ineligible, so it needs only one accumulator.
__device__ __forceinline__ float mixed(const uint8_t* row, int type, int c) {
  const int l = c & 31, g = (c / 32) & 7, b = c / 256;
  switch (type) {
    case kF16: return fp16(u16(row + c * 2));
    case kBF16: return __uint_as_float(u16(row + c * 2) << 16);
    case kF32: return __uint_as_float(u16(row + c * 4) | (u16(row + c * 4 + 2) << 16));
    case kQ8_0: {
      const auto* p = row + (c / 32) * 34;
      return fp16(u16(p)) * s8(p[l + 2]);
    }
    case kQ4_K:
    case kQ5_K: {
      const bool q5 = type == kQ5_K;
      const auto* p = row + b * (q5 ? 176 : 144);
      const auto* s = p + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int bias = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(q5 ? 48 : 16) + (g / 2) * 32 + l];
      const int hi = q5 ? p[16 + l] : 0;
      const int q = ((lo >> ((g & 1) * 4)) & 15) | (((hi >> g) & 1) << 4);
      return (fp16(u16(p)) * scale) * q - fp16(u16(p + 2)) * bias;
    }
    case kQ6_K: {
      const auto* p = row + b * 210;
      const int lo = p[(g / 4) * 64 + (g & 1) * 32 + l];
      const int hi = p[128 + (g / 4) * 32 + l];
      const int q = (((lo >> ((g & 2) * 2)) & 15) | (((hi >> ((g & 3) * 2)) & 3) << 4)) - 32;
      return (fp16(u16(p + 208)) * s8(p[192 + g * 2 + l / 16])) * q;
    }
    case kIQ4_XS: {
      const auto* p = row + b * 136;
      const int lo = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
      const int hi = (u16(p + 2) >> (g * 2)) & 3;
      const int q = (p[8 + g * 16 + (l & 15)] >> ((l / 16) * 4)) & 15;
      const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
      const unsigned z = q < 8 ? 0xf6eaddcfu : 0x71594535u;
      return (fp16(u16(p)) * ((lo | (hi << 4)) - 32)) * s8(__byte_perm(a, z, q & 7));
    }
    default: return __int_as_float(0x7fc00000);
  }
}

template <int Lanes>
__device__ __forceinline__ void finish(float (&acc)[32 / Lanes], __half* out, int lane) {
  // shfl steps correspond to original deltas 16..32/Lanes, then reduce
  // register pairs within lane 0 for the remaining deltas down to 1.
#pragma unroll
  for (int d = Lanes / 2; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < 32 / Lanes; ++j) {
      acc[j] = __fadd_rn(acc[j], __shfl_down_sync(kAll, acc[j], d, Lanes));
    }
  }
  if (lane == 0) {
#pragma unroll
    for (int d = 16 / Lanes; d; d >>= 1) {
#pragma unroll
      for (int j = 0; j < d; ++j) acc[j] = __fadd_rn(acc[j], acc[j + d]);
    }
    *out = __float2half_rn(acc[0]);
  }
}

__device__ __forceinline__ void cold_row(const __half* x, const uint8_t* packed, int2 desc,
                                        __half* out) {
  const int lane = threadIdx.x & 31;
  const int type = desc.x >= 0 ? desc.y : -1;
  const auto* row = packed + (desc.x >= 0 ? desc.x : 0);
  float sum[1] = {};
#pragma unroll 1
  for (int c = lane; c < 2048; c += 32) {
    sum[0] = __fmaf_rn(mixed(row, type, c), __half2float(x[c]), sum[0]);
  }
  finish<32>(sum, out, lane);
}

template <int Lanes, int Depth, bool Shuffle>
__device__ __forceinline__ void dot(const __half* x, const uint8_t* row, int lane,
                                    float (&acc)[32 / Lanes]) {
  static_assert(64 % Depth == 0 && Depth % 2 == 0);
#pragma unroll 1
  for (int base = 0; base < 64; base += Depth) {
    const auto* q = row + base * 34;
    const auto* a = x + base * 32;
    if constexpr (Lanes == 32) {
      float scales[Depth], values[Depth];
      int quants[Depth];
#pragma unroll
      for (int i = 0; i < Depth; ++i) {
        scales[i] = __half2float(*reinterpret_cast<const __half*>(q + i * 34));
        quants[i] = s8(q[i * 34 + 2 + lane]);
        values[i] = __half2float(a[i * 32 + lane]);
      }
#pragma unroll
      for (int i = 0; i < Depth; ++i) {
        acc[0] = __fmaf_rn(scales[i] * quants[i], values[i], acc[0]);
      }
    } else if constexpr (Lanes == 16) {
#pragma unroll
      for (int i = 0; i < Depth; ++i) {
        const auto* p = reinterpret_cast<const uint16_t*>(q + i * 34);
        const unsigned w = p[1 + lane];
        const float d = fp16(p[0]);
        const unsigned v = reinterpret_cast<const unsigned*>(a + i * 32)[lane];
        acc[0] = __fmaf_rn(d * s8(w), fp16(v), acc[0]);
        acc[1] = __fmaf_rn(d * s8(w >> 8), fp16(v >> 16), acc[1]);
      }
    } else {
      static_assert(Lanes == 8);
      // Two consecutive blocks are exactly 17 aligned words. Word 8
      // straddles blocks and contains q0[30:32] and d1. Block 1's quant
      // vector starts at word 9. Neither path reads past the pair.
#pragma unroll
      for (int i = 0; i < Depth; i += 2) {
        const auto* p = reinterpret_cast<const unsigned*>(q + i * 34);
        unsigned w[2];
        float d[2];
        if constexpr (Shuffle) {
          const unsigned first = p[lane], middle = p[8];
          const unsigned next = __shfl_down_sync(kAll, first, 1, 8);
          d[0] = fp16(__shfl_sync(kAll, first, 0, 8));
          w[0] = __byte_perm(first, lane == 7 ? middle : next, 0x5432);
          d[1] = fp16(middle >> 16);
        } else {
          const auto* h = reinterpret_cast<const uint16_t*>(q + i * 34);
          d[0] = fp16(h[0]);
          w[0] = h[lane * 2 + 1] | (unsigned(h[lane * 2 + 2]) << 16);
          d[1] = fp16(h[17]);
        }
        w[1] = p[9 + lane];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          const uint2 v = reinterpret_cast<const uint2*>(a + (i + j) * 32)[lane];
          acc[0] = __fmaf_rn(d[j] * s8(w[j]), fp16(v.x), acc[0]);
          acc[1] = __fmaf_rn(d[j] * s8(w[j] >> 8), fp16(v.x >> 16), acc[1]);
          acc[2] = __fmaf_rn(d[j] * s8(w[j] >> 16), fp16(v.y), acc[2]);
          acc[3] = __fmaf_rn(d[j] * s8(w[j] >> 24), fp16(v.y >> 16), acc[3]);
        }
      }
    }
  }
}

template <int Lanes, int Depth, bool Shuffle = false>
__global__ void direct(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                       const int2* __restrict__ rows, unsigned n, __half* __restrict__ out) {
  const unsigned r = (blockIdx.x * blockDim.x + threadIdx.x) / Lanes;
  const unsigned first = r & ~(32u / Lanes - 1);
  if (first >= n) return;
  // Keep all lanes live for full-mask shuffles. A partial last warp always
  // takes the scalar mixed-row path, which skips rows outside the matrix.
  const int2 desc = rows[r < n ? r : first];
  constexpr int align = Lanes == 8 ? 4 : 2;
  const bool ok = r < n && desc.x >= 0 && desc.y == kQ8_0 && !(desc.x & (align - 1));
  if (!__all_sync(kAll, ok)) {
#pragma unroll 1
    for (unsigned i = first; i < n && i < first + 32 / Lanes; ++i) {
      cold_row(x, packed, rows[i], out + i);
    }
    return;
  }
  const int lane = threadIdx.x % Lanes;
  float acc[32 / Lanes] = {};
  dot<Lanes, Depth, Shuffle>(x, packed + desc.x, lane, acc);
  finish<Lanes>(acc, out + r, lane);
}

// For small N, expose many independent loads per SM. No split-K partial
// sums: the first warp alone consumes all 64 blocks in the original order.
template <int Warps>
__global__ void staged(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                       const int2* __restrict__ rows, __half* __restrict__ out) {
  __shared__ float weights[64][32];
  __shared__ __half inputs[64][32];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int2 desc = rows[blockIdx.x];
  if (desc.x < 0 || desc.y != kQ8_0 || (desc.x & 1)) {
    if (!warp) cold_row(x, packed, desc, out + blockIdx.x);
    return;
  }
  const auto* row = packed + desc.x;
#pragma unroll
  for (int b = warp; b < 64; b += Warps) {
    const auto* p = row + b * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(p));
    weights[b][lane] = d * s8(p[lane + 2]);
    inputs[b][lane] = x[b * 32 + lane];
  }
  __syncthreads();
  if (!warp) {
    float sum[1] = {};
#pragma unroll
    for (int b = 0; b < 64; ++b) {
      sum[0] = __fmaf_rn(weights[b][lane], __half2float(inputs[b][lane]), sum[0]);
    }
    finish<32>(sum, out + blockIdx.x, lane);
  }
}

// One half-warp per row. Keep logical lanes 2*i and 2*i+1 independent
// until the last reduction step. Share the scale and the two quant bytes.
template<int B, bool Q8>
__global__ void attention_rows(const __half2* __restrict__ x, const uint8_t* __restrict__ w,
                               const int2* __restrict__ rows, int n, __half* __restrict__ out) {
  const int r = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
  const int lane = threadIdx.x & 15;
  const int2 desc = rows[r];
  const bool ok = desc.x >= 0 && (Q8 ? desc.y == kQ8_0 && !(desc.x & 1)
                                      : (desc.y == kF16 || desc.y == kBF16) && !(desc.x & 3));
  if (!__all_sync(kAll, ok)) {
    const int first = r & ~1;
    for (int i = first; i < first + 2; ++i) {
      for (int b = 0; b < B; ++b)
        cold_row(reinterpret_cast<const __half*>(x) + b * 2048, w, rows[i], out + b*n + i);
    }
    return;
  }
  const uint8_t* row = w + desc.x;
  float sums[B][2] = {};
#pragma unroll 16
  for (int j = 0; j < 64; ++j) {
    float a, b;
    if constexpr (Q8) {
      const auto* block = reinterpret_cast<const uint16_t*>(row + 34*j);
      const float scale = fp16(block[0]);
      const unsigned q = block[1 + lane];
      a = scale * s8(q);
      b = scale * s8(q >> 8);
    } else {
      const unsigned pair = reinterpret_cast<const unsigned*>(row)[j*16 + lane];
      a = desc.y == kF16 ? fp16(pair) : __uint_as_float(pair << 16);
      b = desc.y == kF16 ? fp16(pair >> 16) : __uint_as_float(pair & 0xffff0000u);
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
      const float2 v = __half22float2(x[t*1024 + j*16 + lane]);
      sums[t][0] = __fmaf_rn(a, v.x, sums[t][0]);
      sums[t][1] = __fmaf_rn(b, v.y, sums[t][1]);
    }
  }
#pragma unroll
  for (int t = 0; t < B; ++t) finish<16>(sums[t], out + t*n + r, lane);
}

}  // namespace

cudaError_t dense_short(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, int n, __half* out, cudaStream_t stream) {
  if (!x || !packed || !rows || !out || (batch != 1 && batch != 2) ||
      !((n == 4608 && batch == 2) || n == 640 || n == 8192 || n == 2048) ||
      ((uintptr_t(x) | uintptr_t(packed) | uintptr_t(rows)) & 7)) return cudaErrorInvalidValue;
  auto kernel = n == 4608 ? attention_rows<2,true>
                          : batch == 1 ? attention_rows<1,false> : attention_rows<2,false>;
  // All allowed row counts are multiples of four; no partial warp.
  kernel<<<n/4,64,0,stream>>>(reinterpret_cast<const __half2*>(x), packed,
                              reinterpret_cast<const int2*>(rows), n, out);
  return cudaGetLastError();
}

cudaError_t q8_direct_v2(const __half* x, const uint8_t* packed, const int32_t* rows,
                         int n, int k, __half* out, cudaStream_t stream,
                         Q8DirectMode mode, int threads) {
  if (!x || !packed || !rows || !out || k != 2048 || n <= 0 ||
      (threads != 64 && threads != 128 && threads != 256) ||
      mode < Q8DirectMode::kWarp16 || mode > Q8DirectMode::kStaged8) {
    return cudaErrorInvalidValue;
  }
  // Keep uncommon sliced tensors on the tested decode_fast implementation.
  if ((reinterpret_cast<uintptr_t>(x) & 7) || (reinterpret_cast<uintptr_t>(packed) & 3) ||
      (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return decode_fast(x, packed, rows, n, k, out, stream,
                       n == 512 ? DecodeFastMode::kExactWarp : DecodeFastMode::kExactPair);
  }
  const auto* desc = reinterpret_cast<const int2*>(rows);
  const auto grid = [n, threads](int lanes) { return 1 + (n - 1) / (threads / lanes); };
  switch (mode) {
    case Q8DirectMode::kWarp16:
      direct<32, 16><<<grid(32), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kWarp64:
      direct<32, 64><<<grid(32), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kPair8:
      direct<16, 8><<<grid(16), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kPair16:
      direct<16, 16><<<grid(16), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kQuad4:
      direct<8, 4><<<grid(8), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kQuad8:
      direct<8, 8><<<grid(8), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kShuffle4:
      direct<8, 4, true><<<grid(8), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kShuffle8:
      direct<8, 8, true><<<grid(8), threads, 0, stream>>>(x, packed, desc, n, out);
      break;
    case Q8DirectMode::kStaged4:
      staged<4><<<n, 128, 0, stream>>>(x, packed, desc, out);
      break;
    case Q8DirectMode::kStaged8:
      staged<8><<<n, 256, 0, stream>>>(x, packed, desc, out);
      break;
    default: return cudaErrorInvalidValue;
  }
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
