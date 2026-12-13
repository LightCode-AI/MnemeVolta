// SPDX-License-Identifier: Apache-2.0
// GGML formulas and IQ4 codebook adapted from gguf_kernels.cu, based on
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

#include "gguf_exact_q8.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <type_traits>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kWarps = 8;
constexpr int kPanel = 8;
constexpr unsigned kAll = 0xffffffffu;

__device__ __forceinline__ unsigned bits16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float to_float(unsigned bits) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits)));
}

__device__ __forceinline__ int s8(unsigned byte) {
  return static_cast<int8_t>(static_cast<uint8_t>(byte));
}

// Cold path for e.g. a descriptor table with one F16 submatrix or odd row
// offsets. K is a multiple of 256 here. Never infer a row type from the shape.
__device__ __forceinline__ float mixed_value(const uint8_t* row, int type, std::size_t c) {
  const int lane = c % 32;
  const int g = c / 32 % 8;
  const std::size_t b = c / 256;
  switch (type) {
    case kQ8_0: {
      const auto* p = row + (c / 32) * 34;
      return to_float(bits16(p)) * s8(p[2 + lane]);
    }
    case kF16: return to_float(bits16(row + c * 2));
    case kBF16: return __uint_as_float(bits16(row + c * 2) << 16);
    case kF32: return __uint_as_float(bits16(row + c * 4) | (bits16(row + c * 4 + 2) << 16));
    case kQ4_K:
    case kQ5_K: {
      const bool q5 = type == kQ5_K;
      const auto* p = row + b * (q5 ? 176 : 144);
      const auto* s = p + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(q5 ? 48 : 16) + (g / 2) * 32 + lane];
      const int hi = q5 ? p[16 + lane] : 0;
      const int q = ((lo >> ((g & 1) * 4)) & 15) | (((hi >> g) & 1) << 4);
      return (to_float(bits16(p)) * scale) * q - to_float(bits16(p + 2)) * minimum;
    }
    case kQ6_K: {
      const auto* p = row + b * 210;
      const int lo = p[(g / 4) * 64 + (g & 1) * 32 + lane];
      const int hi = p[128 + (g / 4) * 32 + lane];
      const int q = (((lo >> ((g & 2) * 2)) & 15) | (((hi >> ((g & 3) * 2)) & 3) << 4)) - 32;
      return (to_float(bits16(p + 208)) * s8(p[192 + g * 2 + lane / 16])) * q;
    }
    case kIQ4_XS: {
      const auto* p = row + b * 136;
      const int low = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
      const int hi = (bits16(p + 2) >> (g * 2)) & 3;
      const unsigned q = (p[8 + g * 16 + (lane & 15)] >> ((lane / 16) * 4)) & 15;
      const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
      const unsigned z = q < 8 ? 0xf6eaddcfu : 0x71594535u;
      return (to_float(bits16(p)) * ((low | (hi << 4)) - 32)) * s8(__byte_perm(a, z, q & 7));
    }
    default: return __int_as_float(0x7fc00000);
  }
}

template <int TM, int TN>
__device__ __forceinline__ void mixed_tile(const __half* x, const uint8_t* packed,
                                          const int32_t* desc, int tokens, int count,
                                          int n, int k, __half* out, int warp, int lane) {
  for (int j = warp; j < TN * (TM / 4); j += kWarps) {
    const int r = j % TN, t = j / TN * 4;
    if (r >= count || t >= tokens) continue;
    const int offset = desc[2 * r];
    const int type = offset < 0 ? -1 : desc[2 * r + 1];
    const auto* row = packed + (offset < 0 ? 0 : offset);
    float acc[4] = {};
    for (int c = lane; c < k; c += 32) {
      const float w = mixed_value(row, type, c);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (t + i < tokens) {
          const float v = __half2float(x[static_cast<std::size_t>(t + i) * k + c]);
          acc[i] = __fmaf_rn(w, v, acc[i]);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float v = acc[i];
#pragma unroll
      for (int d = 16; d > 0; d >>= 1) v += __shfl_down_sync(kAll, v, d);
      if (lane == 0 && t + i < tokens) {
        out[static_cast<std::size_t>(t + i) * n + r] = __float2half_rn(v);
      }
    }
  }
}

// Each half-warp fetches one complete Q8_0 block: offset 0 is a broadcast
// half-scale, offsets 2..33 are sixteen adjacent pairs of signed bytes. Each
// repeat covers 64 K columns; the extra two bytes per block are never copied
// to another layout. Keep the *next* slice compressed until compute is done.
template <int TM, int TN, int TK>
struct Stage {
  static constexpr int kX = TM / kWarps;
  static constexpr int kW = TN / kWarps;
  using XVec = std::conditional_t<TK == 128, uint2, unsigned>;
  XVec xreg[kX];
  unsigned d[kW][TK / 64];
  unsigned qs[kW][TK / 64];

  __device__ __forceinline__ void fetch(const __half* const (&x)[kX],
                                        const uint8_t* const (&w)[kW], int b, int lane) {
#pragma unroll
    for (int t = 0; t < kX; ++t) {
      xreg[t] = reinterpret_cast<const XVec*>(x[t] + b * TK)[lane];
    }
#pragma unroll
    for (int r = 0; r < kW; ++r) {
      const auto* row = w[r] + static_cast<std::size_t>(b) * (TK / 32 * 34);
#pragma unroll
      for (int j = 0; j < TK / 64; ++j) {
        const auto* p = reinterpret_cast<const uint16_t*>(row + 34 * (2 * j + lane / 16));
        d[r][j] = p[0];
        qs[r][j] = p[1 + (lane & 15)];
      }
    }
  }

  __device__ __forceinline__ void commit(float (&a)[TM][TK], float (&w)[TN][TK],
                                         int warp, int lane) const {
#pragma unroll
    for (int t = 0; t < kX; ++t) {
      auto* dst = a[warp + t * kWarps];
      if constexpr (TK == 128) {
        const auto v = xreg[t];
        reinterpret_cast<float4*>(dst)[lane] = make_float4(
            to_float(v.x), to_float(v.x >> 16), to_float(v.y), to_float(v.y >> 16));
      } else {
        const auto v = xreg[t];
        reinterpret_cast<float2*>(dst)[lane] = make_float2(to_float(v), to_float(v >> 16));
      }
    }
#pragma unroll
    for (int r = 0; r < kW; ++r) {
      auto* dst = reinterpret_cast<float2*>(w[warp + r * kWarps]);
#pragma unroll
      for (int j = 0; j < TK / 64; ++j) {
        const float scale = to_float(d[r][j]);
        const unsigned q = qs[r][j];
        dst[32 * j + lane] = make_float2(scale * s8(q), scale * s8(q >> 8));
      }
    }
  }
};

template <int TK, int WM>
__device__ __forceinline__ void outer(const float (*a)[TK], const float (*w)[TK], int lane,
                                     float (&acc)[WM / 4][32]) {
  // Storage-lane order does not change when two bytes are fetched together.
  // All 32/64 independent accumulators retain their previous value across K.
#pragma unroll
  for (int g = 0; g < TK / 32; ++g) {
    const int col = g * 32 + lane;
    float weight[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) weight[r] = w[r][col];
#pragma unroll
    for (int t = 0; t < WM; ++t) {
      const float v = a[t][col];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        float& sum = acc[t / 4][(t % 4) * 8 + r];
        sum = __fmaf_rn(weight[r], v, sum);
      }
    }
  }
}

// Simultaneously reduce 32 dots with the same lane-zero tree as linear().
// At step D each lane keeps one half and swaps the other with lane^D. At
// completion dot i is in lane i. See also reduce_tile in gguf_exact_tiled.
template <int D>
__device__ __forceinline__ float finish(float (&acc)[32], int lane) {
  const bool high = (lane & D) != 0;
#pragma unroll
  for (int j = 0; j < D; ++j) {
    const float keep = high ? acc[j + D] : acc[j];
    const float peer = __shfl_xor_sync(kAll, high ? acc[j] : acc[j + D], D);
    acc[j] = high ? __fadd_rn(peer, keep) : __fadd_rn(keep, peer);
  }
  if constexpr (D > 1) return finish<D / 2>(acc, lane);
  return acc[0];
}

template <int TM, int TN, int TK>
__global__ __launch_bounds__(256, 2) void q8_panel(
    const __half* __restrict__ x, const uint8_t* __restrict__ packed,
    const int32_t* __restrict__ rows, int m, int n, int k, __half* __restrict__ out) {
  static_assert(TK == 64 || TK == 128);
  constexpr int WM = TM * TN / (kWarps * 8);
  static_assert((WM == 4 || WM == 8) && TM % WM == 0 && TN % 8 == 0 && TN <= 32);
  __shared__ __align__(16) float a[TM][TK];
  __shared__ __align__(16) float w[TN][TK];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  // Sweep eight M tiles per weight block before advancing N, instead of
  // walking the full (often larger than L2) weight matrix for each M tile.
  const int t0 = (blockIdx.y * kPanel + blockIdx.x % kPanel) * TM;
  if (t0 >= m) return;
  const int r0 = (blockIdx.x / kPanel) * TN;
  const int tokens = min(TM, m - t0), count = min(TN, n - r0);
  x += static_cast<std::size_t>(t0) * k;
  out += static_cast<std::size_t>(t0) * n + r0;
  const int32_t* desc = rows + static_cast<std::size_t>(r0) * 2;
  // Each warp reads the whole CTA's small descriptor vector. Padding rows
  // reuse the last in-bounds descriptor, but never commit their results.
  const int index = min(lane, count - 1) * 2;
  const int offset = desc[index];
  const bool good = offset >= 0 && desc[index + 1] == kQ8_0 &&
                    ((reinterpret_cast<uintptr_t>(packed) + offset) & 1) == 0;
  if (!__all_sync(kAll, good)) {
    // The vote is CTA-uniform: all warps inspect exactly the same rows.
    mixed_tile<TM, TN>(x, packed, desc, tokens, count, n, k, out, warp, lane);
    return;
  }
  const __half* xp[TM / kWarps];
  const uint8_t* wp[TN / kWarps];
#pragma unroll
  for (int i = 0; i < TM / kWarps; ++i) {
    xp[i] = x + static_cast<std::size_t>(min(warp + i * kWarps, tokens - 1)) * k;
  }
#pragma unroll
  for (int i = 0; i < TN / kWarps; ++i) {
    wp[i] = packed + __shfl_sync(kAll, offset, warp + i * kWarps);
  }
  const int tm = warp / (TN / 8) * WM;
  const int tn = warp % (TN / 8) * 8;
  float acc[WM / 4][32] = {};
  Stage<TM, TN, TK> stage;
  stage.fetch(xp, wp, 0, lane);
#pragma unroll 1
  for (int b = 1; b < k / TK; ++b) {
    stage.commit(a, w, warp, lane);
    // Issue the next global reads before the current slab's shared-memory
    // outer product. Only one FP32 slab lives in shared memory at a time.
    stage.fetch(xp, wp, b, lane);
    __syncthreads();
    outer<TK, WM>(a + tm, w + tn, lane, acc);
    __syncthreads();
  }
  stage.commit(a, w, warp, lane);
  __syncthreads();
  outer<TK, WM>(a + tm, w + tn, lane, acc);
#pragma unroll
  for (int part = 0; part < WM / 4; ++part) {
    const float value = finish<16>(acc[part], lane);
    const int t = tm + part * 4 + lane / 8, r = tn + lane % 8;
    if (t < tokens && r < count) {
      out[static_cast<std::size_t>(t) * n + r] = __float2half_rn(value);
    }
  }
}

template <int TM, int TN, int TK>
cudaError_t launch(const __half* x, const uint8_t* packed, const int32_t* rows, int m, int n,
                   int k, __half* out, cudaStream_t stream) {
  const dim3 grid((1 + (n - 1) / TN) * kPanel, 1 + (m - 1) / (TM * kPanel));
  q8_panel<TM, TN, TK><<<grid, 256, 0, stream>>>(x, packed, rows, m, n, k, out);
  return cudaGetLastError();
}

}  // namespace

cudaError_t linear_exact_q8(const __half* x, const uint8_t* packed, const int32_t* rows,
                           const int32_t* columns, int m, int n, int k, __half* out,
                           cudaStream_t stream, ExactQ8Mode mode) {
  if (m < 16 || m > 65535 * 16 * kPanel || k % 256 != 0 || columns ||
      (reinterpret_cast<uintptr_t>(x) & 7) != 0) {
    return linear_exact_tiled(x, packed, rows, columns, m, n, k, out, stream);
  }
  if (!x || !packed || !rows || !out || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  switch (mode) {
    case ExactQ8Mode::kPanel: return launch<16, 16, 128>(x, packed, rows, m, n, k, out, stream);
    case ExactQ8Mode::kWide: return launch<16, 32, 128>(x, packed, rows, m, n, k, out, stream);
    // Fastest of the five schedules across all measured SM70 TP2 projections.
    case ExactQ8Mode::kAuto:
    case ExactQ8Mode::kTall: return launch<32, 16, 128>(x, packed, rows, m, n, k, out, stream);
    case ExactQ8Mode::kWide64: return launch<16, 32, 64>(x, packed, rows, m, n, k, out, stream);
    case ExactQ8Mode::kTall64: return launch<32, 16, 64>(x, packed, rows, m, n, k, out, stream);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace mlc::llm::gguf_native
