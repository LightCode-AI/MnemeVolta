// SPDX-License-Identifier: Apache-2.0
// Mixed-row GGUF bit layout and dot traversal adapted from gguf_kernels.cu,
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

#include "gguf_routed_decode.h"

#include <cuda_runtime.h>

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {
namespace {

constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr int kHidden = 2048;
constexpr int kIntermediate = 256;
constexpr int kExperts = 256;
constexpr int kRoutes = 8;
constexpr int kFeaturesPerBlock = 2;
constexpr int kWarpsPerBlock = 2 * kFeaturesPerBlock;
static_assert(kHidden % 256 == 0 && kIntermediate % kFeaturesPerBlock == 0);

__device__ __forceinline__ unsigned load_le16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float load_f16(const uint8_t* p) {
  return __half2float(__ushort_as_half(load_le16(p)));
}

__device__ __forceinline__ int signed_byte(uint8_t b) { return static_cast<int8_t>(b); }

__device__ __forceinline__ int iq4_value(unsigned q) {
  const unsigned low = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned high = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return signed_byte(__byte_perm(low, high, q & 7));
}

template <bool Permuted>
__device__ __forceinline__ float activation(const __half* x, const int32_t* columns, int col) {
  if constexpr (Permuted) return __half2float(x[columns[col]]);
  return __half2float(x[col]);
}

// One warp computes one dot, visiting c = lane + 32 * i in the same order as
// the original native moe_gemv. In particular, neither a half weight conversion
// nor the linear rearrangements found in approximate quantized dots are allowed.
template <GGMLType Type, bool Permuted>
__device__ __forceinline__ float dot(const uint8_t* row, const __half* x,
                                     const int32_t* columns, int lane) {
  float acc = 0.f;
  if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int bytes = Type == kQ4_K ? 144 : 176;
    constexpr int low_offset = Type == kQ4_K ? 16 : 48;
    for (int b = 0; b < kHidden / 256; ++b, row += bytes) {
      const float d = load_f16(row), dm = load_f16(row + 2);
      const int high = Type == kQ5_K ? row[16 + lane] : 0;
      const uint8_t* s = row + 4;
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const int low = row[low_offset + pair * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int g = 2 * pair + j;
          const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
          const int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
          const int q = ((low >> (j * 4)) & 15) | (((high >> g) & 1) << 4);
          const float w = (d * scale) * q - dm * min;
          acc = fmaf(w, activation<Permuted>(x, columns, b * 256 + g * 32 + lane), acc);
        }
      }
    }
  } else if constexpr (Type == kQ6_K) {
    for (int b = 0; b < kHidden / 256; ++b, row += 210) {
      const float d = load_f16(row + 208);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int lo0 = row[h * 64 + lane], lo1 = row[h * 64 + 32 + lane];
        const int hi = row[128 + h * 32 + lane];
        #pragma unroll
        for (int qtr = 0; qtr < 4; ++qtr) {
          const int low = qtr % 2 == 0 ? lo0 : lo1;
          const int q = (((low >> (qtr / 2 * 4)) & 15) | (((hi >> (qtr * 2)) & 3) << 4)) - 32;
          const float w = (d * signed_byte(row[192 + h * 8 + qtr * 2 + lane / 16])) * q;
          acc = fmaf(w, activation<Permuted>(x, columns, b * 256 + h * 128 + qtr * 32 + lane),
                     acc);
        }
      }
    }
  } else if constexpr (Type == kIQ4_XS) {
    for (int b = 0; b < kHidden / 256; ++b, row += 136) {
      const float d = load_f16(row);
      const unsigned scale_hi = load_le16(row + 2);
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int low = (row[4 + (g >> 1)] >> ((g & 1) * 4)) & 15;
        const int high = (scale_hi >> (g * 2)) & 3;
        const unsigned q = (row[8 + g * 16 + (lane & 15)] >> ((lane >> 4) * 4)) & 15;
        const float w = (d * ((low | (high << 4)) - 32)) * iq4_value(q);
        acc = fmaf(w, activation<Permuted>(x, columns, b * 256 + g * 32 + lane), acc);
      }
    }
  } else if constexpr (Type == kQ8_0) {
    #pragma unroll 4
    for (int b = 0; b < kHidden / kWarp; ++b, row += 34) {
      const float w = load_f16(row) * signed_byte(row[2 + lane]);
      acc = fmaf(w, activation<Permuted>(x, columns, b * kWarp + lane), acc);
    }
  } else {
    static_assert(Type == kF16 || Type == kBF16 || Type == kF32);
    for (int col = lane; col < kHidden; col += kWarp) {
      float w;
      if constexpr (Type == kF32) {
        const uint8_t* p = row + col * 4;
        w = __uint_as_float(load_le16(p) | (load_le16(p + 2) << 16));
      } else if constexpr (Type == kBF16) {
        w = __uint_as_float(load_le16(row + col * 2) << 16);
      } else {
        w = load_f16(row + col * 2);
      }
      acc = fmaf(w, activation<Permuted>(x, columns, col), acc);
    }
  }
  return acc;
}

template <bool Permuted>
__device__ __forceinline__ float dot_row(const uint8_t* packed, const int32_t* desc,
                                         const __half* x, const int32_t* columns, int lane) {
  if (desc[0] >= 0) {
    const uint8_t* row = packed + desc[0];
    switch (desc[1]) {
      case kF32: return dot<kF32, Permuted>(row, x, columns, lane);
      case kF16: return dot<kF16, Permuted>(row, x, columns, lane);
      case kBF16: return dot<kBF16, Permuted>(row, x, columns, lane);
      case kQ8_0: return dot<kQ8_0, Permuted>(row, x, columns, lane);
      case kQ4_K: return dot<kQ4_K, Permuted>(row, x, columns, lane);
      case kQ5_K: return dot<kQ5_K, Permuted>(row, x, columns, lane);
      case kQ6_K: return dot<kQ6_K, Permuted>(row, x, columns, lane);
      case kIQ4_XS: return dot<kIQ4_XS, Permuted>(row, x, columns, lane);
    }
  }
  return __int_as_float(0x7fc00000);
}

template <bool Permuted>
__global__ void routed_gate_up(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                               const int32_t* rows, const int32_t* columns, __half* out) {
  const int warp = threadIdx.x / kWarp;
  const int lane = threadIdx.x % kWarp;
  const int feature = blockIdx.x * kFeaturesPerBlock + warp / 2;
  const int route = blockIdx.y;
  const int expert = expert_ids[route];
  if (expert < 0 || expert >= kExperts) {
    if (lane == 0 && (warp & 1) == 0) {
      out[route * kIntermediate + feature] = __float2half_rn(__int_as_float(0x7fc00000));
    }
    return;
  }

  // Pair neighbouring warps. Each sees one original GGUF row and may select
  // a different GGML type. This avoids duplicating the dots or splitting their
  // accumulators; only the FP16 up results cross warps.
  const int row = expert * (2 * kIntermediate) + (warp & 1) * kIntermediate + feature;
  float acc = dot_row<Permuted>(packed, rows + row * 2, x, columns, lane);
  #pragma unroll
  for (int d = kWarp / 2; d > 0; d >>= 1) {
    acc += __shfl_down_sync(kFullWarp, acc, d);
  }
  __shared__ __half up[kFeaturesPerBlock];
  const __half proj = __float2half_rn(acc);
  if (lane == 0 && (warp & 1) != 0) up[warp / 2] = proj;
  __syncthreads();
  if (lane == 0 && (warp & 1) == 0) {
    // Pinned TVM's relax.nn.silu legalizes to x * sigmoid(x); the default
    // TIR sigmoid lowers to one / (one + exp(-x)), with hexp on CUDA FP16.
    // Keep the FP16 exp, addition, division, SiLU multiply and final multiply.
    const __half one = __float2half_rn(1.f);
    const __half zero = __float2half_rn(0.f);
    const __half sigmoid = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, proj))));
    const __half silu = __hmul_rn(proj, sigmoid);
    out[route * kIntermediate + feature] = __hmul_rn(silu, up[warp / 2]);
  }
}

}  // namespace

cudaError_t moe_gate_up_swiglu(const __half* x, const int32_t* expert_ids,
                              const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, __half* out, cudaStream_t stream) {
  if (!x || !expert_ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  const dim3 grid(kIntermediate / kFeaturesPerBlock, kRoutes);
  if (columns) {
    routed_gate_up<true><<<grid, kWarpsPerBlock * kWarp, 0, stream>>>(x, expert_ids, packed, rows,
                                                                      columns, out);
  } else {
    routed_gate_up<false><<<grid, kWarpsPerBlock * kWarp, 0, stream>>>(x, expert_ids, packed, rows,
                                                                       nullptr, out);
  }
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
