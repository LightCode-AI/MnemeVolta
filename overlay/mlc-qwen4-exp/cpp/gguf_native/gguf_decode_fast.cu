// SPDX-License-Identifier: Apache-2.0
// The mixed-row GGUF block formulas and IQ4 codebook adapted from gguf_kernels.cu
// are based on llama.cpp's ggml-quants.c and ggml-common.h.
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

#include "gguf_decode_fast.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

#include <limits>

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {
namespace {

constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ bool aligned(const void* p, unsigned bytes) {
  return (reinterpret_cast<uintptr_t>(p) & (bytes - 1)) == 0;
}

__device__ __forceinline__ uint16_t load_le16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float scale_float(uint16_t bits) {
  return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ int signed_byte(unsigned bits) {
  return static_cast<int8_t>(static_cast<uint8_t>(bits));
}

__device__ __forceinline__ float2 activation_pair(unsigned bits) {
  return make_float2(scale_float(bits), scale_float(bits >> 16));
}

// The base and all 34-byte blocks of an even row admit one aligned scale
// load and aligned pairs of quant bytes. Retain byte loads for odd offsets.
template <int Values, bool Aligned>
__device__ __forceinline__ void native_q8_block(const uint8_t* q, const __half* x, int lane,
                                               float (&acc)[Values]) {
  const uint16_t d = Aligned ? *reinterpret_cast<const uint16_t*>(q) : load_le16(q);
  const float s = scale_float(d);
  if constexpr (Values == 2 && Aligned) {
    const auto qs = reinterpret_cast<const uint16_t*>(q + 2)[lane];
    const float2 xs = __half22float2(reinterpret_cast<const __half2*>(x)[lane]);
    acc[0] = fmaf(s * signed_byte(qs), xs.x, acc[0]);
    acc[1] = fmaf(s * signed_byte(qs >> 8), xs.y, acc[1]);
  } else {
    #pragma unroll
    for (int j = 0; j < Values; ++j) {
      const int c = lane * Values + j;
      acc[j] = fmaf(s * signed_byte(q[2 + c]), __half2float(x[c]), acc[j]);
    }
  }
}

template <int FixedK, int Values, bool Aligned, int WarpStride>
__device__ __forceinline__ void dot_native_q8(const uint8_t* q, const __half* x, int k, int lane,
                                             int first, float (&acc)[Values]) {
  constexpr int kUnroll = 4;
  const int blocks = (FixedK ? FixedK : k) / 32;
  int b = first;
  if constexpr (FixedK) {
    static_assert(FixedK % (32 * WarpStride * kUnroll) == 0);
  }
  const int end = FixedK ? blocks : b + (blocks - b) / (WarpStride * kUnroll) *
                                          (WarpStride * kUnroll);
  #pragma unroll 1
  for (; b < end; b += WarpStride * kUnroll) {
    const auto* qb = q + static_cast<std::size_t>(b) * 34;
    const auto* xb = x + b * 32;
    #pragma unroll
    for (int u = 0; u < kUnroll; ++u) {
      native_q8_block<Values, Aligned>(qb + u * WarpStride * 34, xb + u * WarpStride * 32,
                                     lane, acc);
    }
  }
  if constexpr (!FixedK) {
    for (; b < blocks; b += WarpStride) {
      native_q8_block<Values, Aligned>(q + static_cast<std::size_t>(b) * 34, x + b * 32,
                                     lane, acc);
    }
  }
}

template <int FixedK, int Values>
__device__ __forceinline__ void dot_repacked(const uint8_t* q, const uint16_t* d, const __half* x,
                                            int k, int lane, float (&acc)[Values]) {
  static_assert(Values == 4);
  const int blocks = (FixedK ? FixedK : k) / 32;
  #pragma unroll 4
  for (int b = 0; b < blocks; ++b) {
    const auto qs = reinterpret_cast<const uint32_t*>(q + b * 32)[lane];
    const auto xs = reinterpret_cast<const uint2*>(x + b * 32)[lane];
    const float2 x01 = activation_pair(xs.x);
    const float2 x23 = activation_pair(xs.y);
    const float s = scale_float(d[b]);
    acc[0] = fmaf(s * signed_byte(qs), x01.x, acc[0]);
    acc[1] = fmaf(s * signed_byte(qs >> 8), x01.y, acc[1]);
    acc[2] = fmaf(s * signed_byte(qs >> 16), x23.x, acc[2]);
    acc[3] = fmaf(s * signed_byte(qs >> 24), x23.y, acc[3]);
  }
}

__device__ __forceinline__ int iq4_value(unsigned q) {
  // The same IQ4_NL codebook as the generic native GGUF GEMV.
  const unsigned low = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned high = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return signed_byte(__byte_perm(low, high, q & 7));
}

// Cold mixed-row fallback. Group-specialize the packed formats so opting
// into the Q8 fast path need not turn adjacent non-Q8 rows into a scalar decoder.
template <GGMLType Type, int Values, int WarpStride>
__device__ __forceinline__ void dot_other(const uint8_t* row, const __half* x, int k, int lane,
                                         int first, float (&acc)[Values]) {
  if constexpr (Type == kF16 || Type == kBF16 || Type == kF32) {
    for (std::size_t c = first * 32 + lane * Values; c < static_cast<std::size_t>(k);
         c += 32 * WarpStride) {
      #pragma unroll
      for (int j = 0; j < Values; ++j) {
        if (c + j >= static_cast<std::size_t>(k)) break;
        const uint8_t* p = row + (c + j) * (Type == kF32 ? 4 : 2);
        const unsigned lo = load_le16(p);
        float w;
        if constexpr (Type == kF32) {
          w = __uint_as_float(lo | (static_cast<unsigned>(load_le16(p + 2)) << 16u));
        }
        if constexpr (Type == kF16) w = scale_float(lo);
        if constexpr (Type == kBF16) w = __uint_as_float(lo << 16u);
        acc[j] = fmaf(w, __half2float(x[c + j]), acc[j]);
      }
    }
  } else {
    // Compute each group's decoded weight in precisely the generic kernel's
    // order. Unlike the scalar fallback, hoist superblock-wide scale reads.
    constexpr int bytes = Type == kQ4_K   ? 144
                          : Type == kQ5_K ? 176
                          : Type == kQ6_K ? 210
                                          : 136;
    if (k % 256) {
      acc[0] = __int_as_float(0x7fc00000);
      return;
    }
    for (int i = 0; i < k / 256; ++i, row += bytes, x += 256) {
      const float d = scale_float(load_le16(row + (Type == kQ6_K ? 208 : 0)));
      const float dm = Type == kQ4_K || Type == kQ5_K ? scale_float(load_le16(row + 2)) : 0.0f;
      const unsigned hi = Type == kIQ4_XS ? load_le16(row + 2) : 0;
      #pragma unroll
      for (int g = 0; g < 8; g += WarpStride) {
        const int group = g + first;
        #pragma unroll
        for (int j = 0; j < Values; ++j) {
          const int l = lane * Values + j;
          float w;
          if constexpr (Type == kQ4_K || Type == kQ5_K) {
            const uint8_t* s = row + 4;
            const int scale = group < 4 ? s[group] & 63
                                        : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
            const int min = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
            const uint8_t lo = row[(Type == kQ5_K ? 48 : 16) + (group >> 1) * 32 + l];
            int q = (lo >> ((group & 1) * 4)) & 15;
            if constexpr (Type == kQ5_K) q |= ((row[16 + l] >> group) & 1) << 4;
            w = (d * scale) * q - dm * min;
          } else if constexpr (Type == kQ6_K) {
            const int h = group >> 2, quarter = group & 3;
            const int low = row[h * 64 + (quarter & 1) * 32 + l];
            const int high = row[128 + h * 32 + l];
            const int q = (((low >> ((quarter >> 1) * 4)) & 15) |
                           (((high >> (quarter * 2)) & 3) << 4)) - 32;
            w = (d * signed_byte(row[192 + group * 2 + l / 16])) * q;
          } else {
            static_assert(Type == kIQ4_XS);
            const int low = (row[4 + (group >> 1)] >> ((group & 1) * 4)) & 15;
            const int sh = (hi >> (group * 2)) & 3;
            const unsigned q = (row[8 + group * 16 + (l & 15)] >> ((l >> 4) * 4)) & 15;
            w = (d * ((low | (sh << 4)) - 32)) * iq4_value(q);
          }
          acc[j] = fmaf(w, __half2float(x[group * 32 + l]), acc[j]);
        }
      }
    }
  }
}

template <int Values, int WarpStride>
__device__ __forceinline__ void dot_mixed(int type, const uint8_t* q, const __half* x, int k,
                                         int lane, int first, float (&acc)[Values]) {
  switch (type) {
    case kF32: return dot_other<kF32, Values, WarpStride>(q, x, k, lane, first, acc);
    case kF16: return dot_other<kF16, Values, WarpStride>(q, x, k, lane, first, acc);
    case kBF16: return dot_other<kBF16, Values, WarpStride>(q, x, k, lane, first, acc);
    case kQ4_K: return dot_other<kQ4_K, Values, WarpStride>(q, x, k, lane, first, acc);
    case kQ5_K: return dot_other<kQ5_K, Values, WarpStride>(q, x, k, lane, first, acc);
    case kQ6_K: return dot_other<kQ6_K, Values, WarpStride>(q, x, k, lane, first, acc);
    case kIQ4_XS: return dot_other<kIQ4_XS, Values, WarpStride>(q, x, k, lane, first, acc);
    default: acc[0] = __int_as_float(0x7fc00000);
  }
}

template <int FixedK, int Values, int WarpStride, bool Repacked = false>
__device__ __forceinline__ void row_dot(const __half* x, const uint8_t* packed, int2 desc,
                                        const uint8_t* quants, const uint16_t* scales, int k,
                                        int lane, int warp, float (&acc)[Values]) {
  if (desc.x < 0) {
    acc[0] = __int_as_float(0x7fc00000);
    return;
  }
  const auto* row = packed + desc.x;
  if (desc.y != kQ8_0) return dot_mixed<Values, WarpStride>(desc.y, row, x, k, lane, warp, acc);
  if (!FixedK && k % 32) {
    acc[0] = __int_as_float(0x7fc00000);
    return;
  }
  if constexpr (Repacked) {
    dot_repacked<FixedK, Values>(quants, scales, x, k, lane, acc);
  } else if (aligned(row, 2) && (Values == 1 || aligned(x, 4))) {
    dot_native_q8<FixedK, Values, true, WarpStride>(row, x, k, lane, warp, acc);
  } else {
    dot_native_q8<FixedK, Values, false, WarpStride>(row, x, k, lane, warp, acc);
  }
}

template <int FixedK, int Lanes, bool Repacked = false>
__global__ void exact_project(const __half* x, const uint8_t* packed, const int32_t* rows,
                              int n, int k, const uint8_t* repacked, __half* out) {
  constexpr int kValues = 32 / Lanes;
  const unsigned r = blockIdx.x * (blockDim.x / Lanes) + threadIdx.x / Lanes;
  if (r >= static_cast<unsigned>(n)) return;
  const int lane = threadIdx.x % Lanes;
  const int warp_lane = threadIdx.x & 31;
  const unsigned mask = (kFullWarp >> (32 - Lanes)) << (warp_lane - lane);
  const int2 desc = make_int2(rows[static_cast<std::size_t>(r) * 2],
                             rows[static_cast<std::size_t>(r) * 2 + 1]);
  const uint8_t* quant = nullptr;
  const uint16_t* scales = nullptr;
  if constexpr (Repacked) {
    quant = repacked + static_cast<std::size_t>(r) * k;
    scales = reinterpret_cast<const uint16_t*>(repacked + static_cast<std::size_t>(n) * k) +
             static_cast<std::size_t>(r) * (k / 32);
  }
  float acc[kValues] = {};
  row_dot<FixedK, kValues, 1, Repacked>(x, packed, desc, quant, scales, k, lane, 0, acc);
  // Each register corresponds to one original lane. Reduce between physical
  // threads first (original deltas 16..Values), then finish that same tree
  // locally (smaller deltas). No addition or reassociation in the block loop.
  #pragma unroll
  for (int delta = Lanes / 2; delta; delta >>= 1) {
    #pragma unroll
    for (int j = 0; j < kValues; ++j) acc[j] += __shfl_down_sync(mask, acc[j], delta, Lanes);
  }
  if (lane == 0) {
    #pragma unroll
    for (int delta = kValues / 2; delta; delta >>= 1) {
      #pragma unroll
      for (int j = 0; j < delta; ++j) acc[j] += acc[j + delta];
    }
    out[r] = __float2half_rn(acc[0]);
  }
}

template <int FixedK>
__global__ void wide_split4_project(const __half* x, const uint8_t* packed, const int32_t* rows,
                                    int k, __half* out) {
  const int r = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  __shared__ float sums[4];
  const int2 desc = make_int2(rows[static_cast<std::size_t>(r) * 2],
                             rows[static_cast<std::size_t>(r) * 2 + 1]);
  float acc[1] = {};
  row_dot<FixedK, 1, 4>(x, packed, desc, nullptr, nullptr, k, lane, warp, acc);
  #pragma unroll
  for (int d = 16; d; d >>= 1) acc[0] += __shfl_down_sync(kFullWarp, acc[0], d);
  if (lane == 0) sums[warp] = acc[0];
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sum += sums[i];
    out[r] = __float2half_rn(sum);
  }
}

// Copy a row without ever modifying the native bytes. Layout stays row-major
// within both planes; separating scale bits lets every 32-byte quant block
// start at an aligned address and use vector loads without cross-block reads.
__global__ void repack_q8(const uint8_t* packed, const int32_t* rows, int n, int k,
                          uint8_t* repacked) {
  const int r = blockIdx.x;
  const auto* desc = rows + static_cast<std::size_t>(r) * 2;
  if (desc[0] < 0 || desc[1] != kQ8_0) return;
  auto* quants = repacked + static_cast<std::size_t>(r) * k;
  auto* scales = reinterpret_cast<uint16_t*>(repacked + static_cast<std::size_t>(n) * k) +
                 static_cast<std::size_t>(r) * (k / 32);
  const auto* src = packed + desc[0];
  for (std::size_t j = threadIdx.x; j < static_cast<std::size_t>(k); j += blockDim.x) {
    const auto* b = src + (j / 32) * 34;
    const int lane = j & 31;
    quants[j] = b[2 + lane];
    if (lane == 0) scales[j / 32] = load_le16(b);
  }
}

template <int FixedK>
void launch_decode(const __half* x, const uint8_t* packed, const int32_t* rows, int n, int k,
                   const uint8_t* repacked, __half* out, cudaStream_t stream, DecodeFastMode mode) {
  if (repacked) {
    static const bool wide_small_cta = [] {
      const char* opt = std::getenv("MLC_NATIVE_Q8_MHC_SOA_SMALL_CTA");
      return opt && std::strcmp(opt, "1") == 0;
    }();
    if (wide_small_cta && n <= 512 && k == 8192) {
      // More CTAs for the few-output mHC matrix; the eight-lane dot and
      // original 32-component accumulation/reduction tree are unchanged.
      constexpr int threads = 32;
      exact_project<FixedK, 8, true><<<1 + (n - 1) / (threads / 8), threads, 0, stream>>>(
          x, packed, rows, n, k, repacked, out);
      return;
    }
    constexpr int threads = 128;
    exact_project<FixedK, 8, true><<<1 + (n - 1) / (threads / 8), threads, 0, stream>>>(
        x, packed, rows, n, k, repacked, out);
  } else if (mode == DecodeFastMode::kWideSplit4) {
    wide_split4_project<FixedK><<<n, 128, 0, stream>>>(x, packed, rows, k, out);
  } else if (mode == DecodeFastMode::kExactPair ||
             (mode == DecodeFastMode::kExact && n >= 512 && k % 32 == 0)) {
    constexpr int threads = 128;
    exact_project<FixedK, 16><<<1 + (n - 1) / (threads / 16), threads, 0, stream>>>(
        x, packed, rows, n, k, nullptr, out);
  } else {
    const int threads = n < 512 ? 32 : 128;
    exact_project<FixedK, 32><<<1 + (n - 1) / (threads / 32), threads, 0, stream>>>(
        x, packed, rows, n, k, nullptr, out);
  }
}

cudaError_t decode(const __half* x, const uint8_t* packed, const int32_t* rows, int n, int k,
                   const uint8_t* repacked, __half* out, cudaStream_t stream, DecodeFastMode mode) {
  if (!x || !packed || !rows || !out || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (k == 256 && mode == DecodeFastMode::kExactPair && !repacked) {
    // Only the 16-lane shape was selected for K=256. Keep the generic
    // split4 loop for that width: it cannot unroll four groups per warp.
    exact_project<256, 16><<<1 + (n - 1) / 8, 128, 0, stream>>>(x, packed, rows, n, k, nullptr, out);
  } else if (k == 2048) {
    launch_decode<2048>(x, packed, rows, n, k, repacked, out, stream, mode);
  } else if (k == 8192) {
    launch_decode<8192>(x, packed, rows, n, k, repacked, out, stream, mode);
  } else {
    launch_decode<0>(x, packed, rows, n, k, repacked, out, stream, mode);
  }
  return cudaGetLastError();
}

bool valid_repack(int n, int k, const void* buf, std::size_t bytes) {
  const auto needed = decode_fast_q8_repack_size(n, k);
  return buf && reinterpret_cast<uintptr_t>(buf) % 4 == 0 && needed && bytes >= needed;
}

}  // namespace

cudaError_t decode_fast(const __half* x, const uint8_t* packed, const int32_t* rows, int n, int k,
                        __half* out, cudaStream_t stream, DecodeFastMode mode) {
  switch (mode) {
    case DecodeFastMode::kExact:
    case DecodeFastMode::kExactWarp:
    case DecodeFastMode::kExactPair: break;
    case DecodeFastMode::kWideSplit4:
      if (k <= 0 || k % 256 != 0) return cudaErrorInvalidValue;
      break;
    default: return cudaErrorInvalidValue;
  }
  return decode(x, packed, rows, n, k, nullptr, out, stream, mode);
}

std::size_t decode_fast_q8_repack_size(int n, int k) {
  if (n <= 0 || k <= 0 || k % 32 != 0) return 0;
  const std::size_t row_bytes = static_cast<std::size_t>(k / 32) * 34;
  if (static_cast<std::size_t>(n) > std::numeric_limits<std::size_t>::max() / row_bytes) return 0;
  return row_bytes * n;
}

cudaError_t decode_fast_q8_repack(const uint8_t* packed, const int32_t* rows, int n, int k,
                                  uint8_t* repacked, std::size_t repacked_bytes,
                                  cudaStream_t stream) {
  if (!packed || !rows || packed == repacked || !valid_repack(n, k, repacked, repacked_bytes)) {
    return cudaErrorInvalidValue;
  }
  repack_q8<<<n, 128, 0, stream>>>(packed, rows, n, k, repacked);
  return cudaGetLastError();
}

cudaError_t decode_fast_repacked(const __half* x, const uint8_t* packed, const int32_t* rows,
                                 int n, int k, const uint8_t* repacked,
                                 std::size_t repacked_bytes, __half* out, cudaStream_t stream) {
  if (!repacked) return decode_fast(x, packed, rows, n, k, out, stream);
  if (packed == repacked || !valid_repack(n, k, repacked, repacked_bytes)) {
    return cudaErrorInvalidValue;
  }
  if (reinterpret_cast<uintptr_t>(x) % 8 != 0) repacked = nullptr;
  return decode(x, packed, rows, n, k, repacked, out, stream, DecodeFastMode::kExact);
}

}  // namespace mlc::llm::gguf_native
