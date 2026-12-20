// SPDX-License-Identifier: Apache-2.0
// The GGUF block formulas and IQ4 codebook below are based on llama.cpp's ggml-quants.c
// and ggml-common.h (https://github.com/ggml-org/llama.cpp/tree/master/ggml/src).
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

#include "gguf_kernels.h"
#include "mhc_down_v2.h"
#include "dense8.cuh"
#include "bf8.cuh"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kWarp = 32;
constexpr int kWeightRows = 4;
constexpr int kGatherThreads = 128;
constexpr unsigned kFullWarp = 0xffffffffu;

// Use byte-addressed loads: a packed row need not be aligned like a host C struct.
__device__ __forceinline__ uint16_t u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0] | (static_cast<unsigned>(p[1]) << 8));
}

__device__ __forceinline__ float f16(const uint8_t* p) {
  return __half2float(__ushort_as_half(u16(p)));
}

__device__ __forceinline__ int s8(uint8_t x) { return static_cast<int8_t>(x); }

__device__ __forceinline__ float invalid_value() { return __int_as_float(0x7fc00000); }

__device__ __forceinline__ int iq4_value(unsigned q) {
  // IQ4_NL codebook: {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}.
  // Keep the sixteen entries in registers; a divergent constant-memory lookup serializes.
  const unsigned low = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned high = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return s8(static_cast<uint8_t>(__byte_perm(low, high, q & 7)));
}

template <GGMLType Type>
__device__ __forceinline__ float decode(const uint8_t* row, int col) {
  if constexpr (Type == kF32) {
    const uint8_t* p = row + static_cast<std::size_t>(col) * 4;
    return __uint_as_float(u16(p) | (static_cast<unsigned>(u16(p + 2)) << 16));
  } else if constexpr (Type == kF16) {
    return f16(row + static_cast<std::size_t>(col) * 2);
  } else if constexpr (Type == kBF16) {
    return __uint_as_float(static_cast<unsigned>(u16(row + static_cast<std::size_t>(col) * 2))
                           << 16);
  } else if constexpr (Type == kQ8_0) {
    const uint8_t* p = row + static_cast<std::size_t>(col >> 5) * 34;
    return f16(p) * s8(p[2 + (col & 31)]);
  } else if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int bytes = Type == kQ4_K ? 144 : 176;
    constexpr int low_offset = Type == kQ4_K ? 16 : 48;
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * bytes;
    const int group = (col >> 5) & 7;
    const int lane = col & 31;
    const uint8_t* scales = p + 4;
    const int scale = group < 4 ? scales[group] & 63
                                : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
    const int minimum = group < 4 ? scales[group + 4] & 63
                                  : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
    const uint8_t low = p[low_offset + (group >> 1) * 32 + lane];
    int q = (low >> ((group & 1) * 4)) & 15;
    if constexpr (Type == kQ5_K) {
      q |= ((p[16 + lane] >> group) & 1) << 4;
    }
    return (f16(p) * scale) * q - f16(p + 2) * minimum;
  } else if constexpr (Type == kQ6_K) {
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * 210;
    const int half = (col >> 7) & 1;
    const int quarter = (col >> 5) & 3;
    const int lane = col & 31;
    const uint8_t low = p[half * 64 + (quarter & 1) * 32 + lane];
    const uint8_t high = p[128 + half * 32 + lane];
    const int q = (((low >> ((quarter >> 1) * 4)) & 15) | (((high >> (quarter * 2)) & 3) << 4))
                  - 32;
    return f16(p + 208) * s8(p[192 + ((col >> 4) & 15)]) * q;
  } else {
    static_assert(Type == kIQ4_XS);
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * 136;
    const int group = (col >> 5) & 7;
    const int low = (p[4 + (group >> 1)] >> ((group & 1) * 4)) & 15;
    const int high = (u16(p + 2) >> (group * 2)) & 3;
    const uint8_t quants = p[8 + group * 16 + (col & 15)];
    const unsigned q = (quants >> (((col >> 4) & 1) * 4)) & 15;
    return (f16(p) * ((low | (high << 4)) - 32)) * iq4_value(q);
  }
}

template <GGMLType Type>
__device__ __forceinline__ bool valid_k(int k) {
  if constexpr (Type == kF16 || Type == kBF16 || Type == kF32) return true;
  if constexpr (Type == kQ8_0) return k % 32 == 0;
  return k % 256 == 0;
}

template <bool Permuted>
__device__ __forceinline__ int logical_col(const int32_t* columns, int col) {
  if constexpr (Permuted) return columns[col];
  return col;
}

template <int TileM, bool Permuted>
__device__ __forceinline__ void accumulate(float w, const int32_t* columns, const __half* x,
                                           int col, int k, int tokens, float (&acc)[TileM]) {
  const int x_col = logical_col<Permuted>(columns, col);
  #pragma unroll
  for (int t = 0; t < TileM; ++t) {
    if (t < tokens) {
      acc[t] = fmaf(w, __half2float(x[static_cast<std::size_t>(t) * k + x_col]), acc[t]);
    }
  }
}

template <GGMLType Type, int TileM, bool Permuted>
__device__ __forceinline__ void dot(const uint8_t* row, const int32_t* columns, const __half* x,
                                    int k, int tokens, int lane, float (&acc)[TileM]) {
  if (!valid_k<Type>(k)) {
    #pragma unroll
    for (int t = 0; t < TileM; ++t) acc[t] = invalid_value();
    return;
  }
  if constexpr (Type == kQ8_0) {
    // Advance the packed block pointer, rather than recomputing a widened
    // byte address and block index for every scalar element. The unroll
    // retains exactly the original per-lane accumulator order.
    int b = 0;
    for (; b + 3 < k / 32; b += 4, row += 4 * 34) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint8_t* block = row + j * 34;
        const float w = f16(block) * s8(block[2 + lane]);
        accumulate<TileM, Permuted>(w, columns, x, (b + j) * 32 + lane, k, tokens, acc);
      }
    }
    for (; b < k / 32; ++b, row += 34) {
      const float w = f16(row) * s8(row[2 + lane]);
      accumulate<TileM, Permuted>(w, columns, x, b * 32 + lane, k, tokens, acc);
    }
  } else if constexpr (Type == kIQ4_XS) {
    const int nibble_shift = (lane >> 4) * 4;
    for (int b = 0; b < k / 256; ++b, row += 136) {
      const float d = f16(row);
      const unsigned scale_hi = u16(row + 2);
      #pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int low = (row[4 + (g >> 1)] >> ((g & 1) * 4)) & 15;
        const int hi = (scale_hi >> (g * 2)) & 3;
        const int q = (row[8 + g * 16 + (lane & 15)] >> nibble_shift) & 15;
        const float w = (d * ((low | (hi << 4)) - 32)) * iq4_value(q);
        accumulate<TileM, Permuted>(w, columns, x, b * 256 + g * 32 + lane, k, tokens, acc);
      }
    }
  } else if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int bytes = Type == kQ4_K ? 144 : 176;
    constexpr int low_offset = Type == kQ4_K ? 16 : 48;
    // Hold the superblock scales and this lane's packed quants across the groups that use them.
    // The traversal and FP32 accumulation order are the same as the scalar element decoder.
    for (int i = 0; i < k / 256; ++i, row += bytes) {
      const float d = f16(row), dm = f16(row + 2);
      const int high = Type == kQ5_K ? row[16 + lane] : 0;
      #pragma unroll
      for (int pair = 0; pair < 4; ++pair) {
        const int low = row[low_offset + pair * 32 + lane];
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
          const int group = 2 * pair + j;
          const auto* s = row + 4;
          const int scale = group < 4 ? s[group] & 63
                                      : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
          const int minimum = group < 4 ? s[group + 4] & 63
                                        : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
          const int q = ((low >> (j * 4)) & 15) | (((high >> group) & 1) << 4);
          const float w = (d * scale) * q - dm * minimum;
          accumulate<TileM, Permuted>(w, columns, x, i * 256 + group * 32 + lane, k, tokens, acc);
        }
      }
    }
  } else if constexpr (Type == kQ6_K) {
    for (int i = 0; i < k / 256; ++i, row += 210) {
      const float d = f16(row + 208);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int lo0 = row[h * 64 + lane], lo1 = row[h * 64 + 32 + lane];
        const int hi = row[128 + h * 32 + lane];
        #pragma unroll
        for (int qtr = 0; qtr < 4; ++qtr) {
          const int low = qtr % 2 == 0 ? lo0 : lo1;
          const int q = (((low >> (qtr / 2 * 4)) & 15) | (((hi >> (qtr * 2)) & 3) << 4)) - 32;
          const float w = (d * s8(row[192 + h * 8 + qtr * 2 + lane / 16])) * q;
          accumulate<TileM, Permuted>(w, columns, x, i * 256 + h * 128 + qtr * 32 + lane, k,
                                      tokens, acc);
        }
      }
    }
  } else {
    for (std::size_t j = lane; j < static_cast<std::size_t>(k); j += kWarp) {
      const int col = static_cast<int>(j);
      accumulate<TileM, Permuted>(decode<Type>(row, col), columns, x, col, k, tokens, acc);
    }
  }
}

template <int TileM, bool Permuted>
__device__ __forceinline__ void dot_row(const uint8_t* packed, const int32_t* desc,
                                        const int32_t* columns, const __half* x,
                                        int k, int tokens, int lane, float (&acc)[TileM]) {
  // Descriptor and type are warp-uniform. Dispatch once per output row, not per element.
  const int offset = desc != nullptr ? desc[0] : -1;
  if (offset >= 0) {
    const uint8_t* row = packed + offset;
    switch (desc[1]) {
      case kF32: dot<kF32, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kF16: dot<kF16, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kBF16: dot<kBF16, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kQ8_0: dot<kQ8_0, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kQ4_K: dot<kQ4_K, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kQ5_K: dot<kQ5_K, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kQ6_K: dot<kQ6_K, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      case kIQ4_XS: dot<kIQ4_XS, TileM, Permuted>(row, columns, x, k, tokens, lane, acc); break;
      default:
        #pragma unroll
        for (int t = 0; t < TileM; ++t) acc[t] = invalid_value();
    }
  } else {
    #pragma unroll
    for (int t = 0; t < TileM; ++t) acc[t] = invalid_value();
  }
}

template <int TileM, bool Permuted>
__device__ __forceinline__ void project_row(const uint8_t* packed, const int32_t* desc,
                                            const int32_t* columns, const __half* x, __half* out,
                                            int n, int k, int tokens, int lane) {
  float acc[TileM] = {};
  dot_row<TileM, Permuted>(packed, desc, columns, x, k, tokens, lane, acc);
  #pragma unroll
  for (int t = 0; t < TileM; ++t) {
    if (t < tokens) {
      float sum = acc[t];
      #pragma unroll
      for (int delta = kWarp / 2; delta > 0; delta /= 2) {
        sum += __shfl_down_sync(kFullWarp, sum, delta);
      }
      if (lane == 0) out[static_cast<std::size_t>(t) * n] = __float2half_rn(sum);
    }
  }
}

template <bool Permuted>
__global__ void MhcUpMix(const __half* act, const __half* normed, const uint8_t* packed,
                          const int32_t* rows, const int32_t* columns, __half* out) {
  const int feature = blockIdx.x;
  const int lane = threadIdx.x & 31;
  const int stream_id = threadIdx.x / 32;
  constexpr int kHidden = 2048;
  const int row = stream_id * kHidden + feature;
  __shared__ __half sigmoid[4];
  float acc[1] = {};
  dot_row<1, Permuted>(packed, rows + row * 2, columns, act, 256, 1, lane, acc);
  #pragma unroll
  for (int d = 16; d; d >>= 1) acc[0] += __shfl_down_sync(kFullWarp, acc[0], d);
  if (lane == 0) {
    const __half one = __float2half_rn(1.f);
    sigmoid[stream_id] = one / (one + hexp(-__float2half_rn(acc[0])));
  }
  __syncthreads();
  // Confirmed from the original SM70 SASS: one HMUL, three HFMA and
  // a final HMUL. Match the left-fold and projection rounding boundaries.
  if (threadIdx.x == 0) {
    __half sum = __hmul(sigmoid[0], normed[feature]);
    #pragma unroll
    for (int c = 1; c < 4; ++c) {
      sum = __hfma(sigmoid[c], normed[c * kHidden + feature], sum);
    }
    out[feature] = __hmul(sum, __float2half_rn(.25f));
  }
}

enum class Route { kDense, kExpertIds, kIndptr };

template <int TileM, Route Routing, bool Permuted>
__global__ void project(const __half* x, const int32_t* routing, const uint8_t* packed,
                        const int32_t* rows, const int32_t* columns, int m, int e, int n, int k,
                        int x_rows, int64_t tile_count, __half* out) {
  const int lane = threadIdx.x & (kWarp - 1);
  const int r = blockIdx.x * kWeightRows + threadIdx.x / kWarp;
  // Warp-uniform; only complete warps take part in each dot's reduction.
  if (r >= n) return;
  for (int64_t tile = blockIdx.y; tile < tile_count; tile += gridDim.y) {
    int begin, end, expert = 0;
    if constexpr (Routing == Route::kIndptr) {
      // A per-expert tile range lets a warp reuse each decoded weight across up to TileM
      // routed tokens. For TileM>1 reserve one virtual tile per expert to accommodate
      // unaligned starts; skip virtual entries after reading each expert's true range.
      int low = 0;
      int high = e;
      while (high - low > 1) {
        const int mid = low + (high - low) / 2;
        const int64_t start = static_cast<int64_t>(routing[mid]) / TileM + (TileM > 1 ? mid : 0);
        if (start <= tile) low = mid;
        else high = mid;
      }
      expert = low;
      const int first = routing[expert];
      end = routing[expert + 1];
      const int64_t start = static_cast<int64_t>(first) / TileM + (TileM > 1 ? expert : 0);
      const int64_t pos = first + (tile - start) * TileM;
      if (first < 0 || end > m || pos < first || pos >= end) continue;
      begin = static_cast<int>(pos);
    } else {
      begin = static_cast<int>(tile * TileM);
      end = m;
      if constexpr (Routing == Route::kExpertIds) {
        static_assert(TileM == 1);
        expert = routing[begin];
      }
    }
    const int tokens = min(TileM, end - begin);
    const std::size_t x_row = Routing == Route::kExpertIds && x_rows == 1 ? 0 : begin;
    const __half* x_tile = x + x_row * k;
    __half* out_tile = out + static_cast<std::size_t>(begin) * n + r;
    const int32_t* desc = nullptr;
    if (expert >= 0 && expert < e) {
      desc = rows + (static_cast<std::size_t>(expert) * n + r) * 2;
    }
    project_row<TileM, Permuted>(packed, desc, columns, x_tile, out_tile, n, k, tokens, lane);
  }
}

template <GGMLType Type, bool Permuted>
__device__ __forceinline__ void gather_row(const uint8_t* row, const int32_t* columns,
                                           int k, __half* out) {
  const bool good = valid_k<Type>(k);
  for (std::size_t j = threadIdx.x; j < static_cast<std::size_t>(k); j += blockDim.x) {
    const int col = static_cast<int>(j);
    out[logical_col<Permuted>(columns, col)] =
        __float2half_rn(good ? decode<Type>(row, col) : invalid_value());
  }
}

template <bool Permuted, bool Sharded = false>
__global__ void gather(const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                       const int32_t* columns, int n, int k, __half* out, int first = 0) {
  const int id = ids[blockIdx.x];
  __half* out_row = out + static_cast<std::size_t>(blockIdx.x) * k;
  if constexpr (Sharded) {
    if (id < first || id >= first + n || id >= 248077) {
      const auto value = __float2half_rn(unsigned(id) < 248077u ? 0.f : invalid_value());
      for (int j = threadIdx.x; j < k; j += blockDim.x) out_row[j] = value;
      return;
    }
  }
  const int r = id - first;
  if (r >= 0 && r < n) {
    const int32_t* desc = rows + static_cast<std::size_t>(r) * 2;
    if (desc[0] >= 0) {
      const uint8_t* row = packed + desc[0];
      // Host-mapped Q5_K embedding: transfer each 176-byte block only
      // once, rather than refetching each scale and code across PCIe.
      if (!Permuted && k == 2048 && desc[1] == kQ5_K && !(uintptr_t(row) & 15)) {
        __shared__ uint4 cache[88];  // 8 superblocks, 11 aligned vectors each
        if (threadIdx.x < 88) cache[threadIdx.x] = reinterpret_cast<const uint4*>(row)[threadIdx.x];
        __syncthreads();
        return gather_row<kQ5_K, false>(reinterpret_cast<const uint8_t*>(cache), nullptr, k, out_row);
      }
      // Stage all 136 vectors; the gather block has only 128 threads.
      if (!Permuted && k == 2048 && desc[1] == kQ8_0 && !(uintptr_t(row) & 15)) {
        __shared__ uint4 q8_cache[136];
        for (int i=threadIdx.x; i<136; i+=blockDim.x)
          q8_cache[i] = reinterpret_cast<const uint4*>(row)[i];
        __syncthreads();
        return gather_row<kQ8_0, false>(reinterpret_cast<const uint8_t*>(q8_cache), nullptr, k, out_row);
      }
      switch (desc[1]) {
        case kF32: return gather_row<kF32, Permuted>(row, columns, k, out_row);
        case kF16: return gather_row<kF16, Permuted>(row, columns, k, out_row);
        case kBF16: return gather_row<kBF16, Permuted>(row, columns, k, out_row);
        case kQ8_0: return gather_row<kQ8_0, Permuted>(row, columns, k, out_row);
        case kQ4_K: return gather_row<kQ4_K, Permuted>(row, columns, k, out_row);
        case kQ5_K: return gather_row<kQ5_K, Permuted>(row, columns, k, out_row);
        case kQ6_K: return gather_row<kQ6_K, Permuted>(row, columns, k, out_row);
        case kIQ4_XS: return gather_row<kIQ4_XS, Permuted>(row, columns, k, out_row);
      }
    }
  }
  for (std::size_t j = threadIdx.x; j < static_cast<std::size_t>(k); j += blockDim.x) {
    out_row[j] = __float2half_rn(invalid_value());
  }
}

template <int TileM, Route Routing>
cudaError_t launch_project(const __half* x, const int32_t* routing, const uint8_t* packed,
                           const int32_t* rows, const int32_t* columns, int m, int e, int n, int k,
                           int x_rows, __half* out, cudaStream_t stream) {
  const int64_t tile_count = Routing == Route::kIndptr && TileM > 1
                                 ? static_cast<int64_t>(m) / TileM + e
                                 : 1 + (m - 1) / TileM;
  const dim3 grid(1 + (n - 1) / kWeightRows, tile_count < 65535 ? tile_count : 65535);
  if (columns != nullptr) {
    project<TileM, Routing, true><<<grid, kWarp * kWeightRows, 0, stream>>>(
        x, routing, packed, rows, columns, m, e, n, k, x_rows, tile_count, out);
  } else {
    project<TileM, Routing, false><<<grid, kWarp * kWeightRows, 0, stream>>>(
        x, routing, packed, rows, nullptr, m, e, n, k, x_rows, tile_count, out);
  }
  return cudaGetLastError();
}

// The HC down/inject projections are short and wide (260 x 8192). The
// generic four-output CTA leaves some SMs idle with only one long dot per
// warp. One-CTA-per-row also gives the exact one-warp variant more CTAs.
template <int Depth>
__device__ __forceinline__ float pipeline_q8_8192(const uint8_t* row, const __half* x, int lane) {
  // Only 260 warps in this entire launch. Issue several independent HBM
  // loads before consuming a group, but keep just one FMA chain per lane.
  static_assert(256 % Depth == 0);
  float acc = 0.0f;
  #pragma unroll 1
  for (int base = 0; base < 256; base += Depth) {
    const auto* tile = row + base * 34;
    const auto* input = x + base * 32 + lane;
    __half scales[Depth], values[Depth];
    int8_t quants[Depth];
    #pragma unroll
    for (int j = 0; j < Depth; ++j) {
      scales[j] = *reinterpret_cast<const __half*>(tile + j * 34);
      quants[j] = static_cast<int8_t>(tile[j * 34 + 2 + lane]);
      values[j] = input[j * 32];
    }
    #pragma unroll
    for (int j = 0; j < Depth; ++j) {
      acc = __fmaf_rn(__half2float(scales[j]) * quants[j], __half2float(values[j]), acc);
    }
  }
  return acc;
}

template <int Threads, bool Silu = false, bool Permuted = false, int Depth = 0>
__global__ void project_wide_single(const __half* x, const uint8_t* packed,
                                     const int32_t* rows, int k, __half* out,
                                     __half* raw_inject = nullptr, const int32_t* columns = nullptr) {
  constexpr int kThreadsPerWarp = 32;
  constexpr int kWarpsPerRow = Threads / kThreadsPerWarp;
  const int lane = threadIdx.x % kThreadsPerWarp;
  const int warp = threadIdx.x / kThreadsPerWarp;
  __shared__ float sums[kWarpsPerRow];
  const int32_t* desc = rows + static_cast<size_t>(blockIdx.x) * 2;
  float acc = 0.0f;
  if (Depth && !Permuted && Threads == 32 && k == 8192 && desc[0] >= 0 &&
      desc[1] == kQ8_0 && !(reinterpret_cast<uintptr_t>(packed + desc[0]) & 1)) {
    if constexpr (Depth > 0) acc = pipeline_q8_8192<Depth>(packed + desc[0], x, lane);
  } else if (desc[0] >= 0 && desc[1] == kQ8_0) {
    const uint8_t* row = packed + desc[0];
    int b = warp;
    for (; b + 3 * kWarpsPerRow < k / kThreadsPerWarp; b += 4 * kWarpsPerRow) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int group = b + j * kWarpsPerRow;
        const uint8_t* q = row + static_cast<size_t>(group) * 34;
        const float w = f16(q) * s8(q[2 + lane]);
        const int jcol = group * kThreadsPerWarp + lane;
        acc = fmaf(w, __half2float(x[logical_col<Permuted>(columns, jcol)]), acc);
      }
    }
    for (; b < k / kThreadsPerWarp; b += kWarpsPerRow) {
      const uint8_t* q = row + static_cast<size_t>(b) * 34;
      const float w = f16(q) * s8(q[2 + lane]);
      const int jcol = b * kThreadsPerWarp + lane;
      acc = fmaf(w, __half2float(x[logical_col<Permuted>(columns, jcol)]), acc);
    }
  } else {
    // The shape predicate is generic, so don't assume every checkpoint's
    // corresponding modules contain Q8_0. Keep every supported row type.
    const uint8_t* row = packed + (desc[0] >= 0 ? desc[0] : 0);
    for (int j = threadIdx.x; j < k; j += Threads) {
      float w;
      if (desc[0] < 0) {
        w = invalid_value();
      } else {
        switch (desc[1]) {
          case kF32: w = decode<kF32>(row, j); break;
          case kF16: w = decode<kF16>(row, j); break;
          case kBF16: w = decode<kBF16>(row, j); break;
          case kQ4_K: w = decode<kQ4_K>(row, j); break;
          case kQ5_K: w = decode<kQ5_K>(row, j); break;
          case kQ6_K: w = decode<kQ6_K>(row, j); break;
          case kIQ4_XS: w = decode<kIQ4_XS>(row, j); break;
          default: w = invalid_value();
        }
      }
      acc = fmaf(w, __half2float(x[logical_col<Permuted>(columns, j)]), acc);
    }
  }
  #pragma unroll
  for (int d = 16; d > 0; d >>= 1) acc += __shfl_down_sync(kFullWarp, acc, d);
  if constexpr (kWarpsPerRow == 1) {
    // Match the original final shuffle reduction without adding an extra zero.
    if (lane == 0) {
      const __half p = __float2half_rn(acc);
      if constexpr (Silu) {
        if (blockIdx.x < 256) {
          const __half one = __float2half_rn(1.f);
          const __half v = p * __float2half_rn(.25f);
          // Match TVM sigmoid lowering in the original half epilogue:
          // preserve the rounding of its exp, add and quotient.
          out[blockIdx.x] = v * (one / (one + hexp(-v)));
        } else {
          raw_inject[blockIdx.x - 256] = p;
        }
      } else out[blockIdx.x] = p;
    }
    return;
  }
  if (lane == 0) sums[warp] = acc;
  __syncthreads();
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < kWarpsPerRow; ++i) sum += sums[i];
    out[blockIdx.x] = __float2half_rn(sum);
  }
}

// A single warp cannot saturate memory with only 260 independent rows in
// flight. Share the loads and dequantization among warps; do NOT split the
// sum. Only the first warp updates the original 32 floating-point chains.
template <int Blocks, int Warps>
__global__ void staged_mhc(const __half* x, const uint8_t* packed, const int32_t* rows, int,
                           __half* out, __half* raw_inject, const int32_t*) {
  static_assert(256 % Blocks == 0 && Blocks % Warps == 0);
  __shared__ float w[Blocks][32];
  __shared__ __half a[Blocks][32];
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int32_t* desc = rows + 2 * blockIdx.x;
  float sum = 0.f;
  if (desc[0] >= 0 && desc[1] == kQ8_0 &&
      !(reinterpret_cast<uintptr_t>(packed + desc[0]) & 1)) {
    const auto* row = packed + desc[0];
    #pragma unroll 1
    for (int base = 0; base < 256; base += Blocks) {
      #pragma unroll
      for (int b = 0; b < Blocks; b += Warps) {
        const int j = base + b + warp;
        const auto* src = row + j * 34;
        w[b + warp][lane] = __half2float(*reinterpret_cast<const __half*>(src)) * s8(src[lane + 2]);
        a[b + warp][lane] = x[j * 32 + lane];
      }
      __syncthreads();
      if (warp == 0) {
        #pragma unroll 32
        for (int j = 0; j < Blocks; ++j) sum = __fmaf_rn(w[j][lane], __half2float(a[j][lane]), sum);
      }
      if (base + Blocks < 256) __syncthreads();
    }
  } else if (warp == 0) {
    float acc[1] = {};
    dot_row<1, false>(packed, desc, nullptr, x, 8192, 1, lane, acc);
    sum = acc[0];
  }
  if (warp) return;
  #pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(kFullWarp, sum, d);
  if (lane == 0) {
    const __half p = __float2half_rn(sum), one = __float2half_rn(1.f);
    if (blockIdx.x < 256) {
      const __half v = p * __float2half_rn(.25f);
      out[blockIdx.x] = v * (one / (one + hexp(-v)));
    } else raw_inject[blockIdx.x - 256] = p;
  }
}

int WideDotThreads() {
  static const int threads = [] {
    const char* value = std::getenv("MLC_NATIVE_WIDE_DOT");
    if (value && std::strcmp(value, "exact") == 0) return 32;
    return value && std::strcmp(value, "1") == 0 ? 128 : 0;
  }();
  return threads;
}

}  // namespace

namespace {
template<int Pitch>
struct Decode8Fallback {
  // The byte-addressed generic path also accepts unaligned descriptors.
  // Check every supported row's exact extent before using the offset.
  __device__ static bool Valid(int2 d,int n) {
    int bytes;
    switch (d.y) {
      case kF32: bytes=8192; break;
      case kF16: case kBF16: bytes=4096; break;
      case kQ8_0: bytes=2176; break;
      case kQ4_K: bytes=144*8; break;
      case kQ5_K: bytes=176*8; break;
      case kQ6_K: bytes=210*8; break;
      case kIQ4_XS: bytes=136*8; break;
      default: return false;
    }
    return d.x>=0 && d.x<=n*Pitch-bytes;
  }
  template<int B,int Rows>
  __device__ static __noinline__ void Run(const __half* x,const uint8_t* packed,
                                         const int2* rows,__half* out,int n,int first) {
    static_assert(B%4==0);
    for(int j=0;j<Rows;++j) {
      const int r=first+j;
      if(!Valid(rows[r],n)) {
        if ((threadIdx.x&31)==0)
          for(int b=0;b<B;++b) out[b*n+r]=__float2half_rn(invalid_value());
        continue;
      }
      for(int b=0;b<B;b+=4) {
        project_row<4,false>(packed,reinterpret_cast<const int32_t*>(rows+r),nullptr,
                             x+2048*b,out+b*n+r,n,2048,4,threadIdx.x&31);
      }
    }
  }
};
}

cudaError_t dense8_bf(const __half* x,const uint8_t* w,const int32_t* desc,int n,
                       __half* y,cudaStream_t stream) {
  if(!x||!w||!desc||!y||(uintptr_t(x)&3)||(uintptr_t(w)&3)||(uintptr_t(desc)&7))
    return cudaErrorInvalidValue;
  const auto* rows=reinterpret_cast<const int2*>(desc);
  using Slow=Decode8Fallback<4096>;
  if (n==640) {
    decode8::BFloat<4,1,256,4,true,Slow><<<dim3(n/16,2),256,0,stream>>>(x,w,rows,y,n);
  } else if (n==2048) {
    decode8::BFloat<4,2,256,8,true,Slow><<<dim3(n/32,2),256,0,stream>>>(x,w,rows,y,n);
  } else if (n==8192) {
    decode8::BFloat<8,2,256,4,true,Slow><<<n/32,256,0,stream>>>(x,w,rows,y,n);
  } else return cudaErrorInvalidValue;
  return cudaGetLastError();
}

cudaError_t dense8_raw(const __half* x,const uint8_t* w,const int32_t* desc,int n,
                        __half* y,cudaStream_t stream) {
  if(!x||!w||!desc||!y||(uintptr_t(x)&3)||(uintptr_t(w)&1)||(uintptr_t(desc)&7))
    return cudaErrorInvalidValue;
  const auto* rows=reinterpret_cast<const int2*>(desc);
  if (n==2048) {
    decode8::Dense<2,4,2,8,128,false,true,Decode8Fallback<2176>><<<dim3(n/16,2),128,0,stream>>>(x,w,rows,y,n);
  } else if(n==6176) {
    decode8::Dense<2,4,2,4,128,false,false,Decode8Fallback<2176>><<<dim3(n/16,2),128,0,stream>>>(x,w,rows,y,n);
  } else if(n==4608 || n==124160 || n==8192) {
    decode8::Dense<2,8,2,4,256,false,true,Decode8Fallback<2176>><<<n/32,256,0,stream>>>(x,w,rows,y,n);
  } else return cudaErrorInvalidValue;
  return cudaGetLastError();
}

cudaError_t linear(const __half* x, const uint8_t* packed, const int32_t* rows,
                   const int32_t* columns, int m, int n, int k, __half* out,
                   cudaStream_t stream) {
  if (m < 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!x || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (m == 1 && n >= 128 && n <= 512 && k >= 4096 && k % 256 == 0 &&
      columns == nullptr) {
    const int threads = WideDotThreads();
    if (threads == 32) {
      project_wide_single<32><<<n, 32, 0, stream>>>(x, packed, rows, k, out);
      return cudaGetLastError();
    }
    if (threads == 128) {
      project_wide_single<128><<<n, 128, 0, stream>>>(x, packed, rows, k, out);
      return cudaGetLastError();
    }
  }
  if (m > 1) {
    return launch_project<4, Route::kDense>(x, nullptr, packed, rows, columns, m, 1, n, k, m,
                                           out, stream);
  }
  return launch_project<1, Route::kDense>(x, nullptr, packed, rows, columns, m, 1, n, k, m,
                                         out, stream);
}

cudaError_t mhc_down_silu(const __half* x, const uint8_t* packed, const int32_t* rows,
                          const int32_t* columns, int n, __half* act, __half* raw_inject,
                          cudaStream_t stream) {
  if (!x || !packed || !rows || !act || (n != 256 && n != 260) ||
      (n == 260 && !raw_inject)) return cudaErrorInvalidValue;
  if (columns) {
    project_wide_single<32, true, true><<<n, 32, 0, stream>>>(
        x, packed, rows, 8192, act, raw_inject, columns);
  } else {
    static const int depth = [] {
      const char* opt = std::getenv("MLC_NATIVE_MHC_PIPELINE");
      if (opt && std::strcmp(opt, "16") == 0) return 16;
      if (opt && std::strcmp(opt, "32") == 0) return 32;
      if (opt && std::strcmp(opt, "64") == 0) return 64;
      if (opt && std::strcmp(opt, "staged") == 0) return -128;
      if (opt && std::strcmp(opt, "wide32") == 0) return -32;
      return 0;
    }();
    if (depth == -32) {
      return mhc_down_v2(x, packed, rows, nullptr, n, act, raw_inject, stream, 6);
    }
    if (depth == -128) {
      staged_mhc<128, 8><<<n, 256, 0, stream>>>(x, packed, rows, 8192, act, raw_inject, nullptr);
      return cudaGetLastError();
    }
    auto kernel = depth == 16 ? project_wide_single<32, true, false, 16>
                : depth == 32 ? project_wide_single<32, true, false, 32>
                : depth == 64 ? project_wide_single<32, true, false, 64>
                              : project_wide_single<32, true>;
    kernel<<<n, 32, 0, stream>>>(x, packed, rows, 8192, act, raw_inject, nullptr);
  }
  return cudaGetLastError();
}

cudaError_t mhc_up_mix(const __half* act, const __half* normed, const uint8_t* packed,
                       const int32_t* rows, const int32_t* columns, __half* out,
                       cudaStream_t stream) {
  if (!act || !normed || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns) MhcUpMix<true><<<2048, 128, 0, stream>>>(act, normed, packed, rows, columns, out);
  else MhcUpMix<false><<<2048, 128, 0, stream>>>(act, normed, packed, rows, nullptr, out);
  return cudaGetLastError();
}

cudaError_t embedding(const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                      const int32_t* columns, int m, int n, int k, __half* out,
                      cudaStream_t stream) {
  if (m < 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns) {
    gather<true><<<m, kGatherThreads, 0, stream>>>(ids, packed, rows, columns, n, k, out);
  } else {
    gather<false><<<m, kGatherThreads, 0, stream>>>(ids, packed, rows, nullptr, n, k, out);
  }
  return cudaGetLastError();
}

cudaError_t embedding_shard(const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                            int batch, int rank, __half* out, cudaStream_t stream) {
  if (!ids || !packed || !rows || !out || (batch != 1 && batch != 2) || unsigned(rank) > 1)
    return cudaErrorInvalidValue;
  gather<false, true><<<batch, kGatherThreads, 0, stream>>>(
      ids, packed, rows, nullptr, 124160, 2048, out, rank * 124160);
  return cudaGetLastError();
}

cudaError_t moe_gemv(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                     const int32_t* rows, const int32_t* columns, int routes, int x_rows,
                     int e, int n, int k, __half* out, cudaStream_t stream) {
  if (routes < 0 || e <= 0 || n <= 0 || k <= 0 || (x_rows != 1 && x_rows != routes)) {
    return cudaErrorInvalidValue;
  }
  if (routes == 0) return cudaSuccess;
  if (!x || !expert_ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  return launch_project<1, Route::kExpertIds>(x, expert_ids, packed, rows, columns, routes, e,
                                             n, k, x_rows, out, stream);
}

cudaError_t moe_group(const __half* x, const int32_t* indptr, const uint8_t* packed,
                      const int32_t* rows, const int32_t* columns, int m, int e, int n,
                      int k, __half* out, cudaStream_t stream) {
  if (m < 0 || e <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!x || !indptr || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (m > 2LL * e) {
    return launch_project<4, Route::kIndptr>(x, indptr, packed, rows, columns, m, e, n, k, m,
                                            out, stream);
  }
  return launch_project<1, Route::kIndptr>(x, indptr, packed, rows, columns, m, e, n, k, m,
                                          out, stream);
}

}  // namespace mlc::llm::gguf_native

// This implementation shares the mixed-format fallback in this TU.
#include "mhc_down_v2.cu"
