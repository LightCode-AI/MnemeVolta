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

#include "gguf_exact_tiled.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kM = 16, kN = 16, kK = 256;
constexpr int kWarpM = 4, kWarpN = 8;
constexpr int kWarps = (kM / kWarpM) * (kN / kWarpN);
constexpr unsigned kAll = 0xffffffffu;
static_assert(kWarps == 8 && kWarpM * kWarpN == 32);

__device__ __forceinline__ unsigned bits16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float half_value(const uint8_t* p) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(bits16(p))));
}

__device__ __forceinline__ int s8(uint8_t x) { return static_cast<int8_t>(x); }

__device__ __forceinline__ int iq4(unsigned q) {
  const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return s8(static_cast<uint8_t>(__byte_perm(a, b, q & 7)));
}

// Each warp decodes two rows for all four compute warps that consume them.
// Aligned Q8_0 blocks have a 34-byte stride: the scale, not the entire block,
// is naturally aligned. The descriptor contract also permits odd row offsets.
template <bool Aligned>
__device__ __forceinline__ void load_q8(const uint8_t* row, int lane, float* dst) {
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const auto* p = row + g * 34;
    const float d = Aligned ? __half2float(*reinterpret_cast<const __half*>(p)) : half_value(p);
    dst[g * 32 + lane] = d * s8(p[2 + lane]);
  }
}

template <bool Q5>
__device__ __forceinline__ void load_q45(const uint8_t* row, int lane, float* dst) {
  const float d = half_value(row), dm = half_value(row + 2);
  const int high = Q5 ? row[16 + lane] : 0;
  const uint8_t* s = row + 4;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    const int low = row[(Q5 ? 48 : 16) + (g / 2) * 32 + lane];
    const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    const int q = ((low >> ((g & 1) * 4)) & 15) | (((high >> g) & 1) << 4);
    dst[g * 32 + lane] = (d * scale) * q - dm * minimum;
  }
}

// Dispatch once per warp and superblock, never on an assumed tensor-wide type.
// The active rows may belong to different weight formats within a single CTA.
__device__ __forceinline__ void load_mixed(const uint8_t* row, int type, std::size_t b,
                                          int lane, float* dst) {
  switch (type) {
    case kQ8_0: return load_q8<false>(row + b * 272, lane, dst);
    case kQ4_K: return load_q45<false>(row + b * 144, lane, dst);
    case kQ5_K: return load_q45<true>(row + b * 176, lane, dst);
    case kQ6_K: {
      const auto* p = row + b * 210;
      const float d = half_value(p + 208);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int lo = p[(g / 4) * 64 + (g & 1) * 32 + lane];
        const int hi = p[128 + (g / 4) * 32 + lane];
        const int q = (((lo >> ((g & 2) * 2)) & 15) | (((hi >> ((g & 3) * 2)) & 3) << 4)) - 32;
        dst[g * 32 + lane] = (d * s8(p[192 + g * 2 + lane / 16])) * q;
      }
      break;
    }
    case kIQ4_XS: {
      const auto* p = row + b * 136;
      const float d = half_value(p);
      const unsigned high = bits16(p + 2);
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const int lo = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
        const int hi = (high >> (g * 2)) & 3;
        const unsigned q = (p[8 + g * 16 + (lane & 15)] >> ((lane / 16) * 4)) & 15;
        dst[g * 32 + lane] = (d * ((lo | (hi << 4)) - 32)) * iq4(q);
      }
      break;
    }
    case kF32:
    case kF16:
    case kBF16: {
#pragma unroll
      for (int g = 0; g < 8; ++g) {
        const std::size_t col = b * kK + g * 32 + lane;
        const auto* p = row + col * (type == kF32 ? 4 : 2);
        const unsigned low = bits16(p);
        dst[g * 32 + lane] = type == kF32 ? __uint_as_float(low | (bits16(p + 2) << 16))
                             : type == kF16 ? __half2float(__ushort_as_half(low))
                                            : __uint_as_float(low << 16);
      }
      break;
    }
    default:
#pragma unroll
      for (int g = 0; g < 8; ++g) dst[g * 32 + lane] = __int_as_float(0x7fc00000);
  }
}

__device__ __forceinline__ float4 expand(unsigned a, unsigned b) {
  return make_float4(__half2float(__ushort_as_half(a)), __half2float(__ushort_as_half(a >> 16)),
                     __half2float(__ushort_as_half(b)), __half2float(__ushort_as_half(b >> 16)));
}

template <bool Vectorized>
__device__ __forceinline__ void load_x(const __half* x, const int32_t* columns, int base,
                                      int lane, float* dst) {
  if constexpr (Vectorized) {
    const uint4 v = reinterpret_cast<const uint4*>(x + base)[lane];
    auto* vec = reinterpret_cast<float4*>(dst + lane * 8);
    vec[0] = expand(v.x, v.y);
    vec[1] = expand(v.z, v.w);
  } else {
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const int j = g * 32 + lane;
      dst[j] = __half2float(x[columns ? columns[base + j] : base + j]);
    }
  }
}

// Reduce 32 independent dots at once. At each step the low lanes keep the
// first half of the remaining outputs; high lanes keep the second half. An
// XOR shuffle exchanges the complementary halves. For output j the addition
// tree is still ((lane 0 + lane 16) + (lane 8 + lane 24)) ...; the result
// migrates to lane j. This needs 16+8+4+2+1 shuffles, versus 32*5 if each
// dot is separately reduced into lane zero. All lanes must participate.
template <int D>
__device__ __forceinline__ float reduce_tile(float (&acc)[32], int lane) {
  // Keep D compile-time constant: a runtime index here can force all 32
  // accumulators into local memory even when ptxas reports zero spills.
  const bool high = (lane & D) != 0;
#pragma unroll
  for (int j = 0; j < D; ++j) {
    const float keep = high ? acc[j + D] : acc[j];
    const float send = high ? acc[j] : acc[j + D];
    const float peer = __shfl_xor_sync(kAll, send, D);
    acc[j] = high ? __fadd_rn(peer, keep) : __fadd_rn(keep, peer);
  }
  if constexpr (D > 1) return reduce_tile<D / 2>(acc, lane);
  return acc[0];
}

struct Row {
  const uint8_t* data;
  int type;
};

__device__ __forceinline__ Row get_row(const uint8_t* packed, const int32_t* desc, int j,
                                      int count) {
  if (j < count && desc[2 * j] >= 0) return {packed + desc[2 * j], desc[2 * j + 1]};
  return {packed, -1};
}

template <bool Grouped, bool Vectorized>
__global__ __launch_bounds__(256, 2) void exact_project(
    const __half* __restrict__ x, const int32_t* indptr, const uint8_t* __restrict__ packed,
    const int32_t* __restrict__ rows, const int32_t* columns, int m, int e, int n, int k,
    int64_t tiles, __half* __restrict__ out) {
  __shared__ __align__(16) float a[kM][kK];
  __shared__ float w[kN][kK];
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const int tm = warp / (kN / kWarpN) * kWarpM;
  const int tn = warp % (kN / kWarpN) * kWarpN;
  const int col0 = static_cast<int>(blockIdx.x) * kN;

  for (int64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
    int expert = 0, begin, end = m;
    if constexpr (Grouped) {
      // Same virtual ranges as moe_group: floor(indptr[i]/kM) + i is
      // strictly increasing. Discard unused tiles for empty/short experts.
      int high = e;
      while (high - expert > 1) {
        const int mid = expert + (high - expert) / 2;
        if (static_cast<int64_t>(indptr[mid]) / kM + mid <= tile) expert = mid;
        else high = mid;
      }
      const int first = indptr[expert];
      end = indptr[expert + 1];
      const int64_t pos = first + (tile - expert - first / kM) * kM;
      if (first < 0 || end > m || pos < first || pos >= end) continue;
      begin = static_cast<int>(pos);
    } else {
      begin = static_cast<int>(tile * kM);
    }
    const int tokens = min(kM, end - begin);
    const auto* desc = rows + (static_cast<std::size_t>(expert) * n + col0) * 2;
    const Row r0 = get_row(packed, desc, warp, n - col0);
    const Row r1 = get_row(packed, desc, warp + kWarps, n - col0);
    const bool q8 = r0.type == kQ8_0 && r1.type == kQ8_0 &&
                    ((reinterpret_cast<uintptr_t>(r0.data) | reinterpret_cast<uintptr_t>(r1.data))
                     & 1) == 0;
    // Duplicate a valid input row to fill the last tile. Those outputs are
    // masked, and no load may cross an expert boundary or the end of x.
    const auto* x0 = x + static_cast<std::size_t>(begin + min(warp, tokens - 1)) * k;
    const auto* x1 = x + static_cast<std::size_t>(begin + min(warp + kWarps, tokens - 1)) * k;
    float acc[32] = {};
    for (int b = 0; b < k / kK; ++b) {
      load_x<Vectorized>(x0, columns, b * kK, lane, a[warp]);
      load_x<Vectorized>(x1, columns, b * kK, lane, a[warp + kWarps]);
      if (q8) {
        const auto offset = static_cast<std::size_t>(b) * 272;
        load_q8<true>(r0.data + offset, lane, w[warp]);
        load_q8<true>(r1.data + offset, lane, w[warp + kWarps]);
      } else {
        load_mixed(r0.data, r0.type, b, lane, w[warp]);
        load_mixed(r1.data, r1.type, b, lane, w[warp + kWarps]);
      }
      __syncthreads();
      // One lane sees precisely columns lane, lane+32, ... in storage
      // order. Reuse each activation for eight rows and each weight for
      // four tokens in registers, in addition to the reuse across warps.
#pragma unroll 2
      for (int g = 0; g < 8; ++g) {
        const int col = g * 32 + lane;
        float weight[kWarpN];
#pragma unroll
        for (int r = 0; r < kWarpN; ++r) weight[r] = w[tn + r][col];
#pragma unroll
        for (int t = 0; t < kWarpM; ++t) {
          const float v = a[tm + t][col];
#pragma unroll
          for (int r = 0; r < kWarpN; ++r) {
            const int j = t * kWarpN + r;
            acc[j] = __fmaf_rn(weight[r], v, acc[j]);
          }
        }
      }
      __syncthreads();
    }
    const float sum = reduce_tile<16>(acc, lane);
    const int t = tm + lane / kWarpN;
    const int r = col0 + tn + lane % kWarpN;
    if (t < tokens && r < n) {
      out[static_cast<std::size_t>(begin + t) * n + r] = __float2half_rn(sum);
    }
  }
}

template <bool Grouped>
cudaError_t launch(const __half* x, const int32_t* indptr, const uint8_t* packed,
                   const int32_t* rows, const int32_t* columns, int m, int e, int n, int k,
                   __half* out, cudaStream_t stream) {
  const int64_t tiles = Grouped ? static_cast<int64_t>(m) / kM + e : 1 + (m - 1) / kM;
  const dim3 grid(1 + (n - 1) / kN, tiles < 65535 ? tiles : 65535);
  if (!columns && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
    exact_project<Grouped, true><<<grid, 256, 0, stream>>>(
        x, indptr, packed, rows, nullptr, m, e, n, k, tiles, out);
  } else {
    exact_project<Grouped, false><<<grid, 256, 0, stream>>>(
        x, indptr, packed, rows, columns, m, e, n, k, tiles, out);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t linear_exact_tiled(const __half* x, const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, int m, int n, int k, __half* out,
                              cudaStream_t stream) {
  if (m < 8 || k % kK != 0) return linear(x, packed, rows, columns, m, n, k, out, stream);
  if (n <= 0 || k <= 0 || !x || !packed || !rows || !out) return cudaErrorInvalidValue;
  return launch<false>(x, nullptr, packed, rows, columns, m, 1, n, k, out, stream);
}

cudaError_t moe_group_exact_tiled(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                 const int32_t* rows, const int32_t* columns, int m, int e,
                                 int n, int k, __half* out, cudaStream_t stream) {
  if (m < 8LL * e || k % kK != 0) {
    return moe_group(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  if (e <= 0 || n <= 0 || k <= 0 || !x || !indptr || !packed || !rows || !out) {
    return cudaErrorInvalidValue;
  }
  return launch<true>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
}

}  // namespace mlc::llm::gguf_native
