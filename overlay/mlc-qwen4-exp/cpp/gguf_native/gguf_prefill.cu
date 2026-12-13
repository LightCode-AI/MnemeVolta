// SPDX-License-Identifier: Apache-2.0
// GGML block decoding is adapted from gguf_kernels.cu in this directory, whose block formulas
// and IQ4 codebook are based on https://github.com/ggml-org/llama.cpp/tree/master/ggml/src.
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

#include "gguf_prefill.h"

#include <cuda_runtime.h>
#include <mma.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

namespace wmma = nvcuda::wmma;
constexpr int kWarp = 32;
constexpr int kSlice = 64;
// Skew shared leading dimensions to break bank aliasing across K64 stripes. The pitch
// remains a multiple of eight halves, as required by WMMA load_matrix_sync().
constexpr int kPitch = kSlice + 8;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ __forceinline__ unsigned bits16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ __half half16(const uint8_t* p) {
  return __ushort_as_half(static_cast<uint16_t>(bits16(p)));
}

__device__ __forceinline__ float fp16(const uint8_t* p) { return __half2float(half16(p)); }

__device__ __forceinline__ int signed8(uint8_t x) { return static_cast<int8_t>(x); }

__device__ __forceinline__ int iq4_value(unsigned q) {
  const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return signed8(static_cast<uint8_t>(__byte_perm(a, b, q & 7)));
}

template <GGMLType Type>
__device__ __forceinline__ __half scalar_weight(const uint8_t* row, std::size_t col) {
  if constexpr (Type == kF16) {
    return half16(row + 2 * col);
  } else if constexpr (Type == kBF16) {
    return __float2half_rn(__uint_as_float(bits16(row + 2 * col) << 16));
  } else {
    static_assert(Type == kF32);
    const uint8_t* p = row + 4 * col;
    return __float2half_rn(__uint_as_float(bits16(p) | (bits16(p + 2) << 16)));
  }
}

template <GGMLType Type>
__device__ __forceinline__ void load_slice(const uint8_t* row, int base, int k, int lane,
                                          __half* dst) {
  if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int kBytes = Type == kQ4_K ? 144 : 176;
    constexpr int kPayload = Type == kQ4_K ? 16 : 48;
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * kBytes;
    const int pair = (base >> 6) & 3;
    const int even_group = 2 * pair;
    const unsigned lo = block[kPayload + pair * kWarp + lane];
    const unsigned hi = Type == kQ5_K ? block[16 + lane] >> even_group : 0;
    const float d = fp16(block), dm = fp16(block + 2);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int g = even_group + j;
      const uint8_t* s = block + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int q = ((lo >> (4 * j)) & 15) | (((hi >> j) & 1) << 4);
      dst[lane + kWarp * j] = __float2half_rn((d * scale) * q - dm * minimum);
    }
  } else if constexpr (Type == kQ6_K) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * 210;
    const int half = (base >> 7) & 1;
    const int pair = (base >> 6) & 1;
    const int hi = block[128 + half * kWarp + lane] >> (4 * pair);
    const float d = fp16(block + 208);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int lo = block[half * 64 + j * kWarp + lane];
      const int q = (((lo >> (pair * 4)) & 15) | (((hi >> (2 * j)) & 3) << 4)) - 32;
      const int s = signed8(block[192 + half * 8 + pair * 4 + 2 * j + lane / 16]);
      dst[lane + kWarp * j] = __float2half_rn((d * s) * q);
    }
  } else if constexpr (Type == kIQ4_XS) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 8) * 136;
    const int pair = (base >> 6) & 3;
    // Each 16-lane half reads one IQ4_XS group; a lane reuses its byte for the second nibble.
    const int sub = lane >> 4;
    const int g = pair * 2 + sub;
    const int scale_lo = (block[4 + pair] >> (sub * 4)) & 15;
    const int scale_hi = (bits16(block + 2) >> (2 * g)) & 3;
    const float d = fp16(block) * ((scale_lo | (scale_hi << 4)) - 32);
    const unsigned qs = block[8 + g * 16 + (lane & 15)];
    const int c = sub * kWarp + (lane & 15);
    dst[c] = __float2half_rn(d * iq4_value(qs & 15));
    dst[c + 16] = __float2half_rn(d * iq4_value(qs >> 4));
  } else if constexpr (Type == kQ8_0) {
    const uint8_t* block = row + static_cast<std::size_t>(base >> 5) * 34;
    dst[lane] = __float2half_rn(fp16(block) * signed8(block[2 + lane]));
    // A valid Q8_0 row can end after only one of the two 32-column blocks.
    dst[lane + kWarp] = k - base > kWarp
                            ? __float2half_rn(fp16(block + 34) * signed8(block[36 + lane]))
                            : __ushort_as_half(0);
  } else {
    const int c = base + lane;
    dst[lane] = c < k ? scalar_weight<Type>(row, c) : __ushort_as_half(0);
    dst[lane + kWarp] = c + kWarp < k ? scalar_weight<Type>(row, c + kWarp) : __ushort_as_half(0);
  }
}

// Invalid/unknown rows are represented by a NaN rather than interpreted as another format.
// The host validates offsets for otherwise valid rows; byte addresses need not be aligned.
__device__ __forceinline__ int valid_type(int offset, int type, int k) {
  if (offset < 0) return -1;
  switch (type) {
    case kF32:
    case kF16:
    case kBF16: return type;
    case kQ8_0: return k % 32 == 0 ? type : -1;
    case kQ4_K:
    case kQ5_K:
    case kQ6_K:
    case kIQ4_XS: return k % 256 == 0 ? type : -1;
    default: return -1;
  }
}

__device__ __forceinline__ void load_weight(const uint8_t* packed, int offset, int type,
                                           int base, int k, int lane, __half* dst) {
  if (type >= 0) {
    const uint8_t* row = packed + offset;
    switch (type) {
      case kF32: return load_slice<kF32>(row, base, k, lane, dst);
      case kF16: return load_slice<kF16>(row, base, k, lane, dst);
      case kBF16: return load_slice<kBF16>(row, base, k, lane, dst);
      case kQ8_0: return load_slice<kQ8_0>(row, base, k, lane, dst);
      case kQ4_K: return load_slice<kQ4_K>(row, base, k, lane, dst);
      case kQ5_K: return load_slice<kQ5_K>(row, base, k, lane, dst);
      case kQ6_K: return load_slice<kQ6_K>(row, base, k, lane, dst);
      case kIQ4_XS: return load_slice<kIQ4_XS>(row, base, k, lane, dst);
    }
  }
  // A synthetic rightmost matrix column is padded with zero; a real invalid column with NaN.
  const __half v = __ushort_as_half(type == -2 ? 0 : 0x7e00);
  dst[lane] = v;
  dst[lane + kWarp] = v;
}

// Fused projection; row-major A is indexed in storage order, matching column-major B (which
// is the transpose of the original contiguous rows). Grouped MoE needs a narrow M tile: at
// 128 tokens, top-8 routing and 256 experts, a typical expert receives only four tokens.
template <bool Grouped, bool Permuted, int RepeatM>
__global__ __launch_bounds__(128, 4) void project(
    const __half* x, const int32_t* indptr, const uint8_t* packed, const int32_t* rows,
    const int32_t* columns, int m, int e, int n, int k, int64_t tiles, __half* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kWmmaM = Grouped ? 8 : 16;
  constexpr int kWmmaN = Grouped ? 32 : 16;
  constexpr int kWmmaK = 16;
  constexpr int kWarpsM = Grouped ? 1 : 2;
  // Grouped projects a smaller CTA across N and uses two warps at each N along K. This
  // reduces shared B per CTA and gives many short expert ranges enough independent CTAs.
  constexpr int kWarpsN = 2;
  constexpr int kWarpsK = Grouped ? 2 : 1;
  constexpr int kWarps = kWarpsM * kWarpsN * kWarpsK;
  constexpr int kTileM = kWmmaM * kWarpsM * RepeatM;
  constexpr int kTileN = kWmmaN * kWarpsN;
  constexpr int kRowsPerWarp = kTileN / kWarps;
  // end-of-tile epilogue reuses the operand storage after the last MMA barrier.
  union TileMemory {
    struct {
      __half a[kTileM][kPitch];
      __half b[kTileN][kPitch];
    } in;
    float out[kWarpsK][kTileM][kTileN];
  };
  __shared__ __align__(32) TileMemory smem;
  __shared__ int first, count, expert;
  const int tid = threadIdx.x;
  const int lane = tid % kWarp;
  const int warp = tid / kWarp;
  const int warp_k = warp % kWarpsK;
  const int warp_m = warp / (kWarpsN * kWarpsK);
  const int warp_n = (warp / kWarpsK) % kWarpsN;
  const int col0 = static_cast<int>(blockIdx.x) * kTileN;

  for (int64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
    if (tid == 0) {
      if constexpr (Grouped) {
        // Virtual tile starts floor(indptr[i] / kTileM) + i are strictly increasing
        // even for empty experts. This gives every expert enough tiles for an unaligned
        // range, with at most one wasted tile per expert. No host schedule is needed.
        int low = 0, high = e;
        while (high - low > 1) {
          const int mid = low + (high - low) / 2;
          if (static_cast<int64_t>(indptr[mid]) / kTileM + mid <= tile) low = mid;
          else high = mid;
        }
        expert = low;
        const int from = indptr[low], to = indptr[low + 1];
        const int64_t virtual_start = static_cast<int64_t>(from) / kTileM + low;
        const int64_t start = from + (tile - virtual_start) * kTileM;
        count = (from >= 0 && to <= m && start >= from && start < to)
                    ? min(kTileM, to - static_cast<int>(start))
                    : 0;
        first = count == 0 ? 0 : static_cast<int>(start);
      } else {
        expert = 0;
        first = static_cast<int>(tile * kTileM);
        count = min(kTileM, m - first);
      }
    }
    __syncthreads();
    const int tokens = count, begin = first;
    if (tokens == 0) {
      // Synchronize before thread 0 writes the metadata for the next strided tile.
      __syncthreads();
      continue;
    }
    const int32_t* descriptors = rows + (static_cast<std::size_t>(expert) * n + col0) * 2;

    // Each lane keeps one descriptor in registers across the reduction, and broadcasts it
    // when its warp decodes that row. This avoids indexed per-thread descriptor arrays.
    int my_offset = 0, my_type = -2;
    if (lane < kRowsPerWarp) {
      const int col = warp * kRowsPerWarp + lane;
      if (col0 + col < n) {
        my_offset = descriptors[2 * col];
        my_type = valid_type(my_offset, descriptors[2 * col + 1], k);
      }
    }
    wmma::fragment<wmma::accumulator, kWmmaM, kWmmaN, kWmmaK, float> sums[RepeatM];
#pragma unroll
    for (int i = 0; i < RepeatM; ++i) wmma::fill_fragment(sums[i], 0.f);
    for (int slice = 0; slice <= (k - 1) / kSlice; ++slice) {
      const int base = slice * kSlice;
      const int sk = base + tid % kSlice;
      const int logical = Permuted && sk < k ? columns[sk] : sk;
      // Every contiguous half-warp reads activation columns from the same token. Invalid M/K
      // tail entries are zero, and external strides do not need to meet WMMA alignment rules.
#pragma unroll 2
      for (int j = tid; j < kTileM * kSlice; j += kWarps * kWarp) {
        const int tr = j / kSlice;
        __half value = __ushort_as_half(0);
        if (tr < tokens && sk < k) {
          value = x[static_cast<std::size_t>(begin + tr) * k + logical];
        }
        smem.in.a[tr][j % kSlice] = value;
      }
#pragma unroll 1
      for (int i = 0; i < kRowsPerWarp; ++i) {
        const int offset = __shfl_sync(kFullWarp, my_offset, i);
        const int type = __shfl_sync(kFullWarp, my_type, i);
        load_weight(packed, offset, type, base, k, lane,
                    smem.in.b[warp * kRowsPerWarp + i]);
      }
      __syncthreads();
#pragma unroll
      for (int tk = 0; tk < kSlice / kWarpsK; tk += kWmmaK) {
        const int kk = warp_k * (kSlice / kWarpsK) + tk;
        wmma::fragment<wmma::matrix_b, kWmmaM, kWmmaN, kWmmaK, __half, wmma::col_major> b;
        wmma::load_matrix_sync(b, &smem.in.b[warp_n * kWmmaN][kk], kPitch);
#pragma unroll
        for (int i = 0; i < RepeatM; ++i) {
          wmma::fragment<wmma::matrix_a, kWmmaM, kWmmaN, kWmmaK, __half, wmma::row_major> a;
          const int tr = (warp_m * RepeatM + i) * kWmmaM;
          wmma::load_matrix_sync(a, &smem.in.a[tr][kk], kPitch);
          wmma::mma_sync(sums[i], a, b, sums[i]);
        }
      }
      __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < RepeatM; ++i) {
      const int tr = (warp_m * RepeatM + i) * kWmmaM;
      wmma::store_matrix_sync(&smem.out[warp_k][tr][warp_n * kWmmaN], sums[i], kTileN,
                              wmma::mem_row_major);
    }
    __syncthreads();
    for (int j = tid; j < tokens * kTileN; j += kWarps * kWarp) {
      const int tr = j / kTileN;
      const int tc = j % kTileN;
      if (col0 + tc < n) {
        float v = smem.out[0][tr][tc];
        if constexpr (kWarpsK == 2) v += smem.out[1][tr][tc];
        out[static_cast<std::size_t>(begin + tr) * n + col0 + tc] = __float2half_rn(v);
      }
    }
    __syncthreads();
  }
#else
  // This entry point is intended for an SM70+ dispatch. Fail explicitly if misrouted into
  // an older image rather than producing unwritten or misleading output.
  asm volatile("trap;");
#endif
}

template <bool Grouped, int RepeatM>
cudaError_t launch(const __half* x, const int32_t* indptr, const uint8_t* packed,
                   const int32_t* rows, const int32_t* columns, int m, int e, int n, int k,
                   __half* out, cudaStream_t stream) {
  constexpr int kTileM = (Grouped ? 8 : 32) * RepeatM;
  constexpr int kTileN = Grouped ? 64 : 32;
  const int64_t tiles = Grouped ? static_cast<int64_t>(m) / kTileM + e : 1 + (m - 1) / kTileM;
  const dim3 grid(1 + (n - 1) / kTileN, tiles < 65535 ? tiles : 65535);
  if (columns) {
    project<Grouped, true, RepeatM><<<grid, 128, 0, stream>>>(x, indptr, packed, rows, columns,
                                                              m, e, n, k, tiles, out);
  } else {
    project<Grouped, false, RepeatM><<<grid, 128, 0, stream>>>(x, indptr, packed, rows, nullptr,
                                                               m, e, n, k, tiles, out);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t linear_prefill(const __half* x, const uint8_t* packed, const int32_t* rows,
                           const int32_t* columns, int m, int n, int k, __half* out,
                           cudaStream_t stream) {
  if (m < 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!x || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (m >= 64 && n >= 1024) {
    return launch<false, 2>(x, nullptr, packed, rows, columns, m, 1, n, k, out, stream);
  }
  return launch<false, 1>(x, nullptr, packed, rows, columns, m, 1, n, k, out, stream);
}

cudaError_t moe_group_prefill(const __half* x, const int32_t* indptr, const uint8_t* packed,
                              const int32_t* rows, const int32_t* columns, int m, int e, int n,
                              int k, __half* out, cudaStream_t stream) {
  if (m < 0 || e <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!x || !indptr || !packed || !rows || !out) return cudaErrorInvalidValue;
  // Larger prefill chunks want more M reuse: a second virtual tile for an expert otherwise
  // costs another full read/dequant of the same B. Keep the sparse 128-token path at M8.
  if (m >= 16LL * e) {
    return launch<true, 4>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  if (m >= 8LL * e) {
    return launch<true, 2>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  return launch<true, 1>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
}

}  // namespace mlc::llm::gguf_native
