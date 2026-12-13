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

#include "gguf_prefill_precise.h"

#include <cuda_runtime.h>
#include <mma.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

namespace wmma = nvcuda::wmma;
constexpr int kWarp = 32;
constexpr int kSlice = 32;
// WMMA operand strides must be a multiple of eight halves. Skew to avoid bank aliasing.
constexpr int kPitch = kSlice + 8;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr float kResidualScale = 2048.f;
constexpr float kInvResidualScale = 1.f / kResidualScale;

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
__device__ __forceinline__ float decode_weight(const uint8_t* row, int col) {
  const int lane = col & 31;
  if constexpr (Type == kF32) {
    const uint8_t* p = row + static_cast<std::size_t>(col) * 4;
    return __uint_as_float(bits16(p) | (bits16(p + 2) << 16));
  } else if constexpr (Type == kBF16) {
    return __uint_as_float(bits16(row + static_cast<std::size_t>(col) * 2) << 16);
  } else if constexpr (Type == kQ8_0) {
    const uint8_t* p = row + static_cast<std::size_t>(col >> 5) * 34;
    return fp16(p) * signed8(p[2 + lane]);
  } else if constexpr (Type == kQ4_K || Type == kQ5_K) {
    constexpr int kBytes = Type == kQ4_K ? 144 : 176;
    constexpr int kPayload = Type == kQ4_K ? 16 : 48;
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * kBytes;
    const int group = (col >> 5) & 7;
    const uint8_t* s = p + 4;
    const int scale = group < 4 ? s[group] & 63 : (s[group + 4] & 15) | ((s[group - 4] >> 6) << 4);
    const int minimum = group < 4 ? s[group + 4] & 63 : (s[group + 4] >> 4) | ((s[group] >> 6) << 4);
    int q = (p[kPayload + (group >> 1) * 32 + lane] >> ((group & 1) * 4)) & 15;
    if constexpr (Type == kQ5_K) q |= ((p[16 + lane] >> group) & 1) << 4;
    // A half times a 6-bit scale (and, here, a 5-bit quant) fits exactly in FP32
    // before subtraction; the FMA computes the same FP32 weight as the SIMD path.
    return __fmaf_rn(fp16(p) * scale, q, -(fp16(p + 2) * minimum));
  } else if constexpr (Type == kQ6_K) {
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * 210;
    const int half = (col >> 7) & 1;
    const int quarter = (col >> 5) & 3;
    const int lo = p[half * 64 + (quarter & 1) * 32 + lane] >> ((quarter >> 1) * 4);
    const int hi = p[128 + half * 32 + lane] >> (quarter * 2);
    const int q = ((lo & 15) | ((hi & 3) << 4)) - 32;
    return (fp16(p + 208) * signed8(p[192 + ((col >> 4) & 15)])) * q;
  } else {
    static_assert(Type == kIQ4_XS);
    const uint8_t* p = row + static_cast<std::size_t>(col >> 8) * 136;
    const int group = (col >> 5) & 7;
    const int lo = (p[4 + (group >> 1)] >> ((group & 1) * 4)) & 15;
    const int hi = (bits16(p + 2) >> (group * 2)) & 3;
    const unsigned q = (p[8 + group * 16 + (lane & 15)] >> ((lane >> 4) * 4)) & 15;
    return (fp16(p) * ((lo | (hi << 4)) - 32)) * iq4_value(q);
  }
}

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

__device__ __forceinline__ void load_weight(const uint8_t* packed, int offset, int type, int col,
                                           int k, __half& hi, __half& lo) {
  hi = lo = __ushort_as_half(0);
  if (type == -2 || col >= k) return;  // synthetic N padding or K tail
  if (type < 0) {
    hi = __ushort_as_half(0x7e00);  // invalid real descriptor
    return;
  }
  const uint8_t* row = packed + offset;
  float w;
  switch (type) {
    case kF16: hi = half16(row + static_cast<std::size_t>(col) * 2); return;
    case kF32: w = decode_weight<kF32>(row, col); break;
    case kBF16: w = decode_weight<kBF16>(row, col); break;
    case kQ8_0: w = decode_weight<kQ8_0>(row, col); break;
    case kQ4_K: w = decode_weight<kQ4_K>(row, col); break;
    case kQ5_K: w = decode_weight<kQ5_K>(row, col); break;
    case kQ6_K: w = decode_weight<kQ6_K>(row, col); break;
    case kIQ4_XS: w = decode_weight<kIQ4_XS>(row, col); break;
    default: hi = __ushort_as_half(0x7e00); return;
  }
  hi = __float2half_rn(w);
  // Within the finite FP16 rounding range the residual magnitude is <= 16, so its
  // 2^11-scaled value cannot overflow FP16. Leave nonfinite/overflowing high parts
  // uncorrected rather than manufacturing an additional NaN from Inf - Inf.
  if (fabsf(w) < 65520.f) {
    lo = __float2half_rn(__fsub_rn(w, __half2float(hi)) * kResidualScale);
  }
}

template <bool Grouped, int RepeatM>
struct Shape {
  static constexpr int kMmaM = Grouped ? 8 : 16;
  static constexpr int kMmaN = Grouped ? 32 : 16;
  static constexpr int kMmaK = 16;
  static constexpr int kWarpsM = Grouped ? 1 : 2;
  static constexpr int kWarpsN = 2;
  static constexpr int kWarpsK = Grouped ? 2 : 1;
  static constexpr int kWarps = kWarpsM * kWarpsN * kWarpsK;
  static constexpr int kTileM = kMmaM * kWarpsM * RepeatM;
  static constexpr int kTileN = kMmaN * kWarpsN;
};

template <bool Grouped, bool Permuted, int RepeatM>
__global__ __launch_bounds__(128) void project(
    const __half* x, const int32_t* indptr, const uint8_t* packed, const int32_t* rows,
    const int32_t* columns, int m, int e, int n, int k, int64_t tiles, __half* out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  using S = Shape<Grouped, RepeatM>;
  constexpr int kTileM = S::kTileM, kTileN = S::kTileN, kWarpsK = S::kWarpsK;
  constexpr int kRowsPerWarp = kTileN / S::kWarps;
  constexpr int kThreads = S::kWarps * kWarp;
  using A = wmma::fragment<wmma::matrix_a, S::kMmaM, S::kMmaN, S::kMmaK, __half, wmma::row_major>;
  using B = wmma::fragment<wmma::matrix_b, S::kMmaM, S::kMmaN, S::kMmaK, __half, wmma::col_major>;
  using Acc = wmma::fragment<wmma::accumulator, S::kMmaM, S::kMmaN, S::kMmaK, float>;
  union TileMemory {
    struct {
      __half a[kTileM][kPitch];
      __half hi[kTileN][kPitch];
      __half lo[kTileN][kPitch];
    } in;
    float out[Grouped ? 2 : 1][kWarpsK][kTileM][kTileN];
  };
  __shared__ __align__(32) TileMemory smem;
  __shared__ int first, count, expert;
  const int tid = threadIdx.x;
  const int lane = tid % kWarp, warp = tid / kWarp;
  const int warp_k = warp % kWarpsK;
  const int warp_m = warp / (S::kWarpsN * kWarpsK);
  const int warp_n = (warp / kWarpsK) % S::kWarpsN;
  const int col0 = static_cast<int>(blockIdx.x) * kTileN;

  for (int64_t tile = blockIdx.y; tile < tiles; tile += gridDim.y) {
    if (tid == 0) {
      if constexpr (Grouped) {
        // Strictly increasing virtual starts give empty experts no real tiles and allow
        // each nonempty range to begin on an arbitrary token without a routing workspace.
        int low = 0, high = e;
        while (high - low > 1) {
          const int mid = low + (high - low) / 2;
          if (static_cast<int64_t>(indptr[mid]) / kTileM + mid <= tile) low = mid;
          else high = mid;
        }
        expert = low;
        const int from = indptr[low], to = indptr[low + 1];
        const int64_t start = from + (tile - (static_cast<int64_t>(from) / kTileM + low)) * kTileM;
        count = from >= 0 && to <= m && start >= from && start < to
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
      __syncthreads();
      continue;
    }
    const int32_t* desc = rows + (static_cast<std::size_t>(expert) * n + col0) * 2;
    int my_offset = 0, my_type = -2;
    const int my_col = warp * kRowsPerWarp + lane;
    if (lane < kRowsPerWarp && col0 + my_col < n) {
      my_offset = desc[2 * my_col];
      my_type = valid_type(my_offset, desc[2 * my_col + 1], k);
    }

    Acc hi[RepeatM], lo[RepeatM];
#pragma unroll
    for (int rep = 0; rep < RepeatM; ++rep) {
      wmma::fill_fragment(hi[rep], 0.f);
      wmma::fill_fragment(lo[rep], 0.f);
    }
    for (int slice = 0; slice <= (k - 1) / kSlice; ++slice) {
      const int col = slice * kSlice + lane;
      const int logical = Permuted && col < k ? columns[col] : col;
      for (int j = tid; j < kTileM * kSlice; j += kThreads) {
        const int tr = j / kSlice;
        smem.in.a[tr][lane] = tr < tokens && col < k
                                  ? x[static_cast<std::size_t>(begin + tr) * k + logical]
                                  : __ushort_as_half(0);
      }
#pragma unroll 1
      for (int r = 0; r < kRowsPerWarp; ++r) {
        const int offset = __shfl_sync(kFullWarp, my_offset, r);
        const int type = __shfl_sync(kFullWarp, my_type, r);
        const int wr = warp * kRowsPerWarp + r;
        __half bh, bl;
        load_weight(packed, offset, type, col, k, bh, bl);
        smem.in.hi[wr][lane] = bh;
        smem.in.lo[wr][lane] = bl;
      }
      __syncthreads();
#pragma unroll
      for (int tk = 0; tk < kSlice / kWarpsK; tk += S::kMmaK) {
        const int kk = warp_k * (kSlice / kWarpsK) + tk;
        B bh, bl;
        wmma::load_matrix_sync(bh, &smem.in.hi[warp_n * S::kMmaN][kk], kPitch);
        wmma::load_matrix_sync(bl, &smem.in.lo[warp_n * S::kMmaN][kk], kPitch);
#pragma unroll
        for (int rep = 0; rep < RepeatM; ++rep) {
          const int tr = (warp_m * RepeatM + rep) * S::kMmaM;
          A a;
          wmma::load_matrix_sync(a, &smem.in.a[tr][kk], kPitch);
          wmma::mma_sync(hi[rep], a, bh, hi[rep]);
          wmma::mma_sync(lo[rep], a, bl, lo[rep]);
        }
      }
      __syncthreads();
    }

#pragma unroll
    for (int rep = 0; rep < RepeatM; ++rep) {
      const int tr = (warp_m * RepeatM + rep) * S::kMmaM;
      const int tc = warp_n * S::kMmaN;
      if constexpr (Grouped) {
        wmma::store_matrix_sync(&smem.out[0][warp_k][tr][tc], hi[rep], kTileN, wmma::mem_row_major);
        wmma::store_matrix_sync(&smem.out[1][warp_k][tr][tc], lo[rep], kTileN, wmma::mem_row_major);
      } else {
        // Identical fragment types and warp assignments: same per-lane element mapping.
#pragma unroll
        for (int i = 0; i < Acc::num_elements; ++i) {
          hi[rep].x[i] = __fmaf_rn(lo[rep].x[i], kInvResidualScale, hi[rep].x[i]);
        }
        wmma::store_matrix_sync(&smem.out[0][0][tr][tc], hi[rep], kTileN, wmma::mem_row_major);
      }
    }
    __syncthreads();
    for (int j = tid; j < tokens * kTileN; j += kThreads) {
      const int tr = j / kTileN, tc = j % kTileN;
      if (col0 + tc < n) {
        float v = smem.out[0][0][tr][tc];
        if constexpr (Grouped) {
          v += smem.out[0][1][tr][tc];
          const float correction = smem.out[1][0][tr][tc] + smem.out[1][1][tr][tc];
          v = __fmaf_rn(correction, kInvResidualScale, v);
        }
        out[static_cast<std::size_t>(begin + tr) * n + col0 + tc] = __float2half_rn(v);
      }
    }
    __syncthreads();
  }
#else
  asm volatile("trap;");
#endif
}

template <bool Grouped, int RepeatM>
cudaError_t launch(const __half* x, const int32_t* indptr, const uint8_t* packed,
                   const int32_t* rows, const int32_t* columns, int m, int e, int n, int k,
                   __half* out, cudaStream_t stream) {
  using S = Shape<Grouped, RepeatM>;
  const int64_t tiles = Grouped ? static_cast<int64_t>(m) / S::kTileM + e : 1 + (m - 1) / S::kTileM;
  const dim3 grid(1 + (n - 1) / S::kTileN, tiles < 65535 ? tiles : 65535);
  if (columns) {
    project<Grouped, true, RepeatM><<<grid, S::kWarps * kWarp, 0, stream>>>(
        x, indptr, packed, rows, columns, m, e, n, k, tiles, out);
  } else {
    project<Grouped, false, RepeatM><<<grid, S::kWarps * kWarp, 0, stream>>>(
        x, indptr, packed, rows, nullptr, m, e, n, k, tiles, out);
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t linear_prefill_precise(const __half* x, const uint8_t* packed, const int32_t* rows,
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

cudaError_t moe_group_prefill_precise(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                     const int32_t* rows, const int32_t* columns, int m, int e,
                                     int n, int k, __half* out, cudaStream_t stream) {
  if (m < 0 || e <= 0 || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (m == 0) return cudaSuccess;
  if (!x || !indptr || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (m >= 8LL * e) {
    return launch<true, 2>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  return launch<true, 1>(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
}

}  // namespace mlc::llm::gguf_native
