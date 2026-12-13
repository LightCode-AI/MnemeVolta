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

#include "gguf_exact_group.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

constexpr unsigned kAll = 0xffffffffu;
constexpr int kWarps = 8;

struct Range {
  int expert, first, count;
};

// Upper-bound search on virtual starts floor(indptr[i]/TM)+i. Two collective
// probes (rather than eight dependent scalar probes at E=256) cover E<=1024.
// Equal indptr entries still give strictly increasing starts. Extra virtual
// tiles are skipped; never merge a short tail with an adjacent expert.
template <int TM>
__device__ __forceinline__ Range route(const int32_t* p, int tile, int m, int e, int lane) {
  int i = lane * 32;
  const bool a = i < e && p[i] / TM + i <= tile;
  const int base = max(0, __popc(__ballot_sync(kAll, a)) - 1) * 32;
  i = base + lane;
  const bool b = i < e && p[i] / TM + i <= tile;
  const int expert = base + max(0, __popc(__ballot_sync(kAll, b)) - 1);
  const int start = p[expert], end = p[expert + 1];
  const int64_t first = start + static_cast<int64_t>(tile - expert - start / TM) * TM;
  if (start < 0 || end > m || first < start || first >= end) return {expert, 0, 0};
  return {expert, static_cast<int>(first), min(TM, end - static_cast<int>(first))};
}

__device__ __forceinline__ unsigned u16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ float half_value(const uint8_t* p) {
  return __half2float(__ushort_as_half(static_cast<uint16_t>(u16(p))));
}

__device__ __forceinline__ int signed_byte(unsigned v) {
  return static_cast<int8_t>(static_cast<uint8_t>(v));
}

struct Row {
  const uint8_t* data;
  int type;
};

// A producer warp decodes either a whole superblock or one of its 128-value
// halves. Decode to FP32 once, share across every token in the CTA. Byte
// loads are valid even for unaligned GGUF row descriptors.
template <int TK>
__device__ __forceinline__ void decode_slice(Row row, int base, int lane, float* dst) {
  const std::size_t block = base / 256;
  const int g0 = (base / 32) & 7;
  const uint8_t* p = row.data;
  switch (row.type) {
    case kQ4_K:
    case kQ5_K: {
      const bool q5 = row.type == kQ5_K;
      p += block * (q5 ? 176 : 144);
      const float d = half_value(p), dm = half_value(p + 2);
      const int high = q5 ? p[16 + lane] : 0;
      const uint8_t* s = p + 4;
#pragma unroll
      for (int j = 0; j < TK / 32; ++j) {
        const int g = g0 + j;
        const int lo = p[(q5 ? 48 : 16) + g / 2 * 32 + lane];
        const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        const int q = ((lo >> ((j & 1) * 4)) & 15) | (((high >> g) & 1) << 4);
        dst[j * 32 + lane] = (d * sc) * q - dm * mn;
      }
      return;
    }
    case kQ6_K: {
      p += block * 210;
      const float d = half_value(p + 208);
#pragma unroll
      for (int j = 0; j < TK / 32; ++j) {
        const int g = g0 + j;
        const int low = p[g / 4 * 64 + (j & 1) * 32 + lane];
        const int high = p[128 + g / 4 * 32 + lane];
        const int q = (((low >> ((j & 2) * 2)) & 15) | (((high >> ((j & 3) * 2)) & 3) << 4)) - 32;
        dst[j * 32 + lane] = (d * signed_byte(p[192 + g * 2 + lane / 16])) * q;
      }
      return;
    }
    case kIQ4_XS: {
      p += block * 136;
      const float d = half_value(p);
      const unsigned hi = u16(p + 2);
#pragma unroll
      for (int j = 0; j < TK / 32; ++j) {
        const int g = g0 + j;
        const int lo = (p[4 + g / 2] >> ((j & 1) * 4)) & 15;
        const int scale = (lo | (((hi >> (g * 2)) & 3) << 4)) - 32;
        const unsigned q = (p[8 + g * 16 + (lane & 15)] >> ((lane / 16) * 4)) & 15;
        const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
        const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
        dst[j * 32 + lane] = (d * scale) * signed_byte(__byte_perm(a, b, q & 7));
      }
      return;
    }
    default: {
      // Rare mixed rows, including invalid descriptors. Avoid any assumption
      // of identical row types even within one fused gate/up projection.
#pragma unroll 1
      for (int j = lane; j < TK; j += 32) {
        const std::size_t c = base + j;
        const auto* q = p;
        switch (row.type) {
          case kQ8_0:
            q += c / 32 * 34;
            dst[j] = half_value(q) * signed_byte(q[2 + lane]);
            break;
          case kF16: dst[j] = half_value(q + c * 2); break;
          case kBF16: dst[j] = __uint_as_float(u16(q + c * 2) << 16); break;
          case kF32: dst[j] = __uint_as_float(u16(q + c * 4) | (u16(q + c * 4 + 2) << 16)); break;
          default: dst[j] = __int_as_float(0x7fc00000);
        }
      }
    }
  }
}

// One XOR butterfly exchanges the halves of 32 independent dot trees. The
// output moves to lane j, with the original 16,8,4,2,1 summation order.
template <int D>
__device__ __forceinline__ float finish(float (&s)[32], int lane) {
  const bool high = (lane & D) != 0;
#pragma unroll
  for (int j = 0; j < D; ++j) {
    const float keep = high ? s[j + D] : s[j];
    const float peer = __shfl_xor_sync(kAll, high ? s[j] : s[j + D], D);
    s[j] = high ? __fadd_rn(peer, keep) : __fadd_rn(keep, peer);
  }
  if constexpr (D > 1) return finish<D / 2>(s, lane);
  return s[0];
}

template <int TM, int TN, int TK, bool Dense = false>
__global__ __launch_bounds__(256, 2) void expert_project(
    const __half* __restrict__ x, const int32_t* __restrict__ ptr,
    const uint8_t* __restrict__ packed, const int32_t* __restrict__ rows,
    int m, int e, int n, int k, __half* __restrict__ out) {
  static_assert(TM * TN == 512 && (TK == 128 || TK == 256));
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  Range range;
  if constexpr (Dense) {
    // One virtual "expert" covering the whole activation; no indptr read.
    const int first = static_cast<int>(blockIdx.y) * TM;
    range = {0, first, min(TM, m - first)};
  } else {
    range = route<TM>(ptr, blockIdx.y, m, e, lane);
  }
  if (range.count == 0) return;
  const int r0 = blockIdx.x * TN;
  const auto* desc = rows + (static_cast<std::size_t>(range.expert) * n + r0) * 2;
  const int idx = min(lane, n - r0 - 1) * 2;
  const int offset = desc[idx], type = offset < 0 ? -1 : desc[idx + 1];

  // A thread prefetches four consecutive FP16 activations per 128 K slice
  // (compressed in two registers). Overlap loading the following slice with
  // the current FP32 outer products. Clamp the padded inputs within *this*
  // expert instead of looking into the next expert's interval.
  constexpr int kInputs = TM / kWarps;
  const uint2* src[kInputs];
  uint2 next[kInputs][TK / 128];
#pragma unroll
  for (int i = 0; i < kInputs; ++i) {
    const int t = range.first + min(warp + i * kWarps, range.count - 1);
    src[i] = reinterpret_cast<const uint2*>(x + static_cast<std::size_t>(t) * k) + lane;
#pragma unroll
    for (int j = 0; j < TK / 128; ++j) next[i][j] = src[i][j * 32];
  }
  __shared__ __align__(16) float a[TM][TK];
  __shared__ float w[TN][TK];
  float acc[2][32] = {};
  const int tm = warp / (TN / 8) * 8, tn = warp % (TN / 8) * 8;
#pragma unroll 1
  for (int b = 0; b < k / TK; ++b) {
#pragma unroll
    for (int i = 0; i < kInputs; ++i) {
      auto* dst = reinterpret_cast<float4*>(a[warp + i * kWarps]);
#pragma unroll
      for (int j = 0; j < TK / 128; ++j) {
        const uint2 v = next[i][j];
        const float2 lo = __half22float2(__halves2half2(__ushort_as_half(v.x), __ushort_as_half(v.x >> 16)));
        const float2 hi = __half22float2(__halves2half2(__ushort_as_half(v.y), __ushort_as_half(v.y >> 16)));
        dst[j * 32 + lane] = make_float4(lo.x, lo.y, hi.x, hi.y);
      }
    }
    if (b + 1 < k / TK) {
#pragma unroll
      for (int i = 0; i < kInputs; ++i) {
#pragma unroll
        for (int j = 0; j < TK / 128; ++j) next[i][j] = src[i][(b + 1) * (TK / 4) + j * 32];
      }
    }
    // Each lane retains just one descriptor. Broadcasting it when needed
    // avoids a dynamic per-thread row array in local memory.
#pragma unroll 1
    for (int i = 0; i < TN / kWarps; ++i) {
      const int r = warp + i * kWarps;
      const Row row{packed + __shfl_sync(kAll, max(0, offset), r), __shfl_sync(kAll, type, r)};
      decode_slice<TK>(row, b * TK, lane, w[r]);
    }
    __syncthreads();
#pragma unroll 2
    for (int g = 0; g < TK / 32; ++g) {
      const int c = g * 32 + lane;
      float weights[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) weights[r] = w[tn + r][c];
#pragma unroll
      for (int t = 0; t < 8; ++t) {
        const float v = a[tm + t][c];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          float& sum = acc[t / 4][t % 4 * 8 + r];
          sum = __fmaf_rn(weights[r], v, sum);
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int part = 0; part < 2; ++part) {
    const float value = finish<16>(acc[part], lane);
    const int r = r0 + tn + lane % 8, t = tm + part * 4 + lane / 8;
    if (t < range.count && r < n) {
      out[static_cast<std::size_t>(range.first + t) * n + r] = __float2half_rn(value);
    }
  }
}

template <int TM, int TN, int TK, bool Dense>
cudaError_t launch(const __half* x, const int32_t* indptr, const uint8_t* packed,
                   const int32_t* rows, int m, int e, int n, int k, __half* out, cudaStream_t s) {
  const dim3 grid(1 + (n - 1) / TN, Dense ? 1 + (m - 1) / TM : m / TM + e);
  expert_project<TM, TN, TK, Dense><<<grid, 256, 0, s>>>(x, indptr, packed, rows, m, e, n, k, out);
  return cudaGetLastError();
}

}  // namespace

cudaError_t moe_group_exact_fast_mode(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                     const int32_t* rows, const int32_t* columns, int m, int e,
                                     int n, int k, __half* out, cudaStream_t stream,
                                     ExactGroupMode mode) {
  if (e <= 0 || e > 1024 || m < 16LL * e || m / 16 + e > 65535 || k % 256 != 0 || columns ||
      (reinterpret_cast<uintptr_t>(x) & 7) != 0) {
    return moe_group_exact_tiled(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  if (!x || !packed || !indptr || !rows || !out || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  if (mode == ExactGroupMode::kAuto) {
    // 65536 sorted routes, TP2: fastest of all three tested schedules for
    // the five Q4_K/Q5_K/IQ4_XS gate-up and Q5_K/Q6_K down cases on SM70.
    mode = ExactGroupMode::kTall256;
  }
  switch (mode) {
    case ExactGroupMode::kTall128:
      return launch<32, 16, 128, false>(x, indptr, packed, rows, m, e, n, k, out, stream);
    case ExactGroupMode::kTall256:
      return launch<32, 16, 256, false>(x, indptr, packed, rows, m, e, n, k, out, stream);
    case ExactGroupMode::kWide128:
      return launch<16, 32, 128, false>(x, indptr, packed, rows, m, e, n, k, out, stream);
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t moe_group_exact_fast(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                const int32_t* rows, const int32_t* columns, int m, int e,
                                int n, int k, __half* out, cudaStream_t stream) {
  return moe_group_exact_fast_mode(x, indptr, packed, rows, columns, m, e, n, k, out, stream,
                                    ExactGroupMode::kAuto);
}

cudaError_t linear_exact_fast(const __half* x, const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, int m, int n, int k, __half* out,
                              cudaStream_t stream) {
  // Dense mixed-format twin of the grouped kernel: the same 32x16x256 tile,
  // per-row descriptors and FP32 outer products, with a single virtual expert.
  // Q8_0 dense matrices keep their dedicated schedule; anything unaligned or
  // gathered falls back to the generic exact tiling.
  if (m < 16 || k % 256 != 0 || columns || (reinterpret_cast<uintptr_t>(x) & 7) ||
      (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return linear_exact_tiled(x, packed, rows, columns, m, n, k, out, stream);
  }
  if (!x || !packed || !rows || !out || n <= 0 || k <= 0) return cudaErrorInvalidValue;
  return launch<32, 16, 256, true>(x, nullptr, packed, rows, m, 1, n, k, out, stream);
}

}  // namespace mlc::llm::gguf_native
