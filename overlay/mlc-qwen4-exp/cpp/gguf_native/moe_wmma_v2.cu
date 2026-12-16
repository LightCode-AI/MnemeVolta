// SPDX-License-Identifier: Apache-2.0
// GGML block formulas and IQ4 codebook adapted from gguf_prefill.cu, based on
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

#include "moe_wmma_v2.h"

#include <cuda_runtime.h>
#include <mma.h>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {

namespace wmma = nvcuda::wmma;
constexpr unsigned kAll = 0xffffffffu;
constexpr int kWarps = 8, kThreads = 32 * kWarps, kExperts = 256;

struct Range {
  int expert, first, count;
};

// Find the last virtual start floor(indptr[e]/TM)+e <= tile in two warp
// probes. Extra virtual tiles of empty/short experts exit before decoding.
template <int TM>
__device__ __forceinline__ Range route(const int32_t* p, int tile, int m, int lane) {
  const int probe = lane * 8;
  const int group = (__popc(__ballot_sync(kAll, p[probe] / TM + probe <= tile)) - 1) * 8;
  const int idx = max(group, 0) + (lane & 7);
  const unsigned hits = __ballot_sync(kAll, p[idx] / TM + idx <= tile);
  const int expert = max(0, group + __popc(hits & 255u) - 1);
  const int start = p[expert], end = p[expert + 1];
  const int first = start + (tile - expert - start / TM) * TM;
  if (start < 0 || end > m || first < start || first >= end) return {expert, 0, 0};
  return {expert, first, min(TM, end - first)};
}

__device__ __forceinline__ float fp16(unsigned v) {
  return __half2float(__ushort_as_half(static_cast<unsigned short>(v)));
}

__device__ __forceinline__ unsigned le16(const uint8_t* p) {
  return p[0] | (static_cast<unsigned>(p[1]) << 8);
}

__device__ __forceinline__ int iq4_code(unsigned q) {
  const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
  const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
  return static_cast<int8_t>(__byte_perm(a, b, q & 7));
}

template <int V>
__device__ __forceinline__ unsigned load_q(const uint8_t* p) {
  if constexpr (V == 1) return *p;
  if constexpr (V == 2) return *reinterpret_cast<const uint16_t*>(p);
  return *reinterpret_cast<const uint32_t*>(p);
}

// All arithmetic up to this point is FP32, even for Q4_K scale/minima.
// Vectorize the store, not the arithmetic: rounding either factor to FP16
// earlier would change the old WMMA inputs.
template <int V>
__device__ __forceinline__ void put(__half* dst, const float (&w)[V]) {
  if constexpr (V == 1) {
    *dst = __float2half_rn(w[0]);
  } else if constexpr (V == 2) {
    *reinterpret_cast<__half2*>(dst) = __floats2half2_rn(w[0], w[1]);
  } else {
    static_assert(V == 4);
    struct alignas(8) Half4 {
      __half2 lo, hi;
    };
    *reinterpret_cast<Half4*>(dst) = {__floats2half2_rn(w[0], w[1]), __floats2half2_rn(w[2], w[3])};
  }
}

// Store B's even K32 groups together followed by the odd ones. Each half of
// the warp's unpack then issues consecutive vector stores in the Q4/Q5 path.
// Matrix A remains in original order. Only shared-memory addresses change.
template <int TK>
__device__ __forceinline__ int b_index(int c) {
  return (c / 64) * 32 + (c & 31) + ((c & 32) ? TK / 2 : 0);
}

template <int TK, bool Q5>
__device__ __forceinline__ void decode_k(const uint8_t* row, int base, int lane, __half* dst) {
  constexpr int V = TK / 64;
  const int pair = ((base & 255) + lane * V * 2) / 64;
  const int col = lane * V % 32;
  const uint8_t* p = row + (base / 256) * (Q5 ? 176 : 144);
  const uint4 h = *reinterpret_cast<const uint4*>(p);
  const unsigned lo = load_q<V>(p + (Q5 ? 48 : 16) + pair * 32 + col);
  const unsigned hi = Q5 ? load_q<V>(p + 16 + col) >> (2 * pair) : 0;
  const int shift = (pair & 1) * 16;
  const unsigned s = h.y >> shift, m = h.z >> shift, t = h.w >> shift;
  const unsigned sc = pair < 2 ? s & 0x3f3f : ((s >> 2) & 0x3030) | (t & 0x0f0f);
  const unsigned mn = pair < 2 ? m & 0x3f3f : ((m >> 2) & 0x3030) | ((t >> 4) & 0x0f0f);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const float d = fp16(h.x) * ((sc >> (8 * j)) & 63);
    const float dm = fp16(h.x >> 16) * ((mn >> (8 * j)) & 63);
    const unsigned qs = ((lo >> (4 * j)) & 0x0f0f0f0fu) | (((hi >> j) & 0x01010101u) << 4);
    float w[V];
#pragma unroll
    for (int i = 0; i < V; ++i) w[i] = d * static_cast<int>((qs >> (8 * i)) & 31) - dm;
    put(dst + j * (TK / 2) + lane * V, w);
  }
}

template <int TK>
__device__ __forceinline__ void decode_iq(const uint8_t* row, int base, int lane, __half* dst,
                                          float code) {
  constexpr int V = TK / 64;
  const int g = ((base & 255) + lane * V * 2) / 32;
  const uint8_t* p = row + (base / 256) * 136;
  const uint2 h = *reinterpret_cast<const uint2*>(p);
  const unsigned qs = load_q<V>(p + 8 + (base & 255) / 2 + lane * V);
  const unsigned lo = (h.y >> (g * 4)) & 15, hi = (h.x >> (16 + g * 2)) & 3;
  const float d = fp16(h.x) * (static_cast<int>(lo | (hi << 4)) - 32);
  const int c = b_index<TK>(lane * V / 16 * 32 + lane * V % 16);
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    float w[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
      const unsigned q = (qs >> (8 * i + 4 * j)) & 15;
      w[i] = d * __shfl_sync(kAll, code, q);
    }
    put(dst + c + 16 * j, w);
  }
}

template <int TK>
__device__ __forceinline__ void decode_q6(const uint8_t* row, int base, int lane, __half* dst) {
  constexpr int V = TK / 128;
  const int half = (base & 255) / 128 + lane * V / 32;
  const int col = lane * V % 32;
  const uint8_t* p = row + (base / 256) * 210;
  const float d = fp16(load_q<2>(p + 208));
  const unsigned high = load_q<V>(p + 128 + half * 32 + col);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned low = load_q<V>(p + half * 64 + (j % 2) * 32 + col);
    const float scale = d * static_cast<int8_t>(p[192 + half * 8 + 2 * j + col / 16]);
    const unsigned qs = ((low >> (j / 2 * 4)) & 0x0f0f) | (((high >> (2 * j)) & 0x0303) << 4);
    float w[V];
#pragma unroll
    for (int i = 0; i < V; ++i) w[i] = scale * (static_cast<int>((qs >> (8 * i)) & 63) - 32);
    put(dst + b_index<TK>(lane * V / 32 * 128 + j * 32 + col), w);
  }
}

// Byte-addressable fallback for arbitrary mixtures inside a producer warp,
// non-aligned GGUF rows, scalar/Q8 rows, and corrupt descriptors. No vector
// load is issued until all the producer's rows have passed their checks.
template <int TK>
__device__ __forceinline__ void generic(const uint8_t* row, int type, int base, int lane,
                                        __half* dst) {
#pragma unroll 1
  for (int i = lane; i < TK; i += 32) {
    const int c = base + i, g = c / 32 % 8, b = c / 256;
    const uint8_t* p = row;
    __half value;
    switch (type) {
      case kQ4_K:
      case kQ5_K: {
        const bool q5 = type == kQ5_K;
        p += b * (q5 ? 176 : 144);
        const uint8_t* s = p + 4;
        const int sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        const int lo = p[(q5 ? 48 : 16) + (g / 2) * 32 + lane];
        const int hi = q5 ? p[16 + lane] : 0;
        const int q = ((lo >> ((g & 1) * 4)) & 15) | (((hi >> g) & 1) << 4);
        value = __float2half_rn((fp16(le16(p)) * sc) * q - fp16(le16(p + 2)) * mn);
        break;
      }
      case kIQ4_XS: {
        p += b * 136;
        const int lo = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
        const int sc = (lo | (((le16(p + 2) >> (g * 2)) & 3) << 4)) - 32;
        const int q = (p[8 + g * 16 + lane % 16] >> (lane / 16 * 4)) & 15;
        value = __float2half_rn((fp16(le16(p)) * sc) * iq4_code(q));
        break;
      }
      case kQ6_K: {
        p += b * 210;
        const int lo = p[g / 4 * 64 + (g & 1) * 32 + lane];
        const int hi = p[128 + g / 4 * 32 + lane];
        const int q = ((lo >> ((g & 2) * 2)) & 15) | (((hi >> ((g & 3) * 2)) & 3) << 4);
        const int sc = static_cast<int8_t>(p[192 + 2 * g + lane / 16]);
        value = __float2half_rn((fp16(le16(p + 208)) * sc) * (q - 32));
        break;
      }
      case kQ8_0:
        p += c / 32 * 34;
        value = __float2half_rn(fp16(le16(p)) * static_cast<int8_t>(p[2 + lane]));
        break;
      case kF16: value = __ushort_as_half(le16(p + 2 * c)); break;
      case kBF16: value = __float2half_rn(__uint_as_float(le16(p + 2 * c) << 16)); break;
      case kF32:
        value = __float2half_rn(__uint_as_float(le16(p + 4 * c) | (le16(p + 4 * c + 2) << 16)));
        break;
      default: value = __ushort_as_half(0x7e00);
    }
    dst[b_index<TK>(i)] = value;
  }
}

template <int TK, int R, GGMLType Type>
__device__ __forceinline__ void unpack(const uint8_t* packed, int offset, int base, int lane,
                                       __half (*b)[TK + 8], float code) {
  // Issue independent vector reads from two rows at a time. Each entire warp
  // processes a single row, so INT8 scale broadcasts are warp-uniform.
#pragma unroll 2
  for (int i = 0; i < R; ++i) {
    const auto* row = packed + __shfl_sync(kAll, offset, i);
    if constexpr (Type == kQ4_K || Type == kQ5_K) {
      decode_k<TK, Type == kQ5_K>(row, base, lane, b[i]);
    } else if constexpr (Type == kIQ4_XS) {
      decode_iq<TK>(row, base, lane, b[i], code);
    } else {
      decode_q6<TK>(row, base, lane, b[i]);
    }
  }
}

template <int TM, int TN, int TK>
__global__ __launch_bounds__(kThreads, 2) void project_v2(
    const __half* __restrict__ x, const int32_t* __restrict__ indptr,
    const uint8_t* __restrict__ packed, const int2* __restrict__ rows, int m, int n, int k,
    __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int kPitch = TK + 8;
  constexpr int kRows = TN / kWarps, kWarpsN = TN / 32, kWarpsM = kWarps / (2 * kWarpsN);
  constexpr int kRepeat = TM / (8 * kWarpsM);
  static_assert((TK == 128 || TK == 256) && TM == kWarpsM * 8 * kRepeat);
  union Tile {
    struct {
      __half a[TM][kPitch];
      __half b[TN][kPitch];
    } in;
    float partial[2][TM][TN];
  };
  __shared__ __align__(32) Tile smem;
  const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
  const auto r = route<TM>(indptr, blockIdx.y, m, lane);
  if (!r.count) return;
  const int col = blockIdx.x * TN;
  const int2 desc = rows[r.expert * n + col + warp * kRows + lane % kRows];
  const int type = desc.x < 0 ? -1 : desc.y;
  const int first_type = __shfl_sync(kAll, type, 0);
  const int align = type == kQ6_K ? 2 : type == kIQ4_XS ? 8 : 16;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(packed) + desc.x;
  const bool uniform = __all_sync(kAll, type == first_type && !(addr & (align - 1)));
  const int format = uniform ? first_type : -1;
  const float code = iq4_code(lane & 15);
  const int wk = warp & 1, wn = (warp / 2 % kWarpsN) * 32;
  const int wm = (warp / (2 * kWarpsN)) * kRepeat * 8;
  wmma::fragment<wmma::accumulator, 8, 32, 16, float> sum[kRepeat];
#pragma unroll
  for (int i = 0; i < kRepeat; ++i) wmma::fill_fragment(sum[i], 0.f);
#pragma unroll 1
  for (int base = 0; base < k; base += TK) {
#pragma unroll
    for (int i = 0; i < TM * TK / (8 * kThreads); ++i) {
      const int j = (tid + i * kThreads) * 8;
      const int tr = j / TK, c = j % TK;
      uint4 v = make_uint4(0, 0, 0, 0);
      if (tr < r.count) v = *reinterpret_cast<const uint4*>(x + (r.first + tr) * k + base + c);
      *reinterpret_cast<uint4*>(&smem.in.a[tr][c]) = v;
    }
    auto* b = &smem.in.b[warp * kRows];
    switch (format) {
      case kQ4_K: unpack<TK, kRows, kQ4_K>(packed, desc.x, base, lane, b, code); break;
      case kQ5_K: unpack<TK, kRows, kQ5_K>(packed, desc.x, base, lane, b, code); break;
      case kIQ4_XS: unpack<TK, kRows, kIQ4_XS>(packed, desc.x, base, lane, b, code); break;
      case kQ6_K: unpack<TK, kRows, kQ6_K>(packed, desc.x, base, lane, b, code); break;
      default:
#pragma unroll 1
        for (int i = 0; i < kRows; ++i) {
          const int off = __shfl_sync(kAll, desc.x, i);
          generic<TK>(packed + max(off, 0), __shfl_sync(kAll, type, i), base, lane, b[i]);
        }
    }
    __syncthreads();
    // Exactly project<true,false,4>'s two chains of m8n32k16 products:
    // wk=0 visits [0,16,64,80,...], wk=1 visits [32,48,96,112,...].
#pragma unroll
    for (int j = 0; j < TK / 2; j += 16) {
      const int ka = (j / 32) * 64 + wk * 32 + j % 32;
      wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bf;
      wmma::load_matrix_sync(bf, &smem.in.b[wn][wk * (TK / 2) + j], kPitch);
#pragma unroll
      for (int i = 0; i < kRepeat; ++i) {
        wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> af;
        wmma::load_matrix_sync(af, &smem.in.a[wm + i * 8][ka], kPitch);
        wmma::mma_sync(sum[i], af, bf, sum[i]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int i = 0; i < kRepeat; ++i) {
    wmma::store_matrix_sync(&smem.partial[wk][wm + i * 8][wn], sum[i], TN, wmma::mem_row_major);
  }
  __syncthreads();
  for (int j = tid * 2; j < r.count * TN; j += 2 * kThreads) {
    const int tr = j / TN, tc = j % TN;
    const auto a = *reinterpret_cast<float2*>(&smem.partial[0][tr][tc]);
    const auto b = *reinterpret_cast<float2*>(&smem.partial[1][tr][tc]);
    *reinterpret_cast<__half2*>(out + (r.first + tr) * n + col + tc) =
        __floats2half2_rn(a.x + b.x, a.y + b.y);
  }
#else
  asm volatile("trap;");
#endif
}

template <int TM, int TN, int TK>
cudaError_t launch(const __half* x, const int32_t* indptr, const uint8_t* packed,
                   const int32_t* rows, int m, int n, int k, __half* out, cudaStream_t stream) {
  const dim3 grid(n / TN, m / TM + kExperts);
  project_v2<TM, TN, TK><<<grid, kThreads, 0, stream>>>(
      x, indptr, packed, reinterpret_cast<const int2*>(rows), m, n, k, out);
  return cudaGetLastError();
}

}  // namespace

#include "moe_wmma_v3.cuh"

namespace {

// 512 tokens x top-8, one CTA per (expert, N32). Each producer warp owns
// four GGML rows. Decode all four headers together: one lane per K32 group
// instead of each lane decoding the same four pairs of scales independently.
// Only metadata is exchanged. Keep the FP32 expressions and V2's FP16 stores.
// SM70: integer-to-float and float-to-half conversions compete for the
// conversion pipe. PRMT inserts a byte into the low mantissa bits of 2^23,
// whose ulp is 1. The explicit RN subtraction is exact and cannot fuse with
// the scale. This is NOT a bias adjustment of the subsequent FFMA.
template <bool Permute, int Zero>
__device__ __forceinline__ float pp_byte(unsigned qs, int v) {
  if constexpr (Permute) {
    unsigned bits = __byte_perm(qs, 0x4b000000u, 0x7650u | v);
    return __fsub_rn(__uint_as_float(bits), 8388608.f + Zero);
  } else {
    return static_cast<int>((qs >> (8 * v)) & (Zero ? 63 : 31)) - Zero;
  }
}

template <bool Q5, bool Permute = false>
__device__ __forceinline__ void next_k(const uint8_t* p, int off, int lane,
                                       __half (*b)[264]) {
  const int g = lane & 7;
  const uint4 h = *reinterpret_cast<const uint4*>(p + __shfl_sync(kAll, off, lane / 8));
  const int sh = (g & 3) * 8;
  const unsigned s = h.y >> sh, m = h.z >> sh, t = h.w >> sh;
  const unsigned sc = g < 4 ? s & 63 : ((s >> 2) & 48) | (t & 15);
  const unsigned mn = g < 4 ? m & 63 : ((m >> 2) & 48) | ((t >> 4) & 15);
  const float scale = fp16(h.x) * sc, bias = fp16(h.x >> 16) * mn;
  const int pair = lane / 8;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto* row = p + __shfl_sync(kAll, off, i);
    const unsigned lo = load_q<4>(row + (Q5 ? 48 : 16) + lane * 4);
    const unsigned hi = Q5 ? load_q<4>(row + 16 + (lane & 7) * 4) >> (2 * pair) : 0;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int src = i * 8 + pair * 2 + j;
      const float d = __shfl_sync(kAll, scale, src), dm = __shfl_sync(kAll, bias, src);
      const unsigned qs = ((lo >> (4 * j)) & 0x0f0f0f0fu) | (((hi >> j) & 0x01010101u) << 4);
      float w[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) w[v] = d * pp_byte<Permute, 0>(qs, v) - dm;
      put(b[i] + j * 128 + lane * 4, w);
    }
  }
}

__device__ __forceinline__ void next_iq(const uint8_t* p, int off, int lane,
                                        __half (*b)[264]) {
  const float code = iq4_code(lane & 15);
  const int group = lane & 7;
  const uint2 h = *reinterpret_cast<const uint2*>(p + __shfl_sync(kAll, off, lane / 8));
  const unsigned lo = (h.y >> (group * 4)) & 15, hi = (h.x >> (16 + group * 2)) & 3;
  const float scale = fp16(h.x) * (static_cast<int>(lo | (hi << 4)) - 32);
  // Read the same 128 bytes but own even K32 groups in the first half warp,
  // odd in the second. Thus concurrent shared stores no longer alias banks.
  const int g = ((lane / 4) & 3) * 2 + lane / 16;
  const int col = (lane & 3) * 4;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto* row = p + __shfl_sync(kAll, off, i);
    const unsigned qs = load_q<4>(row + 8 + g * 16 + col);
    const float d = __shfl_sync(kAll, scale, i * 8 + g);
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float w[4];
#pragma unroll
      for (int v = 0; v < 4; ++v) {
        const unsigned q = (qs >> (8 * v + 4 * j)) & 15;
        w[v] = d * __shfl_sync(kAll, code, q);
      }
      put(b[i] + (lane / 4) * 32 + col + 16 * j, w);
    }
  }
}

template <bool Permute = false>
__device__ __forceinline__ void next_q6(const uint8_t* p, int off, int lane,
                                        __half (*b)[264]) {
  const int half = lane / 16, col = (lane & 15) * 2;
  // Two rows at a time, each lane scales one signed K16 coefficient.
#pragma unroll
  for (int t = 0; t < 4; t += 2) {
    const auto* head = p + __shfl_sync(kAll, off, t + half);
    const float scale = fp16(load_q<2>(head + 208)) * static_cast<int8_t>(head[192 + (lane & 15)]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const auto* row = p + __shfl_sync(kAll, off, t + i);
      const unsigned high = load_q<2>(row + 128 + half * 32 + col);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned low = load_q<2>(row + half * 64 + (j % 2) * 32 + col);
        const float d = __shfl_sync(kAll, scale, i * 16 + half * 8 + 2 * j + col / 16);
        const unsigned qs = ((low >> (j / 2 * 4)) & 0x0f0f) | (((high >> (2 * j)) & 0x0303) << 4);
        float w[2];
#pragma unroll
        for (int v = 0; v < 2; ++v) w[v] = d * pp_byte<Permute, 32>(qs, v);
        put(b[t + i] + b_index<256>(half * 128 + j * 32 + col), w);
      }
    }
  }
}

template <bool Permute = false>
__device__ __forceinline__ void next_unpack(const uint8_t* p, int2 desc, int type, int format,
                                           int base, int lane, __half (*b)[264]) {
  switch (format) {
    case kQ4_K: next_k<false, Permute>(p + (base / 256) * 144, desc.x, lane, b); break;
    case kQ5_K: next_k<true, Permute>(p + (base / 256) * 176, desc.x, lane, b); break;
    case kIQ4_XS: next_iq(p + (base / 256) * 136, desc.x, lane, b); break;
    case kQ6_K: next_q6<Permute>(p + (base / 256) * 210, desc.x, lane, b); break;
    default:
#pragma unroll 1
      for (int i = 0; i < 4; ++i) {
        const int off = __shfl_sync(kAll, desc.x, i);
        generic<256>(p + max(off, 0), __shfl_sync(kAll, type, i), base, lane, b[i]);
      }
  }
}

// Down has just one K tile: keep it resident through *all* 32-row batches
// of this expert. Its shared partials do not alias B. Gate retains V3's
// coalesced A staging, reusing that space for partials after the last K tile.
// Policy 0: shipped path. Policy 1: PRMT conversion only. Policy 2:
// direct loads with 3 CTAs/SM (gate), staged A + B (down). Policy 3:
// stage 48 rows for gate, reuse each B fragment for rows 32..47; down
// uses direct loads but also reuses B fragments on hot experts.
template <bool Down, int Policy = 0>
__global__ __launch_bounds__(kThreads, (Down ? Policy != 2 : Policy == 2) ? 3 : 2) void project_next(
    const __half* __restrict__ x, const int32_t* __restrict__ indptr,
    const uint8_t* __restrict__ packed, const int2* __restrict__ rows, __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int M = 4096, N = Down ? 2048 : 512, K = Down ? 256 : 2048;
  constexpr bool Direct = Down != (Policy == 2);
  constexpr int TM = Policy == 3 ? 48 : 32;
  __shared__ __align__(32) __half b[32][264];
  union Scratch {
    __half a[Direct ? 1 : TM][264];
    float partial[2][TM][32];
  };
  __shared__ __align__(32) Scratch smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int wk = warp & 1, wm = (warp / 2) * 8;
  const int expert = blockIdx.y, col = blockIdx.x * 32;
  const int start = indptr[expert], end = indptr[expert + 1];
  if (start < 0 || end > M || start >= end) return;
  const int2 desc = rows[expert * N + col + warp * 4 + (lane & 3)];
  const int type = desc.x < 0 ? -1 : desc.y;
  const int first_type = __shfl_sync(kAll, type, 0);
  const int align = type == kQ6_K ? 2 : type == kIQ4_XS ? 8 : 16;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(packed) + desc.x;
  const bool uniform = __all_sync(kAll, type == first_type && !(addr & (align - 1)));
  const int format = uniform ? first_type : -1;
  if constexpr (Down) {
    next_unpack<(Policy != 0)>(packed, desc, type, format, 0, lane, &b[warp * 4]);
    if constexpr (Direct) __syncthreads();
  }
#pragma unroll 1
  for (int first = start; first < end; first += TM) {
    const int count = min(TM, end - first);
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> sum;
    [[maybe_unused]] wmma::fragment<wmma::accumulator, 8, 32, 16, float> second;
    wmma::fill_fragment(sum, 0.f);
    if constexpr (TM > 32) wmma::fill_fragment(second, 0.f);
#pragma unroll 1
    for (int base = 0; base < K; base += 256) {
      if constexpr (!Direct) {
#pragma unroll
        for (int tr = warp; tr < TM; tr += kWarps) {
          if (tr < ((count + 7) & ~7)) {
            const int row = min(M - 1, first + tr);
            *reinterpret_cast<uint4*>(&smem.a[tr][lane * 8]) =
                *reinterpret_cast<const uint4*>(x + row * K + base + lane * 8);
          }
        }
      }
      if constexpr (!Down)
        next_unpack<(Policy != 0)>(packed, desc, type, format, base, lane, &b[warp * 4]);
      if constexpr (!Down || !Direct) __syncthreads();
      if (wm < count) {
        constexpr int unroll_k = Policy >= 2 ? 2 : (Down ? 4 : 8);
#pragma unroll unroll_k
        for (int j = 0; j < 128; j += 16) {
          const int ka = (j / 32) * 64 + wk * 32 + j % 32;
          wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bf;
          wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> af;
          wmma::load_matrix_sync(bf, &b[0][wk * 128 + j], 264);
          if constexpr (Direct) {
            wmma::load_matrix_sync(af, x + min(M - 8, first + wm) * K + base + ka, K);
          } else {
            wmma::load_matrix_sync(af, &smem.a[wm][ka], 264);
          }
          wmma::mma_sync(sum, af, bf, sum);
          if constexpr (TM > 32) {
            if (wm + 32 < count) {
              if constexpr (Direct) {
                wmma::load_matrix_sync(af, x + min(M - 8, first + wm + 32) * K + base + ka, K);
              } else {
                wmma::load_matrix_sync(af, &smem.a[wm + 32][ka], 264);
              }
              wmma::mma_sync(second, af, bf, second);
            }
          }
        }
      }
      if constexpr (!Down || !Direct) __syncthreads();
    }
    if (wm < count) wmma::store_matrix_sync(&smem.partial[wk][wm][0], sum, 32, wmma::mem_row_major);
    if constexpr (TM > 32) {
      if (wm + 32 < count)
        wmma::store_matrix_sync(&smem.partial[wk][wm + 32][0], second, 32, wmma::mem_row_major);
    }
    __syncthreads();
    for (int j = tid * 2; j < count * 32; j += 2 * kThreads) {
      const int tr = j / 32, tc = j % 32;
      const int src = tr + (Direct ? max(0, first + (tr & ~7) + 8 - M) : 0);
      const auto a = *reinterpret_cast<float2*>(&smem.partial[0][src][tc]);
      const auto d = *reinterpret_cast<float2*>(&smem.partial[1][src][tc]);
      *reinterpret_cast<__half2*>(out + (first + tr) * N + col + tc) =
          __floats2half2_rn(a.x + d.x, a.y + d.y);
    }
    if (first + TM < end) __syncthreads();  // protect shared partials on reuse
  }
#else
  asm volatile("trap;");
#endif
}

template <bool Down, int Policy = 0>
cudaError_t launch_next(const __half* x, const int32_t* indptr, const uint8_t* packed,
                        const int32_t* rows, int m, int n, int k, __half* out, cudaStream_t stream) {
  if ((Down || Policy == 2) && (reinterpret_cast<uintptr_t>(x) & 31)) {
    if constexpr (!Down) return launch_next<false>(x, indptr, packed, rows, m, n, k, out, stream);
    return launch<32, 64, 128>(x, indptr, packed, rows, m, n, k, out, stream);
  }
  const dim3 grid(n / 32, kExperts);
  project_next<Down, Policy><<<grid, kThreads, 0, stream>>>(
      x, indptr, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

// PP6 gate/up: each octet owns one GGML row, including its metadata. Two 64-byte
// stripes give each lane eight adjacent values per vector store. Q5's high
// bits need only one load per stripe pair. No assumption about row spacing.
struct Stripe {
  uint4 h;
  uint2 lo[2], hi;
};

__device__ __forceinline__ Stripe fetch_stripe(const uint8_t* row, int format, int tile, int lane) {
  Stripe q;
  const int c = (lane & 7) * 8;
  if (format == kIQ4_XS) {
    const auto* p = row + tile * 136;
    const uint2 h = *reinterpret_cast<const uint2*>(p);
    q.h = make_uint4(h.x, h.y, 0, 0);
    q.lo[0] = *reinterpret_cast<const uint2*>(p + 8 + c);
    q.lo[1] = *reinterpret_cast<const uint2*>(p + 72 + c);
    q.hi = make_uint2(0, 0);
  } else {
    const bool q5 = format == kQ5_K;
    const auto* p = row + tile * (q5 ? 176 : 144);
    const auto* l = p + (q5 ? 48 : 16) + c;
    q.h = *reinterpret_cast<const uint4*>(p);
    q.lo[0] = *reinterpret_cast<const uint2*>(l);
    q.lo[1] = *reinterpret_cast<const uint2*>(l + 64);
    q.hi = q5 ? *reinterpret_cast<const uint2*>(p + 16 + (c & 31)) : make_uint2(0, 0);
  }
  return q;
}

template <bool IQ>
__device__ __forceinline__ void expand_stripe(const Stripe& q, int lane, __half (*b)[264]) {
  const int g = lane & 7;
  const auto h = q.h;
  float scale, bias = 0.f;
  if constexpr (IQ) {
    const unsigned lo = (h.y >> (g * 4)) & 15, hi = (h.x >> (16 + g * 2)) & 3;
    scale = fp16(h.x) * (static_cast<int>(lo | (hi << 4)) - 32);
  } else {
    const int sh = (g & 3) * 8;
    const unsigned s = h.y >> sh, m = h.z >> sh, t = h.w >> sh;
    const unsigned sc = g < 4 ? s & 63 : ((s >> 2) & 48) | (t & 15);
    const unsigned mn = g < 4 ? m & 63 : ((m >> 2) & 48) | ((t >> 4) & 15);
    scale = fp16(h.x) * sc;
    bias = fp16(h.x >> 16) * mn;
  }
  const float code = iq4_code(lane & 15);
#pragma unroll
  for (int t = 0; t < 2; ++t) {
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int group = t * 4 + (IQ ? g / 2 : (g / 4) * 2 + j);
      const float d = __shfl_sync(kAll, scale, group, 8);
      const float dm = __shfl_sync(kAll, bias, group, 8);
      const int col = IQ ? (g & 1) * 8 + j * 16 : (g & 3) * 8;
      struct alignas(16) Half8 {
        __half2 pair[4];
      } v;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const unsigned lo = i ? q.lo[t].y : q.lo[t].x;
        const unsigned hi = i ? q.hi.y : q.hi.x;
        const unsigned qs = ((lo >> (4 * j)) & 0x0f0f0f0fu) | (((hi >> group) & 0x01010101u) << 4);
        float w[4];
#pragma unroll
        for (int z = 0; z < 4; ++z) {
          if constexpr (IQ) w[z] = d * __shfl_sync(kAll, code, (qs >> (8 * z)) & 15);
          else w[z] = d * pp_byte<true, 0>(qs, z) - dm;
        }
        v.pair[2 * i] = __floats2half2_rn(w[0], w[1]);
        v.pair[2 * i + 1] = __floats2half2_rn(w[2], w[3]);
      }
      *reinterpret_cast<Half8*>(b[lane / 8] + b_index<256>(group * 32 + col)) = v;
    }
  }
}

// Keep the two ordered K32 chains. Stage the first 24 of up to 64 routed
// rows for coalesced loads, then reclaim the input tile for the epilogue.
constexpr int kGateTile = 64;
__global__ __launch_bounds__(kThreads, 3) void project_prefix_gate(
    const __half* __restrict__ x, const int32_t* __restrict__ indptr,
    const uint8_t* __restrict__ packed, const int2* __restrict__ rows, __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int TM = kGateTile, Staged = 24, M = 4096, N = 512, K = 2048;
  union Tile {
    __half in[32 + Staged][264];  // B, then A prefix
    float partial[2][TM][32];
  };
  __shared__ __align__(32) Tile smem;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int wk = warp & 1, wm = (warp / 2) * 8;
  const auto r = route<TM>(indptr, blockIdx.y, M, lane);
  if (!r.count) return;
  const int col = blockIdx.x * 32;
  const int2 desc = rows[r.expert * N + col + warp * 4 + (lane & 3)];
  const int type = desc.x < 0 ? -1 : desc.y;
  const int first_type = __shfl_sync(kAll, type, 0);
  const int align = type == kQ6_K ? 2 : type == kIQ4_XS ? 8 : 16;
  const uintptr_t addr = reinterpret_cast<uintptr_t>(packed) + desc.x;
  const bool uniform = __all_sync(kAll, type == first_type && !(addr & (align - 1)));
  const int format = uniform ? first_type : -1;
  wmma::fragment<wmma::accumulator, 8, 32, 16, float> sum[TM / 32];
#pragma unroll
  for (int i = 0; i < TM / 32; ++i) wmma::fill_fragment(sum[i], 0.f);
  const bool stripes = format == kQ4_K || format == kQ5_K || format == kIQ4_XS;
  const uint8_t* row_base = packed;
  Stripe q;
  if (stripes) {
    row_base += __shfl_sync(kAll, desc.x, lane / 8);
    q = fetch_stripe(row_base, format, 0, lane);
  }
#pragma unroll 1
  for (int base = 0; base < K; base += 256) {
#pragma unroll
    for (int tr = warp; tr < Staged; tr += kWarps) {
      if (tr < ((r.count + 7) & ~7)) {
        const int row = min(M - 1, r.first + tr);
        *reinterpret_cast<uint4*>(&smem.in[32 + tr][lane * 8]) =
            *reinterpret_cast<const uint4*>(x + row * K + base + lane * 8);
      }
    }
    if (stripes) {
      if (format == kIQ4_XS) expand_stripe<true>(q, lane, &smem.in[warp * 4]);
      else expand_stripe<false>(q, lane, &smem.in[warp * 4]);
      // Issue the next compressed payload before consuming this B via WMMA.
      if (base + 256 < K) q = fetch_stripe(row_base, format, base / 256 + 1, lane);
    } else {
      next_unpack<true>(packed, desc, type, format, base, lane, &smem.in[warp * 4]);
    }
    __syncthreads();
    if (wm < r.count) {
#pragma unroll 2
      for (int j = 0; j < 128; j += 16) {
        const int ka = (j / 32) * 64 + wk * 32 + j % 32;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bf;
        wmma::load_matrix_sync(bf, &smem.in[0][wk * 128 + j], 264);
#pragma unroll
        for (int i = 0; i < TM / 32; ++i) {
          const int tr = wm + i * 32;
          if (tr < r.count) {
            wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> af;
            if (tr < Staged) {
              wmma::load_matrix_sync(af, &smem.in[32 + tr][ka], 264);
            } else {
              const int row = min(M - 8, r.first + tr);
              wmma::load_matrix_sync(af, x + row * K + base + ka, K);
            }
            wmma::mma_sync(sum[i], af, bf, sum[i]);
          }
        }
      }
    }
    __syncthreads();  // before overwriting B with either next K or partials
  }
#pragma unroll
  for (int i = 0; i < TM / 32; ++i) {
    const int tr = wm + i * 32;
    if (tr < r.count)
      wmma::store_matrix_sync(&smem.partial[wk][tr][0], sum[i], 32, wmma::mem_row_major);
  }
  __syncthreads();
  for (int j = tid * 2; j < r.count * 32; j += 2 * kThreads) {
    const int tr = j / 32, tc = j % 32;
    // Direct suffix only: undo the shift of a fragment crossing the end of X.
    const int src = tr + (tr < Staged ? 0 : max(0, r.first + (tr & ~7) + 8 - M));
    const auto a = *reinterpret_cast<float2*>(&smem.partial[0][src][tc]);
    const auto b = *reinterpret_cast<float2*>(&smem.partial[1][src][tc]);
    *reinterpret_cast<__half2*>(out + (r.first + tr) * N + col + tc) =
        __floats2half2_rn(a.x + b.x, a.y + b.y);
  }
#else
  asm volatile("trap;");
#endif
}

// PP7 down: one CTA per (expert, N64), keeping all of K in B across
// arbitrarily many batches. Both N halves consume the same staged A.
// 33792 bytes of B + 8448 of A/partials, 2 CTAs per V100 SM.
__global__ __launch_bounds__(kThreads, 2) void project_resident_down(
    const __half* __restrict__ x, const int32_t* __restrict__ indptr,
    const uint8_t* __restrict__ packed, const int2* __restrict__ rows, __half* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  constexpr int M = 4096, N = 2048, K = 256;
  __shared__ __align__(32) __half b[64][264];
  union Scratch {
    __half a[16][264];
    float partial[2][16][64];
  };
  __shared__ __align__(32) Scratch smem;
  const int expert = blockIdx.y, col = blockIdx.x * 64;
  const int start = indptr[expert], end = indptr[expert + 1];
  if (start < 0 || end > M || start >= end) return;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  const int wk = warp & 1, wn = (warp / 2 % 2) * 32, wm = (warp / 4) * 8;
#pragma unroll 2
  for (int i = 0; i < 2; ++i) {
    const int off = warp * 4 + i * 32;
    const int2 desc = rows[expert * N + col + off + (lane & 3)];
    const int type = desc.x < 0 ? -1 : desc.y;
    const int first_type = __shfl_sync(kAll, type, 0);
    const int align = type == kQ6_K ? 2 : type == kIQ4_XS ? 8 : 16;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(packed) + desc.x;
    const bool uniform = __all_sync(kAll, type == first_type && !(addr & (align - 1)));
    next_unpack<true>(packed, desc, type, uniform ? first_type : -1, 0, lane, &b[off]);
  }
#pragma unroll 1
  for (int first = start; first < end; first += 16) {
    const int count = min(16, end - first);
#pragma unroll
    for (int tr = warp; tr < 16; tr += kWarps) {
      if (tr < ((count + 7) & ~7)) {
        const int row = min(M - 1, first + tr);
        *reinterpret_cast<uint4*>(&smem.a[tr][lane * 8]) =
            *reinterpret_cast<const uint4*>(x + row * K + lane * 8);
      }
    }
    __syncthreads();
    wmma::fragment<wmma::accumulator, 8, 32, 16, float> sum;
    wmma::fill_fragment(sum, 0.f);
    if (wm < count) {
#pragma unroll 4
      for (int j = 0; j < 128; j += 16) {
        const int ka = (j / 32) * 64 + wk * 32 + j % 32;
        wmma::fragment<wmma::matrix_b, 8, 32, 16, __half, wmma::col_major> bf;
        wmma::fragment<wmma::matrix_a, 8, 32, 16, __half, wmma::row_major> af;
        wmma::load_matrix_sync(bf, &b[wn][wk * 128 + j], 264);
        wmma::load_matrix_sync(af, &smem.a[wm][ka], 264);
        wmma::mma_sync(sum, af, bf, sum);
      }
    }
    __syncthreads();  // partials alias A, never B
    if (wm < count) wmma::store_matrix_sync(&smem.partial[wk][wm][wn], sum, 64, wmma::mem_row_major);
    __syncthreads();
    for (int j = tid * 2; j < count * 64; j += 2 * kThreads) {
      const int tr = j / 64, tc = j % 64;
      const auto a = *reinterpret_cast<float2*>(&smem.partial[0][tr][tc]);
      const auto d = *reinterpret_cast<float2*>(&smem.partial[1][tr][tc]);
      *reinterpret_cast<__half2*>(out + (first + tr) * N + col + tc) =
          __floats2half2_rn(a.x + d.x, a.y + d.y);
    }
    if (first + 16 < end) __syncthreads();
  }
#else
  asm volatile("trap;");
#endif
}

// A single 0..3 sets both projections. 6 is gate/up only, 7 down only.
// Two digits select gate/up and down independently; zero keeps auto.
// Read per call for differential testing, rejecting malformed pairs as a unit.
int prefill_policy(bool down) {
  const char* pp = std::getenv("MV_BOOST_PP");
  if (!pp || !pp[0]) return 0;
  const auto common = [](char c) { return c >= '0' && c <= '3'; };
  if (!pp[1]) {
    const bool valid = common(pp[0]) || pp[0] == (down ? '7' : '6');
    return valid ? pp[0] - '0' : 0;
  }
  if (pp[2] || (!common(pp[0]) && pp[0] != '6') || (!common(pp[1]) && pp[1] != '7')) return 0;
  return pp[down ? 1 : 0] - '0';
}

}  // namespace

cudaError_t moe_group_prefill_v2_mode(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                      const int32_t* rows, const int32_t* columns, int m, int e,
                                      int n, int k, __half* out, cudaStream_t stream,
                                      MoeWmmaMode mode) {
  const bool shape = (n == 512 && k == 2048) || (n == 2048 && k == 256);
  if (e != kExperts || m < 16 * kExperts || m > 65536 || columns || !shape ||
      (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(rows) & 7) ||
      (reinterpret_cast<uintptr_t>(out) & 3)) {
    return moe_group_prefill(x, indptr, packed, rows, columns, m, e, n, k, out, stream);
  }
  if (!x || !indptr || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (mode == MoeWmmaMode::kAuto) {
#ifndef MLC_WMMA_V3_TEST
    if (m == 4096) {
      const int policy = prefill_policy(n == 2048);
      if (policy == 6) {
        // The direct suffix of A needs 32-byte alignment for WMMA.
        if (reinterpret_cast<uintptr_t>(x) & 31)
          return launch_next<false, 3>(x, indptr, packed, rows, m, n, k, out, stream);
        const dim3 grid(n / 32, m / kGateTile + kExperts);
        project_prefix_gate<<<grid, kThreads, 0, stream>>>(
            x, indptr, packed, reinterpret_cast<const int2*>(rows), out);
        return cudaGetLastError();
      }
      if (policy == 7) {
        const dim3 grid(n / 64, kExperts);
        project_resident_down<<<grid, kThreads, 0, stream>>>(
            x, indptr, packed, reinterpret_cast<const int2*>(rows), out);
        return cudaGetLastError();
      }
      if (policy) {
        auto run = n == 512 ? (policy == 1 ? launch_next<false, 1> :
                               policy == 2 ? launch_next<false, 2> : launch_next<false, 3>)
                            : (policy == 1 ? launch_next<true, 1> :
                               policy == 2 ? launch_next<true, 2> : launch_next<true, 3>);
        return run(x, indptr, packed, rows, m, n, k, out, stream);
      }
      // MLC_NEXT_PP: 1 = both, 2 = gate/up only, 3 = down only.
      static const int next = [] {
        const char* v = std::getenv("MLC_NEXT_PP");
        return v && v[0] >= '1' && v[0] <= '3' && !v[1] ? v[0] - '0' : 0;
      }();
      if (next == 1 || next == (n == 512 ? 2 : 3)) {
        return n == 512 ? launch_next<false>(x, indptr, packed, rows, m, n, k, out, stream)
                        : launch_next<true>(x, indptr, packed, rows, m, n, k, out, stream);
      }
    }
    // Tested for 512 tokens x eight selected experts. Keep the original
    // auto choices for all other sizes and for the differential test.
    static const bool adaptive = [] {
      const char* value = std::getenv("MLC_NATIVE_GROUP_WMMA_V3");
      return value && std::strcmp(value, "1") == 0;
    }();
    if (adaptive && m == 4096) {
      return n == 512 ? launch_v3<32, 256, false>(x, indptr, packed, rows, m, n, k, out, stream)
                      : launch_v3<64, 256, true>(x, indptr, packed, rows, m, n, k, out, stream);
    }
#endif
    // SM70 TP2 sweep: wider K for gate/up, wider N for the short-K down projection.
    mode = n == 512 ? MoeWmmaMode::k32x32x256 : MoeWmmaMode::k32x64x128;
  }
  switch (mode) {
    case MoeWmmaMode::k32x32x128: return launch<32, 32, 128>(x, indptr, packed, rows, m, n, k, out, stream);
    case MoeWmmaMode::k32x32x256: return launch<32, 32, 256>(x, indptr, packed, rows, m, n, k, out, stream);
    case MoeWmmaMode::k32x64x128: return launch<32, 64, 128>(x, indptr, packed, rows, m, n, k, out, stream);
    case MoeWmmaMode::k64x32x128: return launch<64, 32, 128>(x, indptr, packed, rows, m, n, k, out, stream);
    default: return cudaErrorInvalidValue;
  }
}

cudaError_t moe_group_prefill_v2(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                 const int32_t* rows, const int32_t* columns, int m, int e, int n,
                                 int k, __half* out, cudaStream_t stream) {
  return moe_group_prefill_v2_mode(x, indptr, packed, rows, columns, m, e, n, k, out, stream,
                                    MoeWmmaMode::kAuto);
}

}  // namespace mlc::llm::gguf_native
