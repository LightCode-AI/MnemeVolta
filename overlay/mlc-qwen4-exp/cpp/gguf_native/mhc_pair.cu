// SPDX-License-Identifier: Apache-2.0
// The mixed-row fallback uses the formulas and IQ4 codebook from gguf_kernels.cu,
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

#include "mhc_pair.h"
#include "gguf_kernels.h"
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace mhc_pair_impl {
constexpr unsigned kMask = 0xffffffffu;

__device__ __forceinline__ unsigned le16(const uint8_t* p) {
  return p[0] | (unsigned(p[1]) << 8);
}

__device__ __forceinline__ float fp16(const uint8_t* p) {
  return __half2float(__ushort_as_half(le16(p)));
}

// Keep the cold path out of the unrolled Q8 loop. In particular a Q8 descriptor
// with an odd byte offset is valid; it just can't use pairs of aligned bytes.
__device__ __forceinline__ float weight(const uint8_t* p, int type, int g, int l) {
  const int c = g * 32 + l;
  switch (type) {
    case kF16: return fp16(p + c * 2);
    case kBF16: return __uint_as_float(le16(p + c * 2) << 16);
    case kF32: return __uint_as_float(le16(p + c * 4) | (le16(p + c * 4 + 2) << 16));
    case kQ8_0: return fp16(p + g * 34) * int8_t(p[g * 34 + 2 + l]);
    case kQ4_K:
    case kQ5_K: {
      const auto* s = p + 4;
      const int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
      const int minimum = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
      const int lo = p[(type == kQ5_K ? 48 : 16) + (g >> 1) * 32 + l];
      int q = (lo >> ((g & 1) * 4)) & 15;
      if (type == kQ5_K) q |= ((p[16 + l] >> g) & 1) << 4;
      return (fp16(p) * scale) * q - fp16(p + 2) * minimum;
    }
    case kQ6_K: {
      const int h = g >> 2, part = g & 3;
      const int lo = p[h * 64 + (part & 1) * 32 + l];
      const int hi = p[128 + h * 32 + l];
      const int q = (((lo >> ((part >> 1) * 4)) & 15) | (((hi >> (part * 2)) & 3) << 4)) - 32;
      return fp16(p + 208) * int8_t(p[192 + 2 * g + l / 16]) * q;
    }
    case kIQ4_XS: {
      const int lo = (p[4 + g / 2] >> ((g & 1) * 4)) & 15;
      const int hi = (le16(p + 2) >> (g * 2)) & 3;
      const int q = (p[8 + g * 16 + l % 16] >> ((l / 16) * 4)) & 15;
      const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
      const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
      return (fp16(p) * ((lo | (hi << 4)) - 32)) * int8_t(__byte_perm(a, b, q & 7));
    }
    default: return __int_as_float(0x7fc00000);
  }
}

// Resolve a superblock for the 8192-wide down path. For up, g is always < 8.
__device__ __forceinline__ float scalar(const uint8_t* row, int type, int g, int l) {
  switch (type) {
    case kQ4_K: return weight(row + (g >> 3) * 144, kQ4_K, g & 7, l);
    case kQ5_K: return weight(row + (g >> 3) * 176, kQ5_K, g & 7, l);
    case kQ6_K: return weight(row + (g >> 3) * 210, kQ6_K, g & 7, l);
    case kIQ4_XS: return weight(row + (g >> 3) * 136, kIQ4_XS, g & 7, l);
    default: return weight(row, type, g, l);
  }
}

__device__ __forceinline__ float2 step(float2 a, float w, __half x, __half y) {
  return make_float2(__fmaf_rn(w, __half2float(x), a.x), __fmaf_rn(w, __half2float(y), a.y));
}

__device__ __forceinline__ __half sigmoid(__half x) {
  const __half one = __float2half_rn(1.f);
  return one / (one + hexp(-x));
}

// One lane per stream leader. Shuffle the two tokens together, but use the
// same scalar sigmoid and left-to-right half HMUL/HFMA rounding as B=1.
__device__ __forceinline__ void combine(float2 dot, __half n0, __half n1,
                                        int feature, __half* out) {
  const __half2 gate = __halves2half2(sigmoid(__float2half_rn(dot.x)),
                                     sigmoid(__float2half_rn(dot.y)));
  const __half2 norm = __halves2half2(n0, n1);
  __half2 sum = __hmul2(gate, norm);
  #pragma unroll
  for (int j = 8; j <= 24; j += 8) {
    const auto g = __shfl_sync(0x01010101u, gate, j);
    const auto v = __shfl_sync(0x01010101u, norm, j);
    sum = __hfma2(g, v, sum);
  }
  if (!(threadIdx.x & 31)) {
    sum = __hmul2(sum, __float2half2_rn(.25f));
    out[feature] = __low2half(sum);
    out[2048 + feature] = __high2half(sum);
  }
}

// Eight lanes per descriptor. Each float2 holds corresponding chains for
// different tokens, not adjacent columns. Share each dequantized weight.
enum class Inputs { Direct, Early };

template <Inputs Mode>
__device__ __forceinline__ void up_core(const __half* act, const __half* normed,
                                        const uint8_t* packed, const int32_t* rows,
                                        const int32_t* columns, __half* out) {
  const int feature = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 7;
  const int r = ((threadIdx.x >> 3) & 3) * 2048 + feature;
  int offset, type;
  if constexpr (Mode == Inputs::Direct) {
    offset = rows[2*r];
    type = rows[2*r + 1];
  } else {
    const int2 desc = reinterpret_cast<const int2*>(rows)[r];
    offset = desc.x;
    type = desc.y;
  }
  const __half n0 = normed[r], n1 = normed[8192+r];
  uint2 early[2][8];
  if constexpr (Mode == Inputs::Early) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
      early[0][i] = reinterpret_cast<const uint2*>(act)[i*8 + lane];
      early[1][i] = reinterpret_cast<const uint2*>(act)[i*8 + lane + 64];
    }
  }
  const auto* row = packed + (offset >= 0 ? offset : 0);
  float2 a[4] = {};
  const bool fast = !columns && offset >= 0 && type == kQ8_0 &&
                    !(reinterpret_cast<uintptr_t>(row) & 3) && !(reinterpret_cast<uintptr_t>(act) & 7);
  const unsigned participating = __ballot_sync(kMask, fast);
  if (fast) {
    const auto* x = reinterpret_cast<const uint2*>(act) + lane;
    // Two consecutive blocks are 17 aligned words. The first scale and
    // first two quants share word 0; word 8 holds q30:31 and scale 1.
    #pragma unroll
    for (int g = 0; g < 8; g += 2) {
      const auto* w = reinterpret_cast<const unsigned*>(row + 34*g);
      const unsigned left = w[lane], next = w[lane+1], odd = w[9+lane];
      const unsigned head = __shfl_sync(participating, left, 0, 8);
      const unsigned tail = __shfl_sync(participating, next, 7, 8);
      #pragma unroll
      for (int h = 0; h < 2; ++h) {
        const float d = __half2float(__ushort_as_half(h ? tail >> 16 : head));
        const unsigned q = h ? odd : (left >> 16) | (next << 16);
        const uint2 u = Mode == Inputs::Early ? early[0][g+h] : x[(g+h)*8];
        const uint2 v = Mode == Inputs::Early ? early[1][g+h] : x[(g+h)*8 + 64];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
          const float coeff = d * int8_t(q >> (j*8));
          const int shift = (j&1)*16;
          a[j] = step(a[j], coeff, __ushort_as_half((j < 2 ? u.x : u.y) >> shift),
                                   __ushort_as_half((j < 2 ? v.x : v.y) >> shift));
        }
      }
    }
  } else if (offset >= 0) {
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int l = lane * 4 + j, c = 32*g + l;
        const int i = columns ? columns[c] : c;
        a[j] = step(a[j], weight(row, type, g, l), act[i], act[256+i]);
      }
    }
  } else {
    a[0].x = a[0].y = __int_as_float(0x7fc00000);
  }
  // Original displacements 16,8,4 via shuffles then 2,1 locally.
  #pragma unroll
  for (int d = 4; d; d >>= 1) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      a[i].x += __shfl_down_sync(kMask, a[i].x, d, 8);
      a[i].y += __shfl_down_sync(kMask, a[i].y, d, 8);
    }
  }
  if (!lane) {
    const float p = (a[0].x + a[2].x) + (a[1].x + a[3].x);
    const float q = (a[0].y + a[2].y) + (a[1].y + a[3].y);
    combine(make_float2(p,q), n0, n1, feature, out);
  }
}

__global__ void Up(const __half* __restrict__ act, const __half* __restrict__ normed,
                   const uint8_t* __restrict__ packed, const int32_t* __restrict__ rows,
                   const int32_t* __restrict__ columns, __half* __restrict__ out) {
  up_core<Inputs::Direct>(act, normed, packed, rows, columns, out);
}

__global__ void UpPrefetch(const __half* __restrict__ act, const __half* __restrict__ normed,
                           const uint8_t* __restrict__ packed, const int32_t* __restrict__ rows,
                           __half* __restrict__ out) {
  up_core<Inputs::Early>(act, normed, packed, rows, nullptr, out);
}

// Two 12 KiB stages: eight producer warps decode one Q8 tile while two
// consumers (one per token) each advance their 32 original FP32 chains.
// Shared memory holds a single copy of the decoded weights, no split-K.
struct Stage {
  float2 w[512];
  float2 x[2][512];
};

__device__ __forceinline__ void load(Stage& s, const uint8_t* row, const __half2* x, int tile) {
  #pragma unroll
  for (int j = 0; j < 512; j += 256) {
    const int i = j + threadIdx.x, col = tile * 512 + i;
    const auto* p = row + (col >> 4) * 34;
    const float d = __half2float(*reinterpret_cast<const __half*>(p));
    const unsigned q = reinterpret_cast<const uint16_t*>(p + 2)[i & 15];
    s.w[i] = make_float2(d * int8_t(q), d * int8_t(q >> 8));
    s.x[0][i] = __half22float2(x[col]);
    s.x[1][i] = __half22float2(x[4096+col]);
  }
}

__device__ __forceinline__ float consume(const Stage& s, int token, int lane, float sum) {
  const auto* w = reinterpret_cast<const float*>(s.w);
  const auto* x = reinterpret_cast<const float*>(s.x[token]);
  #pragma unroll
  for (int g = 0; g < 32; ++g) {
    const int i = 32*g + lane;
    sum = __fmaf_rn(w[i], x[i], sum);
  }
  return sum;
}

__device__ __forceinline__ void finish_row(float sum, int token, int lane, int r,
                                            __half* act, __half* raw) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(kMask, sum, d);
  if (!lane) {
    const __half p = __float2half_rn(sum);
    if (r < 256) {
      const __half v = p * __float2half_rn(.25f);
      act[256*token + r] = v * sigmoid(v);
    } else raw[4*token + r - 256] = p;
  }
}

__device__ __forceinline__ void finish(float sum, int token, int lane, __half* act, __half* raw) {
  finish_row(sum, token, lane, blockIdx.x, act, raw);
}

__global__ void Down(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                     const int32_t* __restrict__ rows, const int32_t* __restrict__ columns,
                     __half* __restrict__ act, __half* __restrict__ raw) {
  __shared__ Stage stages[2];
  const int offset = rows[2*blockIdx.x], type = rows[2*blockIdx.x+1];
  const auto* row = packed + (offset >= 0 ? offset : 0);
  const int lane = threadIdx.x & 31;
  if (columns || offset < 0 || type != kQ8_0 || (reinterpret_cast<uintptr_t>(row) & 1) ||
      (reinterpret_cast<uintptr_t>(x) & 3)) {
    if (threadIdx.x < 32) {
      float2 sum = {};
      #pragma unroll 1
      for (int g = 0; g < 256; ++g) {
        const int c = 32*g + lane, i = columns ? columns[c] : c;
        const float w = offset < 0 ? __int_as_float(0x7fc00000) : scalar(row, type, g, lane);
        sum = step(sum, w, x[i], x[8192+i]);
      }
      finish(sum.x, 0, lane, act, raw);
      finish(sum.y, 1, lane, act, raw);
    }
    return;
  }
  const int token = int(threadIdx.x / 32) - 8;
  const auto* pairs = reinterpret_cast<const __half2*>(x);
  float sum = 0.f;
  if (token < 0) load(stages[0], row, pairs, 0);
  #pragma unroll 1
  for (int i = 1; i < 8; ++i) {
    __syncthreads();
    if (token < 0) load(stages[i&1], row, pairs, i);
    else sum = consume(stages[(i-1)&1], token, lane, sum);
  }
  __syncthreads();
  if (token >= 0) finish(consume(stages[1], token, lane, sum), token, lane, act, raw);
}

// Eight producer warps share activation loads and conversions across two
// complete rows. Each of the four consumers owns one (row, token) pair.
constexpr int kPairRows = 2;
constexpr int kProducers = 8;

struct PairTile {
  float2 w[kPairRows][512];
  float2 x[2][512];
};

struct PairBatch {
  static constexpr int kCount = 16 / kProducers;
  struct Packet {
    __half2 x[2];
    __half d[kPairRows];
    int16_t q[kPairRows];
  } packets[kCount];

  __device__ __forceinline__ void fetch(const uint8_t* const* row, const __half2* x, int base) {
    const unsigned t = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < kCount; ++j) {
      const unsigned g = base + j * (2 * kProducers) + (t >> 4);
      const int col = g * 16 + (t & 15);
      packets[j].x[0] = x[col];
      packets[j].x[1] = x[4096 + col];
      #pragma unroll
      for (int r = 0; r < kPairRows; ++r) {
        const auto* src = row[r] + g * 34;
        packets[j].d[r] = *reinterpret_cast<const __half*>(src);
        packets[j].q[r] = reinterpret_cast<const int16_t*>(src + 2)[t & 15];
      }
    }
  }

  __device__ __forceinline__ float2 weights(int j, int r) const {
    const float d = __half2float(packets[j].d[r]);
    const int q = packets[j].q[r];
    return make_float2(d * int8_t(q), d * (q >> 8));
  }

  __device__ __forceinline__ void publish(PairTile& tile) const {
    const unsigned t = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < kCount; ++j) {
      const unsigned i = j * kProducers * 32 + t;
      #pragma unroll
      for (int r = 0; r < kPairRows; ++r) tile.w[r][i] = weights(j, r);
      #pragma unroll
      for (int k = 0; k < 2; ++k) tile.x[k][i] = __half22float2(packets[j].x[k]);
    }
  }
};

__device__ __forceinline__ float consume_pair(const PairTile& tile, int r, int token,
                                              unsigned lane, float sum) {
  const auto* w = reinterpret_cast<const float*>(tile.w[r]);
  const auto* x = reinterpret_cast<const float*>(tile.x[token]);
  #pragma unroll
  for (int i = 0; i < 32; ++i) sum = __fmaf_rn(w[32*i + lane], x[32*i + lane], sum);
  return sum;
}

// Keep the mixed-format decoder out of each unrolled producer path. If a
// two-row CTA has an exceptional row, use one warp per row for the whole CTA.
__device__ __noinline__ void cold_pair(const __half* x, const uint8_t* packed, int2 d,
                                       int r, __half* act, __half* raw) {
  const int lane = threadIdx.x & 31;
  const auto* row = packed + (d.x >= 0 ? d.x : 0);
  float2 sum = {};
  #pragma unroll 1
  for (int g = 0; g < 256; ++g) {
    const int i = 32*g + lane;
    const float w = d.x < 0 ? __int_as_float(0x7fc00000) : scalar(row, d.y, g, lane);
    sum = step(sum, w, x[i], x[8192+i]);
  }
  finish_row(sum.x, 0, lane, r, act, raw);
  finish_row(sum.y, 1, lane, r, act, raw);
}

__global__ void DownPrefetch(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                             const int2* __restrict__ rows, __half* act, __half* raw) {
  x += blockIdx.y * 2 * 8192;
  act += blockIdx.y * 2 * 256;
  if (raw) raw += blockIdx.y * 2 * 4;
  __shared__ PairTile tiles[2];
  const int first = blockIdx.x * kPairRows, warp = threadIdx.x / 32;
  const uint8_t* row[kPairRows];
  bool fast = true;
  #pragma unroll
  for (int r = 0; r < kPairRows; ++r) {
    const int2 d = rows[first+r];
    row[r] = packed + (d.x >= 0 ? d.x : 0);
    fast &= d.x >= 0 && d.y == kQ8_0 && !(reinterpret_cast<uintptr_t>(row[r]) & 1);
  }
  if (!fast) {
    if (warp < kPairRows) cold_pair(x, packed, rows[first+warp], first+warp, act, raw);
    return;
  }
  const bool loader = warp < kProducers;
  const int r = (warp - kProducers) / 2, token = (warp - kProducers) & 1;
  const unsigned lane = threadIdx.x & 31;
  const auto* pairs = reinterpret_cast<const __half2*>(x);
  PairBatch queue[8];
  if (loader) queue[0].fetch(row, pairs, 0);
  // Fetch one tile ahead with static indices to keep packets in registers.
  // Every barrier publishes the next tile and releases the previous tile.
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (loader) {
      if (i + 1 < 8) queue[i+1].fetch(row, pairs, 32*(i+1));
      queue[i].publish(tiles[i & 1]);
    } else if (i) {
      sum = consume_pair(tiles[(i-1) & 1], r, token, lane, sum);
    }
    __syncthreads();
  }
  if (!loader) {
    sum = consume_pair(tiles[1], r, token, lane, sum);
    finish_row(sum, token, lane, first+r, act, raw);
  }
}

#include "prefetch8.cuh"
}  // namespace mhc_pair_impl

cudaError_t mhc_pair_up(const __half* act, const __half* normed, const uint8_t* packed,
                        const int32_t* rows, const int32_t* columns, __half* out,
                        cudaStream_t stream) {
  if (!act || !normed || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns || (reinterpret_cast<uintptr_t>(rows) & 7) || (reinterpret_cast<uintptr_t>(act) & 7)) {
    mhc_pair_impl::Up<<<512, 128, 0, stream>>>(act, normed, packed, rows, columns, out);
  } else {
    mhc_pair_impl::UpPrefetch<<<1024, 64, 0, stream>>>(act, normed, packed, rows, out);
  }
  return cudaGetLastError();
}

cudaError_t mhc_down56(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int n, __half* act, __half* raw, cudaStream_t stream, int b) {
  if (!x || !packed || !rows || !act || (n != 256 && n != 260) || (n == 260 && !raw) ||
      b < 2 || b > 128 || (b & 1) || (uintptr_t(rows)&7) || (uintptr_t(x)&3))
    return cudaErrorInvalidValue;
  static const bool down8=[] {
    const auto* s=std::getenv("MLC_DECODE8_MHC");
    return !s || std::strcmp(s,"0");
  }();
  if (b==8 && down8) {
    mhc_pair_impl::DownEight<4,4,16,8,2><<<dim3(n/4,2),512,0,stream>>>(
        x,packed,reinterpret_cast<const int2*>(rows),act,raw);
    return cudaGetLastError();
  }
  constexpr int nt = 32 * (mhc_pair_impl::kProducers + 2 * mhc_pair_impl::kPairRows);
  mhc_pair_impl::DownPrefetch<<<dim3(n / mhc_pair_impl::kPairRows, b/2), nt, 0, stream>>>(
      x, packed, reinterpret_cast<const int2*>(rows), act, raw);
  return cudaGetLastError();
}

cudaError_t mhc_pair_down(const __half* x, const uint8_t* packed, const int32_t* rows,
                          const int32_t* columns, int n, __half* act, __half* raw_inject,
                          cudaStream_t stream) {
  if (!x || !packed || !rows || !act || (n != 256 && n != 260) ||
      (n == 260 && !raw_inject)) return cudaErrorInvalidValue;
  if (columns || (reinterpret_cast<uintptr_t>(rows) & 7) || (reinterpret_cast<uintptr_t>(x) & 3)) {
    mhc_pair_impl::Down<<<n, 320, 0, stream>>>(x, packed, rows, columns, act, raw_inject);
  } else {
    constexpr int threads = 32 * (mhc_pair_impl::kProducers + 2 * mhc_pair_impl::kPairRows);
    mhc_pair_impl::DownPrefetch<<<n / mhc_pair_impl::kPairRows, threads, 0, stream>>>(
        x, packed, reinterpret_cast<const int2*>(rows), act, raw_inject);
  }
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
