// SPDX-License-Identifier: Apache-2.0
// Include once at the end of mhc_mix_fast.cu. Reuse its byte-safe mixed
// decoder, scalar sigmoid convention, and bit-exact half left fold.
#pragma once
#include "mhc_mix50.h"

namespace mlc::llm::gguf_native {
namespace mix50 {

// Called only for a mismatched descriptor. Use the original weight() with
// the actual offset, even if it is odd. Guard malformed descriptors too:
// do not form an out-of-allocation pointer, even for an unknown type.
__device__ __forceinline__ bool in_bounds(int2 d) {
  int bytes;
  switch (d.y) {
    case kF32: bytes = 1024; break;
    case kF16: case kBF16: bytes = 512; break;
    case kQ8_0: bytes = 272; break;
    case kQ4_K: bytes = 144; break;
    case kQ5_K: bytes = 176; break;
    case kQ6_K: bytes = 210; break;
    case kIQ4_XS: bytes = 136; break;
    default: return false;
  }
  return unsigned(d.x) <= unsigned(kMix50Bytes - bytes);
}

template <int B>
struct Chains {
  float v[B][4];

  // Block g advances four independent columns for each token. Keep the
  // FP32 scale*int8 product INSIDE the chain, shared only between tokens.
  __device__ __forceinline__ void step(unsigned q, float scale, const uint2* x, int g) {
    uint2 bits[B];
    #pragma unroll
    for (int t = 0; t < B; ++t) bits[t] = x[64*t + 8*g];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
      const float w = scale * int8_t(q >> (8*j));
      #pragma unroll
      for (int t = 0; t < B; ++t) {
        const unsigned z = j < 2 ? bits[t].x : bits[t].y;
        const float a = __half2float(__ushort_as_half(z >> (16*(j & 1))));
        v[t][j] = __fmaf_rn(w, a, v[t][j]);
      }
    }
  }

  __device__ __forceinline__ void replace(const __half* act, const uint8_t* packed,
                                           int2 desc, int lane) {
    *this = {};
    if (!in_bounds(desc)) {
      #pragma unroll
      for (int t = 0; t < B; ++t) v[t][0] = __int_as_float(0x7fc00000);
      return;
    }
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int l = 4*lane + j;
        const float w = weight(packed + desc.x, desc.y, g, l);
        #pragma unroll
        for (int t = 0; t < B; ++t) {
          v[t][j] = __fmaf_rn(w, __half2float(act[t*256 + g*32 + l]), v[t][j]);
        }
      }
    }
  }

  __device__ __forceinline__ void finish(const __half* n, int f, __half* out) {
    // The same tree as original warp per row: 16,8,4 then local 2,1.
    #pragma unroll
    for (int d = 4; d; d >>= 1) {
      #pragma unroll
      for (int t = 0; t < B; ++t) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[t][j] += __shfl_down_sync(kMask, v[t][j], d, 8);
      }
    }
    if (!(threadIdx.x & 7)) {
      #pragma unroll
      for (int t = 0; t < B; ++t) {
        const float dot = (v[t][0] + v[t][2]) + (v[t][1] + v[t][3]);
        const __half one = __float2half_rn(1.f);
        const __half gate = one / (one + hexp(-__float2half_rn(dot)));
        const unsigned p = __half_as_ushort(gate) | (unsigned(__half_as_ushort(n[t])) << 16);
        const unsigned p1 = __shfl_sync(0x01010101u, p, 8);
        const unsigned p2 = __shfl_sync(0x01010101u, p, 16);
        const unsigned p3 = __shfl_sync(0x01010101u, p, 24);
        if (!(threadIdx.x & 31)) out[2048*t + f] = mix(p, p1, p2, p3);
      }
    }
  }
};

// Speculate only within the exact contiguous allocation. All 32 lanes
// execute all payload and scale shuffles, including for noncanonical rows.
// Therefore no ballot or descriptor-dependent branch precedes the weights.
template <int B, bool Compact>
__global__ void Up(const __half* __restrict__ act, const __half* __restrict__ normed,
                   const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                   __half* __restrict__ out) {
  act += blockIdx.y * B * 256;
  normed += blockIdx.y * B * 8192;
  out += blockIdx.y * B * 2048;
  const int f = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 7;
  const int r = ((threadIdx.x >> 3) & 3) * kHidden + f;
  const int2 desc = rows[r];
  __half n[B];
  #pragma unroll
  for (int t = 0; t < B; ++t) n[t] = normed[t*8192 + r];
  const auto* row = reinterpret_cast<const unsigned*>(packed) + 68*r;
  const auto* x = reinterpret_cast<const uint2*>(act) + lane;
  // Each 68-byte pair has [d0,q0:1] ... [q30:31,d1] [q32:35] ... [q60:63].
  // Compact: one extra load for all four boundaries. Lanes 0..3 provide
  // them, lanes 4..7 repeat in-range addresses. No word beyond index 67.
  [[maybe_unused]] unsigned edge = 0;
  if constexpr (Compact) edge = row[17*(lane & 3) + 8];
  Chains<B> acc = {};
  #pragma unroll
  for (int i = 0; i < 4; ++i) {
    const auto* p = row + 17*i;
    const unsigned left = p[lane];
    const unsigned odd = p[lane + 9];
    const unsigned first = __shfl_sync(kMask, left, 0, 8);
    unsigned right, last;
    if constexpr (Compact) {
      last = __shfl_sync(kMask, edge, i, 8);
      right = __shfl_down_sync(kMask, left, 1, 8);
      if (lane == 7) right = last;
    } else {
      right = p[lane + 1];
      last = __shfl_sync(kMask, right, 7, 8);
    }
    acc.step((left >> 16) | (right << 16), __half2float(__ushort_as_half(first)), x, 2*i);
    acc.step(odd, __half2float(__ushort_as_half(last >> 16)), x, 2*i+1);
  }
  // Discard speculative data, including any NaNs, for this 8-lane group
  // only. The scalar decoder contains no shuffles; reconverge in finish().
  if (desc.x != 272*r || desc.y != kQ8_0) acc.replace(act, packed, desc, lane);
  acc.finish(n, f, out);
}

template <int B>
cudaError_t launch(int variant, const __half* x, const __half* normed, const uint8_t* packed,
                   const int32_t* rows, __half* out, cudaStream_t stream) {
  const int cta = variant > 2 ? 128 : 64;
  const auto* desc = reinterpret_cast<const int2*>(rows);
  if (variant & 1) Up<B, false><<<65536 / cta, cta, 0, stream>>>(x, normed, packed, desc, out);
  else Up<B, true><<<65536 / cta, cta, 0, stream>>>(x, normed, packed, desc, out);
  return cudaGetLastError();
}

}  // namespace mix50

cudaError_t mhc_mix50(int b, int variant, const __half* x, const __half* normed,
                      const uint8_t* packed, int64_t bytes, const int32_t* rows,
                      const int32_t* columns, __half* out, cudaStream_t stream) {
  if (!normed || !out || !mix50_accept(b, variant, x, packed, bytes, rows, columns))
    return cudaErrorInvalidValue;
  if (b > 2) {
    const auto* desc = reinterpret_cast<const int2*>(rows);
    if (b >= 4) {
      mix50::Up<4,false><<<dim3(512,b/4),128,0,stream>>>(x,normed,packed,desc,out);
      auto status = cudaGetLastError();
      if (status != cudaSuccess) return status;
      const int done = b/4*4;
      x += done*256; normed += done*8192; out += done*2048; b -= done;
    }
    if (!b) return cudaSuccess;
    mix50::Up<1,false><<<dim3(512,b),128,0,stream>>>(x,normed,packed,desc,out);
    return cudaGetLastError();
  }
  if (b == 1) return mix50::launch<1>(variant, x, normed, packed, rows, out, stream);
  return mix50::launch<2>(variant, x, normed, packed, rows, out, stream);
}

}  // namespace mlc::llm::gguf_native
