// SPDX-License-Identifier: Apache-2.0
// Include after gguf_kernels.cu's definitions (also in the standalone test).
// Reuse its GGUF decoder for exceptional rows instead of maintaining a copy.
#ifndef MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_CU_
#define MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_CU_
#include "mhc_down_v2.h"
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace mhc_v2 {

__device__ __forceinline__ void Finish(float sum, int lane, __half* act, __half* inject) {
  #pragma unroll
  for (int d = 16; d; d >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, d);
  if (!lane) {
    const __half p = __float2half_rn(sum);
    if (blockIdx.x < 256) {
      const __half v = p * __float2half_rn(.25f), one = __float2half_rn(1.f);
      act[blockIdx.x] = v * (one / (one + hexp(-v)));
    } else {
      inject[blockIdx.x - 256] = p;
    }
  }
}

__device__ __noinline__ void ColdRow(const __half* x, const uint8_t* packed, int2 desc,
                                     __half* act, __half* inject) {
  const int32_t d[2] = {desc.x, desc.y};
  float acc[1] = {};
  dot_row<1, false>(packed, d, nullptr, x, 8192, 1, threadIdx.x, acc);
  Finish(acc[0], threadIdx.x, act, inject);
}

// Two distinct layouts: the expanded tile lets a consumer fetch both
// operands with one LDS.64. Keeping x in half instead lets four 64-group
// double-buffered CTAs fit the SM70 shared memory (24 KiB each).
template <int Groups, bool Compact>
struct Tile;

template <int Groups>
struct Tile<Groups, false> {
  float4 pairs[Groups * 16];
  __device__ __forceinline__ void put(int i, float a, float b, __half2 x) {
    const float2 f = __half22float2(x);
    pairs[i] = make_float4(a, f.x, b, f.y);
  }
  __device__ __forceinline__ float2 get(int i) const {
    return reinterpret_cast<const float2*>(pairs)[i];
  }
};

template <int Groups>
struct Tile<Groups, true> {
  float2 weights[Groups * 16];
  __half2 values[Groups * 16];
  __device__ __forceinline__ void put(int i, float a, float b, __half2 x) {
    weights[i] = make_float2(a, b);
    values[i] = x;
  }
  __device__ __forceinline__ float2 get(int i) const {
    return make_float2(reinterpret_cast<const float*>(weights)[i],
                       __half2float(reinterpret_cast<const __half*>(values)[i]));
  }
};

// Each half warp decodes a GGML block. Alignment is only two bytes, even
// for the payload of every other block in a 256-byte-aligned packed row.
// The flat pair index maps two adjacent half warps to adjacent blocks.
template <int Producers, int Groups, bool Compact>
__device__ __forceinline__ void Produce(Tile<Groups, Compact>& tile, const __half2* x,
                                        const uint8_t* row, int base) {
  static_assert(Groups % (2 * Producers) == 0);
  const int t = threadIdx.x;
  const int first = base + t / 16;
  const auto* block = row + first * 34;
  #pragma unroll
  for (int j = 0; j < Groups; j += 2 * Producers) {
    const auto* src = block + j * 34;
    const auto xy = x[(base + j) * 16 + t];
    const float d = __half2float(*reinterpret_cast<const __half*>(src));
    const unsigned q = reinterpret_cast<const uint16_t*>(src + 2)[t % 16];
    tile.put(j * 16 + t, d * int8_t(q), d * int8_t(q >> 8), xy);
  }
}

template <int Groups, bool Compact>
__device__ __forceinline__ float Consume(const Tile<Groups, Compact>& tile, int lane,
                                         float sum) {
  #pragma unroll 32
  for (int j = 0; j < Groups; ++j) {
    const float2 wx = tile.get(j * 32 + lane);
    sum = __fmaf_rn(wx.x, wx.y, sum);
  }
  return sum;
}

// SM70 has no cp.async. Keep one warp on the exact FMA chain while the
// other warps concurrently load and decode the *next* tile. A single CTA
// barrier makes the next tile visible and releases the old tile for reuse.
template <int Groups, int Producers, bool Compact>
__global__ void Pipeline(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                         const int2* __restrict__ rows, __half* act, __half* inject) {
  static_assert(256 % Groups == 0);
  __shared__ Tile<Groups, Compact> tiles[2];
  const int2 d = rows[blockIdx.x];
  const auto* row = packed + (d.x >= 0 ? d.x : 0);
  if (d.x < 0 || d.y != kQ8_0 || (reinterpret_cast<uintptr_t>(row) & 1)) {
    if (threadIdx.x < 32) ColdRow(x, packed, d, act, inject);
    return;
  }
  const bool loader = threadIdx.x < 32 * Producers;
  const int lane = threadIdx.x % 32;
  const auto* pairs = reinterpret_cast<const __half2*>(x);
  float sum = 0.f;
  if (loader) Produce<Producers>(tiles[0], pairs, row, 0);
  #pragma unroll 1
  for (int i = 1; i < 256 / Groups; ++i) {
    __syncthreads();
    if (loader) Produce<Producers>(tiles[i & 1], pairs, row, i * Groups);
    else sum = Consume(tiles[(i - 1) & 1], lane, sum);
  }
  __syncthreads();
  if (!loader) Finish(Consume(tiles[1], lane, sum), lane, act, inject);
}

// An alternative to staging 48 KiB per CTA: distribute contiguous segments
// of the chain among warps, decode all operands to registers, and transfer
// only the 32 live sums. This is not split-K: warp i starts exactly where
// warp i-1 left off, without adding a zero or rounding any partial sums.
template <int Warps>
__global__ void Relay(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                      const int2* __restrict__ rows, __half* act, __half* inject) {
  constexpr int length = 256 / Warps;
  static_assert(256 % Warps == 0);
  const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  const int2 d = rows[blockIdx.x];
  const auto* row = packed + (d.x >= 0 ? d.x : 0);
  if (d.x < 0 || d.y != kQ8_0 || (reinterpret_cast<uintptr_t>(row) & 1)) {
    if (!warp) ColdRow(x, packed, d, act, inject);
    return;
  }
  float w[length], a[length];
  #pragma unroll
  for (int j = 0; j < length; ++j) {
    const int g = warp * length + j;
    const auto* src = row + g * 34;
    a[j] = __half2float(x[g * 32 + lane]);
    w[j] = __half2float(*reinterpret_cast<const __half*>(src)) * int8_t(src[2 + lane]);
  }
  // Keep the compiler from sinking the operand fetches into the serial path.
  #pragma unroll
  for (int j = 0; j < length; ++j) asm volatile("" :: "f"(w[j]), "f"(a[j]));
  __shared__ float baton[32];
  // Keep the CTA barrier outside the warp-dependent branch. Unroll only
  // the inner loop so the emitted code has a single sequence of FFMAs.
  #pragma unroll 1
  for (int i = 0; i < Warps; ++i) {
    if (i) __syncthreads();
    if (i == warp) {
      float sum = i ? baton[lane] : 0.f;
      #pragma unroll
      for (int j = 0; j < length; ++j) sum = __fmaf_rn(w[j], a[j], sum);
      if (i == Warps - 1) Finish(sum, lane, act, inject);
      else baton[lane] = sum;
    }
  }
}

// Boost experiments: 32 Q8_0 groups per tile, 8 tiles per row. A producer
// fetches two consecutive columns per group; even the last group needs only
// a 2-byte-aligned row. Hold multiple future tiles in registers, not shared
// memory. This does not require weight reformatting, workspace or cp.async.
struct Packet {
  __half2 xy;
  __half d;
  int16_t q;
};

template <int Producers, bool Dual>
struct Batch {
  static constexpr int kCount = 16 / Producers;
  static_assert(16 % Producers == 0 && kCount % 2 == 0);
  Packet p[kCount];

  __device__ __forceinline__ void Fetch(const uint8_t* row, const __half2* x, int base) {
    const unsigned t = threadIdx.x;
    #pragma unroll
    for (int j = 0; j < kCount; ++j) {
      // Pair adjacent groups for Dual; ordinary group-major for the rest.
      const unsigned g = base + (Dual ? (j / 2) * (4 * Producers) + (t >> 4) * 2 + (j & 1)
                                      : j * (2 * Producers) + (t >> 4));
      const auto* b = row + g * 34;
      p[j].d = *reinterpret_cast<const __half*>(b);
      p[j].q = reinterpret_cast<const int16_t*>(b + 2)[t & 15];
      p[j].xy = x[g * 16 + (t & 15)];
    }
  }

  __device__ __forceinline__ float4 Decode(int j) const {
    const float d = __half2float(p[j].d);
    const float2 a = __half22float2(p[j].xy);
    return make_float4(d * int8_t(p[j].q), a.x, d * (p[j].q >> 8), a.y);
  }

  __device__ __forceinline__ void Publish(Tile<32, false>& tile) const {
    const unsigned t = threadIdx.x;
    if constexpr (Dual) {
      // One LDS.128 for two successive FFMAs. Permute *addresses*, never
      // lanes in the reduction tree. Within each 8-lane STS/LDS transaction
      // the float4 indices have distinct low 3 bits in both directions.
      #pragma unroll
      for (int j = 0; j < kCount; j += 2) {
        const float4 a = Decode(j), b = Decode(j + 1);
        const unsigned i = j * Producers * 32 + (t >> 4) * 32 + (t & 8) * 2 + (t & 7);
        tile.pairs[i] = make_float4(a.x, a.y, b.x, b.y);
        tile.pairs[i ^ 12] = make_float4(a.z, a.w, b.z, b.w);
      }
    } else {
      #pragma unroll
      for (int j = 0; j < kCount; ++j) tile.pairs[j * Producers * 32 + t] = Decode(j);
    }
  }
};

template <bool Dual>
__device__ __forceinline__ float ReadTile(const Tile<32, false>& tile, unsigned lane, float sum) {
  if constexpr (Dual) {
    const unsigned col = ((lane & 16) | ((lane >> 1) & 7)) ^ ((lane & 1) * 12);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      const float4 a = tile.pairs[j * 32 + col];
      sum = __fmaf_rn(a.x, a.y, sum);
      sum = __fmaf_rn(a.z, a.w, sum);
    }
    return sum;
  } else {
    return Consume(tile, lane, sum);
  }
}

// Lookahead=0 is a control without register prefetch. Unrolling the
// eight steps makes the register queue statically addressable. The queue
// drains before the last tile; no speculative reads past the packed row.
template <int Producers, int Lookahead, bool Dual>
__global__ void Prefetch(const __half* __restrict__ x, const uint8_t* __restrict__ packed,
                         const int2* __restrict__ rows, __half* act, __half* inject) {
  static_assert(Lookahead >= 0 && Lookahead < 8);
  __shared__ Tile<32, false> tiles[2];
  const int2 d = rows[blockIdx.x];
  const auto* row = packed + (d.x >= 0 ? d.x : 0);
  if (d.x < 0 || d.y != kQ8_0 || (reinterpret_cast<uintptr_t>(row) & 1)) {
    if (threadIdx.x < 32) ColdRow(x, packed, d, act, inject);
    return;
  }
  const bool loader = threadIdx.x < 32 * Producers;
  const unsigned lane = threadIdx.x & 31;
  const auto* pairs = reinterpret_cast<const __half2*>(x);
  Batch<Producers, Dual> queue[8];
  if (loader) {
    #pragma unroll
    for (int i = 0; i < Lookahead; ++i) queue[i].Fetch(row, pairs, 32 * i);
  }
  float sum = 0.f;
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    if (loader) {
      if (i + Lookahead < 8) queue[i + Lookahead].Fetch(row, pairs, 32 * (i + Lookahead));
      queue[i].Publish(tiles[i & 1]);
    } else if (i) {
      sum = ReadTile<Dual>(tiles[(i - 1) & 1], lane, sum);
    }
    __syncthreads();
  }
  if (!loader) Finish(ReadTile<Dual>(tiles[1], lane, sum), lane, act, inject);
}

constexpr int kBoostCount = 10;
static int BoostChoice() {
  static const int choice = [] {
    const char* s = std::getenv("MV_BOOST_MHC");
    if (s && s[0] >= '1' && s[0] <= '9' && !s[1]) return s[0] - '0';
    if (s && !std::strcmp(s, "10")) return 10;
    return 0;
  }();
  return choice;
}

static cudaError_t Dispatch(const __half* x, const uint8_t* packed, const int32_t* rows,
                            const int32_t* columns, int n, __half* act, __half* raw_inject,
                            cudaStream_t stream, int variant, int boost) {
  if (!x || !packed || !rows || !act || (n != 256 && n != 260) ||
      (n == 260 && !raw_inject) || variant < 1 || variant > kMhcDownV2Variants) {
    return cudaErrorInvalidValue;
  }
  if (columns) {
    project_wide_single<32, true, true><<<n, 32, 0, stream>>>(
        x, packed, rows, 8192, act, raw_inject, columns);
  } else if ((reinterpret_cast<uintptr_t>(rows) & 7) || (reinterpret_cast<uintptr_t>(x) & 3)) {
    staged_mhc<128, 8><<<n, 256, 0, stream>>>(x, packed, rows, 8192, act, raw_inject, nullptr);
  } else {
    const auto* desc = reinterpret_cast<const int2*>(rows);
    #define MHC_PIPE(G, P, C) Pipeline<G, P, C><<<n, 32*((P)+1), 0, stream>>>(x, packed, desc, act, raw_inject)
    #define MHC_RELAY(W) Relay<W><<<n, 32*(W), 0, stream>>>(x, packed, desc, act, raw_inject)
    #define MHC_PREF(P, A, D) Prefetch<P, A, D><<<n, 32*((P)+1), 0, stream>>>(x, packed, desc, act, raw_inject)
    switch (variant) {
      case 1: MHC_PIPE(64, 4, true); break;
      case 2: MHC_PIPE(64, 8, true); break;
      case 3: MHC_PIPE(64, 4, false); break;
      case 4: MHC_PIPE(64, 8, false); break;
      case 5: MHC_PIPE(32, 4, false); break;
      case 6:
        switch (boost) {
          case 1: MHC_PREF(8, 0, false); break;
          case 2: MHC_PREF(8, 1, false); break;
          case 3: MHC_PREF(8, 3, false); break;
          case 4: MHC_PREF(8, 7, false); break;
          case 5: MHC_PREF(4, 1, false); break;
          case 6: MHC_PREF(4, 3, false); break;
          case 7: MHC_PREF(8, 0, true); break;
          case 8: MHC_PREF(8, 1, true); break;
          case 9: MHC_PREF(8, 3, true); break;
          case 10: MHC_PREF(4, 2, true); break;
          default: MHC_PIPE(32, 8, false); break;
        }
        break;
      case 7: MHC_RELAY(8); break;
      case 8: MHC_RELAY(16); break;
      case 9: MHC_RELAY(4); break;
    }
    #undef MHC_PREF
    #undef MHC_RELAY
    #undef MHC_PIPE
  }
  return cudaGetLastError();
}

}  // namespace mhc_v2

cudaError_t mhc_down_v2(const __half* x, const uint8_t* packed, const int32_t* rows,
                        const int32_t* columns, int n, __half* act, __half* raw_inject,
                        cudaStream_t stream, int variant) {
  return mhc_v2::Dispatch(x, packed, rows, columns, n, act, raw_inject, stream, variant,
                          variant == 6 ? mhc_v2::BoostChoice() : 0);
}

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_CU_
