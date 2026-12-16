// SPDX-License-Identifier: Apache-2.0
// Include inside mlc::llm::gguf_native after the private helpers in route_pair.cu.
// Uses the original GGML layouts and IQ4 codebook; see the MIT notice there.
#ifndef MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_V3_CUH_
#define MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_V3_CUH_

namespace {

// Keep four independent FP32 chains per lane. With a 128-thread CTA the same
// activation would otherwise be converted by 16 rows. Stage only x, never W;
// all four subgroups of a warp read the same eight float4s for each group.
template <GGMLType Type, int Unroll, bool StageX, bool ByteFloat>
__device__ __forceinline__ void pair_dot_v3(const uint8_t* p, const __half* x,
                                           const float4* tile, int lane, unsigned mask,
                                           float (&acc)[4]) {
  constexpr bool iq = Type == kIQ4_XS, q5 = Type == kQ5_K;
  static_assert(iq || q5 || Type == kQ4_K);
  constexpr int bytes = iq ? 136 : q5 ? 176 : 144;
  // For IQ4 two adjacent octets hold all 16 entries. The caller checks
  // *both* octets before either uses the other one's codebook registers.
  [[maybe_unused]] const unsigned pair_mask = 0xffffu << (threadIdx.x & 16);
  [[maybe_unused]] const float code = iq ? iq4_code(threadIdx.x & 15) : 0.f;
  const int col = 4 * lane;
#pragma unroll Unroll
  for (int b = 0; b < kHidden / 256; ++b, p += bytes) {
    float scale, minimum = 0.f;
    if constexpr (iq) {
      const uint2 h = *reinterpret_cast<const uint2*>(p);
      const unsigned lo = (h.y >> (lane * 4)) & 15;
      const unsigned hi = (h.x >> (16 + lane * 2)) & 3;
      scale = half_float(h.x) * (static_cast<int>(lo | (hi << 4)) - 32);
    } else {
      const uint4 h = *reinterpret_cast<const uint4*>(p);
      const int shift = (lane & 3) * 8;
      const unsigned a = h.y >> shift, m = h.z >> shift, t = h.w >> shift;
      const int sc = (lane & 4) ? ((a >> 2) & 48) | (t & 15) : a & 63;
      const int mn = (lane & 4) ? ((m >> 2) & 48) | ((t >> 4) & 15) : m & 63;
      scale = half_float(h.x) * sc;
      minimum = half_float(h.x >> 16) * mn;
    }
    [[maybe_unused]] const unsigned hi = q5 ? quants<4>(p + 16 + col) : 0;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const float s = __shfl_sync(mask, scale, g, 8);
      [[maybe_unused]] const float z = iq ? 0.f : __shfl_sync(mask, minimum, g, 8);
      unsigned qs;
      if constexpr (iq) {
        qs = quants<4>(p + 8 + g * 16 + col % 16) >> ((col / 16) * 4);
      } else {
        const unsigned lo = quants<4>(p + (q5 ? 48 : 16) + (g / 2) * 32 + col);
        qs = ((lo >> ((g & 1) * 4)) & 0x0f0f0f0fu) | (((hi >> g) & 0x01010101u) << 4);
      }
      float a[4];
      if constexpr (StageX) {
        const float4 v = tile[b * 64 + g * 8 + lane];
        a[0] = v.x;
        a[1] = v.y;
        a[2] = v.z;
        a[3] = v.w;
      } else {
        activations(x + b * 256 + g * 32 + col, a);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float w;
        if constexpr (iq) {
          const int q = (qs >> (8 * j)) & 15;
          w = s * __shfl_sync(pair_mask, code, q, 16);
        } else {
          float q;
          if constexpr (ByteFloat) {
            // PRMT inserts one byte into the mantissa of 2^23. The exact
            // subtraction is separate: do not fold the bias into the minimum.
            const unsigned bits = __byte_perm(qs, 0x4b000000u, 0x7650 + j);
            q = __fsub_rn(__uint_as_float(bits), 8388608.f);
          } else {
            q = static_cast<int>((qs >> (8 * j)) & 255);
          }
          w = s * q - z;
        }
        acc[j] = __fmaf_rn(w, a[j], acc[j]);
      }
    }
  }
}

// Register pipeline for the native 144/176-byte K blocks. Fetch b+1 while
// consuming b; the last iteration never loads past the end of the row.
struct RouteBlock {
  uint4 header;
  unsigned high, low[4];
};

template <bool Q5>
__device__ __forceinline__ RouteBlock route_block(const uint8_t* p, int lane) {
  RouteBlock v;
  v.header = *reinterpret_cast<const uint4*>(p);
  v.high = Q5 ? quants<4>(p + 16 + 4 * lane) : 0;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v.low[i] = quants<4>(p + (Q5 ? 48 : 16) + 32 * i + 4 * lane);
  return v;
}

template <bool Q5>
__device__ __forceinline__ void route_pipeline(const uint8_t* p, const float4* tile,
                                               int lane, unsigned mask, float (&acc)[4]) {
  constexpr int bytes = Q5 ? 176 : 144;
  RouteBlock next = route_block<Q5>(p, lane);
#pragma unroll 1
  for (int b = 0; b < kHidden / 256; ++b) {
    const RouteBlock cur = next;
    if (b + 1 < kHidden / 256) next = route_block<Q5>(p + (b + 1) * bytes, lane);
    const uint4 h = cur.header;
    const int shift = (lane & 3) * 8;
    const unsigned a = h.y >> shift, m = h.z >> shift, t = h.w >> shift;
    const float scale = half_float(h.x) * ((lane & 4) ? ((a >> 2) & 48) | (t & 15) : a & 63);
    const float minimum = half_float(h.x >> 16) *
        ((lane & 4) ? ((m >> 2) & 48) | ((t >> 4) & 15) : m & 63);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
      const unsigned qs = ((cur.low[g / 2] >> (4 * (g & 1))) & 0x0f0f0f0fu) |
                          (((cur.high >> g) & 0x01010101u) << 4);
      const float s = __shfl_sync(mask, scale, g, 8);
      const float z = __shfl_sync(mask, minimum, g, 8);
      const float4 v = tile[64 * b + 8 * g + lane];
      const float x[] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned bits = __byte_perm(qs, 0x4b000000u, 0x7650 + j);
        const float q = __fsub_rn(__uint_as_float(bits), 8388608.f);
        acc[j] = __fmaf_rn(s * q - z, x[j], acc[j]);
      }
    }
  }
}

template <int Threads, int Unroll, bool StageX, bool Split, bool ByteFloat, bool Pipeline = false>
__global__ void paired_gate_up_v3(const __half* __restrict__ x, const int32_t* __restrict__ ids,
                                  const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                                  __half* __restrict__ out) {
  static_assert(!Pipeline || (StageX && Split && ByteFloat));
  constexpr int features = Threads / 16;
  const int lane = threadIdx.x & 7, octet = threadIdx.x / 8;
  // Split assigns whole warps to each branch when the gate and up slabs
  // have different types. The paired variant needs no CTA exchange.
  const int branch = Split ? octet / features : octet & 1;
  const int local = Split ? octet % features : octet / 2;
  const int route = blockIdx.y, expert = ids[route];
  x += (route / kRoutes) * kHidden;
  const int feature = blockIdx.x * features + local;
  const unsigned mask = 0xffu << (threadIdx.x & 24);
  if (static_cast<unsigned>(expert) >= kExperts) {
    if (!branch && !lane) out[route * kFeatures + feature] = __float2half_rn(__int_as_float(0x7fc00000));
    return;  // uniform across the CTA
  }
  const int2 desc = rows[(expert * 2 + branch) * kFeatures + feature];
  __shared__ float4 tile[StageX ? kHidden / 4 : 1];
  if constexpr (StageX) {
#pragma unroll
    for (int i = threadIdx.x; i < kHidden / 4; i += Threads) {
      float v[4];
      activations(x + 4 * i, v);
      tile[i] = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
  }

  const uint8_t* p = packed + max(0, desc.x);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
  const bool iq = desc.x >= 0 && desc.y == kIQ4_XS && !(addr & 7);
  const unsigned pair_mask = 0xffffu << (threadIdx.x & 16);
  const bool lookup = (__ballot_sync(0xffffffffu, iq) & pair_mask) == pair_mask;
  float acc[4] = {};
  if (desc.x < 0) {
    acc[0] = __int_as_float(0x7fc00000);
  } else if (desc.y == kQ4_K && !(addr & 15)) {
    if constexpr (Pipeline) route_pipeline<false>(p, tile, lane, mask, acc);
    else if constexpr (!StageX && !ByteFloat) dot_k<false, Unroll>(p, x, lane, mask, acc);
    else pair_dot_v3<kQ4_K, Unroll, StageX, ByteFloat>(p, x, tile, lane, mask, acc);
  } else if (desc.y == kQ5_K && !(addr & 15)) {
    if constexpr (Pipeline) route_pipeline<true>(p, tile, lane, mask, acc);
    else if constexpr (!StageX && !ByteFloat) dot_k<true, Unroll>(p, x, lane, mask, acc);
    else pair_dot_v3<kQ5_K, Unroll, StageX, ByteFloat>(p, x, tile, lane, mask, acc);
  } else if (lookup) {
    pair_dot_v3<kIQ4_XS, Unroll, StageX, false>(p, x, tile, lane, mask, acc);
  } else if (iq) {
    dot_iq<1>(p, x, lane, mask, acc);
  } else {
#pragma unroll 1
    for (int g = 0; g < kHidden / 32; ++g) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int c = 32 * g + lane * 4 + j;
        acc[j] = __fmaf_rn(scalar_weight(p, desc.y, c), __half2float(x[c]), acc[j]);
      }
    }
  }
  // Identical to paired_gate_up<8,2>: strides 16, 8, 4, then 2 and 1.
#pragma unroll
  for (int d = 4; d; d >>= 1) {
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] += __shfl_down_sync(mask, acc[j], d, 8);
  }
  acc[0] += acc[2];
  acc[1] += acc[3];
  acc[0] += acc[1];
  float partner;
  if constexpr (Split) {
    __shared__ float up[features];
    if (branch && !lane) up[local] = acc[0];
    __syncthreads();
    partner = up[local];
  } else {
    partner = __shfl_xor_sync(0xffffffffu, acc[0], 8);
  }
  if (!branch && !lane) {
    const __half gate = __float2half_rn(acc[0]), up = __float2half_rn(partner);
    const __half one = __float2half_rn(1.f), zero = __float2half_rn(0.f);
    const __half sigmoid = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, gate))));
    out[route * kFeatures + feature] = __hmul_rn(__hmul_rn(gate, sigmoid), up);
  }
}

template <int Threads = 128, int Unroll = 2, bool StageX = true, bool Split = false,
          bool ByteFloat = false, bool Pipeline = false>
cudaError_t launch_pair_v3(const __half* x, const int32_t* ids, const uint8_t* packed,
                           const int32_t* rows, const int32_t* columns, __half* out,
                           cudaStream_t stream) {
  static_assert(Threads == 64 || Threads == 128 || Threads == 256);
  static_assert(Unroll == 1 || Unroll == 2 || Unroll == 4);
  if (!x || !ids || !packed || !rows || !out) return cudaErrorInvalidValue;
  if (columns || (reinterpret_cast<uintptr_t>(x) & 7) || (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return moe_gate_up_swiglu(x, ids, packed, rows, columns, out, stream);
  }
  const dim3 grid(kFeatures * 16 / Threads, kRoutes);
  paired_gate_up_v3<Threads, Unroll, StageX, Split, ByteFloat, Pipeline><<<grid, Threads, 0, stream>>>(
      x, ids, packed, reinterpret_cast<const int2*>(rows), out);
  return cudaGetLastError();
}

}  // namespace
#endif  // MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_V3_CUH_
