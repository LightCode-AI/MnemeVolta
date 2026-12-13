// SPDX-License-Identifier: Apache-2.0
// Include inside mhc_mix_fast.cu's anonymous namespace after launch().
// Uses that TU's mac_pair, weight, mix and original launch<8, true>.
#ifndef MLC_LLM_GGUF_NATIVE_MHC_UP_V3_CUH_
#define MLC_LLM_GGUF_NATIVE_MHC_UP_V3_CUH_

namespace up_v3 {

// Each group of eight lanes projects a single row. Two Q8_0 blocks occupy
// exactly 17 aligned words; the first quant vector is NOT word-aligned:
//    [d0,q0:1] [q2:5] ... [q26:29] [q30:31,d1] [q32:35] ... [q60:63]
// No load crosses a pair boundary, even for the very last row.
enum class Loads { Overlap, Edge, Gather, Direct };

__device__ __forceinline__ float2 unpack(unsigned v) {
  return make_float2(__half2float(__ushort_as_half(v)), __half2float(__ushort_as_half(v >> 16)));
}

template <Loads Mode, int Prefetch>
__device__ __forceinline__ float dot(const __half* act, const uint8_t* packed, int2 desc,
                                     int lane) {
  const auto* row = packed + (desc.x >= 0 ? desc.x : 0);
  const auto* x = reinterpret_cast<const uint2*>(act) + lane;
  // The 512 B activation is common to all rows. Issue some/all independent
  // fetches without waiting on the descriptor -> weight dependency.
  uint2 early[Prefetch ? Prefetch : 1];
  #pragma unroll
  for (int i = 0; i < Prefetch; ++i) early[i] = x[i * 8];

  float a = 0.f, b = 0.f, c = 0.f, d = 0.f;
  const bool fast = desc.x >= 0 && desc.y == kQ8_0 && !(reinterpret_cast<uintptr_t>(row) & 3);
  // A row's eight lanes agree on fast, but the four rows need not agree.
  // Never name a lane on the cold branch in a scale or payload shuffle.
  const unsigned active = __ballot_sync(kMask, fast);
  if (fast) {
    [[maybe_unused]] float own_scale = 0.f;
    if constexpr (Mode == Loads::Gather) {
      own_scale = __half2float(*reinterpret_cast<const __half*>(row + 34 * lane));
    }
    #pragma unroll
    for (int g = 0; g < 8; g += 2) {
      const auto* w = reinterpret_cast<const unsigned*>(row + g * 34);
      const unsigned odd = w[9 + lane];
      unsigned lo, hi;
      float s0, s1;
      if constexpr (Mode == Loads::Overlap || Mode == Loads::Edge) {
        const unsigned left = w[lane];
        const unsigned head = __shfl_sync(active, left, 0, 8);
        lo = left >> 16;
        unsigned tail;
        if constexpr (Mode == Loads::Overlap) {
          // Reuse the two overlapping loads as scale loads as well.
          hi = w[lane + 1];
          tail = __shfl_sync(active, hi, 7, 8);
        } else {
          // Fetch only the boundary word instead of reloading 7 words.
          tail = w[8];
          hi = __shfl_down_sync(active, left, 1, 8);
          if (lane == 7) hi = tail;
        }
        s0 = __half2float(__ushort_as_half(head));
        s1 = __half2float(__ushort_as_half(tail >> 16));
      } else {
        const auto* q = reinterpret_cast<const uint16_t*>(w) + 1 + lane * 2;
        lo = q[0];
        hi = q[1];
        if constexpr (Mode == Loads::Gather) {
          s0 = __shfl_sync(active, own_scale, g, 8);
          s1 = __shfl_sync(active, own_scale, g + 1, 8);
        } else {
          s0 = __half2float(*reinterpret_cast<const __half*>(row + g * 34));
          s1 = __half2float(*reinterpret_cast<const __half*>(row + (g + 1) * 34));
        }
      }
      const uint2 u = g < Prefetch ? early[g] : x[g * 8];
      const uint2 v = g + 1 < Prefetch ? early[g + 1] : x[(g + 1) * 8];
      // Four original column chains. Do not factor out s0/s1 or accumulate
      // even and odd blocks independently, including in the first pair.
      mac_pair(s0, lo, unpack(u.x), a, b);
      mac_pair(s0, hi, unpack(u.y), c, d);
      mac_pair(s1, odd, unpack(v.x), a, b);
      mac_pair(s1, odd >> 16, unpack(v.y), c, d);
    }
  } else if (desc.x >= 0) {
    // Also covers Q8_0 rows with odd offsets. Use the existing byte decoder.
    const int col = lane * 4;
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
      const auto* v = act + 32 * g + col;
      a = fmaf(weight(row, desc.y, g, col), __half2float(v[0]), a);
      b = fmaf(weight(row, desc.y, g, col + 1), __half2float(v[1]), b);
      c = fmaf(weight(row, desc.y, g, col + 2), __half2float(v[2]), c);
      d = fmaf(weight(row, desc.y, g, col + 3), __half2float(v[3]), d);
    }
  } else {
    a = __int_as_float(0x7fc00000);
  }
  // Original FP32 reduction at distances 16,8,4,2,1, in that order.
  #pragma unroll
  for (int delta = 4; delta; delta >>= 1) {
    a += __shfl_down_sync(kMask, a, delta, 8);
    b += __shfl_down_sync(kMask, b, delta, 8);
    c += __shfl_down_sync(kMask, c, delta, 8);
    d += __shfl_down_sync(kMask, d, delta, 8);
  }
  return (a + c) + (b + d);
}

template <Loads Mode, int Prefetch>
__global__ void UpMixV3(const __half* __restrict__ act, const __half* __restrict__ normed,
                        const uint8_t* __restrict__ packed, const int2* __restrict__ rows,
                        __half* __restrict__ out) {
  const int feature = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  const int lane = threadIdx.x & 7;
  const int stream = (threadIdx.x >> 3) & 3;
  const int r = stream * kHidden + feature;
  const int2 desc = rows[r];
  const __half norm = normed[r];
  const float value = dot<Mode, Prefetch>(act, packed, desc, lane);
  if (!lane) {
    const __half one = __float2half_rn(1.f);
    const __half gate = one / (one + hexp(-__float2half_rn(value)));
    const unsigned p0 = __half_as_ushort(gate) | (unsigned(__half_as_ushort(norm)) << 16);
    constexpr unsigned leaders = 0x01010101u;
    const unsigned p1 = __shfl_sync(leaders, p0, 8);
    const unsigned p2 = __shfl_sync(leaders, p0, 16);
    const unsigned p3 = __shfl_sync(leaders, p0, 24);
    if (!stream) out[feature] = mix(p0, p1, p2, p3);
  }
}

}  // namespace up_v3

constexpr int kMhcUpV3Variants = 8;

cudaError_t launch_up_v3(const __half* act, const __half* normed, const uint8_t* packed,
                         const int32_t* rows, const int32_t* columns, __half* out,
                         cudaStream_t stream, int variant) {
  if (!act || !normed || !packed || !rows || !out || variant < 0 || variant > kMhcUpV3Variants)
    return cudaErrorInvalidValue;
  if (!variant || columns || (reinterpret_cast<uintptr_t>(act) & 7) ||
      (reinterpret_cast<uintptr_t>(rows) & 7)) {
    return launch<8, true>(act, normed, packed, rows, columns, out, stream, 128);
  }
  const auto* desc = reinterpret_cast<const int2*>(rows);
#define MHC_UP_V3(MODE, PREFETCH, CTA)                                                         \
  up_v3::UpMixV3<up_v3::Loads::MODE, PREFETCH><<<kHidden * 32 / CTA, CTA, 0, stream>>>(         \
      act, normed, packed, desc, out)
  switch (variant) {
    case 1: MHC_UP_V3(Overlap, 0, 128); break;
    case 2: MHC_UP_V3(Overlap, 8, 128); break;
    case 3: MHC_UP_V3(Edge, 8, 128); break;
    case 4: MHC_UP_V3(Gather, 8, 128); break;
    case 5: MHC_UP_V3(Direct, 8, 128); break;
    case 6: MHC_UP_V3(Overlap, 8, 64); break;
    case 7: MHC_UP_V3(Edge, 8, 64); break;
    case 8: MHC_UP_V3(Gather, 8, 64); break;
  }
#undef MHC_UP_V3
  return cudaGetLastError();
}

#endif  // MLC_LLM_GGUF_NATIVE_MHC_UP_V3_CUH_
