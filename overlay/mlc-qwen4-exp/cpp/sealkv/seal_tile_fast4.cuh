// SPDX-License-Identifier: Apache-2.0
// Include after seal_tile_gather.cuh in volta_seal_codec.cu's anonymous namespace.
#ifndef MLC_LLM_SEALKV_SEAL_TILE_FAST4_CUH_
#define MLC_LLM_SEALKV_SEAL_TILE_FAST4_CUH_

__device__ __forceinline__ unsigned StagePairBits4(float x, float y) {
  const unsigned lo = __half_as_ushort(__float2half_rn(x));
  const unsigned hi = __half_as_ushort(__float2half_rn(y));
  return lo | (hi << 16);
}

// Lane l owns channels 4l..4l+3 in EACH 128-channel half. Re-lane the
// existing transform, not the arithmetic: strides 1,2 are now register-local,
// then XOR lane by 1,2,4,8,16 for channel strides 4,8,16,32,64 respectively.
__device__ __forceinline__ void StageHadamard4(float (&x)[2][4], int lane) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const float a = x[h][0] + x[h][1], b = x[h][0] - x[h][1];
    const float c = x[h][2] + x[h][3], d = x[h][2] - x[h][3];
    x[h][0] = a + c;
    x[h][1] = b + d;
    x[h][2] = a - c;
    x[h][3] = b - d;
  }
#pragma unroll
  for (int step = 1; step < kLanes; step <<= 1) {
    // Multiplication by +/-1 is exact. The fused instruction rounds just
    // once, like the original add or reverse subtract (including signed zero).
    const float s = (lane & step) ? -1.f : 1.f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float other = __shfl_xor_sync(kWarpMask, x[h][j], step);
        x[h][j] = fmaf(x[h][j], s, other);
      }
    }
  }
}

// One warp per token and one CTA per four-token group per side. Use the same
// compact list, physical staging order and bounded grid as DecodeTile4.
__global__ __launch_bounds__(128, 8)
void DecodeTileFast4(vsc_pool pool, int sink, const int32_t* __restrict__ groups,
                     const int32_t* __restrict__ last, __half* __restrict__ keys,
                     __half* __restrict__ values, int capacity = 2147483647) {
  static_assert(kTokens == 16 && kWidth == 128 && kDim == 256 && kLanes == 32 &&
                kWarps == 4 && kGatherGroup == 4 && VSC_CODEBOOK_SIZE == 1024 &&
                Trellis<4>::kRowBytes == 64 && sizeof(uint2) == 8);
  const int count = min(capacity, *last + 1);
  if (blockIdx.x >= count) return;  // uniform for the entire CTA
  const bool val = blockIdx.y != 0;
  const vsc_side_buf buf = val ? pool.v : pool.k;
  auto* out = reinterpret_cast<uint2*>(val ? values : keys);
  const int lane = threadIdx.x & 31, t = threadIdx.x >> 5;

  // Avoid eight divergent global lookups per lane per group. FP16 -> FP32
  // conversion is exact; the CTA reuses this table across all ranks it owns.
  __shared__ float lut[VSC_CODEBOOK_SIZE];
#pragma unroll
  for (int i = 0; i < VSC_CODEBOOK_SIZE; i += kWarps * kLanes) {
    const int idx = i + threadIdx.x;
    lut[idx] = __half2float(pool.codebook[idx]);
  }
  float norm[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    // The API specifies signs in {-1,+1}, so this scaling is exact.
    const char4 s = reinterpret_cast<const char4*>(pool.rht_sign)[h * kLanes + lane];
    norm[h][0] = kInvSqrtHalf * s.x;
    norm[h][1] = kInvSqrtHalf * s.y;
    norm[h][2] = kInvSqrtHalf * s.z;
    norm[h][3] = kInvSqrtHalf * s.w;
  }
  __syncthreads();

#pragma unroll 1
  for (int rank = blockIdx.x; rank < count; rank += gridDim.x) {
    const unsigned pos = sink + groups[rank] * kGatherGroup + t;
    const unsigned slot = pos >> 4;  // no wrapping: checked on the host
    const auto* record = buf.mean + static_cast<size_t>(slot) * VSC_MEAN_HALF_WORDS;
    const auto* packed = reinterpret_cast<const uint16_t*>(record);
    float x[2][4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const unsigned row = slot * (2 * kTokens) + h * kTokens + (pos & 15);
      const auto* words = reinterpret_cast<const uint16_t*>(buf.codes) +
                          static_cast<size_t>(row) * kLanes;
      const unsigned low = words[lane];
      // Four 10-bit windows at shifts 0,4,8,12 need only 22 bits. Lane 31
      // wraps to lane 0 of THIS row, including the last row in the ring.
      const unsigned high = __shfl_sync(kWarpMask, low, (lane + 1) & 31);
      const unsigned bits = low | (high << 16);
      const unsigned means = packed[h * kLanes + lane];
      const float mean_scale = __half2float(record[kMeanScaleIndex + h]);
      const float scale = __half2float(buf.scale[row]);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned window = (bits >> (4 * j)) & 1023u;
        const int q = static_cast<int>((means >> (4 * j)) & 15) - 8;
        x[h][j] = fmaf(scale, lut[window], mean_scale * q);
      }
    }
    StageHadamard4(x, lane);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const auto lo = StagePairBits4(x[h][0] * norm[h][0], x[h][1] * norm[h][1]);
      const auto hi = StagePairBits4(x[h][2] * norm[h][2], x[h][3] * norm[h][3]);
      out[((rank * kGatherGroup + t) * 2 + h) * kLanes + lane] = make_uint2(lo, hi);
    }
  }
}

bool UseFastStage4(const vsc_pool& pool, int boundary, __half* keys, __half* values) {
  static const bool enabled = [] {
    const char* mode = std::getenv("MLC_SEAL_STAGE_FAST4");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  // Keep the generic path for wrapped rings and legal unaligned views.
  return enabled && boundary / kTokens <= pool.n_blocks &&
         (reinterpret_cast<uintptr_t>(pool.k.codes) & 1) == 0 &&
         (reinterpret_cast<uintptr_t>(pool.v.codes) & 1) == 0 &&
         (reinterpret_cast<uintptr_t>(pool.rht_sign) & 3) == 0 &&
         (reinterpret_cast<uintptr_t>(keys) & 7) == 0 &&
         (reinterpret_cast<uintptr_t>(values) & 7) == 0;
}

#endif  // MLC_LLM_SEALKV_SEAL_TILE_FAST4_CUH_
