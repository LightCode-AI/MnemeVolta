// SPDX-License-Identifier: Apache-2.0
// Include inside volta_attention.cu's anonymous namespace, after merge_attention.
#ifndef MLC_LLM_SEALKV_SCAN_GATHER_FAST_CUH_
#define MLC_LLM_SEALKV_SCAN_GATHER_FAST_CUH_

// One unpacked row. Consecutive CTAs consume the same K/V split for different
// query heads. Positions are a mask only: scratch rows use the QSA ordinal.
__global__ void scan_gather_fast(const __half* __restrict__ q,
                                 const int32_t* __restrict__ positions,
                                 const __half* __restrict__ keys,
                                 const __half* __restrict__ values, int stride,
                                 float* __restrict__ partial) {
  static_assert(kTokensPerSplit == 128 && kHeadDim == 256 && kWarp == 32);
  const int head = blockIdx.x, split = blockIdx.y, col = threadIdx.x;
  const int warp = col / kWarp, lane = col % kWarp;
  const int base = split * kTokensPerSplit;
  const int count = min(kTokensPerSplit, stride - base);
  const __half* k = keys + base * kHeadDim;
  const __half* v = values + base * kHeadDim;
  float* dst = partial + (head * gridDim.y + split) * kStride;
  __shared__ int valid[kTokensPerSplit];
  __shared__ float scores[kTokensPerSplit], maxima[4];
  __shared__ float2 factors[kTokensPerSplit];

  const bool live = col < count && positions[base + col] >= 0;
  if (col < kTokensPerSplit) valid[col] = live;
  float query[8];
#pragma unroll
  for (int d = 0; d < 8; ++d) query[d] = __half2float(q[head * kHeadDim + lane + 32 * d]);
  const bool dense = __syncthreads_and(col >= kTokensPerSplit || live);

  // Interleave four independent dot products without changing either the
  // lane-local FMA chain or the 16,8,4,2,1 warp tree. Only lane 0 stores.
#pragma unroll 1
  for (int t = 0; t < kTokensPerSplit; t += 32) {
    float dot[4] = {};
    bool active[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int j = t + warp + 8 * i;
      active[i] = dense || valid[j];
      if (active[i]) {
#pragma unroll
        for (int d = 0; d < 8; ++d) {
          dot[i] = fmaf(query[d], __half2float(k[j * kHeadDim + lane + 32 * d]), dot[i]);
        }
      }
    }
#pragma unroll
    for (int delta = 16; delta; delta /= 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) dot[i] += __shfl_down_sync(0xffffffff, dot[i], delta);
    }
    if (lane == 0) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        scores[t + warp + 8 * i] = active[i] ? dot[i] * 0.0625f : -CUDART_INF_F;
      }
    }
  }
  __syncthreads();

  // Keep each prefix in registers. Only the terminal maximum of each warp
  // crosses warp boundaries. Missing tokens advance neither recurrence.
  float score = -CUDART_INF_F, prefix = -CUDART_INF_F;
  if (col < kTokensPerSplit) {
    score = prefix = scores[col];
#pragma unroll
    for (int delta = 1; delta < 32; delta *= 2) {
      const float x = __shfl_up_sync(0xffffffff, prefix, delta);
      if (lane >= delta) prefix = fmaxf(prefix, x);
    }
    if (lane == 31) maxima[warp] = prefix;
  }
  __syncthreads();
  if (col < kTokensPerSplit) {
    float carry = -CUDART_INF_F;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (g < warp) carry = fmaxf(carry, maxima[g]);
    }
    const float before = __shfl_up_sync(0xffffffff, prefix, 1);
    const float prev = lane == 0 ? carry : fmaxf(carry, before);
    const float mx = fmaxf(carry, prefix);
    if (live) factors[col] = make_float2(expf(prev - mx), expf(score - mx));
    if (col == kTokensPerSplit - 1) dst[kHeadDim] = mx;
  }
  __syncthreads();

  // The usual 16 full splits have no pointer chasing or per-token branches.
  // Expose independent global loads ahead of the serial FP32 recurrence.
  float result = 0.f, norm = 0.f;
  if (dense) {
#pragma unroll 16
    for (int j = 0; j < kTokensPerSplit; ++j) {
      const float2 aw = factors[j];
      result = fmaf(aw.y, __half2float(v[j * kHeadDim + col]), aw.x * result);
      norm = aw.x * norm + aw.y;
    }
  } else {
    for (int j = 0; j < count; ++j) {
      if (!valid[j]) continue;
      const float2 aw = factors[j];
      result = fmaf(aw.y, __half2float(v[j * kHeadDim + col]), aw.x * result);
      norm = aw.x * norm + aw.y;
    }
  }
  dst[col] = result;
  if (col == 0) dst[kHeadDim + 1] = norm;
}

// The two-head schedule uses 16 warps for K, then 8 for V. Each warp
// consumes its own K rows for BOTH heads. Neither the FMA chain nor the
// shuffles mix heads. The one-head schedule retains twice as many CTAs.
template <int Heads>
__device__ __forceinline__ void scan_v2_update(float value, const float2* factors,
                                               float (&result)[Heads], float (&norm)[Heads]) {
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    const float2 aw = factors[h * kTokensPerSplit];
    result[h] = fmaf(aw.y, value, aw.x * result[h]);
    norm[h] = aw.x * norm[h] + aw.y;
  }
}

// At stride 2051 there are 136 / Heads CTAs on 80 SMs. Bound the
// prefetch registers to allow two single-head or one paired CTA per SM.
template <int Heads>
__global__ __launch_bounds__(Heads * kHeadDim, 2 / Heads)
void scan_gather_v2(const __half* __restrict__ q,
                    const int32_t* __restrict__ positions,
                    const __half* __restrict__ keys,
                    const __half* __restrict__ values, int stride,
                    float* __restrict__ partial) {
  static_assert(Heads == 1 || Heads == 2);
  static_assert(kHeadDim == 256 && kWarp == 32 && kTokensPerSplit == 128 && kQueryHeads == 8);
  constexpr int threads = Heads * kHeadDim, warps = threads / kWarp;
  constexpr int tile = 4 * warps;
  const int head = blockIdx.x * Heads, split = blockIdx.y, tid = threadIdx.x;
  const int warp = tid / kWarp, lane = tid % kWarp;
  const int base = split * kTokensPerSplit;
  const int count = min(kTokensPerSplit, stride - base);
  const __half* k = keys + base * kHeadDim;
  const __half* v = values + base * kHeadDim;
  const int step = gridDim.y * kStride;
  float* dst = partial + head * step + split * kStride;
  __shared__ int valid[kTokensPerSplit];
  __shared__ float scores[Heads * kTokensPerSplit], maxima[Heads * 4];
  __shared__ float2 factors[Heads * kTokensPerSplit];

  const bool live = tid < count && positions[base + tid] >= 0;
  if (tid < kTokensPerSplit) valid[tid] = live;
  float query[Heads][8];
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      query[h][d] = __half2float(q[(head + h) * kHeadDim + lane + kWarp * d]);
    }
  }
  const bool dense = __syncthreads_and(tid >= kTokensPerSplit || live);

  // Keep the full-tile path independent of shared masks, including the K
  // loads. Sparse splits (usually just the final 0..3 live tokens) must
  // not read uninitialized or out-of-range scratch, even speculatively.
  if (dense) {
#pragma unroll 1
    for (int t = 0; t < kTokensPerSplit; t += tile) {
      float dots[Heads][4] = {};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int j = t + warp + i * warps;
          const float x = __half2float(k[j * kHeadDim + lane + kWarp * d]);
#pragma unroll
          for (int h = 0; h < Heads; ++h) dots[h][i] = fmaf(query[h][d], x, dots[h][i]);
        }
      }
#pragma unroll
      for (int delta = 16; delta; delta /= 2) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            dots[h][i] += __shfl_down_sync(0xffffffff, dots[h][i], delta);
          }
        }
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) {
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            scores[h * kTokensPerSplit + t + warp + i * warps] = dots[h][i] * 0.0625f;
          }
        }
      }
    }
  } else {
    for (int j = warp; j < count; j += warps) {
      if (!valid[j]) continue;
      float dots[Heads] = {};
#pragma unroll
      for (int d = 0; d < 8; ++d) {
        const float x = __half2float(k[j * kHeadDim + lane + kWarp * d]);
#pragma unroll
        for (int h = 0; h < Heads; ++h) dots[h] = fmaf(query[h][d], x, dots[h]);
      }
#pragma unroll
      for (int delta = 16; delta; delta /= 2) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) dots[h] += __shfl_down_sync(0xffffffff, dots[h], delta);
      }
      if (lane == 0) {
#pragma unroll
        for (int h = 0; h < Heads; ++h) scores[h * kTokensPerSplit + j] = dots[h] * 0.0625f;
      }
    }
  }
  __syncthreads();

  // Issue V loads ahead of the two prefix barriers. For Heads=2 the
  // upper eight warps compute the factors while the lower eight prefetch.
  constexpr int window = Heads == 2 ? 16 : 32;
  __half pending[window];
  if (dense && tid < kHeadDim) {
#pragma unroll
    for (int i = 0; i < window; ++i) pending[i] = v[i * kHeadDim + tid];
  }
  const int p = tid - threads / 2;
  const int h = p / kTokensPerSplit, group = (p / kWarp) % 4;
  float score = -CUDART_INF_F, prefix = -CUDART_INF_F;
  bool present = false;
  if (p >= 0) {
    present = dense || valid[p % kTokensPerSplit];
    if (present) score = prefix = scores[p];
#pragma unroll
    for (int delta = 1; delta < kWarp; delta *= 2) {
      const float x = __shfl_up_sync(0xffffffff, prefix, delta);
      if (lane >= delta) prefix = fmaxf(prefix, x);
    }
    if (lane == 31) maxima[h * 4 + group] = prefix;
  }
  __syncthreads();
  if (p >= 0) {
    float carry = -CUDART_INF_F;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      if (g < group) carry = fmaxf(carry, maxima[h * 4 + g]);
    }
    const float before = __shfl_up_sync(0xffffffff, prefix, 1);
    const float prev = lane == 0 ? carry : fmaxf(carry, before);
    const float mx = fmaxf(carry, prefix);
    if (present) factors[p] = make_float2(expf(prev - mx), expf(score - mx));
    if (p % kTokensPerSplit == kTokensPerSplit - 1) dst[h * step + kHeadDim] = mx;
  }
  __syncthreads();
  if (tid >= kHeadDim) return;

  float result[Heads] = {}, norm[Heads] = {};
  if (dense) {
    // Overlap the next group of independent half loads with the current
    // group's dependent recurrences. The final group never reads past V.
#pragma unroll 1
    for (int t = 0; t < kTokensPerSplit - window; t += window) {
      __half next[window];
#pragma unroll
      for (int i = 0; i < window; ++i) next[i] = v[(t + window + i) * kHeadDim + tid];
#pragma unroll
      for (int i = 0; i < window; ++i) {
        scan_v2_update(__half2float(pending[i]), factors + t + i, result, norm);
        pending[i] = next[i];
      }
    }
#pragma unroll
    for (int i = 0; i < window; ++i) {
      scan_v2_update(__half2float(pending[i]), factors + kTokensPerSplit - window + i,
                     result, norm);
    }
  } else {
    for (int j = 0; j < count; ++j) {
      if (!valid[j]) continue;
      scan_v2_update(__half2float(v[j * kHeadDim + tid]), factors + j, result, norm);
    }
  }
#pragma unroll
  for (int i = 0; i < Heads; ++i) {
    dst[i * step + tid] = result[i];
    if (tid == 0) dst[i * step + kHeadDim + 1] = norm[i];
  }
}

// A 2048-token budget plus the incomplete group takes 17 splits. Spread
// the eight heads over 64 CTAs. Each lane computes one split's exponential;
// all lanes then fold the broadcasts in the reference split order.
template <int Splits>
__global__ void merge_gather_fast(const float* __restrict__ partial, __half* out) {
  static_assert(Splits <= kWarp);
  const int head = blockIdx.y, lane = threadIdx.x, d = blockIdx.x * kWarp + lane;
  const float* data = partial + head * Splits * kStride;
  float mx = -CUDART_INF_F, norm = 0.f;
  if (lane < Splits) {
    mx = data[lane * kStride + kHeadDim];
    norm = data[lane * kStride + kHeadDim + 1];
  }
  float maximum = mx;
#pragma unroll
  for (int delta = 16; delta; delta /= 2) {
    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
  }
  const float weight = norm == 0.f ? 0.f : expf(mx - maximum);
  float result = 0.f, sum = 0.f;
#pragma unroll
  for (int p = 0; p < Splits; ++p) {
    const float n = __shfl_sync(0xffffffff, norm, p);
    const float w = __shfl_sync(0xffffffff, weight, p);
    if (n != 0.f) {
      sum += w * n;
      result = fmaf(w, data[p * kStride + d], result);
    }
  }
  out[head * kHeadDim + d] = __float2half_rn(sum == 0.f ? 0.f : result / sum);
}

inline void launch_scan_gather_partials(int mode, const __half* queries, const int32_t* positions,
                                        const __half* keys, const __half* values, int stride,
                                        float* workspace, cudaStream_t stream) {
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  if (mode == 2) {
    scan_gather_v2<2><<<dim3(kQueryHeads / 2, splits), 2 * kHeadDim, 0, stream>>>(
        queries, positions, keys, values, stride, workspace);
  } else if (mode == 1) {
    scan_gather_v2<1><<<dim3(kQueryHeads, splits), kHeadDim, 0, stream>>>(
        queries, positions, keys, values, stride, workspace);
  } else {
    scan_gather_fast<<<dim3(kQueryHeads, splits), kHeadDim, 0, stream>>>(
        queries, positions, keys, values, stride, workspace);
  }
}

inline void launch_scan_gather_fast(const __half* queries, const int32_t* positions,
                                    const __half* keys, const __half* values, int stride,
                                    float* workspace, __half* output, cudaStream_t stream) {
  static const int mode = [] {
    const char* s = std::getenv("MLC_VOLTA_SCAN_V2");
    if (s && std::strcmp(s, "1") == 0) return 1;
    if (s && std::strcmp(s, "2") == 0) return 2;
    return 0;
  }();
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  launch_scan_gather_partials(mode, queries, positions, keys, values, stride, workspace, stream);
  if (splits == 17) {
    merge_gather_fast<17><<<dim3(kHeadDim / kWarp, kQueryHeads), kWarp, 0, stream>>>(
        workspace, output);
  } else {
    merge_attention<<<kQueryHeads, kHeadDim, 0, stream>>>(workspace, splits, output);
  }
}

#endif  // MLC_LLM_SEALKV_SCAN_GATHER_FAST_CUH_
