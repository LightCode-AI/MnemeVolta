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

inline void launch_scan_gather_fast(const __half* queries, const int32_t* positions,
                                    const __half* keys, const __half* values, int stride,
                                    float* workspace, __half* output, cudaStream_t stream) {
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  scan_gather_fast<<<dim3(kQueryHeads, splits), kHeadDim, 0, stream>>>(
      queries, positions, keys, values, stride, workspace);
  if (splits == 17) {
    merge_gather_fast<17><<<dim3(kHeadDim / kWarp, kQueryHeads), kWarp, 0, stream>>>(
        workspace, output);
  } else {
    merge_attention<<<kQueryHeads, kHeadDim, 0, stream>>>(workspace, splits, output);
  }
}

#endif  // MLC_LLM_SEALKV_SCAN_GATHER_FAST_CUH_
