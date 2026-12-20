// SPDX-License-Identifier: Apache-2.0
// Included in volta_attention.cu's anonymous namespace after merge_attention.
#ifndef MLC_LLM_SEALKV_ATTENTION_BULK_FAST_CUH_
#define MLC_LLM_SEALKV_ATTENTION_BULK_FAST_CUH_

// At each level of the 16,8,4,2,1 tree, use the otherwise redundant upper
// half of the lanes for a second head. E.g. lane i sends head 4 to i+16
// and receives head 0 from it. The partials on either side of each addition
// are exactly those of sum_warp; no head or token is summed with another.
template <int Heads>
__device__ __forceinline__ float bulk_reduce_heads(float (&dot)[Heads], int lane) {
  constexpr int width = kWarp / Heads;
#pragma unroll
  for (int half = Heads / 2; half; half >>= 1) {
    const int delta = width * half;
    const bool upper = (lane & delta) != 0;
#pragma unroll
    for (int h = 0; h < half; ++h) {
      const float a = dot[h], b = dot[h + half];
      const float other = __shfl_xor_sync(0xffffffff, upper ? a : b, delta);
      dot[h] = (upper ? b : a) + other;
    }
  }
  float x = dot[0];
#pragma unroll
  for (int delta = width / 2; delta; delta >>= 1) x += __shfl_down_sync(0xffffffff, x, delta);
  return x;
}

// A warp owns all 128 scores for a head. Scan four 32-token stripes in
// parallel and carry only their maxima. Both FP32 recurrences below are
// still evaluated in strict position order, including on sparse splits.
__device__ __forceinline__ float bulk_factors(const float* scores, int count, int lane,
                                               float2* factors) {
  float score[4], mx[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int j = i * kWarp + lane;
    score[i] = mx[i] = j < count ? scores[j] : -CUDART_INF_F;
  }
#pragma unroll
  for (int d = 1; d < kWarp; d <<= 1) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float prev = __shfl_up_sync(0xffffffff, mx[i], d);
      if (lane >= d) mx[i] = fmaxf(prev, mx[i]);
    }
  }
  float carry = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float before = __shfl_up_sync(0xffffffff, mx[i], 1);
    const float prev = lane ? fmaxf(carry, before) : carry;
    const float next = fmaxf(carry, mx[i]);
    carry = __shfl_sync(0xffffffff, next, kWarp - 1);
    const int j = i * kWarp + lane;
    if (j < count) factors[j] = make_float2(expf(prev - next), expf(score[i] - next));
  }
  return carry;
}

template <int Heads, int Warps, int Unroll, bool Pair = false, bool Ranked = false, int Phase = 0>
__global__ void attention_bulk_fast(const __half* __restrict__ q, const int32_t* positions,
                                    int start, const __half* k_sink, const __half* v_sink,
                                    const __half* k_tail, const __half* v_tail, int tail_capacity,
                                    const __half* k_mirror, const __half* v_mirror, int stride,
                                    float* __restrict__ partial, const int32_t* rank = nullptr,
                                    const int32_t* last = nullptr) {
  if constexpr (Phase == 1) { if (blockIdx.y >= 32 && *last >= kBoundGroups) return; }
  if constexpr (Phase == 2) { if (*last < kBoundGroups) return; }
  static_assert(kTokensPerSplit == 128 && kHeadDim == 256 && kWarp == 32 && kQueryHeads == 8);
  static_assert((Heads == 4 || Heads == 8) && (Warps == 4 || Warps == 8));
  constexpr int threads = Warps * kWarp, cols = kHeadDim / threads;
  static_assert(!Pair || (cols == 2 && kStride % 2 == 0));
  const int row = blockIdx.y, split = blockIdx.x, tid = threadIdx.x;
  const int warp = tid / kWarp, lane = tid % kWarp;
  const int head = row * kQueryHeads + blockIdx.z * Heads;
  const int base = split * kTokensPerSplit;
  const int step = gridDim.x * kStride;
  float* dst = partial + head * step + split * kStride;
  __shared__ const __half* key[kTokensPerSplit];
  __shared__ const __half* value[kTokensPerSplit];
  __shared__ int live[4];
  __shared__ float scores[Heads][kTokensPerSplit + 1];
  // One extra float2 per head prevents all norm lanes hitting the same
  // pair of banks at the same token in the paired kernel.
  __shared__ float2 factors[Heads][kTokensPerSplit + (Pair ? 1 : 0)];

  // Compute pointers just once for all heads, using this query's seal
  // boundary. Compact negative entries stably (not just trailing padding)
  // so neither loop below needs a per-token branch or an invalid K/V load.
  const int token = tid < kTokensPerSplit && base + tid < stride
                        ? positions[row * stride + base + tid] : -1;
  const unsigned mask = __ballot_sync(0xffffffff, token >= 0);
  if (warp < 4 && lane == 0) live[warp] = __popc(mask);
  const int count = __syncthreads_count(token >= 0);
  if (token >= 0) {
    int j = __popc(mask & ((1u << lane) - 1));
#pragma unroll
    for (int i = 0; i < 3; ++i) if (i < warp) j += live[i];
    const int boundary = max(kSink, (start + row - kSealCold) / kBlock * kBlock);
    const bool sink = token < kSink, sealed = !sink && token < boundary;
    const int index = sink ? token : sealed ? sealed_index<Ranked>(token, rank)
                                             : token % tail_capacity;
    const int offset = index * kHeadDim;
    key[j] = (sink ? k_sink : sealed ? k_mirror : k_tail) + offset;
    value[j] = (sink ? v_sink : sealed ? v_mirror : v_tail) + offset;
  }
  float query[Heads][8];
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      query[h][d] = __half2float(q[(head + h) * kHeadDim + d * kWarp + lane]);
    }
  }
  __syncthreads();

  // One warp per selected token. A K load serves all Heads independent
  // chains, preserving the 8 FMA operations in each reference lane.
#pragma unroll 1
  for (int j = warp; j < count; j += Warps) {
    const __half* k = key[j];
    float dot[Heads] = {};
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const float x = __half2float(k[d * kWarp + lane]);
#pragma unroll
      for (int h = 0; h < Heads; ++h) dot[h] = fmaf(query[h][d], x, dot[h]);
    }
    const float reduced = bulk_reduce_heads(dot, lane);
    constexpr int width = kWarp / Heads;
    if (lane % width == 0) scores[lane / width][j] = reduced * 0.0625f;
  }
  __syncthreads();
  for (int h = warp; h < Heads; h += Warps) {
    const float mx = bulk_factors(scores[h], count, lane, factors[h]);
    if (lane == 0) dst[h * step + kHeadDim] = mx;
  }
  __syncthreads();

  // Each V element is read and converted once. Unroll across tokens to
  // overlap pointer and global loads with independent per-head updates.
  float result[Heads][cols] = {};
  float norm = 0.f;
#pragma unroll Unroll
  for (int j = 0; j < count; ++j) {
    float x[cols];
    if constexpr (Pair) {
      // Adjacent columns share a single aligned 32-bit load. Convert to
      // FP32 before arithmetic, just as in the two scalar stripes.
      const float2 pair = __half22float2(reinterpret_cast<const __half2*>(value[j])[tid]);
      x[0] = pair.x;
      x[1] = pair.y;
    } else {
#pragma unroll
      for (int c = 0; c < cols; ++c) x[c] = __half2float(value[j][tid + c * threads]);
    }
    // Overlap the serial normalizer with V loads. Use one lane per head
    // rather than running a second 128-step loop after all V updates.
    if constexpr (Pair) {
      if (tid < Heads) {
        const float2 aw = factors[tid][j];
        norm = aw.x * norm + aw.y;
      }
    }
#pragma unroll
    for (int h = 0; h < Heads; ++h) {
      const float2 aw = factors[h][j];
#pragma unroll
      for (int c = 0; c < cols; ++c) result[h][c] = fmaf(aw.y, x[c], aw.x * result[h][c]);
    }
  }
#pragma unroll
  for (int h = 0; h < Heads; ++h) {
    if constexpr (Pair) {
      reinterpret_cast<float2*>(dst + h * step)[tid] = make_float2(result[h][0], result[h][1]);
    } else {
#pragma unroll
      for (int c = 0; c < cols; ++c) dst[h * step + tid + c * threads] = result[h][c];
    }
  }
  if (tid < Heads) {
    if constexpr (!Pair) {
#pragma unroll 8
      for (int j = 0; j < count; ++j) {
        const float2 aw = factors[tid][j];
        norm = aw.x * norm + aw.y;
      }
    }
    dst[tid * step + kHeadDim + 1] = norm;
  }
}

template <int Heads = 8, int Warps = 8, int Unroll = 4, bool Pair = false, bool Ranked = false>
inline void launch_attention_bulk_fast(const __half* queries, const int32_t* positions, int start,
                                       const __half* k_sink, const __half* v_sink,
                                       const __half* k_tail, const __half* v_tail,
                                       int tail_capacity, const __half* k_mirror,
                                       const __half* v_mirror, int rows, int stride,
                                       float* workspace, __half* output, cudaStream_t stream,
                                       const int32_t* rank = nullptr) {
  const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
  attention_bulk_fast<Heads, Warps, Unroll, Pair, Ranked>
      <<<dim3(splits, rows, kQueryHeads / Heads), kWarp * Warps, 0, stream>>>(
          queries, positions, start, k_sink, v_sink, k_tail, v_tail, tail_capacity,
          k_mirror, v_mirror, stride, workspace, rank);
  merge_attention<<<rows * kQueryHeads, kHeadDim, 0, stream>>>(workspace, splits, output);
}

#endif  // MLC_LLM_SEALKV_ATTENTION_BULK_FAST_CUH_
