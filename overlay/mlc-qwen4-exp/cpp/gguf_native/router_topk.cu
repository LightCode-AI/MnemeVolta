// SPDX-License-Identifier: Apache-2.0
#include "router_topk.h"

#include <cub/block/block_radix_sort.cuh>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {
__device__ __forceinline__ unsigned ordered_key(__half value, int expert) {
  unsigned bits = __half_as_ushort(value);
  if ((bits & 0x7fffu) == 0) bits = 0;  // signed zeros tie
  return ((bits ^ ((bits & 0x8000u) ? 0xffffu : 0x8000u)) << 8) | (255 - expert);
}

// No shared storage, one decode row per warp. The expert id makes every key
// distinct. Use the previous winner as an exclusive bound, not a sentinel
// that could collide with the lowest key.
__global__ void WarpRouter(const __half* logits, float* scores, int32_t* indices) {
  const int lane = threadIdx.x;
  unsigned keys[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int i = j * 32 + lane;
    keys[j] = ordered_key(logits[i], i);
  }
  unsigned limit = 0xffffffffu;
  #pragma unroll
  for (int k = 0; k < 8; ++k) {
    unsigned winner = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) winner = max(winner, keys[j] < limit ? keys[j] : 0u);
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) winner = max(winner, __shfl_xor_sync(0xffffffff, winner, d));
    if (lane == k) {
      const int id = 255 - (winner & 255);
      indices[k] = id;
      scores[k] = __half2float(logits[id]);
    }
    limit = winner;
  }
}

// Keep eight ordered winners of each pair of lists. Keys include the
// expert ID, so equality is unambiguous even for +/-0 or tied logits.
__device__ __forceinline__ unsigned SortEight(unsigned key, int lane) {
  #pragma unroll
  for (int d = 4; d; d >>= 1) {
    const unsigned peer = __shfl_xor_sync(0xffffffff, key, d);
    key = (lane & d) ? min(key, peer) : max(key, peer);
  }
  return key;
}

template<bool Normalize>
__global__ void MergeRouter(const __half* logits, float* scores, int32_t* indices, __half* probs) {
  logits += 256 * blockIdx.x; indices += 8 * blockIdx.x;
  if constexpr (Normalize) probs += 8 * blockIdx.x;
  else scores += 8 * blockIdx.x;
  __shared__ unsigned winners[64];
  const int i = threadIdx.x, lane = i % 32;
  unsigned k = ordered_key(logits[i], i);
  // Four 8-element runs in each warp, then two truncated bitonic merges.
  #pragma unroll
  for (int size = 2; size <= 8; size <<= 1) {
    #pragma unroll
    for (int d = size / 2; d; d >>= 1) {
      const unsigned peer = __shfl_xor_sync(0xffffffff, k, d);
      const bool ascending = size < 8 && (lane & size);
      k = (ascending != bool(lane & d)) ? min(k, peer) : max(k, peer);
    }
  }
  k = SortEight(max(k, __shfl_xor_sync(0xffffffff, k, 15)), lane);
  k = SortEight(max(k, __shfl_xor_sync(0xffffffff, k, 23)), lane);
  if (lane < 8) winners[i / 32 * 8 + lane] = k;
  __syncthreads();
  if (i >= 32) return;
  const int first = (i / 8) * 16;
  k = SortEight(max(winners[first + i % 8], winners[first + 15 - i % 8]), lane);
  k = SortEight(max(k, __shfl_xor_sync(0xffffffff, k, 15)), lane);
  k = SortEight(max(k, __shfl_xor_sync(0xffffffff, k, 23)), lane);
  if (i < 8) {
    const int id = 255 - (k & 255);
    indices[i] = id;
    const float value = __half2float(logits[id]);
    if constexpr (Normalize) {
      // Sorting has put the maximum in lane zero. TIR sums the same eight
      // nonzero terms in the order 4,2,1; all other lanes were zero padding.
      const float peak = __shfl_sync(0xffu, value, 0, 8);
      const float e = __expf(__fsub_rn(value, peak));
      float total = e;
      #pragma unroll
      for (int d=4; d; d>>=1) total = __fadd_rn(total, __shfl_down_sync(0xffu,total,d,8));
      probs[i] = __float2half_rn(__fdiv_rn(e, __shfl_sync(0xffu,total,0,8)));
    } else scores[i] = value;
  }
}

__global__ void RouterTopK(const __half* logits, float* scores, int32_t* indices) {
  using Sort = cub::BlockRadixSort<uint32_t, 128, 2>;
  __shared__ typename Sort::TempStorage tmp;
  const int row = blockIdx.x;
  uint32_t keys[2];
  #pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int expert = 2 * threadIdx.x + i;
    keys[i] = ordered_key(logits[row * 256 + expert], expert);
  }
  Sort(tmp).SortDescendingBlockedToStriped(keys, 0, 24);
  const int dst = threadIdx.x;
  if (dst < 8) {
    const int expert = 255 - (keys[0] & 255);
    scores[row * 8 + dst] = __half2float(logits[row * 256 + expert]);
    indices[row * 8 + dst] = expert;
  }
}
}  // namespace

cudaError_t router_weights(const __half* logits,int count,__half* probs,int32_t* indices,cudaStream_t stream) {
  if (!logits || !probs || !indices || (count != 1 && count != 2)) return cudaErrorInvalidValue;
  MergeRouter<true><<<count,256,0,stream>>>(logits,nullptr,indices,probs);
  return cudaGetLastError();
}

cudaError_t router_topk(const __half* logits, int count, float* scores, int32_t* indices,
                        cudaStream_t stream) {
  if (!logits || !scores || !indices || count <= 0 || count > 8192) return cudaErrorInvalidValue;
  static const bool warp = [] {
    const auto* opt = std::getenv("MLC_NATIVE_WARP_ROUTER");
    return opt && std::strcmp(opt, "1") == 0;
  }();
  static const bool merge = [] {
    const auto* opt = std::getenv("MLC_NATIVE_WARP_ROUTER");
    return opt && std::strcmp(opt, "merge") == 0;
  }();
  if (count <= 2 && merge) MergeRouter<false><<<count, 256, 0, stream>>>(logits, scores, indices, nullptr);
  else if (count == 1 && warp) WarpRouter<<<1, 32, 0, stream>>>(logits, scores, indices);
  else RouterTopK<<<count, 128, 0, stream>>>(logits, scores, indices);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
