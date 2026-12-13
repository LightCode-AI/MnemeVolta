// SPDX-License-Identifier: Apache-2.0
#include "greedy_reduce.h"

#include <cub/block/block_reduce.cuh>
#include <math_constants.h>
#include <climits>

namespace mlc::llm::gguf_native {
namespace {
constexpr int kBlocks = 128;
constexpr int kThreads = 256;
static_assert(kGreedyScratchWords == 2 * kBlocks);

struct Pair {
  float value;
  int id;
};

struct Pick {
  __device__ Pair operator()(Pair a, Pair b) const {
    if (a.id == -1 || b.id == -1) return {-CUDART_INF_F, -1};
    return b.value > a.value || (b.value == a.value && b.id < a.id) ? b : a;
  }
};

__device__ float ReadLogit(float v) { return v; }
__device__ float ReadLogit(__half v) { return __half2float(v); }

template <typename T>
__global__ void ReduceBlocks(const T* logits, int count, int32_t* results) {
  using Red = cub::BlockReduce<Pair, kThreads>;
  __shared__ typename Red::TempStorage tmp;
  Pair p{-CUDART_INF_F, INT_MAX};
  for (int i = blockIdx.x * kThreads + threadIdx.x; i < count; i += kBlocks * kThreads) {
    const float v = ReadLogit(logits[i]);
    p = Pick{}(p, {v, isfinite(v) ? i : -1});
  }
  p = Red(tmp).Reduce(p, Pick{});
  if (threadIdx.x == 0) {
    results[2 * blockIdx.x] = __float_as_int(p.value);
    results[2 * blockIdx.x + 1] = p.id;
  }
}

__global__ void LocalCandidate(const int32_t* results, int id_offset, int32_t* out) {
  using Red = cub::BlockReduce<Pair, kBlocks>;
  __shared__ typename Red::TempStorage tmp;
  const int i = 2 * threadIdx.x;
  const Pair p = Red(tmp).Reduce({__int_as_float(results[i]), results[i + 1]}, Pick{});
  if (threadIdx.x == 0) {
    out[0] = __float_as_int(p.value);
    out[1] = p.id >= 0 && p.id != INT_MAX ? p.id + id_offset : p.id;
  }
}

__global__ void MergeCandidates(const int32_t* pairs, int32_t* out) {
  const Pair p = Pick{}({__int_as_float(pairs[0]), pairs[1]},
                        {__int_as_float(pairs[2]), pairs[3]});
  *out = p.id == INT_MAX ? -1 : p.id;
}

__global__ void ReduceFinal(const int32_t* results, int32_t* out, int32_t* guarded_next) {
  using Red = cub::BlockReduce<Pair, kBlocks>;
  __shared__ typename Red::TempStorage tmp;
  const int i = 2 * threadIdx.x;
  const Pair p = Red(tmp).Reduce({__int_as_float(results[i]), results[i + 1]}, Pick{});
  if (threadIdx.x == 0) {
    *out = p.id;
    // Retain the error sentinel in the trajectory, but never forward it as a token.
    if (guarded_next) *guarded_next = p.id < 0 ? 0 : p.id;
  }
}
}  // namespace

cudaError_t greedy_reduce(const float* logits, int count, int32_t* work, int32_t* out,
                          cudaStream_t stream, int32_t* guarded_next) {
  if (!logits || !work || !out || count <= 0) return cudaErrorInvalidValue;
  ReduceBlocks<<<kBlocks, kThreads, 0, stream>>>(logits, count, work);
  auto code = cudaGetLastError();
  if (code != cudaSuccess) return code;
  ReduceFinal<<<1, kBlocks, 0, stream>>>(work, out, guarded_next);
  return cudaGetLastError();
}

cudaError_t greedy_local(const __half* logits, int count, int id_offset, int32_t* work,
                          int32_t* pair, cudaStream_t stream) {
  if (!logits || !work || !pair || count < 0 || id_offset < 0 || count > INT_MAX - id_offset) {
    return cudaErrorInvalidValue;
  }
  ReduceBlocks<<<kBlocks, kThreads, 0, stream>>>(logits, count, work);
  auto code = cudaGetLastError();
  if (code != cudaSuccess) return code;
  LocalCandidate<<<1, kBlocks, 0, stream>>>(work, id_offset, pair);
  return cudaGetLastError();
}

cudaError_t greedy_merge_two(const int32_t* pairs, int32_t* out, cudaStream_t stream) {
  if (!pairs || !out) return cudaErrorInvalidValue;
  MergeCandidates<<<1, 1, 0, stream>>>(pairs, out);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
