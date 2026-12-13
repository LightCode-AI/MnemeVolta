// SPDX-License-Identifier: Apache-2.0
#include "greedy_reduce.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

using namespace mlc::llm::gguf_native;

#define CUDA(expr) do {                                                        \
  if (const auto status = (expr); status != cudaSuccess) {                       \
    std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(status));           \
    return 1;                                                                  \
  }                                                                            \
} while (false)

int main() {
  constexpr int kShard = 124160;
  std::vector<__half> h0(kShard, __float2half(-2.0f)), h1(h0);
  h0[73] = __float2half(3.0f);
  h0[83033] = __float2half(3.0f);
  h1[1] = __float2half(3.0f);
  h1[kShard - 1] = __float2half(99.0f);  // outside the active vocabulary
  __half *d0, *d1;
  int32_t *work, *pairs, *out;
  CUDA(cudaMalloc(&d0, kShard * sizeof(__half)));
  CUDA(cudaMalloc(&d1, kShard * sizeof(__half)));
  CUDA(cudaMalloc(&work, kGreedyScratchWords * sizeof(int32_t)));
  CUDA(cudaMalloc(&pairs, 4 * sizeof(int32_t)));
  CUDA(cudaMalloc(&out, sizeof(int32_t)));
  CUDA(cudaMemcpy(d0, h0.data(), kShard * sizeof(__half), cudaMemcpyHostToDevice));
  for (const auto& test : {0, 1, 2, 3}) {
    if (test == 1) h1[1] = __float2half(4.0f);
    if (test == 2) h1[5] = __float2half(std::numeric_limits<float>::quiet_NaN());
    CUDA(cudaMemcpy(d1, h1.data(), kShard * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA(greedy_local(d0, kShard, 0, work, pairs, nullptr));
    CUDA(greedy_local(d1, test == 3 ? 0 : kShard - 1, kShard, work, pairs + 2, nullptr));
    CUDA(greedy_merge_two(pairs, out, nullptr));
    const auto expected = test == 1 ? kShard + 1 : test == 2 ? -1 : 73;
    int32_t actual;
    CUDA(cudaMemcpy(&actual, out, sizeof(actual), cudaMemcpyDeviceToHost));
    if (actual != expected) {
      std::fprintf(stderr, "case %d wanted %d got %d\n", test, expected, actual);
      return 2;
    }
  }
  CUDA(cudaFree(out));
  CUDA(cudaFree(pairs));
  CUDA(cudaFree(work));
  CUDA(cudaFree(d1));
  CUDA(cudaFree(d0));
  std::puts("PASS: FP16 rank-local top-1, ties, inactive tail, empty shard, nonfinite propagation");
}
