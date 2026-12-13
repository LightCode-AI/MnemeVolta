// SPDX-License-Identifier: Apache-2.0
#include "gdn_qkv.h"
#include <cuda_runtime.h>

namespace mlc::llm::gguf_native {
namespace {
__global__ void ActivateQkv(const __half* __restrict__ input, __half* __restrict__ q,
                            __half* __restrict__ k, __half* __restrict__ v) {
  const int h = blockIdx.x, d = threadIdx.x, lane = d % 32;
  const __half x = input[h * 128 + d], one = __float2half_rn(1.f);
  // Preserve both half-rounding boundaries, including the sigmoid result.
  const __half activated = x * (one / (one + hexp(-x)));
  if (h >= 16) {
    v[(h - 16) * 128 + d] = activated;
    return;
  }
  // Match the generated SM70 fused_multiply_sum_kernel: 4 independent
  // warp trees, followed by (warp0 + warp2) + (warp1 + warp3).
  __shared__ float partial[4];
  const float a = __half2float(activated);
  float val = __fmaf_rn(a, a, 0.f);
  #pragma unroll
  for (int step = 16; step > 0; step /= 2) {
    val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, step));
  }
  if (lane == 0) partial[d / 32] = val;
  __syncthreads();
  const float ssq = __fadd_rn(__fadd_rn(partial[0], partial[2]), __fadd_rn(partial[1], partial[3]));
  const float scale = __fsqrt_rn(__fadd_rn(ssq, 1.e-6f));
  (h < 8 ? q : k)[(h % 8) * 128 + d] = __float2half_rn(__fdiv_rn(a, scale));
}
}  // namespace

cudaError_t gdn_qkv(const __half* input, __half* q, __half* k, __half* v, cudaStream_t stream) {
  if (!input || !q || !k || !v) return cudaErrorInvalidValue;
  ActivateQkv<<<32, 128, 0, stream>>>(input, q, k, v);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
