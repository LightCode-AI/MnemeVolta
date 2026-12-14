// SPDX-License-Identifier: Apache-2.0
#include "shared.h"

#include <cuda_runtime.h>

namespace mlc::llm::gguf_native {
namespace {

// Each lane keeps one FP32 chain per token. Do not split K, round weights
// through half or commute the scale with x. Only code + scale are shared.
template <int B, int K, bool Aligned>
__device__ __forceinline__ void accumulate(const __half* x, const uint8_t* row,
                                           float (&sum)[B]) {
  const int lane = threadIdx.x & 31;
#pragma unroll (Aligned ? K / 32 : 4)
  for (int j = 0; j < K / 32; ++j) {
    const uint8_t* p = row + 34 * j;
    const __half d = Aligned ? *reinterpret_cast<const __half*>(p)
                             : __ushort_as_half(p[0] | (unsigned(p[1]) << 8));
    const float w = __half2float(d) * static_cast<int8_t>(p[2 + lane]);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      sum[b] = __fmaf_rn(w, __half2float(x[b * K + 32 * j + lane]), sum[b]);
    }
  }
}

template <int B, int K>
__device__ __forceinline__ void dot(const __half* x, const uint8_t* packed,
                                    const int32_t* desc, __half (&value)[B]) {
  const int off = desc[0];
  // Entire warp takes the same path. Never leave a partner waiting at the CTA barrier.
  if ((off < 0) | (desc[1] != 8)) {
#pragma unroll
    for (int b = 0; b < B; ++b) value[b] = __ushort_as_half(0x7e00);
    return;
  }
  const uint8_t* row = packed + off;
  float sum[B] = {};
  if ((reinterpret_cast<uintptr_t>(row) & 1) == 0) {
    accumulate<B, K, true>(x, row, sum);
  } else {
    accumulate<B, K, false>(x, row, sum);
  }
#pragma unroll
  for (int delta = 16; delta; delta >>= 1) {
#pragma unroll
    for (int b = 0; b < B; ++b) {
      sum[b] = __fadd_rn(sum[b], __shfl_down_sync(0xffffffffu, sum[b], delta));
    }
  }
#pragma unroll
  for (int b = 0; b < B; ++b) value[b] = __float2half_rn(sum[b]);
}

// A CTA owns one output feature. Independent gate/up warps expose 512 rows
// even at B=1. Exchange just the rounded up scalar(s), not any partial dots.
template <int B>
__global__ __launch_bounds__(64, 6) void shared_gate_kernel(const __half* __restrict__ x,
                                   const uint8_t* __restrict__ packed,
                                   const int32_t* __restrict__ rows, __half* __restrict__ out) {
  __shared__ __half up[B];
  const int f = blockIdx.x;
  const int row = f + 256 * (threadIdx.x / 32);
  __half v[B];
  dot<B, 2048>(x, packed, rows + 2 * row, v);
  if (threadIdx.x == 32) {
#pragma unroll
    for (int b = 0; b < B; ++b) up[b] = v[b];
  }
  if (threadIdx.x == 0) {
    const __half one = __float2half_rn(1.f), zero = __float2half_rn(0.f);
#pragma unroll
    for (int b = 0; b < B; ++b) {
      // Keep all the half-rounding boundaries of TIR's x * sigmoid(x).
      const __half s = __hdiv(one, __hadd_rn(one, hexp(__hsub_rn(zero, v[b]))));
      v[b] = __hmul_rn(v[b], s);
    }
  }
  __syncthreads();
  if (threadIdx.x == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) out[b * 256 + f] = __hmul_rn(v[b], up[b]);
  }
}

template <int B>
__global__ void shared_down_kernel(const __half* __restrict__ x,
                                   const uint8_t* __restrict__ packed,
                                   const int32_t* __restrict__ rows, __half* __restrict__ out) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  __half v[B];
  dot<B, 256>(x, packed, rows + 2 * row, v);
  if ((threadIdx.x & 31) == 0) {
#pragma unroll
    for (int b = 0; b < B; ++b) out[b * 2048 + row] = v[b];
  }
}

}  // namespace

cudaError_t shared_gate(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream) {
  if (!x || !packed || !rows || !out || (batch != 1 && batch != 2)) return cudaErrorInvalidValue;
  if (batch == 1) shared_gate_kernel<1><<<256, 64, 0, stream>>>(x, packed, rows, out);
  else shared_gate_kernel<2><<<256, 64, 0, stream>>>(x, packed, rows, out);
  return cudaGetLastError();
}

cudaError_t shared_down(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream) {
  if (!x || !packed || !rows || !out || (batch != 1 && batch != 2)) return cudaErrorInvalidValue;
  if (batch == 1) shared_down_kernel<1><<<512, 128, 0, stream>>>(x, packed, rows, out);
  else shared_down_kernel<2><<<512, 128, 0, stream>>>(x, packed, rows, out);
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
