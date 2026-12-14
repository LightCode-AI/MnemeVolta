// SPDX-License-Identifier: Apache-2.0
#include "gdn_front.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kDim = 128, kKeyHeads = 8, kValueHeads = 16;
constexpr int kQkvHeads = 2 * kKeyHeads + kValueHeads;
constexpr int kQkv = kQkvHeads * kDim, kAlpha = kQkv + kValueHeads * kDim;

// One block per Q/K/V/Z head, then one block for A/B. Keep the rounding
// boundaries of the static SM70 graph, including the half-precision sigmoid.
__global__ void Front(const __half* __restrict__ in, const __half* __restrict__ weights,
                      __half* storage, const int32_t* seq, const int32_t* hist,
                      const float* log_a, const float* dt, __half* q, __half* k, __half* v,
                      __half* z, float* gate, float* beta, int history) {
  const int row = blockIdx.y;
  in += row * 6176; seq += row; hist += row;
  q += row * 1024; k += row * 1024; v += row * 2048; z += row * 2048;
  gate += row * 16; beta += row * 16;
  const int h = blockIdx.x, i = threadIdx.x, lane = i & 31;
  if (h >= kQkvHeads) {
    if (h < kQkvHeads + kValueHeads) {
      const int j = (h - kQkvHeads) * kDim + i;
      z[j] = in[kQkv + j];
    } else if (i < kValueHeads) {
      const float a = __fadd_rn(__half2float(in[kAlpha + i]), dt[i]);
      const float sp = a > 20.f ? a : __logf(__fadd_rn(1.f, __expf(a)));
      gate[i] = __expf(__fmul_rn(-__expf(log_a[i]), sp));
      const __half one = __float2half_rn(1.f);
      beta[i] = __half2float(one / (one + hexp(-in[kAlpha + kValueHeads + i])));
    }
    return;
  }

  // Each thread owns one channel. Stage all three taps before writing the
  // next slot: it aliases the current slot when history == 1.
  const int j = h * kDim + i;
  const std::size_t entry = static_cast<std::size_t>(seq[0]) * history;
  const int index = hist[0], next_index = index + 1 == history ? 0 : index + 1;
  const __half* prev = storage + (entry + index) * (3 * kQkv) + j;
  __half* next = storage + (entry + next_index) * (3 * kQkv) + j;
  const __half a = prev[0], b = prev[kQkv], c = prev[2 * kQkv], d = in[j];
  __half x = __hfma(a, weights[4 * j], __float2half_rn(0.f));
  x = __hfma(b, weights[4 * j + 1], x);
  x = __hfma(c, weights[4 * j + 2], x);
  x = __hfma(d, weights[4 * j + 3], x);
  next[0] = b;
  next[kQkv] = c;
  next[2 * kQkv] = d;
  const __half one = __float2half_rn(1.f);
  const __half y = x * (one / (one + hexp(-x)));
  if (h >= 2 * kKeyHeads) {
    v[j - 2 * kKeyHeads * kDim] = y;
    return;
  }

  // Match gdn_qkv: four warp trees, then (warp0 + warp2) + (warp1 + warp3).
  __shared__ float partial[4];
  const float val = __half2float(y);
  float sum = __fmaf_rn(val, val, 0.f);
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, step));
  }
  if (!lane) partial[i / 32] = sum;
  __syncthreads();
  const float ssq = __fadd_rn(__fadd_rn(partial[0], partial[2]), __fadd_rn(partial[1], partial[3]));
  const float scale = __fsqrt_rn(__fadd_rn(ssq, 1e-6f));
  (h < kKeyHeads ? q : k)[j % (kKeyHeads * kDim)] = __float2half_rn(__fdiv_rn(val, scale));
}

}  // namespace

cudaError_t gdn_front(const __half* input, const __half* weight, __half* storage,
                      const int32_t* seq, const int32_t* hist, const float* log_a, const float* dt,
                      __half* q, __half* k, __half* v, __half* z, float* gate, float* beta,
                      int history, cudaStream_t stream, int batch) {
  if (!input || !weight || !storage || !seq || !hist || !log_a || !dt || !q || !k || !v || !z ||
      !gate || !beta || history <= 0) {
    return cudaErrorInvalidValue;
  }
  if (batch != 1 && batch != 2) return cudaErrorInvalidValue;
  Front<<<dim3(kQkvHeads + kValueHeads + 1,batch), kDim, 0, stream>>>(
      input, weight, storage, seq, hist, log_a, dt, q, k, v, z, gate, beta, history);
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
