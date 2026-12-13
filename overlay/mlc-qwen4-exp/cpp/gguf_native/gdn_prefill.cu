// SPDX-License-Identifier: Apache-2.0
#include "gdn_prefill.h"

#include <cuda_runtime.h>

#include <cstddef>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kKeyHeads = 8, kValueHeads = 16, kK = 128, kV = 128;
constexpr int kStateSize = kValueHeads * kK * kV;
constexpr int kWarp = 32, kColumnsPerWarp = 4, kLanesPerColumn = kWarp / kColumnsPerWarp;
constexpr int kColsPerBlock = 16, kWarpsPerBlock = kColsPerBlock / kColumnsPerWarp;
constexpr int kRowsPerLane = kK / kLanesPerColumn;
constexpr unsigned kFullWarp = 0xffffffffu;
constexpr float kOutputScale = 0.08838834764831844f;
constexpr float kMinLazyScale = 0.125f;

// One warp per (batch, token, key head), with adjacent lanes reading adjacent
// rows. This dot is independent of the 16 carried states and shared by the two
// value heads paired with each key head. No FP16 products or accumulations.
__global__ void precompute_qk(const __half* __restrict__ q, const __half* __restrict__ k,
                              int seq_len, float* __restrict__ qk) {
  const int lane = threadIdx.x % kWarp;
  const std::size_t token = static_cast<std::size_t>(blockIdx.y) * seq_len + blockIdx.x;
  const std::size_t index = token * kKeyHeads + threadIdx.x / kWarp;
  const std::size_t base = index * kK + lane;
  float sum = 0.f;
#pragma unroll
  for (int r = 0; r < kK; r += kWarp) {
    sum = __fmaf_rn(__half2float(q[base + r]), __half2float(k[base + r]), sum);
  }
#pragma unroll
  for (int delta = kWarp / 2; delta != 0; delta /= 2) {
    sum += __shfl_down_sync(kFullWarp, sum, delta);
  }
  if (lane == 0) qk[index] = sum;
}

// Each warp lays out lanes as [row_part=8, value_column=4]. Shuffles toggle
// only row bits, so four independent columns reduce in parallel. The lanes
// that share one row load contiguous columns of the unchanged storage format.
template <bool AllLanes>
__device__ __forceinline__ float column_sum(float value) {
#pragma unroll
  for (int delta = kWarp / 2; delta >= kColumnsPerWarp; delta /= 2) {
    if constexpr (AllLanes) {
      value += __shfl_xor_sync(kFullWarp, value, delta);
    } else {
      value += __shfl_down_sync(kFullWarp, value, delta);
    }
  }
  return value;
}

template <GdnPrefillHistory History, GdnPrefillMath Math>
__global__ void recurrence(const __half* __restrict__ q, const __half* __restrict__ k,
                           const __half* __restrict__ v, const float* __restrict__ gate,
                           const float* __restrict__ beta, float* __restrict__ storage,
                           const int32_t* __restrict__ seq_slot,
                           const int32_t* __restrict__ hist_slot, int seq_len, int max_history,
                           const float* __restrict__ qk, float* __restrict__ out) {
  const int head = blockIdx.x / (kV / kColsPerBlock);
  const int key_head = head / (kValueHeads / kKeyHeads);
  const int lane = threadIdx.x % kWarp;
  const int part = lane / kColumnsPerWarp;
  const int col = blockIdx.x % (kV / kColsPerBlock) * kColsPerBlock +
                  threadIdx.x / kWarp * kColumnsPerWarp + lane % kColumnsPerWarp;
  const int hist_in = hist_slot[blockIdx.y];
  const int hist_next = hist_in + 1 == max_history ? 0 : hist_in + 1;
  const std::size_t seq_base = static_cast<std::size_t>(seq_slot[blockIdx.y]) * max_history;
  const std::size_t state_offset = (head * kK + part) * kV + col;
  const float* input = storage + (seq_base + hist_in) * kStateSize + state_offset;
  const std::size_t token_base = static_cast<std::size_t>(blockIdx.y) * seq_len;

  float state[kRowsPerLane];
#pragma unroll
  for (int i = 0; i < kRowsPerLane; ++i) state[i] = input[i * kLanesPerColumn * kV];

  // Only used by kPerToken, where the first surviving t can land at any slot.
  // Keep the modulo off the token loop, and avoid signed overflow on the sum.
  [[maybe_unused]] const int first_flush = seq_len > max_history ? seq_len - max_history : 0;
  [[maybe_unused]] int slot = 0;
  if constexpr (History == GdnPrefillHistory::kPerToken) {
    slot = (static_cast<int64_t>(hist_next) + first_flush) % max_history;
  }
  float carry_scale = 1.f;

  for (int t = 0; t < seq_len; ++t) {
    const std::size_t value_idx = (token_base + t) * kValueHeads + head;
    const std::size_t key_idx = (token_base + t) * kKeyHeads + key_head;
    const std::size_t qk_row = key_idx * kK + part;
    const std::size_t out_idx = value_idx * kV + col;
    const float g = gate[value_idx];
    const float b = beta[value_idx];
    float keys[kRowsPerLane];
    float sk0 = 0.f, sk1 = 0.f;
    float sq0 = 0.f, sq1 = 0.f;
#pragma unroll
    for (int i = 0; i < kRowsPerLane; i += 2) {
      const int r0 = i * kLanesPerColumn;
      const int r1 = (i + 1) * kLanesPerColumn;
      keys[i] = __half2float(k[qk_row + r0]);
      keys[i + 1] = __half2float(k[qk_row + r1]);
      if constexpr (Math == GdnPrefillMath::kTwoPass) {
        state[i] = __fmul_rn(state[i], g);
        state[i + 1] = __fmul_rn(state[i + 1], g);
      } else {
        sq0 = __fmaf_rn(state[i], __half2float(q[qk_row + r0]), sq0);
        sq1 = __fmaf_rn(state[i + 1], __half2float(q[qk_row + r1]), sq1);
      }
      sk0 = __fmaf_rn(state[i], keys[i], sk0);
      sk1 = __fmaf_rn(state[i + 1], keys[i + 1], sk1);
    }

    const float sk = column_sum<true>(sk0 + sk1);
    const float value = __half2float(v[out_idx]);
    if constexpr (Math == GdnPrefillMath::kTwoPass) {
      const float delta = b * (value - sk);
#pragma unroll
      for (int i = 0; i < kRowsPerLane; i += 2) {
        const int r0 = i * kLanesPerColumn;
        const int r1 = (i + 1) * kLanesPerColumn;
        state[i] = __fmaf_rn(keys[i], delta, state[i]);
        state[i + 1] = __fmaf_rn(keys[i + 1], delta, state[i + 1]);
        sq0 = __fmaf_rn(state[i], __half2float(q[qk_row + r0]), sq0);
        sq1 = __fmaf_rn(state[i + 1], __half2float(q[qk_row + r1]), sq1);
      }
      const float sq = column_sum<false>(sq0 + sq1);
      if (part == 0) out[out_idx] = sq * kOutputScale;
    } else {
      // S = carry_scale * state. With s = g * carry_scale, the K projection
      // after decay is s * sk. Instead of projecting the updated matrix onto Q,
      // apply the rank-one correction directly to the Q projection of old state.
      const float s = g * carry_scale;
      const float delta = b * (value - __fmul_rn(s, sk));
      const float sq = column_sum<false>(sq0 + sq1);
      if (part == 0) {
        out[out_idx] = __fmaf_rn(qk[key_idx], delta, __fmul_rn(s, sq)) * kOutputScale;
      }

      if constexpr (Math == GdnPrefillMath::kLazyDecay) {
        if (s >= kMinLazyScale) {
          // Use one bounded reciprocal per warp, not a division per state
          // element. The scale is uniform across all columns and row slices.
          const float inv_s = __shfl_sync(kFullWarp, lane == 0 ? __frcp_rn(s) : 0.f, 0);
          const float scaled_delta = delta * inv_s;
#pragma unroll
          for (int i = 0; i < kRowsPerLane; ++i) {
            state[i] = __fmaf_rn(keys[i], scaled_delta, state[i]);
          }
          carry_scale = s;
        } else {
          // Materialize the scaled state on small/zero gates. Never divide
          // by a near-zero scale, or accumulate a scale across the full chunk.
#pragma unroll
          for (int i = 0; i < kRowsPerLane; ++i) {
            state[i] = __fmaf_rn(keys[i], delta, __fmul_rn(s, state[i]));
          }
          carry_scale = 1.f;
        }
      } else {
#pragma unroll
        for (int i = 0; i < kRowsPerLane; ++i) {
          state[i] = __fmaf_rn(keys[i], delta, __fmul_rn(g, state[i]));
        }
      }
    }

    if constexpr (History == GdnPrefillHistory::kPerToken) {
      // Each lane owns unique (head,row,col) elements and preloads them before
      // its first write, even when the ring wraps to the input slot itself.
      if (t >= first_flush) {
        float* dst = storage + (seq_base + slot) * kStateSize + state_offset;
#pragma unroll
        for (int i = 0; i < kRowsPerLane; ++i) {
          dst[i * kLanesPerColumn * kV] = state[i] * carry_scale;
        }
        slot = slot + 1 == max_history ? 0 : slot + 1;
      }
    }
  }

  if constexpr (History == GdnPrefillHistory::kFinal) {
    float* dst = storage + (seq_base + hist_next) * kStateSize + state_offset;
#pragma unroll
    for (int i = 0; i < kRowsPerLane; ++i) {
      dst[i * kLanesPerColumn * kV] = state[i] * carry_scale;
    }
  }
}

template <GdnPrefillHistory History>
cudaError_t dispatch_math(const __half* q, const __half* k, const __half* v, const float* gate,
                          const float* beta, float* storage, const int32_t* seq_slot,
                          const int32_t* hist_slot, int batch, int seq_len, int max_history,
                          GdnPrefillMath math, float* qk, float* out, cudaStream_t stream) {
  const dim3 grid(kValueHeads * (kV / kColsPerBlock), batch);
  constexpr int threads = kWarpsPerBlock * kWarp;
  switch (math) {
    case GdnPrefillMath::kTwoPass:
      recurrence<History, GdnPrefillMath::kTwoPass><<<grid, threads, 0, stream>>>(
          q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, qk, out);
      break;
    case GdnPrefillMath::kProjected:
      recurrence<History, GdnPrefillMath::kProjected><<<grid, threads, 0, stream>>>(
          q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, qk, out);
      break;
    case GdnPrefillMath::kLazyDecay:
      recurrence<History, GdnPrefillMath::kLazyDecay><<<grid, threads, 0, stream>>>(
          q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, qk, out);
      break;
  }
  return cudaGetLastError();
}

}  // namespace

cudaError_t gdn_prefill(const __half* q, const __half* k, const __half* v, const float* gate,
                       const float* beta, float* storage, const int32_t* seq_slot,
                       const int32_t* hist_slot, int batch, int seq_len, int max_history,
                       GdnPrefillHistory history, GdnPrefillMath math, float* qk_scratch,
                       float* out, cudaStream_t stream) {
  if (batch <= 0 || batch > 65535 || seq_len <= 0 || max_history <= 0 || !q || !k || !v ||
      !gate || !beta || !storage || !seq_slot || !hist_slot || !out ||
      (history != GdnPrefillHistory::kFinal && history != GdnPrefillHistory::kPerToken) ||
      (math != GdnPrefillMath::kTwoPass && math != GdnPrefillMath::kProjected &&
       math != GdnPrefillMath::kLazyDecay)) {
    return cudaErrorInvalidValue;
  }
  if (math != GdnPrefillMath::kTwoPass) {
    if (!qk_scratch) return cudaErrorInvalidValue;
    constexpr int kPrecomputeThreads = 256;
    static_assert(kPrecomputeThreads / kWarp == kKeyHeads);
    precompute_qk<<<dim3(seq_len, batch), kPrecomputeThreads, 0, stream>>>(q, k, seq_len,
                                                                        qk_scratch);
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  if (history == GdnPrefillHistory::kFinal) {
    return dispatch_math<GdnPrefillHistory::kFinal>(q, k, v, gate, beta, storage, seq_slot,
                                                    hist_slot, batch, seq_len, max_history, math,
                                                    qk_scratch, out, stream);
  }
  return dispatch_math<GdnPrefillHistory::kPerToken>(q, k, v, gate, beta, storage, seq_slot,
                                                     hist_slot, batch, seq_len, max_history, math,
                                                     qk_scratch, out, stream);
}

}  // namespace mlc::llm::gguf_native
