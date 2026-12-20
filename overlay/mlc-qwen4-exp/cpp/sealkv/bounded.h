// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "volta_attention.h"
#include "volta_seal_codec.h"

namespace mlc::llm::volta_kv {
// Device-only decision. Each of the first 32 rows has at most 512 sealed
// groups. Mark these rows before the remaining rows so all their ranks fit.
constexpr int kBoundGroups = 32 * 512;
constexpr int kBoundStride = 2051;
constexpr int kBoundRows = 64;
constexpr int kBoundRanks = 524288 / kIndexGroup;
// Scratch: FP32 partials, second map, full list incl last index, second list.
// Both map and lists are reused on the same stream after selection.
inline size_t bounded_bytes() {
  return attention_workspace(kBoundRows,kBoundStride)*sizeof(float) +
         sizeof(int32_t)*(kBoundRanks + 3*kBoundGroups + 2);
}
cudaError_t bounded_stage(const vsc_pool& pool, const int32_t* positions, int start,
                          int rows, int32_t* rank, int32_t* list, __half* k, __half* v,
                          const int32_t* overflow, cudaStream_t stream);
cudaError_t bounded_attention(const vsc_pool& pool, const __half* q, const int32_t* positions,
                              int start, int rows, const __half* sk, const __half* sv,
                              const __half* tk, const __half* tv, int tail, __half* k, __half* v,
                              int32_t* rank, void* scratch, size_t bytes, __half* out,
                              cudaStream_t stream);
}  // namespace mlc::llm::volta_kv

#include "push_config.h"
