// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::deep_tp {
inline constexpr int kBytes = 512 * 1024;
inline constexpr int kMaxRows = 224;
inline constexpr int kStride = 2051;

// The mapping and epoch belong to one worker, not to a slot or cache instance.
struct Ticket {
  void* pages = nullptr;
  uint32_t* fault = nullptr;  // Device-local, sticky first failed epoch.
  uint32_t epoch = 0;
  int rank = -1;
};

// Kept public so the standalone test uses exactly the runtime batch policy.
inline int Batch(int half, int fit, int cap) {
  int limit = cap > 0 && cap < fit ? cap : fit;
  if (limit >= half) return half;
  // Avoid a final 4-row dispatch on the untiled scorer if possible.
  if (half % limit == 4 && limit >= 12) {
    for (int n = limit - 4; n >= 8 && (half + n - 1) / n == (half + limit - 1) / limit; n -= 4) {
      if (half % n != 4) return n;
    }
  }
  return limit;
}

cudaError_t Exchange(Ticket t, int start, int rows, int layer, int slot, bool witness,
                     int32_t* positions, cudaStream_t stream);
// With mismatch=nullptr this is the pre-commit barrier for a timed append.
cudaError_t Agree(Ticket t, const int32_t* mismatch, int32_t* result, cudaStream_t stream);
}  // namespace mlc::llm::deep_tp

namespace mlc::llm::gguf_native {
void CheckDeepOwner(int device, int rank, cudaStream_t stream);
deep_tp::Ticket DeepTicket(int device, int rank, cudaStream_t stream);
}  // namespace mlc::llm::gguf_native
