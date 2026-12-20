// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <cstdlib>

namespace mlc::llm::gguf_native {

// Feed the actual byte extent of the contiguous uint8 packed tensor, NOT an
// extent inferred from the descriptor count. This is evaluated at capture.
constexpr int kMix50Bytes = 8192 * 272;
inline bool mix50_accept(int b, int variant, const __half* x, const uint8_t* packed,
                         int64_t bytes, const int32_t* rows, const int32_t* columns) {
  return (b >= 1 && b <= 128) && variant >= 1 && variant <= 4 && !columns &&
         bytes == kMix50Bytes && x && rows && packed &&
         !((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(rows)) & 7) &&
         !(reinterpret_cast<uintptr_t>(packed) & 3);
}

inline int mix50_option(const char* name) {
  const char* s = std::getenv(name);
  return s && *s >= '1' && *s <= '4' && !s[1] ? *s - '0' : 0;
}

cudaError_t mhc_mix50(int b, int variant, const __half* x, const __half* normed,
                      const uint8_t* packed, int64_t bytes, const int32_t* rows,
                      const int32_t* columns, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
