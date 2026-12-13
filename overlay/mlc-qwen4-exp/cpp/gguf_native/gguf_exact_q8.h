// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_EXACT_Q8_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_EXACT_Q8_H_

#include "gguf_exact_tiled.h"

namespace mlc::llm::gguf_native {

// Dense Q8_0 prefill candidates; all consume unmodified native GGML rows.
// No extra buffer, asynchronous repack, or host-side descriptor scan needed.
enum class ExactQ8Mode : int {
  kAuto = 0,
  kPanel = 1,   // 16x16 CTA, K128, 4x8 warp
  kWide = 2,    // 16x32 CTA, K128, 8x8 warp
  kTall = 3,    // 32x16 CTA, K128, 8x8 warp
  kWide64 = 4,  // 16x32 CTA, K64, 8x8 warp
  kTall64 = 5,  // 32x16 CTA, K64, 8x8 warp
};

// Same inputs and stream contract as linear_exact_tiled(). Intended for
// dense Q8_0 with an identity column map. Mixed/odd rows remain valid but
// dispatch to a slower per-CTA decoder. Non-null maps, short M, unaligned
// activations and K not divisible by 256 use linear_exact_tiled().
cudaError_t linear_exact_q8(const __half* x, const uint8_t* packed, const int32_t* rows,
                           const int32_t* columns, int m, int n, int k, __half* out,
                           cudaStream_t stream, ExactQ8Mode mode = ExactQ8Mode::kAuto);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_EXACT_Q8_H_
