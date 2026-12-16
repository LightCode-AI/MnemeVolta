// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_Q8_DIRECT_V2_H_
#define MLC_LLM_GGUF_NATIVE_Q8_DIRECT_V2_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Explicit modes for A/B testing. No tuning, allocation or synchronization on launch.
enum class Q8DirectMode {
  kWarp16 = 1,      // 32 lanes, 16 independent block loads
  kWarp64,          // 32 lanes, fully unrolled
  kPair8,           // 16 lanes, 8 independent block loads
  kPair16,          // 16 lanes, 16 independent block loads
  kQuad4,           // 8 lanes, alternating two halfwords and one word
  kQuad8,
  kShuffle4,        // 8 lanes, three word loads per two blocks, with shuffles
  kShuffle8,
  kStaged4,         // 4 warps stage one row, one warp computes it
  kStaged8,
};

// T=1, K=2048, identity columns only. Same rows, bounds and non-aliasing
// contract as linear(). Works on the original GGUF bytes, including mixed
// and unaligned rows. Uses the original 32 FP32 FMA chains and reduction tree.
// Threads = 64/128/256 for the lane modes; staged modes set their own CTA size.
cudaError_t q8_direct_v2(const __half* x, const uint8_t* packed, const int32_t* rows,
                         int n, int k, __half* out, cudaStream_t stream,
                         Q8DirectMode mode, int threads = 128);

// Fixed K=2048 attention projections, identity columns. The two input
// sequences never share an accumulator or an output row.
cudaError_t dense_short(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, int n, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_Q8_DIRECT_V2_H_
