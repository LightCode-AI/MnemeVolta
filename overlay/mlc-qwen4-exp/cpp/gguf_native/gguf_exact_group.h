// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_EXACT_GROUP_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_EXACT_GROUP_H_

#include "gguf_exact_tiled.h"

namespace mlc::llm::gguf_native {

// Same descriptors, expert-sorted activations, indptr, FP32 dot order and
// stream contract as moe_group_exact_tiled. No repack or temporary workspace.
cudaError_t moe_group_exact_fast(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                const int32_t* rows, const int32_t* columns, int m, int e,
                                 int n, int k, __half* out, cudaStream_t stream);

// Dense [M,K]x[N,K] with mixed native GGUF rows, same operands and dot order
// as linear_exact_tiled(). Uses the 32x16x256 grouped schedule with one
// virtual expert; delegates small M, gathers and unaligned views.
cudaError_t linear_exact_fast(const __half* x, const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, int m, int n, int k, __half* out,
                              cudaStream_t stream);

enum class ExactGroupMode : int {
  kAuto = 0,
  kTall128 = 1,  // 32 tokens x 16 weights x 128 K
  kTall256 = 2,  // 32 tokens x 16 weights x 256 K
  kWide128 = 3,  // 16 tokens x 32 weights x 128 K
};

cudaError_t moe_group_exact_fast_mode(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                     const int32_t* rows, const int32_t* columns, int m, int e,
                                     int n, int k, __half* out, cudaStream_t stream,
                                     ExactGroupMode mode);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_EXACT_GROUP_H_
