// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_MOE_WMMA_V2_H_
#define MLC_LLM_GGUF_NATIVE_MOE_WMMA_V2_H_

#include "gguf_prefill.h"

namespace mlc::llm::gguf_native {

// Same device buffers, stream and numerical contract as moe_group_prefill.
// Specializes unpermuted TP2 expert matrices; unsupported shapes/alignments
// dispatch to the original kernel. No workspace or host-side routing needed.
cudaError_t moe_group_prefill_v2(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                 const int32_t* rows, const int32_t* columns, int m, int e, int n,
                                 int k, __half* out, cudaStream_t stream);

// Explicit CTA schedules (M x N x K) for standalone comparisons on Volta.
enum class MoeWmmaMode { kAuto, k32x32x128, k32x32x256, k32x64x128, k64x32x128 };

cudaError_t moe_group_prefill_v2_mode(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                      const int32_t* rows, const int32_t* columns, int m, int e,
                                      int n, int k, __half* out, cudaStream_t stream,
                                      MoeWmmaMode mode);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_MOE_WMMA_V2_H_
