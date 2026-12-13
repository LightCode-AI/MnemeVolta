// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_EXACT_TILED_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_EXACT_TILED_H_

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {

// Same buffers, descriptors, column map and stream contract as linear / moe_group.
// Prefill uses the native 32-lane FP32 dot order, not a half-rounded weight or
// tensor-core dot. The original kernels handle non-256 widths and tiny batches.
// No global weight expansion, device allocation, host routing or synchronization.
cudaError_t linear_exact_tiled(const __half* x, const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, int m, int n, int k, __half* out,
                              cudaStream_t stream);

cudaError_t moe_group_exact_tiled(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                 const int32_t* rows, const int32_t* columns, int m, int e,
                                 int n, int k, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_EXACT_TILED_H_
