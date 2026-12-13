// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_MOE_DOWN_FAST_H_
#define MLC_LLM_GGUF_NATIVE_MOE_DOWN_FAST_H_

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {

// Drop-in moe_gemv. Specialize the TP2 one-token down projection only:
// x[8,256], expert_ids[8], weights[256,2048,256], out[8,2048]. No scratch.
cudaError_t moe_down_fast(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                          const int32_t* rows, const int32_t* columns, int routes, int x_rows,
                          int e, int n, int k, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_MOE_DOWN_FAST_H_
