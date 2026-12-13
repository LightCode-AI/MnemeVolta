// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_H_

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {

// Tensor-core specializations for SM70 and newer. Same buffer layout and device/stream
// contract as linear() and moe_group(). GGML data is not modified or globally expanded:
// only the current tile is rounded to FP16 in shared memory. Matrix accumulation is FP32;
// outputs are FP16. Thus rounding differs from the FP32-weight SIMD path. Use the latter
// for decode, very small batches, or callers requiring those accumulation semantics.
cudaError_t linear_prefill(const __half* x, const uint8_t* packed, const int32_t* rows,
                           const int32_t* columns, int m, int n, int k, __half* out,
                           cudaStream_t stream);

// No routing scratch or device-to-host copy. Nondecreasing indptr[E+1] with endpoints 0, M
// remains a precondition; empty experts and final incomplete tiles need no explicit padding.
cudaError_t moe_group_prefill(const __half* x, const int32_t* indptr, const uint8_t* packed,
                              const int32_t* rows, const int32_t* columns, int m, int e, int n,
                              int k, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_H_
