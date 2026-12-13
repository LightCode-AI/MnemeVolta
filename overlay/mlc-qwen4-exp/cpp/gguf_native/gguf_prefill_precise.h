// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_PRECISE_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_PRECISE_H_

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {

// Opt-in SM70+ tensor-core candidate. Same layouts, FP16 x/out, and asynchronous
// stream contract as linear() / moe_group(). No external scratch, extra weight
// copy, or change to the packed GGML blocks. A tile holds RN16(w) and
// RN16(2^11 * (w - FP32(RN16(w)))), where w is the FP32 GGML decode.
// The two products accumulate separately in FP32; the second is unscaled and
// added only after the complete K reduction, before the sole FP16 output cast.
// This reduces weight rounding but is not bit-equivalent to FP32 SIMD matmul
// (WMMA reduction order/precision, FP16 residual, and final output rounding).
// The precision improvement assumes finite weights with a finite FP16 high part.
cudaError_t linear_prefill_precise(const __half* x, const uint8_t* packed, const int32_t* rows,
                                  const int32_t* columns, int m, int n, int k, __half* out,
                                  cudaStream_t stream);

cudaError_t moe_group_prefill_precise(const __half* x, const int32_t* indptr, const uint8_t* packed,
                                     const int32_t* rows, const int32_t* columns, int m, int e,
                                     int n, int k, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_PREFILL_PRECISE_H_
