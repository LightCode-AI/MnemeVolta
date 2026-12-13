// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_ROUTED_DECODE_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_ROUTED_DECODE_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Optional singleton Qwen4 TP2 route: x[1,2048], expert_ids[1,8], and native
// gate/up weights of shape [256,512,2048]. In each expert's rows[256,512,2],
// indices [0,256) are gate and [256,512) are up. Each row independently uses
// the {byte offset, GGMLType} descriptor and block layout from gguf_kernels.h.
// columns is nullptr or the storage-to-logical int32[2048] column permutation.
// Writes out[8,256] in expert_ids slot order, ready for unchanged moe_down_proj
// with the same IDs. Both projections are rounded to FP16 before FP16 SwiGLU.
//
// Buffers must be contiguous, device-resident, and non-overlapping. Caller
// validates sizes, packed byte ranges, and permutation bounds. A bad device
// expert ID, negative row offset, or unsupported GGML type produces NaN for
// the affected output. Enqueues on stream without allocating or synchronizing.
cudaError_t moe_gate_up_swiglu(const __half* x, const int32_t* expert_ids,
                              const uint8_t* packed, const int32_t* rows,
                              const int32_t* columns, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_ROUTED_DECODE_H_
