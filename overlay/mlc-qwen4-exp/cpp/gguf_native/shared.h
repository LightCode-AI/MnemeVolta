// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_SHARED_H_
#define MLC_LLM_GGUF_NATIVE_SHARED_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {

// TP2 shared expert, contiguous device buffers, B=1 or 2, identity columns.
// rows[N,2] = {byte offset in packed, 8 (GGML Q8_0)} in logical row order.
// Caller validates byte ranges, type, columns, and non-overlap before dispatch.
// No repacking, workspace allocation or synchronization on the host.
// x[B,2048], W[512,2048] = [gate;up], out[B,256] = SiLU(gate) * up.
cudaError_t shared_gate(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream);

// x[B,256], W[2048,256], out[B,2048]. No external router gate or TP sum.
cudaError_t shared_down(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int batch, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_SHARED_H_
