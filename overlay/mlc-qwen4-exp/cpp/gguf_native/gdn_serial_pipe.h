// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GDN_SERIAL_PIPE_H_
#define MLC_LLM_GGUF_NATIVE_GDN_SERIAL_PIPE_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Final-state GDN for a Qwen4 TP2 rank. Contiguous, non-overlapping device buffers:
//   q, k: FP16 [batch, seq_len, 8, 128], L2 normalized, no output scaling yet
//   v, out: FP16 and FP32 [batch, seq_len, 16, 128]; head h uses Q/K head h/2
//   gate, beta: FP32 [batch, seq_len, 16], already exp and sigmoid respectively
//   storage: FP32 [max_batch, max_history, 16, 128, 128] (key row, value column)
//   seq_slot, hist_slot: int32 [batch], valid indices with unique sequence IDs.
// Reads hist_slot, writes only (hist_slot+1)%max_history, even for long prompts.
// max_history=1 may overwrite the input state. The caller advances the indices.
// No scratch, allocation or host synchronization; uses the supplied stream.
cudaError_t gdn_serial_pipe(const __half* q, const __half* k, const __half* v, const float* gate,
                            const float* beta, float* storage, const int32_t* seq_slot,
                            const int32_t* hist_slot, int batch, int seq_len, int max_history,
                            float* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GDN_SERIAL_PIPE_H_
