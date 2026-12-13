// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GDN_PREFILL_H_
#define MLC_LLM_GGUF_NATIVE_GDN_PREFILL_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

enum class GdnPrefillHistory {
  kFinal,     // Flush the final state into (hist_slot + 1) % max_history.
  kPerToken,  // Flush surviving post-t states into (hist_slot + 1 + t) % max_history.
};

enum class GdnPrefillMath {
  kTwoPass,    // Conventional recurrence, with warp-split FP32 dots (control).
  kProjected,  // Parallel Q/S and K/S dots of the carried, undecayed state.
  kLazyDecay,  // kProjected with bounded rescaling of the carried state.
};

// Standalone SM70+ prefill prototype for one TP rank and one layer. All pointers
// are non-overlapping device buffers, contiguous in row-major order:
//   q, k: [batch, seq_len, 8, 128], FP16, L2 normalized, no 1/sqrt(128) scaling
//   v, out: [batch, seq_len, 16, 128], FP16 and FP32 respectively; value heads
//           2*h and 2*h+1 use key head h
//   gate, beta: [batch, seq_len, 16], FP32, finite and in [0,1], already exp/sigmoid
//   storage: [max_batch, max_history, 16, 128, 128], FP32 (key row, value column)
//   seq_slot, hist_slot: [batch], valid indices; seq_slot IDs must be distinct
//   qk_scratch: [batch, seq_len, 8] FP32; may be nullptr for kTwoPass only
// No allocation or synchronization. For the projected modes, scratch may be
// reused across layers enqueued on the same stream. The caller owns ring-index
// advancement: this function reads but never mutates seq_slot / hist_slot.
// All modes preserve the real-valued recurrence but are not bit-exact with the
// serial FP32 dots. Lazy decay also changes where FP32 rounding happens in state
// updates. The format in storage is unchanged even with lazy decay.
cudaError_t gdn_prefill(const __half* q, const __half* k, const __half* v, const float* gate,
                       const float* beta, float* storage, const int32_t* seq_slot,
                       const int32_t* hist_slot, int batch, int seq_len, int max_history,
                       GdnPrefillHistory history, GdnPrefillMath math, float* qk_scratch,
                       float* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GDN_PREFILL_H_
