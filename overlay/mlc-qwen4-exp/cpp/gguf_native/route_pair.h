// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_H_
#define MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_H_

#include "gguf_routed_decode.h"

namespace mlc::llm::gguf_native {

// Drop-in for moe_gate_up_swiglu. One TP2 token [2048], eight expert slots,
// rows[256,512,2] (gate then up), out[8,256]. Same native row descriptors,
// FP32 dot order, FP16 rounding points, invalid-ID/row NaNs and stream contract.
// Column gathers and unaligned activation/descriptor views use the original
// kernel. No repacking, workspace, allocations or device-to-host dispatch.
cudaError_t route_pair(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                       const int32_t* rows, const int32_t* columns, __half* out,
                       cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_ROUTE_PAIR_H_
