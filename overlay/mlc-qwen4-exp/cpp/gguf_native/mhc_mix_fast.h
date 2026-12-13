// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_MHC_MIX_FAST_H_
#define MLC_LLM_GGUF_NATIVE_MHC_MIX_FAST_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Optional replacement for mhc_up_mix, with the same descriptors and stream contract.
// act[256], normed[4,2048], packed rows[8192,2], optional columns[256], out[2048].
// Reads the original GGUF bytes; no weight cache, scratch space or host synchronization.
cudaError_t mhc_mix_fast(const __half* act, const __half* normed, const uint8_t* packed,
                         const int32_t* rows, const int32_t* columns, __half* out,
                         cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_MHC_MIX_FAST_H_
