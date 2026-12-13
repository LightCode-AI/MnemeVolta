// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_H_
#define MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_H_

#include "gguf_kernels.h"

namespace mlc::llm::gguf_native {

// Same input and rounding contract as mhc_down_silu. Include mhc_down_v2.cu
// at the end of gguf_kernels.cu, not as another CMake compilation unit.
// Select the variant from the rotating-weight benchmark, not at run time
// via autotuning: launch must stay asynchronous and graph-capturable.
constexpr int kMhcDownV2Variants = 9;
cudaError_t mhc_down_v2(const __half* x, const uint8_t* packed, const int32_t* rows,
                        const int32_t* columns, int n, __half* act, __half* raw_inject,
                        cudaStream_t stream, int variant);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_MHC_DOWN_V2_H_
