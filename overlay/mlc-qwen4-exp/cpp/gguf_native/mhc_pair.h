// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {

// Same GGUF descriptors and stream contract as mhc_mix_fast/mhc_down_silu.
// B=2, contiguous FP16 tensors. The two tokens share weights and columns.
// act[2,256], normed[2,8192] -> out[2,2048].
cudaError_t mhc_pair_up(const __half* act, const __half* normed, const uint8_t* packed,
                        const int32_t* rows, const int32_t* columns, __half* out,
                        cudaStream_t stream);

// x[2,8192] -> act[2,256], optionally raw_inject[2,4] if n == 260.
cudaError_t mhc_pair_down(const __half* x, const uint8_t* packed, const int32_t* rows,
                          const int32_t* columns, int n, __half* act, __half* raw_inject,
                          cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
