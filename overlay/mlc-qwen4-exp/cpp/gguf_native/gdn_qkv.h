// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

namespace mlc::llm::gguf_native {
// Static one-token post-convolution activation [4096] -> [8,128], [8,128],
// [16,128]. Caller supplies contiguous, non-overlapping device allocations.
cudaError_t gdn_qkv(const __half* input, __half* q, __half* k, __half* v, cudaStream_t stream);
}  // namespace mlc::llm::gguf_native
