// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
// Each row has 256 FP16 gate logits, returning sorted top eight FP32 scores
// and int32 expert IDs. Ties use ascending expert ID. Softmax stays in TVM.
cudaError_t router_topk(const __half* logits, int count, float* scores, int32_t* indices,
                        cudaStream_t stream);
}  // namespace mlc::llm::gguf_native
