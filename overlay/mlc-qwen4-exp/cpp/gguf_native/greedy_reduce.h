// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
// One finite float32 logit row. Returns the lowest ID on a tie, or -1 if any
// active logit is non-finite. Workspace is caller-owned, 2 * 128 int32 words.
constexpr int kGreedyScratchWords = 256;
cudaError_t greedy_reduce(const float* logits, int count, int32_t* work, int32_t* out,
                          cudaStream_t stream, int32_t* guarded_next = nullptr);
// Local top-1 after the head's FP16 rounding. Pair is [float32 score bits,
// global token ID]; -1 marks a non-finite local logit, INT_MAX an empty shard.
cudaError_t greedy_local(const __half* logits, int count, int id_offset, int32_t* work,
                          int32_t* pair, cudaStream_t stream);
cudaError_t greedy_merge_two(const int32_t* pairs, int32_t* out, cudaStream_t stream);
cudaError_t greedy_local8(const __half*,int,int,int,int*,int*,cudaStream_t);
cudaError_t greedy_merge8(const int*,int*,cudaStream_t);
}  // namespace mlc::llm::gguf_native
