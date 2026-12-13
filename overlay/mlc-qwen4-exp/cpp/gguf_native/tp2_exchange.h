// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
// Only for the experimental two-process, single-stream, same-host SM70 run.
constexpr int kExchangeBytes = 32768;
cudaError_t tp2_exchange(void* mailbox, int rank, const void* input, void* output,
                         uint32_t* state, cudaStream_t stream);
}  // namespace mlc::llm::gguf_native
