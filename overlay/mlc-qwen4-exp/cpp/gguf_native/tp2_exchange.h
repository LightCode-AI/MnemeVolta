// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
// Only for the experimental two-process, single-stream, same-host SM70 run.
constexpr int kExchangeBytes = 65536;
// Two 2 MiB pages per rank, followed by 4 KiB of independent ready tags.
constexpr int kBulkBytes = 8 * 1024 * 1024 + 4096;
cudaError_t tp2_bulk(void* pages, int rank, const void* input, void* output,
                     uint32_t epoch, uint32_t* fault, int mode, cudaStream_t stream);
cudaError_t tp2_exchange(void* mailbox, int rank, const void* input, void* output,
                         uint32_t* state, cudaStream_t stream);
}  // namespace mlc::llm::gguf_native
