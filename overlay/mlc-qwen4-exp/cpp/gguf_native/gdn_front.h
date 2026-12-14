// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Qwen4 TP2, one decode token per launch. All buffers are contiguous and device-resident.
//   input: FP16 [Q|K|V|Z|A|B] (1024, 1024, 2048, 2048, 16, 16), weight: FP16 [4096, 1, 4]
//   storage: FP16 [max_batch, history, 3, 4096], seq/hist: valid int32 slot IDs [1]
//   log_a, dt: FP32 [16] each
//   outputs: FP16 q/k [8, 128], v/z [16, 128] and FP32 gate/beta [16] each
// Reads hist[0] and writes (hist[0] + 1) % history without advancing the slot IDs.
cudaError_t gdn_front(const __half* input, const __half* weight, __half* storage,
                      const int32_t* seq, const int32_t* hist, const float* log_a, const float* dt,
                      __half* q, __half* k, __half* v, __half* z, float* gate, float* beta,
                      int history, cudaStream_t stream, int batch = 1);

}  // namespace mlc::llm::gguf_native
