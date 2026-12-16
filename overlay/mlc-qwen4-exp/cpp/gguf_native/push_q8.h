// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>
#include <cstdint>

namespace mlc::llm::gguf_native {
// x[batch,2048], int8[N,2048] then half[N,64], out[batch,N]. Distinct
// device buffers, x and planes 8-byte aligned. No allocation or sync.
// batch = 1 or 2. Mode 0 chooses a candidate, 1..20 select explicitly.
inline constexpr int kPushQ8Modes = 20;
cudaError_t push_q8(const __half* x, const uint8_t* planes, int n, int batch,
                    __half* out, cudaStream_t stream, int mode = 0);
}  // namespace mlc::llm::gguf_native
