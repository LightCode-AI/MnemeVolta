// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// One activation row, identity columns, K=2048, N=2048/4608/6176/124160.
// All descriptors must be valid Q8_0: decode_fast_q8_repack skips other rows
// and this kernel reads only the resulting int8[N,K] and half[N,K/32] planes.
// Use distinct contiguous device buffers, with x and repacked 8-byte aligned.
// Mode 0 selects by N (10 for 2048, 13 for 6176); explicit modes 1..9 use
// 64 threads, 10..18 the same variants with 128. No allocation or sync.
inline constexpr int kQ8FastModes = 18;
cudaError_t q8fast(const __half* x, const uint8_t* repacked, int n, int k, __half* out,
                   cudaStream_t stream, int mode = 0);

}  // namespace mlc::llm::gguf_native
