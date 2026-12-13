// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_DECODE_FAST_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_DECODE_FAST_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace mlc::llm::gguf_native {

enum class DecodeFastMode {
  kExact,       // Choose a native kernel with the original one-warp reduction order.
  kWideSplit4,  // Match project_wide_single<128>, not the original one-warp rounding.
  kExactWarp,   // Force one warp per output; for A/B measurements.
  kExactPair,   // Force one half-warp per output; for A/B measurements.
};

// Dense T=1 and identity activation columns only. The packed bytes and row
// descriptors use the linear() contract. No allocation or sync; other GGUF
// row types still use their native decode, with the selected reduction order.
cudaError_t decode_fast(const __half* x, const uint8_t* packed, const int32_t* rows,
                        int n, int k, __half* out, cudaStream_t stream,
                        DecodeFastMode mode = DecodeFastMode::kExact);

// Optional diagnostic layout: [N,K] original quant bytes followed by [N,K/32]
// original little-endian scale bits. Exactly the native Q8_0 byte count for
// an all-Q8_0 matrix. Keep the native bytes and descriptors: non-Q8_0/invalid
// rows are skipped during repack and fall back to the original bytes on decode.
// Caller owns the distinct device buffer (aligned to 4 bytes), must keep it in
// sync with packed/rows, and must order repack before any decode using that buffer.
// A zero size indicates an unsupported shape/overflow. These calls do not
// allocate, synchronize or mutate the native weights or descriptors.
std::size_t decode_fast_q8_repack_size(int n, int k);

cudaError_t decode_fast_q8_repack(const uint8_t* packed, const int32_t* rows, int n, int k,
                                  uint8_t* repacked, std::size_t repacked_bytes,
                                  cudaStream_t stream);

// Same reduction order as kExact. Uses the native path if x is not aligned to
// eight bytes; the repack buffer (when present) must meet the contract above.
cudaError_t decode_fast_repacked(const __half* x, const uint8_t* packed, const int32_t* rows,
                                 int n, int k, const uint8_t* repacked,
                                 std::size_t repacked_bytes, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_DECODE_FAST_H_
