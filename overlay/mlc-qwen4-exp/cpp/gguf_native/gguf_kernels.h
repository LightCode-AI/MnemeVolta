// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_KERNELS_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_KERNELS_H_

#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <cstdint>

namespace mlc::llm::gguf_native {

// Stable ggml_type values written in GGUF, not MLC's quantization mode IDs.
enum GGMLType : int32_t {
  kF32 = 0,
  kF16 = 1,
  kQ8_0 = 8,
  kQ4_K = 12,
  kQ5_K = 13,
  kQ6_K = 14,
  kIQ4_XS = 23,
  kBF16 = 30,
};

// Common contract: contiguous, device-resident, non-overlapping input/output buffers. Each
// logical weight row has two int32s {nonnegative byte offset into packed, GGMLType}. The row's
// complete GGML blocks are contiguous and unmodified; each K-format row and each IQ4_XS row
// requires K % 256 == 0, and Q8_0 requires K % 32 == 0. Scalar formats accept any K.
// Columns is nullptr for identity or one device int32[K] permutation mapping storage -> logical
// activation columns, shared by all rows. The caller validates that the permutation and packed
// byte ranges are in bounds. Outputs are FP16; projections decode and accumulate in FP32.
// The functions enqueue on stream without allocation/synchronization and report launch errors.
// Bad device IDs or unsupported row types produce NaNs rather than reading a different row.

// x[M,K] times transposed weights[N,K], out[M,N]; M=1 is the decode matvec path.
cudaError_t linear(const __half* x, const uint8_t* packed, const int32_t* rows,
                   const int32_t* columns, int m, int n, int k, __half* out,
                   cudaStream_t stream);

// One Qwen4 mHC projection at K=8192, N=256 or 260. Preserve the one-warp
// native FP32 dot and FP16 rounding before fusing the 256 SiLU outputs. Leave
// the four optional injection logits raw to preserve the write-back epilogue.
cudaError_t mhc_down_silu(const __half* x, const uint8_t* packed, const int32_t* rows,
                          const int32_t* columns, int n, __half* act, __half* raw_inject,
                          cudaStream_t stream);

// K=256, N=8192 up projection followed by the original four-stream mix.
// `normed` has 8192 FP16 elements; writes 2048 FP16 elements to `out`.
cudaError_t mhc_up_mix(const __half* act, const __half* normed, const uint8_t* packed,
                       const int32_t* rows, const int32_t* columns, __half* out,
                       cudaStream_t stream);

// Gather ids[M] from N rows and scatter the decoded storage columns to out[M,K].
cudaError_t embedding(const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                      const int32_t* columns, int m, int n, int k, __half* out,
                      cudaStream_t stream);

// Global token IDs are already resident on both workers in scalar decode.
// Return the unmodified local row or positive zero for a peer-owned token.
cudaError_t embedding_shard(const int32_t* ids, const uint8_t* packed, const int32_t* rows,
                            int batch, int rank, __half* out, cudaStream_t stream);

// Expert-major rows[E*N,2]. One expert id per route. When x_rows=1, broadcast x[1,K];
// when x_rows=routes, route i consumes x[i,K]. Output has shape [routes,N].
cudaError_t moe_gemv(const __half* x, const int32_t* expert_ids, const uint8_t* packed,
                     const int32_t* rows, const int32_t* columns, int routes, int x_rows,
                     int e, int n, int k, __half* out, cudaStream_t stream);

// Expert-major rows[E*N,2]. x[M,K] and out[M,N] are both in expert-sorted order.
// The nondecreasing indptr[E+1] has indptr[0]=0 and indptr[E]=M and describes half-open ranges.
cudaError_t moe_group(const __half* x, const int32_t* indptr, const uint8_t* packed,
                      const int32_t* rows, const int32_t* columns, int m, int e, int n,
                      int k, __half* out, cudaStream_t stream);

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GGUF_KERNELS_H_
