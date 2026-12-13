// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_BLAS_PREFILL_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_BLAS_PREFILL_H_

#include "gguf_kernels.h"

#include <cublas_v2.h>

#include <cstddef>

extern "C" {

// Device workspace for one contiguous FP16 [n, k] matrix; zero for invalid dimensions/overflow.
std::size_t gguf_blas_prefill_scratch_bytes(int n, int k);

// Decode one matrix into caller-owned, CUDA-allocated scratch. `rows` describes source_n rows
// of `packed` as in gguf_kernels.h. Optional device row_ids[n] selects rows in scratch order;
// nullptr selects the first n rows (advance `rows` for a contiguous subset). Invalid IDs,
// negative offsets, unknown types and invalid GGML block widths yield NaN rows. The caller
// checks positive packed byte ranges and `columns` (a storage -> logical permutation or
// nullptr for identity). Weights are rounded as in linear_prefill and stored in logical order.
// Buffers must not overlap. No allocation or synchronization; packed weights are not modified.
cudaError_t gguf_blas_prefill_dequantize(const uint8_t* packed, const int32_t* rows,
                                        const int32_t* columns, const int32_t* row_ids,
                                        int source_n, int n, int k, __half* scratch,
                                        std::size_t scratch_bytes, cudaStream_t stream);

// Configure a dedicated cuBLAS handle, created on the device of stream and scratch, once per
// stream. Sets the stream, host scalar pointers and math mode (disallows FP16 split-K reduction).
// Configure before setting a custom cuBLAS workspace: cublasSetStream resets that workspace.
cublasStatus_t gguf_blas_prefill_configure(cublasHandle_t handle, cudaStream_t stream);

// x[M,K] * W[N,K]^T -> out[M,N]. FP16 operands and output, FP32 compute. Enqueues dequantize
// and GEMM on the handle's stream configured by gguf_blas_prefill_configure. Caller must select
// the handle's device and not rebind/share the handle concurrently. Same-stream sequential
// scratch reuse is safe. Keep scratch and input/output storage alive until the last queued use
// completes; synchronize before destroying the handle/scratch or reusing scratch on another
// stream. This wrapper owns no resources. cuBLAS may use its own separate workspace.
cublasStatus_t gguf_blas_prefill_linear(cublasHandle_t handle, const __half* x,
                                       const uint8_t* packed, const int32_t* rows,
                                       const int32_t* columns, int m, int n, int k, __half* out,
                                       void* scratch, std::size_t scratch_bytes);

}  // extern "C"

#endif  // MLC_LLM_GGUF_NATIVE_GGUF_BLAS_PREFILL_H_
