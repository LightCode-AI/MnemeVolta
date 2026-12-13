// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GGUF_BLAS_GROUP_H_
#define MLC_LLM_GGUF_NATIVE_GGUF_BLAS_GROUP_H_

#include "gguf_blas_prefill.h"

extern "C" {

// Scratch for one expert projection (weights + packed tail tiles + pointer tables).
// m counts routes, not input tokens. tile_m is 16, 32 or 64. e <= 256, and n and k
// must be multiples of 8. Returns zero for m=0, unsupported shapes or overflow. The
// caller sets its cap.
std::size_t gguf_blas_group_scratch_bytes(int m, int e, int n, int k, int tile_m);

// Same sorted x[M,K], out[M,N], indptr[E+1], expert-major rows[E*N,2], and columns as
// moe_group_prefill. indptr is on device, nondecreasing, and starts at 0 and ends at M.
// x/out and the caller-owned device scratch must be >=16-byte aligned, non-overlapping.
// The handle must be configured with gguf_blas_prefill_configure. One handle/scratch
// per active stream; lifetime and synchronization follow gguf_blas_prefill_linear.
// No D2H transfer or host synchronization; weights round to FP16 before GEMM, and
// GEMMs use FP32 compute, FP16 output. Scratch is reusable after the queued scatter.
cublasStatus_t gguf_blas_group(cublasHandle_t handle, const __half* x, const int32_t* indptr,
                               const uint8_t* packed, const int32_t* rows, const int32_t* columns,
                               int m, int e, int n, int k, int tile_m, __half* out, void* scratch,
                               std::size_t scratch_bytes);

}  // extern "C"

#endif  // MLC_LLM_GGUF_NATIVE_GGUF_BLAS_GROUP_H_
