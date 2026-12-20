// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "volta_attention.h"
#include "volta_seal_codec.h"

namespace mlc::llm::volta_kv {
// Rows are in the caller's actual launch order. The lengths and ring bases
// belong to logical requests. No graph can capture this changing argument.
struct Row8 {
  vsc_pool seal;
  const __half *ks, *vs;
  __half *kt, *vt, *raw, *index;
  const float* rope;
  int length, origin, boundary, to_seal;
};
struct Batch8 {
  Row8 row[8];
};
static_assert(sizeof(Batch8) < 3000, "SM70 launch parameter budget");

cudaError_t seal8(const Batch8& rows, int tail, cudaStream_t stream);
cudaError_t gather8(const Batch8& rows, const int32_t* pos, int stride, int tail,
                    __half* keys, __half* values, cudaStream_t stream);
cudaError_t prepare8(const Batch8& rows, const __half* q, const __half* k,
                     const __half* v, const __half* iq, const __half* ik, const __half* weight,
                     __half* qr, __half* ir, int* positions, int stride, int tail, int ring, float eps, cudaStream_t stream);
cudaError_t select8(const Batch8& rows,const __half* q,int* positions,int stride,
                    void* scratch,size_t bytes,cudaStream_t stream);
cudaError_t scan8(const __half* qr, const int32_t* pos, const __half* keys,
                  const __half* values, int stride, float* partial, __half* out, cudaStream_t stream);
}  // namespace mlc::llm::volta_kv
