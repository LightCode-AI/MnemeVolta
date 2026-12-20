// SPDX-License-Identifier: Apache-2.0
// Included in mlc::llm::volta_kv, before bounded_attention.
static cudaError_t push_attention(const vsc_pool& pool, const __half* q, const int32_t* positions,
                                  int start, int rows, const __half* sk, const __half* sv,
                                  const __half* tk, const __half* tv, int tail, __half* k, __half* v,
                                  int32_t* rank, void* scratch, size_t bytes, __half* out,
                                  cudaStream_t stream) {
  if (rows > kPushRows || start < kSink + kSealCold + kBlock || start > 524288 - rows ||
      bytes < push_bytes(rows)) return cudaErrorInvalidValue;
  constexpr int splits = (kBoundStride + kTokensPerSplit - 1) / kTokensPerSplit;
  auto* ws = static_cast<float*>(scratch);
  auto* list = reinterpret_cast<int32_t*>(ws + attention_workspace(std::max(kBoundRows, rows),
                                                                 kBoundStride)) + kBoundRanks;
  auto status = push_stage(pool, positions, start, rows, rank, list, k, v, false, stream);
  if (status != cudaSuccess) return status;
  if (push_fits(start, rows)) {
    // Shape proves that every possible winner fits in the physical buffer.
    // No predicate, overflow launch or device-to-host synchronization.
    attention_bulk_fast<8,4,4,true,true><<<dim3(splits,rows),128,0,stream>>>(
        q,positions,start,sk,sv,tk,tv,tail,k,v,kBoundStride,ws,rank);
  } else {
    attention_bulk_fast<8,4,4,true,true,1><<<dim3(splits,rows),128,0,stream>>>(
        q,positions,start,sk,sv,tk,tv,tail,k,v,kBoundStride,ws,rank,list);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    status = push_stage(pool, positions, start, rows, rank, list, k, v, true, stream);
    if (status != cudaSuccess) return status;
    attention_bulk_fast<8,4,4,true,true,2><<<dim3(splits,rows-32),128,0,stream>>>(
        q+32*kQueryHeads*kHeadDim,positions+32*kBoundStride,start+32,sk,sv,tk,tv,tail,k,v,
        kBoundStride,ws+32*kQueryHeads*splits*kStride,rank,list);
  }
  status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  merge_attention<<<rows*kQueryHeads,kHeadDim,0,stream>>>(ws,splits,out);
  return cudaGetLastError();
}
