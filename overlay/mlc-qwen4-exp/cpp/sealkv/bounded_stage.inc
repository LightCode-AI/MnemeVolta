namespace mlc::llm::volta_kv {
// Only the exceptional path resets the second map. A block-wide uniform
// predicate is safe here: overflow is immutable until the final merge.
__global__ void ResetOverflow(int32_t* map, int n, int32_t* last, const int32_t* overflow) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (!i) *last = -1;
  if (*overflow >= kBoundGroups && i < n) map[i] = -1;
}

cudaError_t bounded_stage(const vsc_pool& pool, const int32_t* positions, int start,
                          int rows, int32_t* rank, int32_t* list, __half* k, __half* v,
                          const int32_t* overflow, cudaStream_t stream) {
  if (!positions || !rank || !list || !k || !v || !IsPoolValid(&pool) ||
      !IsSideValid(pool.k) || !IsSideValid(pool.v) || pool.k.bits != 4 || pool.v.bits != 4 ||
      rows < 1 || rows > (overflow ? 32 : kBoundRows) || start < kSink+kSealCold+kBlock ||
      start > 524288-rows) return cudaErrorInvalidValue;
  const int boundary = (start+rows-1-kSealCold)/kBlock*kBlock;
  const int n = (boundary-kSink)/kIndexGroup;
  if (!overflow) {
    auto status = cudaMemsetAsync(rank,0xff,n*sizeof(*rank),stream);
    if (status != cudaSuccess) return status;
    status = cudaMemsetAsync(list,0xff,sizeof(*list),stream);
    if (status != cudaSuccess) return status;
  } else {
    ResetOverflow<<<(n+255)/256,256,0,stream>>>(rank,n,list,overflow);
    auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
  }
  for (int i=0;i<rows;i+=32) {
    MarkTile4<<<dim3(4,min(32,rows-i)),128,0,stream>>>(positions+i*kBoundStride,start+i,
        kBoundStride,kSink,kSealCold,rank,list+1,list,overflow);
    auto status=cudaGetLastError();
    if (status!=cudaSuccess) return status;
  }
  // Truncating the decoder never truncates a query: the first half fits by
  // construction, and on overflow the second half is re-marked from scratch.
  if (UseFastStage4(pool,boundary,k,v)) {
    DecodeTileFast4<<<dim3(320,2),128,0,stream>>>(pool,kSink,list+1,list,k,v,kBoundGroups);
  } else {
    DecodeTile4<<<dim3(320,2),128,0,stream>>>(pool,kSink,list+1,list,k,v,kBoundGroups);
  }
  return cudaGetLastError();
}
}  // namespace mlc::llm::volta_kv

#include "push_stage.inc"
