#include "push_attention.inc"

cudaError_t bounded_attention(const vsc_pool& pool, const __half* q, const int32_t* positions,
                              int start, int rows, const __half* sk, const __half* sv,
                              const __half* tk, const __half* tv, int tail, __half* k, __half* v,
                              int32_t* rank, void* scratch, size_t bytes, __half* out,
                              cudaStream_t stream) {
  if (!q || !sk || !sv || !tk || !tv || !scratch || !out || !positions || !k || !v ||
      !rank || bytes<bounded_bytes() || rows<=32 || rows>(push_mode()==2 ? kPushRows : kBoundRows) || tail<=0 ||
      (reinterpret_cast<uintptr_t>(scratch)&7) || ((reinterpret_cast<uintptr_t>(sv) |
      reinterpret_cast<uintptr_t>(tv) | reinterpret_cast<uintptr_t>(v))&3))
    return cudaErrorInvalidValue;
  if (push_mode()) {
    return push_attention(pool,q,positions,start,rows,sk,sv,tk,tv,tail,k,v,rank,scratch,bytes,out,stream);
  }
  constexpr int splits=(kBoundStride+kTokensPerSplit-1)/kTokensPerSplit;
  auto* ws=static_cast<float*>(scratch);
  auto* map2=reinterpret_cast<int32_t*>(ws+attention_workspace(kBoundRows,kBoundStride));
  auto* list=map2+kBoundRanks;
  auto* list2=list+2*kBoundGroups+1;
  auto status=bounded_stage(pool,positions,start,rows,rank,list,k,v,nullptr,stream);
  if (status!=cudaSuccess) return status;
  attention_bulk_fast<8,4,4,true,true,1><<<dim3(splits,rows),128,0,stream>>>(
      q,positions,start,sk,sv,tk,tv,tail,k,v,kBoundStride,ws,rank,list);
  status=cudaGetLastError();
  if (status!=cudaSuccess) return status;
  // All consumers of the first K/V now precede any overwrite. Retain the
  // original partials for all rows when rank count <= capacity.
  status=bounded_stage(pool,positions+32*kBoundStride,start+32,rows-32,map2,list2,k,v,list,stream);
  if (status!=cudaSuccess) return status;
  attention_bulk_fast<8,4,4,true,true,2><<<dim3(splits,rows-32),128,0,stream>>>(
      q+32*kQueryHeads*kHeadDim,positions+32*kBoundStride,start+32,sk,sv,tk,tv,tail,k,v,
      kBoundStride,ws+32*kQueryHeads*splits*kStride,map2,list);
  status=cudaGetLastError();
  if (status!=cudaSuccess) return status;
  merge_attention<<<rows*kQueryHeads,kHeadDim,0,stream>>>(ws,splits,out);
  return cudaGetLastError();
}
