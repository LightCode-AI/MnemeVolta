// SPDX-License-Identifier: Apache-2.0
// For 1x2051 gathers. Entries are still indexed by ordinal. Never change
// the position order and never access encoded data for an unsealed entry.
template<int Warps, bool Shared, bool Together>
__global__ void Gather50(vsc_pool pool,const int32_t* positions,int entries,int sink,int boundary,
                         const __half* ks,const __half* vs,const __half* kt,const __half* vt,
                         int tail,__half* keys,__half* values) {
  static_assert(kDim==256 && kTokens==16 && kLanes==32 && VSC_CODEBOOK_SIZE==1024);
  const unsigned w=threadIdx.x/32, lane=threadIdx.x%32;
  const int entry=blockIdx.x*(Together ? Warps/2 : Warps)+(Together ? (w/2) : w);
  const int pos=entry<entries ? positions[entry] : -1;
  const bool val=Together ? (w&1)!=0 : blockIdx.y!=0;
  __shared__ float lut[Shared ? VSC_CODEBOOK_SIZE : 1];
  if constexpr (Shared) {
    #pragma unroll
    for(int g=0;g<1024;g+=Warps*32)lut[g+threadIdx.x]=__half2float(pool.codebook[g+threadIdx.x]);
    __syncthreads();
  }
  if(pos<0)return;
  auto* dst=reinterpret_cast<uint2*>((val ? values : keys)+entry*kDim);
  if(pos<sink || pos>=boundary){
    const auto* src=(pos<sink ? (val?vs:ks) : (val?vt:kt)) + size_t(pos<sink ? pos : pos%tail)*kDim;
    dst[lane]=reinterpret_cast<const uint2*>(src)[lane];
    dst[32+lane]=reinterpret_cast<const uint2*>(src)[32+lane];
    return;
  }
  const auto buf=val ? pool.v : pool.k;
  const int block=pos/16;
  const auto* mean=buf.mean+size_t(block)*VSC_MEAN_HALF_WORDS;
  float x[2][4];char4 signs[2];
  #pragma unroll
  for(int h=0;h<2;++h){
    const size_t row=size_t(block)*32+h*16+(pos&15);
    const unsigned word=reinterpret_cast<const uint16_t*>(buf.codes)[row*32+lane];
    const unsigned nib=reinterpret_cast<const uint16_t*>(mean)[h*32+lane];
    const float scale=__half2float(buf.scale[row]);
    const float step=__half2float(mean[kMeanScaleIndex+h]);
    signs[h]=reinterpret_cast<const char4*>(pool.rht_sign)[h*32+lane];
    const unsigned bits=word|(__shfl_sync(kWarpMask,word,(lane+1)&31)<<16);
    #pragma unroll
    for(int j=0;j<4;++j){
      const unsigned i=(bits>>(j*4))&1023u;
      const float v=Shared ? lut[i] : __half2float(pool.codebook[i]);
      x[h][j]=fmaf(scale,v,step*(int((nib>>(j*4))&15u)-8));
    }
  }
  StageHadamard4(x,lane);
  #pragma unroll
  for(int h=0;h<2;++h){
    const auto s=signs[h];
    const unsigned lo=StagePairBits4(x[h][0]*kInvSqrtHalf*s.x,x[h][1]*kInvSqrtHalf*s.y);
    const unsigned hi=StagePairBits4(x[h][2]*kInvSqrtHalf*s.z,x[h][3]*kInvSqrtHalf*s.w);
    dst[h*32+lane]=make_uint2(lo,hi);
  }
}

inline bool CanGather50(const vsc_pool& p,int boundary,const __half* ks,const __half* vs,
                        const __half* kt,const __half* vt,const __half* k,const __half* v){
  return boundary>=0 && int64_t(boundary)<=int64_t(p.n_blocks)*16 &&
         !((uintptr_t(ks)|uintptr_t(vs)|uintptr_t(kt)|uintptr_t(vt)|uintptr_t(k)|uintptr_t(v))&7) &&
         !(uintptr_t(p.rht_sign)&3) && !((uintptr_t(p.k.codes)|uintptr_t(p.v.codes))&1);
}

inline cudaError_t DoGather50(int mode,const vsc_pool& p,cudaStream_t st,const int32_t* pos,
                              int n,int sink,int bound,const __half* ks,const __half* vs,
                              const __half* kt,const __half* vt,int tail,__half* k,__half* v){
  #define LAUNCH50(W,S,B) Gather50<W,S,B><<<dim3((n*(B?2:1)+W-1)/W,B?1:2),W*32,0,st>>>(p,pos,n,sink,bound,ks,vs,kt,vt,tail,k,v)
  switch(mode){
    case 1: LAUNCH50(4,true,false);break;
    case 2: LAUNCH50(4,false,false);break;
    case 3: LAUNCH50(8,true,false);break;
    case 4: LAUNCH50(8,false,false);break;
    case 5: LAUNCH50(8,true,true);break;
    case 6: LAUNCH50(8,false,true);break;
    case 7: LAUNCH50(4,true,true);break;
    case 8: LAUNCH50(4,false,true);break;
    default:return cudaErrorInvalidValue;
  }
  #undef LAUNCH50
  return cudaGetLastError();
}
