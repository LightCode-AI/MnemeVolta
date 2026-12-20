// SPDX-License-Identifier: Apache-2.0
// Link the exact measured objects, not a separate copy of the production kernels.
#include "gguf_kernels.h"
#include "push_q8.h"
#include <decode8.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <climits>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
#include <array>

namespace mlc::llm::gguf_native {
cudaError_t dense8_raw(const __half*,const uint8_t*,const int32_t*,int,__half*,cudaStream_t);
}
using namespace mlc::llm::gguf_native;
namespace kv=mlc::llm::volta_kv;
#define OK(s) do { auto rc=(s); if(rc!=cudaSuccess) { \
  std::fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(rc));std::exit(2); } }while(0)
#define CHECK(s) do { if(!(s)) {std::fprintf(stderr,"check failed line %d\n",__LINE__);std::exit(3);} }while(0)
template<class T> struct Buf {
  T* p;
  size_t n;
  explicit Buf(size_t sz):n(sz) {OK(cudaMalloc(&p,n*sizeof(T)));}
  ~Buf(){cudaFree(p);}
  void fill(int v){OK(cudaMemset(p,v,sizeof(T)*n));}
  std::vector<T> get()const {
    std::vector<T> v(n);
    OK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
    return v;
  }
};

__device__ unsigned data8(unsigned x) {
  unsigned a=x*1664525u+1013904223u;
  return a^(a>>19)^(a<<9);
}
__global__ void Init(__half* x,int count,unsigned seed) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<count) x[i]=__float2half_rn(float(int(data8(seed+i)%1777)-887)*0.00052f);
}
__global__ void Q8(uint8_t* w,uint8_t* planes,int2* desc,int n) {
  const int g=blockIdx.x*blockDim.x+threadIdx.x;
  if(g>=n*64) return;
  const auto d=__float2half_rn((3+int(data8(g)%79))*.000036f);
  *reinterpret_cast<__half*>(w+g*34)=d;
  reinterpret_cast<__half*>(planes+n*2048)[g]=d;
  for(int i=0;i<32;++i) w[34*g+2+i]=planes[32*g+i]=data8(g*32+i+25)>>6;
  if(g<n)desc[g]={g*2176,kQ8_0};
}
__global__ void Mixed(int2* rows,int n,bool bad) {
  const int i=threadIdx.x;
  if(i==0)rows[n-1]={1,kQ8_0};
  if(i==1)rows[3]={11,kF32};
  if(i==2)rows[16]={400,kF16};
  if(i==3)rows[17]={300,kBF16};
  if(i==4)rows[24]={1776,kQ4_K};
  if(i==5)rows[25]={21,kQ5_K};
  if(i==6)rows[100]={2600,kQ6_K};
  if(i==7)rows[1024]={3003,kIQ4_XS};
  if(i==8)rows[99]={-1,kQ8_0};
  if(i==9)rows[n-8]={0,127};
  if(i==10)rows[n-23]={0,kQ8_0};
  if(bad && i==11)rows[10]={2176*n-1,kQ8_0};
  if(bad && i==12)rows[11]={INT_MAX,kF16};
  if(bad && i==13)rows[12]={2176*n-4096,kF32};
}
static long long checked=0;
void dense(int n) {
  Buf<__half> x(8*2048),ref(8*n+16),test(8*n+16);
  Buf<int> rows(2*n);
  Buf<uint8_t> raw(2176*n),planes(2176*n);
  Init<<<64,256>>>(x.p,8*2048,n);
  Q8<<<(64*n+255)/256,256>>>(raw.p,planes.p,reinterpret_cast<int2*>(rows.p),n);
  ref.fill(37);
  for(int pass=0;pass<3;++pass){
    if(pass) Mixed<<<1,16>>>(reinterpret_cast<int2*>(rows.p),n,pass==2);
    if(pass<2) OK(linear(x.p,raw.p,rows.p,nullptr,8,n,2048,ref.p,nullptr));
    auto host=ref.get();
    auto verify=[&](){
      auto out=test.get();
      for(size_t i=0;i<host.size();++i){
        if(pass==2 && i<8u*n && i%n>=10 && i%n<13) {
          CHECK(std::isnan(__half2float(out[i])));
        } else if(std::memcmp(&host[i],&out[i],sizeof(__half))) {
          std::fprintf(stderr,"dense failure n=%d pass=%d idx=%zu a=%f b=%f\n",n,pass,i,
                        __half2float(host[i]),__half2float(out[i])); std::exit(4);
        }
      }
      checked+=8*n;
    };
    test.fill(37);
    OK(dense8_raw(x.p,raw.p,rows.p,n,test.p,nullptr));
    verify();
    if(!pass && (n==2048||n==6176||n==124160)){
      test.fill(37);
      OK(push_q8(x.p,planes.p,n,8,test.p,nullptr));
      verify();
    }
  }
  CHECK(dense8_raw(x.p+1,raw.p,rows.p,n,test.p,nullptr)==cudaErrorInvalidValue);
  CHECK(dense8_raw(x.p,raw.p+1,rows.p,n,test.p,nullptr)==cudaErrorInvalidValue);
  CHECK(dense8_raw(x.p,raw.p,rows.p+1,n,test.p,nullptr)==cudaErrorInvalidValue);
  CHECK(dense8_raw(x.p,raw.p,rows.p,n-1,test.p,nullptr)==cudaErrorInvalidValue);
}
static long long selected=0;
void sparse() {
  constexpr int maxn=40961, stride=2051, blocks=8*maxn*128;
  Buf<__half> q(8*512),pool(blocks);
  Buf<int> baseline(8*stride+16),got(8*stride+16);
  Buf<uint8_t> tmp(std::max(size_t(8<<20),kv::select_scratch_bytes(1,maxn)));
  using Group=std::array<int,8>;
  std::vector<Group> sets{
      {513,514,654,1023,1024,1025,1535,1536},
      {1801,2047,2048,2049,2190,2299,2303,2304},
      {513,515,1024,2049,2304,2305,3072,4096},
      {2049,4097,8191,8192,8193,9000,10000,16383},
      {512,513,2049,16383,16384,16385,32768,40960},
      {32768,32769,33000,33001,33002,40958,40959,40960},
      {400,513,2000,4096,8192,16384,32768,40961}};
  for(int seed=0;seed<3;++seed) {
    if(!seed) {pool.fill(0);q.fill(0);}
    else {
      Init<<<16,256>>>(q.p,8*512,seed);
      Init<<<(blocks+255)/256,256>>>(pool.p,blocks,seed*77311);
    }
    for(auto& v:sets)for(int tail=0;tail<4;++tail) {
      kv::Batch8 batch{};
      baseline.fill(0xa7);got.fill(0xa7);
      for(int b=0;b<8;++b){
        auto& r=batch.row[b];
        r.length=4*v[b]-1+(tail+b)%4;
        r.index=pool.p+b*maxn*128;
        if(v[b]>512) OK(kv::select_positions(q.p+512*b,r.index,r.length,1,v[b],512,stride,
                                 tmp.p,tmp.n,baseline.p+stride*b,nullptr));
      }
      OK(kv::select8(batch,q.p,got.p,stride,tmp.p,tmp.n,nullptr));
      auto a=baseline.get(),b=got.get();
      for(size_t i=0;i<a.size();++i) if(a[i]!=b[i]) {
        std::fprintf(stderr,"sparse mismatch seed=%d max=%d row=%zu idx=%zu a=%d b=%d\n",
                   seed,v[7],i/stride,i%stride,a[i],b[i]);std::exit(5);
      }
      for(int n:v) if(n>512) selected+=stride;
    }
  }
}
int main(){
  setenv("MV_BOOST_ATTN","1",1);
  setenv("MLC_QSA_DECODE48","3",1);
  setenv("MLC_QSA_DECODE_LONG","1",1);
  setenv("MLC_QSA_SPLIT_TOP","1",1);
  setenv("MLC_QSA_TOP_V2","256",1);
  setenv("MLC_DECODE8_DENSE","1",1);
  setenv("MLC_DECODE8_SELECT","1",1);
  for(int n:{2048,4608,6176,8192,124160}) dense(n);
  sparse();
  OK(cudaDeviceSynchronize());
  std::printf("PASS dense=%lld positions=%lld\n",checked,selected);
  return 0;
}
