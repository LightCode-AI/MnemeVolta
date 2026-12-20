// SPDX-License-Identifier: Apache-2.0
// Build with decode8_edge.cu available, linked against the measured object files.
#define main previous_tests
#include "decode8_edge.cu"
#undef main
#include <mhc_mix50.h>
#include <compact8.h>
namespace mlc::llm::gguf_native {
cudaError_t unpack_blocks8(const uint8_t*,uint8_t*,int,cudaStream_t);
cudaError_t dense8_bf(const __half*,const uint8_t*,const int32_t*,int,__half*,cudaStream_t);
cudaError_t mhc_down56(const __half*,const uint8_t*,const int*,int,__half*,__half*,cudaStream_t,int);
cudaError_t gate56(const __half*,const __half*,const uint8_t*,const int*,__half*,__half*,cudaStream_t,int);
}
static long long extra=0;

void repack_roundtrip(int n) {
  Buf<uint8_t> codes(2176*n),restored(2176*n+16);
  std::vector<uint8_t> raw(codes.n),converted(codes.n);
  for(size_t j=0;j<raw.size();++j)raw[j]=uint8_t(j*29+(j>>9)*19);
  TransposeBlocks8(raw.data(),converted.data(),n*64,false);
  OK(cudaMemcpy(codes.p,converted.data(),codes.n,cudaMemcpyHostToDevice));
  restored.fill(31);
  OK(unpack_blocks8(codes.p,restored.p,n,nullptr));
  auto recv=restored.get();
  CHECK(std::equal(raw.begin(),raw.end(),recv.begin()));
  for(size_t i=raw.size();i<recv.size();++i)CHECK(recv[i]==31);
  CHECK(unpack_blocks8(codes.p,restored.p,n+1,nullptr)==cudaErrorInvalidValue);
  CHECK(unpack_blocks8(codes.p,codes.p,n,nullptr)==cudaErrorInvalidValue);
}

__global__ void BfWeights(uint8_t* w,int2* rows,int n) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n)rows[i]={4096*i,30};
  if(i<n*2048)reinterpret_cast<unsigned short*>(w)[i]=__float_as_uint(
                     (int(data8(i+20)%8192)-4096)/4096.f)>>16;
}
__global__ void MixedBf(int2* rows,int n,int pass) {
  if(!threadIdx.x) {
    rows[2]={1,kBF16};rows[3]={2,kBF16};rows[4]={1,kF16};
    rows[5]={1,kF32};rows[6]={44,kQ8_0};rows[n-1]={3,kQ5_K};
    rows[100]={-1,kQ8_0};rows[110]={4,127};
    if(pass==2){rows[39]={n*4096-4000,30};rows[40]={INT_MAX,0};}
  }
}
void bf(int n) {
  Buf<__half> x(16384),test(n*8+16),reference(n*8+16);
  Buf<uint8_t> w(4096*n);
  Buf<int> rows(2*n);
  Init<<<64,256>>>(x.p,16384,n+12);
  BfWeights<<<n*8,256>>>(w.p,reinterpret_cast<int2*>(rows.p),n);
  reference.fill(35);
  for(int pass=0;pass<3;++pass){
    if(pass) MixedBf<<<1,1>>>(reinterpret_cast<int2*>(rows.p),n,pass);
    if(pass!=2) OK(linear(x.p,w.p,rows.p,nullptr,8,n,2048,reference.p,nullptr));
    test.fill(35);
    OK(dense8_bf(x.p,w.p,rows.p,n,test.p,nullptr));
    auto want=reference.get(), actual=test.get();
    for(int i=0;i<n*8+16;++i) {
      if(pass==2 && (i%n==39||i%n==40))CHECK(std::isnan(__half2float(actual[i])));
      else CHECK(!std::memcmp(&actual[i],&want[i],2));
    }
    extra+=8*n;
  }
  CHECK(dense8_bf(x.p,w.p+2,rows.p,n,test.p,nullptr)==cudaErrorInvalidValue);
  CHECK(dense8_bf(x.p,w.p,rows.p,n-1,test.p,nullptr)==cudaErrorInvalidValue);
}

__global__ void Packed(uint8_t* w,int2* rows,int n,int k,int seed) {
  const int g=blockIdx.x*blockDim.x+threadIdx.x;
  if(g<n)rows[g]={g*(k/32)*34,8};
  if(g<n*k/32) {
    *reinterpret_cast<__half*>(w+34*g)=__float2half_rn(float(1+data8(g+seed)%101)*.00004f);
    for(int c=0;c<32;++c)w[34*g+2+c]=data8(32*g+c+seed)>>10;
  }
}
__global__ void Exceptions(int2* rows,int task,int n) {
  if(threadIdx.x==0){
    rows[1]={1,kQ8_0}; rows[2]={-1,8};rows[7]={16,77};
    rows[n-1]={0,8};
    if(task!=2) {
      rows[36]={0,kQ4_K};rows[37]={0,kQ5_K};rows[38]={0,kQ6_K};rows[39]={0,kIQ4_XS};
    }
  }
}
void test_features(int task,int n,int k) {
  const int len=task==0?8*n:task==1?8*2048:8*512;
  Buf<__half> x(8*k),z(524288),ref(len+16),test(len+16);
  Buf<uint8_t> w(n*k/32*34);
  Buf<int> rows(2*n);
  for(int pass=0;pass<4;++pass) {
    Init<<<(8*k+255)/256,256>>>(x.p,8*k,pass*127);
    Init<<<2048,256>>>(z.p,524288,pass*89);
    Packed<<<(n*k/32+255)/256,256>>>(w.p,reinterpret_cast<int2*>(rows.p),n,k,pass);
    if(pass&1) Exceptions<<<1,1>>>(reinterpret_cast<int2*>(rows.p),task,n);
    setenv("MV_GATE_FMA",pass<2?"1":"0",1);
    auto run=[&](int b,Buf<__half>& result){
      result.fill(0xb2);
      for(int i=0;i<8;i+=b){
        if(task==0) OK(mhc_down56(x.p+i*k,w.p,rows.p,n,result.p+i*256,
                                  n==260?result.p+2048+i*4:nullptr,nullptr,b));
        else if(task==1) OK(mhc_mix50(b,3,x.p+i*k,z.p+i*8192,w.p,w.n,rows.p,nullptr,
                                      result.p+i*2048,nullptr));
        else OK(gate56(x.p+i*k,z.p,w.p,rows.p,result.p+i*256,result.p+2048+i*256,nullptr,b));
      }
    };
    run(4,ref);run(8,test);
    auto a=ref.get(),b=test.get();
    for(size_t i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],2)) {
      fprintf(stderr,"mismatch task=%d n=%d pass=%d idx=%zu %f %f\n",task,n,pass,i,
              __half2float(a[i]),__half2float(b[i]));exit(5);
    }
    extra+=len;
  }
}
int main(){
  previous_tests();
  repack_roundtrip(2048);repack_roundtrip(6176);
  for(int n:{640,2048,8192}) bf(n);
  test_features(0,260,8192);test_features(0,256,8192);
  test_features(1,8192,256);test_features(2,512,2048);
  OK(cudaDeviceSynchronize());
  printf("PASS core=%lld\n",extra);
  return 0;
}
