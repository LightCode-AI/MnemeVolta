// SPDX-License-Identifier: Apache-2.0
// From tests/cpp: G=../../cpp/gguf_native
// nvcc -O3 -std=c++17 -arch=sm_70 -I$G bench_q8.cu $G/push_q8.cu $G/q8fast.cu $G/pair.cu -o bench_q8
// ./bench_q8 [N=0] [batch=0]  (0 = sweep; 4608 available explicitly)
#include "push_q8.h"
#include "q8fast.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace mlc::llm::gguf_native {
cudaError_t pair_q8(const __half*, const uint8_t*, int, __half*, cudaStream_t);
}
using namespace mlc::llm::gguf_native;
#define OK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
  fprintf(stderr,"line %d: %s: %s\n",__LINE__,#call,cudaGetErrorString(e_)); exit(1); } } while (0)

namespace {
constexpr int K = 2048, samples = 7;
__device__ unsigned hash32(unsigned v) {
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v = (v ^ (v >> 15)) * 0x846ca68bu;
  return v ^ (v >> 16);
}
__global__ void fixture(unsigned* q, uint16_t* d, uint16_t* x, int n, int b, int seed) {
  int t = blockIdx.x*blockDim.x+threadIdx.x;
  unsigned h = hash32(t + 0x13699a37u * seed);
  q[t] = h;
  if (t < n*64) d[t] = (h & 0x8000u) | ((h >> 16) % 0x2800u);
  if (t < b*K) x[t] = (h & 0x8000u) | ((h >> 16) % 0x4000u);
}

void bench(int n, int b, cudaStream_t st) {
  const int copies = n == 124160 ? 2 : n == 2048 ? 32 : 16;
  const int reps = n == 124160 ? 3 : 6;
  const size_t bytes = size_t(n)*2176;
  uint8_t* p;
  __half *x, *y;
  std::vector<uint16_t> ref(n*b*copies), got(ref.size());
  OK(cudaMalloc(&p, copies*bytes));
  OK(cudaMalloc(&x, copies*b*K*2));
  OK(cudaMalloc(&y, ref.size()*2));
  for (int i=0; i<copies; ++i) {
    uint8_t* w = p+i*bytes;
    fixture<<<n*2,256,0,st>>>(reinterpret_cast<unsigned*>(w),
        reinterpret_cast<uint16_t*>(w+n*K), reinterpret_cast<uint16_t*>(x+i*b*K), n,b,i+1);
    OK(cudaGetLastError());
  }
  // Index 0: b calls to q8fast, index 1: pair_q8 (only B2), then all push modes.
  constexpr int count = kPushQ8Modes+3;
  cudaGraphExec_t exec[count] = {};
  float us[count][samples] = {};
  for (int j=0; j<count; ++j) {
    if (j==1 && b==1) continue;
    cudaGraph_t graph;
    OK(cudaStreamBeginCapture(st,cudaStreamCaptureModeThreadLocal));
    for (int i=0; i<copies; ++i) {
      auto xi=x+i*b*K, yi=y+i*b*n;
      auto pi=p+i*bytes;
      if (!j) {
        for (int a=0; a<b; ++a) OK(q8fast(xi+a*K,pi,n,K,yi+a*n,st,0));
      } else if (j==1) OK(pair_q8(xi,pi,n,yi,st));
      else OK(push_q8(xi,pi,n,b,yi,st,j-2));
    }
    OK(cudaStreamEndCapture(st,&graph));
    OK(cudaGraphInstantiate(&exec[j],graph,nullptr,nullptr,0));
    OK(cudaGraphDestroy(graph));
    OK(cudaMemsetAsync(y,j ? 0xff : 0x55,ref.size()*2,st));
    OK(cudaGraphLaunch(exec[j],st));
    OK(cudaMemcpyAsync(got.data(),y,got.size()*2,cudaMemcpyDeviceToHost,st));
    OK(cudaStreamSynchronize(st));
    if (!j) ref=got;
    if (got!=ref) {
      int i=int(std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin());
      fprintf(stderr,"FAIL N=%d B=%d mode=%d copy=%d batch=%d row=%d ref=%04x got=%04x\n",
              n,b,j-2,i/(b*n),i/n%b,i%n,unsigned(ref[i]),unsigned(got[i]));
      exit(2);
    }
  }
  cudaEvent_t start,stop;
  OK(cudaEventCreate(&start)); OK(cudaEventCreate(&stop));
  for (int s=0; s<samples; ++s) for (int t=0; t<count; ++t) {
    int j=(t+7*s)%count;
    if (!exec[j]) continue;
    OK(cudaGraphLaunch(exec[j],st));
    OK(cudaEventRecord(start,st));
    for (int r=0; r<reps; ++r) OK(cudaGraphLaunch(exec[j],st));
    OK(cudaEventRecord(stop,st)); OK(cudaEventSynchronize(stop));
    float ms;
    OK(cudaEventElapsedTime(&ms,start,stop));
    us[j][s]=ms*1000.f/(reps*copies);
  }
  int best=3;
  printf("N=%d K=2048 B=%d copies=%d bits=equal median_us",n,b,copies);
  for (int j=0; j<count; ++j) if (exec[j]) {
    std::sort(us[j],us[j]+samples);
    float val=us[j][samples/2];
    if (j>=3 && val<us[best][samples/2]) best=j;
    if (!j) printf(" q8fast_x%d=%.3f",b,val);
    else if (j==1) printf(" pair=%.3f",val);
    else printf(" m%d=%.3f",j-2,val);
    OK(cudaGraphExecDestroy(exec[j]));
  }
  printf(" best=%d speedup=%.3fx\n",best-2,us[b-1][samples/2]/us[best][samples/2]);
  fflush(stdout);
  OK(cudaEventDestroy(start)); OK(cudaEventDestroy(stop));
  OK(cudaFree(y)); OK(cudaFree(x)); OK(cudaFree(p));
}
}  // namespace

int main(int argc,char** argv) {
  int n=argc>1 ? atoi(argv[1]) : 0, b=argc>2 ? atoi(argv[2]) : 0;
  if (argc>3 || (n && n!=124160 && n!=6176 && n!=2048 && n!=4608) || b<0 || b>2) return 1;
  cudaStream_t st;
  OK(cudaStreamCreateWithFlags(&st,cudaStreamNonBlocking));
  for (int batch : {2,1}) if (!b || b==batch) {
    if (n) bench(n,batch,st);
    else for (int shape : {124160,6176,2048}) bench(shape,batch,st);
  }
  OK(cudaStreamDestroy(st));
}
