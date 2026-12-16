// SPDX-License-Identifier: Apache-2.0
// Two V100s, one process per device. Check every value at every generation.
#include "tp2_exchange.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <vector>
using namespace mlc::llm::gguf_native;
#define CK(f) do {auto e=(f);if(e!=cudaSuccess){fprintf(stderr,"%d %s\n",__LINE__,cudaGetErrorString(e));exit(1);}}while(0)
constexpr int N=512*2048;
__device__ float sample(int rank,int i,int epoch){
  return float(int((i*113u+epoch*53u+rank*127u+unsigned(i>>9)*101u)%1021u)-510)*0.125f;
}
__global__ void generate(int rank,half* x,int epoch){
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  x[i]=__float2half_rn(sample(rank,i,epoch));
}
__global__ void check(const half* x,int epoch,unsigned* error){
  int i=blockDim.x*blockIdx.x+threadIdx.x;
  if(__half2float(x[i])!=sample(0,i,epoch)+sample(1,i,epoch))atomicAdd(error,1u);
}
int run(void* host,int rank,int fd,int mode){
  CK(cudaSetDevice(rank)); CK(cudaHostRegister(host,kBulkBytes,cudaHostRegisterMapped));
  void* box;CK(cudaHostGetDevicePointer(&box,host,0));
  cudaStream_t s; CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  unsigned* error; half *x,*y; CK(cudaMalloc(&error,8));CK(cudaMalloc(&x,N*2));CK(cudaMalloc(&y,N*2));
  CK(cudaMemsetAsync(error,0,8,s));
  int epoch=0;
  if(tp2_bulk(box,rank,x,x,1,error,mode,s)!=cudaErrorInvalidValue)return 5;
  {
    std::vector<float> times;
    for(int pass=0;pass<8;pass++){
      CK(cudaStreamSynchronize(s));char c=0;
      if(send(fd,&c,1,MSG_NOSIGNAL)!=1||recv(fd,&c,1,0)!=1)return 4;
      CK(cudaEventRecord(a,s));
      for(int j=0;j<40;j++){
        ++epoch; if(epoch%29==rank)usleep(60);
        generate<<<N/256,256,0,s>>>(rank,x,epoch);
        CK(tp2_bulk(box,rank,x,y,epoch,error,mode,s));
        check<<<N/256,256,0,s>>>(y,epoch,error+1);
      }
      CK(cudaEventRecord(b,s));CK(cudaEventSynchronize(b));float ms;CK(cudaEventElapsedTime(&ms,a,b));
      unsigned status[2]; CK(cudaMemcpy(status,error,8,cudaMemcpyDeviceToHost));
      if(status[0]||status[1]){fprintf(stderr,"rank %d mode %d timeout %u mismatches %u\n",rank,mode,status[0],status[1]);return 2;}
      if(pass)times.push_back(ms*25.f);
    }
    std::sort(times.begin(),times.end());
    if(!rank)printf("MLC_TP2_BULK=%d check=pass median_us=%.3f\n",mode,times[3]);fflush(stdout);
  }
  char ready=0;
  if(send(fd,&ready,1,MSG_NOSIGNAL)!=1||recv(fd,&ready,1,0)!=1)return 4;
  if(!rank){
    CK(tp2_bulk(box,rank,x,y,epoch+1,error,mode,s));
    CK(tp2_bulk(box,rank,x,y,epoch+2,error,mode,s));
    CK(cudaStreamSynchronize(s));
    unsigned status=0;CK(cudaMemcpy(&status,error,sizeof(status),cudaMemcpyDeviceToHost));
    if(status!=unsigned(epoch+1))return 6;
    std::vector<unsigned short> z(N); CK(cudaMemcpy(z.data(),y,N*2,cudaMemcpyDeviceToHost));
    for(auto v:z)if(v!=0x7e00)return 7;
    auto* flags=reinterpret_cast<unsigned*>(static_cast<char*>(host)+8*1024*1024);
    for(int i=0;i<512;i++)if(flags[i]==unsigned(epoch+2))return 8;
    puts("PASS timeout, sticky fault, no re-publication, alias protection");
  }
  if(send(fd,&ready,1,MSG_NOSIGNAL)!=1||recv(fd,&ready,1,0)!=1)return 4;
  CK(cudaFree(error));CK(cudaFree(x));CK(cudaFree(y));CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
  CK(cudaStreamDestroy(s));CK(cudaHostUnregister(host));return 0;
}
int main(){
  constexpr int mode=3;
  void* host=mmap(nullptr,kBulkBytes,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
  int fd[2]; if(host==MAP_FAILED||socketpair(AF_UNIX,SOCK_STREAM,0,fd))return 1;
  auto child=fork(); if(child<0)return 1;
  int rank=child?0:1; close(fd[1-rank]);int rc=run(host,rank,fd[rank],mode);close(fd[rank]);
  if(!child)_exit(rc);
  int status; if(waitpid(child,&status,0)!=child||!WIFEXITED(status)||WEXITSTATUS(status))return 3;
  munmap(host,kBulkBytes);return rc;
}
