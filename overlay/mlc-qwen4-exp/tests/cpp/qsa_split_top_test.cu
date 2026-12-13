// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 equivalence + timing sweep; compile with -Icpp/sealkv.
#include "volta_attention.cu"
namespace mlc::llm::volta_kv { namespace {
#include "qsa_split_top.cuh"
} }
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>
using namespace mlc::llm::volta_kv;
#define CHECK(x) do { auto err = (x); if (err != cudaSuccess) { \
  fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(err)); exit(1); } } while (0)

template <typename F> float measure(F f, int runs) {
  cudaEvent_t a,b;
  CHECK(cudaEventCreate(&a)); CHECK(cudaEventCreate(&b));
  for (int i=0; i<4; ++i) f();
  CHECK(cudaEventRecord(a));
  for (int i=0; i<runs; ++i) f();
  CHECK(cudaEventRecord(b)); CHECK(cudaEventSynchronize(b));
  float ms; CHECK(cudaEventElapsedTime(&ms,a,b));
  CHECK(cudaEventDestroy(a)); CHECK(cudaEventDestroy(b));
  return ms*1000/runs;
}

int main() {
  constexpr int stride = 2051, rows_max = 224, max_groups = 65535;
  const size_t bytes = select_scratch_bytes(rows_max, 9216);
  void* scratch;
  int *pos;
  __half *q, *pool;
  CHECK(cudaMalloc(&scratch,bytes)); CHECK(cudaMalloc(&pos,rows_max*stride*4));
  CHECK(cudaMalloc(&q,rows_max*4*128*2)); CHECK(cudaMalloc(&pool,max_groups*128*2));
  setenv("MLC_QSA_SHORT_SORT","1",1); setenv("MLC_QSA_COMPACT_SORT","1",1);
  std::mt19937 rng(127);
  std::vector<__half> host(max_groups*128);
  for (int pattern=0; pattern<3; ++pattern) {
    for (auto& x:host) x=__float2half_rn(pattern==0 ? (int(rng()%4096)-2048)/1024.f :
                                         pattern==1 ? float(int(rng()%3)-1) : 0.f);
    CHECK(cudaMemcpy(q,host.data(),rows_max*4*128*2,cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(pool,host.data(),host.size()*2,cudaMemcpyHostToDevice));
    for (int rows : {1, 224}) for (int groups : {600,1024,1025,2048,2049,2080,2304,4096,4097,
                                                 8192,8193,8224,9216,32768,65535}) {
      if (rows>1 && groups>9216) continue;
      int start=groups*4-rows+(groups+pattern)%4;
      auto ref=[&] { CHECK(select_positions(q,pool,start,rows,groups,512,stride,scratch,bytes,pos,0)); };
      ref();
      const size_t offset=align256(size_t(rows)*groups*4);
      auto* s=reinterpret_cast<QsaKey*>(static_cast<char*>(scratch)+offset);
      std::vector<int> expected(rows*stride), got(rows*stride);
      CHECK(cudaMemcpy(expected.data(),pos,expected.size()*4,cudaMemcpyDeviceToHost));
      const bool timed=pattern==0 && (groups==2049 || groups==8193 || groups==8224);
      int runs=rows==1 ? 512 : 20;
      if (timed) printf("rows=%d groups=%d original=%.2fus",rows,groups,measure(ref,runs));
      auto test=[&](auto t, auto i) {
        auto run=[&] {
          select_score_kernel<<<dim3((rows+3)/4,(groups+63)/64),128>>>(q,pool,start,rows,groups,
              static_cast<float*>(scratch),reinterpret_cast<int*>(static_cast<char*>(scratch)+2*offset));
          if (!qsa_split_top<decltype(t)::value,decltype(i)::value>(static_cast<float*>(scratch),
              start,rows,groups,stride,s,bytes-offset,pos,0)) exit(3);
        };
        CHECK(cudaMemset(pos,0x55,got.size()*4)); run(); CHECK(cudaGetLastError());
        CHECK(cudaMemcpy(got.data(),pos,got.size()*4,cudaMemcpyDeviceToHost));
        if (got!=expected) {
          auto j=std::mismatch(got.begin(),got.end(),expected.begin()).first-got.begin();
          fprintf(stderr,"FAIL pattern=%d rows=%d groups=%d %dx%d idx=%ld got=%d want=%d\n",
                  pattern,rows,groups,int(t),int(i),long(j),got[j],expected[j]); exit(2);
        }
        if (timed) printf(" %dx%d=%.2fus",int(t),int(i),measure(run,runs));
      };
      #define VAR(T,I) test(std::integral_constant<int,T>{},std::integral_constant<int,I>{})
      VAR(256,4); VAR(256,5); VAR(256,9); VAR(512,2); VAR(512,3); VAR(512,5);
      if (timed) puts("");
    }
  }
  CHECK(cudaFree(q)); CHECK(cudaFree(pool)); CHECK(cudaFree(pos)); CHECK(cudaFree(scratch));
  puts("PASS ordered top-512, every lane, partial tails and ties");
}
