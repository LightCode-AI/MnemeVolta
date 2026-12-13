// SPDX-License-Identifier: Apache-2.0
// Build as one TU to compare FP32 partials and the actual row ordering as
// well as FP16 outputs. Use the QSA kernel to create causal attention masks.
#include "volta_attention.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace mlc::llm::volta_kv;
#define TEST(op) do { auto rc=(op); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(rc)); std::exit(1); } } while (0)
namespace {
template<class T> struct Buf {
  T* p;
  size_t count;
  explicit Buf(size_t n):count(n) { TEST(cudaMalloc(&p,n*sizeof(T))); }
  ~Buf() { cudaFree(p); }
  std::vector<unsigned char> read() const {
    std::vector<unsigned char> out(count*sizeof(T));
    TEST(cudaMemcpy(out.data(),p,out.size(),cudaMemcpyDeviceToHost));
    return out;
  }
};

template<class Launch> float measure(Launch run) {
  cudaEvent_t a,b;
  TEST(cudaEventCreate(&a)); TEST(cudaEventCreate(&b));
  float samples[3];
  run();
  for (float& sample : samples) {
    TEST(cudaEventRecord(a));
    for (int j=0;j<12;++j) run();
    TEST(cudaEventRecord(b)); TEST(cudaEventSynchronize(b));
    TEST(cudaEventElapsedTime(&sample,a,b));
    sample *= 1000.f/12;
  }
  TEST(cudaEventDestroy(a)); TEST(cudaEventDestroy(b));
  std::sort(samples,samples+3);
  return samples[1];
}
} // namespace

int main() {
  constexpr int tail=496, hidden=kHeadDim*kQueryHeads;
  std::mt19937 rng(12923);
  auto init = [&](Buf<__half>& buf) {
    std::vector<__half> host(buf.count);
    for (auto& v : host) v=__float2half_rn((int(rng()%4096)-2048)/1024.f);
    TEST(cudaMemcpy(buf.p,host.data(),buf.count*2,cudaMemcpyHostToDevice));
  };
  Buf<__half> keys(8320*kHeadDim), values(keys.count), tailk(tail*kHeadDim), tailv(tailk.count);
  Buf<__half> query(224*hidden), idx(224*kIndexHeads*kIndexDim), pool(2080*kIndexDim);
  init(keys); init(values); init(tailk); init(tailv); init(query); init(idx); init(pool);
  for (int start : {0, 256, 1952, 4081, 7968}) {
    const int rows=224, stride=std::min(start+rows,2051), splits=(stride+127)/128;
    Buf<int> ref_ids(rows*stride), ids(rows*stride);
    Buf<float> ref_work(attention_workspace(rows,stride)), work(ref_work.count);
    Buf<__half> ref_out(rows*hidden), out(rows*hidden);
    Buf<unsigned char> tmp(select_scratch_bytes(rows,2080));
    auto select = [&](int tile, int* output) {
      for (int i=0; i<rows; i+=tile) {
        int count=std::min(rows-i,tile), groups=(start+i+count)/4;
        if (groups<=512) make_positions(output+i*stride,nullptr,start+i,count,512,stride,nullptr);
        else TEST(select_positions(idx.p+i*kIndexHeads*kIndexDim,pool.p,start+i,count,groups,
                                   512,stride,tmp.p,tmp.count,output+i*stride,nullptr));
      }
    };
    select(8,ref_ids.p);
    for (int tile : {8,32,64,112,224}) {
      select(tile,ids.p);
      if (ref_ids.read()!=ids.read()) { std::fprintf(stderr,"QSA mismatch %d %d\n",start,tile); return 2; }
      if (start==7968) std::printf("QSA start=%d rows=%d tile=%d us=%.3f\n", start,rows,tile,
                                  measure([&]{select(tile,ids.p);}));
    }
    auto attend = [&](int tile, int mode, float* dst, __half* result) {
      for (int i=0; i<rows; i+=tile) {
        const int count=std::min(rows-i,tile);
        auto* k=keys.p; auto* v=values.p; auto* km=k+kSink*kHeadDim; auto* vm=v+kSink*kHeadDim;
        const auto* q=query.p+i*hidden;
        auto* work=dst+attention_workspace(i,stride);
        if (!mode) {
          scan_mirrored<<<dim3(splits,kQueryHeads,count),256>>>(q,ids.p+i*stride,stride,start+i,
              k,v,tailk.p,tailv.p,tail,km,vm,work);
        } else {
          auto launch = [&](auto heads) {
            constexpr int H=decltype(heads)::value;
            partial_attention<true,H><<<dim3(count,splits,8/H),32*H>>>(q,ids.p+i*stride,km,vm,
                stride,splits,work,start+i,k,v,tailk.p,tailv.p,tail);
          };
          if (mode==8) launch(std::integral_constant<int,8>{});
          else if (mode==4) launch(std::integral_constant<int,4>{});
          else launch(std::integral_constant<int,2>{});
        }
        merge_attention<<<count*kQueryHeads,kHeadDim>>>(work,splits,result+i*hidden);
      }
    };
    attend(16,8,ref_work.p,ref_out.p);
    const auto before=ref_work.read(), expected=ref_out.read();
    for (int mode : {8,4,2,0}) for (int tile : {16,32,64,112,224,448,1024}) {
      auto run=[&]{attend(tile,mode,work.p,out.p);};
      TEST(cudaMemset(work.p,0xaa,work.count*4)); TEST(cudaMemset(out.p,0xbb,out.count*2));
      run(); TEST(cudaGetLastError());
      if (before!=work.read() || expected!=out.read()) {
        std::fprintf(stderr,"GQA mismatch start=%d mode=%d tile=%d\n",start,mode,tile); return 3;
      }
      if (start==7968 || start==4081) std::printf("GQA start=%d heads=%d tile=%d us=%.3f\n",
                                                start,mode,tile,measure(run));
    }
    std::printf("PASS: start=%d rows=224 positions, split FP32 and merged FP16 bitwise\n",start);
  }
}
