// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/q4_pair_test.cu \
//   cpp/gguf_native/{shared,q8_direct_v2,gguf_decode_fast}.cu -o q4_pair_test
#include "q8_direct_v2.h"
#include "gguf_kernels.h"
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace mlc::llm::gguf_native {
cudaError_t launch_parallel(const half*, const half*, const uint8_t*, const int*, half*, half*, cudaStream_t);
cudaError_t launch_parallel_pair(const half*, const half*, const uint8_t*, const int*, half*, half*, cudaStream_t);
}
using namespace mlc::llm::gguf_native;
#define CHECK(call) do { const auto status = (call); if (status != cudaSuccess) { \
  fprintf(stderr, "%d: %s\n", __LINE__, cudaGetErrorString(status)); std::exit(1); } } while (0)

template<class T> struct Device {
  T* data;
  explicit Device(size_t count) { CHECK(cudaMalloc(&data, count * sizeof(T))); }
  ~Device() { cudaFree(data); }
  void put(const std::vector<T>& values) {
    CHECK(cudaMemcpy(data, values.data(), values.size()*sizeof(T), cudaMemcpyHostToDevice));
  }
};

int main() {
  std::mt19937 random(35);
  constexpr int k = 2048;
  std::vector<half> x(2*k), router(256*k);
  for (auto& v : x) v = __float2half_rn((int(random() % 8192) - 4096) * 0x1p-12f);
  for (auto& v : router) v = __float2half_rn((int(random() % 8192) - 4096) * 0x1p-17f);
  Device<half> dx(x.size()), dw(router.size());
  dx.put(x); dw.put(router);
  for (int n : {512, 640, 4608, 2048, 8192}) {
    const bool dense = n != 512 && n != 4608;
    const int bytes = dense ? 4096 : 2176;
    std::vector<uint8_t> raw(n * bytes);
    std::vector<int> rows(n * 2);
    for (auto& byte : raw) byte = random() & 255;
    for (int r = 0; r < n; ++r) {
      const int offset = (n-1-r)*bytes;
      rows[2*r] = offset;
      rows[2*r+1] = dense ? (r & 1 ? kF16 : kBF16) : kQ8_0;
      for (int i = 0; i < bytes; i += dense ? 2 : 34) {
        raw[offset+i+1] = (random() & 0x80) | (dense ? (r & 1 ? 0x21 : 0x3c) : 0x0b);
      }
    }
    Device<uint8_t> packed(raw.size()); Device<int> desc(rows.size());
    Device<half> ref(2*n), result(2*n);
    packed.put(raw); desc.put(rows);
    if (n == 512) {
      for (int i = 0; i < 2; ++i)
        CHECK(launch_parallel(dx.data + k*i, dw.data, packed.data, desc.data,
                              ref.data + i*256, ref.data + 512 + i*256, nullptr));
      CHECK(launch_parallel_pair(dx.data, dw.data, packed.data, desc.data,
                                 result.data, result.data + 512, nullptr));
    } else {
      for (int i = 0; i < 2; ++i)
        CHECK(q8_direct_v2(dx.data + k*i, packed.data, desc.data, n, k, ref.data + n*i,
                           nullptr, Q8DirectMode::kPair8, 64));
      CHECK(dense_short(dx.data, packed.data, desc.data, 2, n, result.data, nullptr));
    }
    std::vector<uint16_t> a(2*n), b(2*n);
    CHECK(cudaMemcpy(a.data(), ref.data, n*4, cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(b.data(), result.data, n*4, cudaMemcpyDeviceToHost));
    if (a != b) { fprintf(stderr, "mismatch: N=%d\n", n); return 2; }
    if (dense) {
      CHECK(cudaMemset(result.data, 0xff, n*2));
      CHECK(dense_short(dx.data, packed.data, desc.data, 1, n, result.data, nullptr));
      CHECK(cudaMemcpy(b.data(), result.data, n*2, cudaMemcpyDeviceToHost));
      if (a != b) return 3;
    }
    printf("PASS paired FP16 bits: N=%d\n", n);
  }
}
