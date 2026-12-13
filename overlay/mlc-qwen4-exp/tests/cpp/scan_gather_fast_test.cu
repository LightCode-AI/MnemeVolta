// SPDX-License-Identifier: Apache-2.0
// Standalone TU: nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/sealkv tests/cpp/scan_gather_fast_test.cu
#include "volta_attention.cu"
namespace mlc::llm::volta_kv {
namespace {
#include "scan_gather_fast.cuh"
}  // namespace
}  // namespace mlc::llm::volta_kv

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

using namespace mlc::llm::volta_kv;
#define CHECK_FAST(op) do { cudaError_t e = (op); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(e)); std::exit(1); } } while (0)

template <class T> struct Buffer {
  T* p;
  size_t count;
  explicit Buffer(size_t n) : count(n) { CHECK_FAST(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  void upload(const std::vector<T>& v) {
    CHECK_FAST(cudaMemcpy(p, v.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<unsigned char> bytes() const {
    std::vector<unsigned char> raw(count * sizeof(T));
    CHECK_FAST(cudaMemcpy(raw.data(), p, raw.size(), cudaMemcpyDeviceToHost));
    return raw;
  }
};

template <class Launch> float time_us(Launch launch, cudaStream_t stream) {
  cudaEvent_t begin, end;
  CHECK_FAST(cudaEventCreate(&begin));
  CHECK_FAST(cudaEventCreate(&end));
  for (int i = 0; i < 16; ++i) launch();
  CHECK_FAST(cudaEventRecord(begin, stream));
  for (int i = 0; i < 256; ++i) launch();
  CHECK_FAST(cudaEventRecord(end, stream));
  CHECK_FAST(cudaEventSynchronize(end));
  CHECK_FAST(cudaGetLastError());
  float ms;
  CHECK_FAST(cudaEventElapsedTime(&ms, begin, end));
  CHECK_FAST(cudaEventDestroy(begin));
  CHECK_FAST(cudaEventDestroy(end));
  return ms * 1000.f / 256;
}

int main() {
  cudaStream_t stream;
  CHECK_FAST(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::mt19937 rng(715);
  constexpr int hidden = kQueryHeads * kHeadDim;
  Buffer<__half> query(hidden), expected(hidden), actual(hidden);
  auto sample = [&] { return __float2half_rn((int(rng() % 4096) - 2048) / 1024.f); };
  std::vector<__half> q(hidden);
  std::generate(q.begin(), q.end(), sample);
  query.upload(q);
  const __half poison = __float2half_rn(std::numeric_limits<float>::quiet_NaN());
  int cases = 0;
  for (int stride : {1, 31, 32, 33, 127, 128, 129, 255, 256, 383, 1027, 2048, 2049, 2051}) {
    const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
    Buffer<float> ref(attention_workspace(1, stride)), got(ref.count);
    Buffer<int32_t> positions(stride);
    Buffer<__half> keys(stride * kHeadDim), values(keys.count);
    std::vector<int32_t> ids(stride);
    std::vector<__half> k(keys.count), v(keys.count);
    auto baseline = [&] {
      scan_mirrored<true><<<dim3(splits, kQueryHeads), kHeadDim, 0, stream>>>(
          query.p, positions.p, stride, 0, nullptr, nullptr, nullptr, nullptr, 0,
          keys.p, values.p, ref.p);
      merge_attention<<<kQueryHeads, kHeadDim, 0, stream>>>(ref.p, splits, expected.p);
    };
    auto candidate = [&] {
      launch_scan_gather_fast(query.p, positions.p, keys.p, values.p, stride, got.p, actual.p, stream);
    };
    for (int mask = 0; mask < (stride == 2051 ? 7 : 4); ++mask) {
      for (int i = 0; i < stride; ++i) {
        bool live = true;
        if (mask == 1) live = i % 7 != 0 && i / 128 != 2 && i % 32 != 31;
        if (mask == 2) live = i == stride - 1;
        if (mask == 3) live = false;
        if (mask >= 4) live = i < 2048 + mask - 4;
        ids[i] = live ? int(rng() % 524288) : -1 - i;
        for (int d = 0; d < kHeadDim; ++d) {
          k[i * kHeadDim + d] = live ? sample() : poison;
          v[i * kHeadDim + d] = live ? sample() : poison;
        }
      }
      positions.upload(ids);
      keys.upload(k);
      values.upload(v);
      CHECK_FAST(cudaDeviceSynchronize());
      baseline();
      candidate();
      CHECK_FAST(cudaGetLastError());
      CHECK_FAST(cudaStreamSynchronize(stream));
      const auto left = ref.bytes(), right = got.bytes();
      const auto e = expected.bytes(), a = actual.bytes();
      if (left != right || e != a) {
        const auto word = (std::mismatch(left.begin(), left.end(), right.begin()).first - left.begin()) / 4;
        const auto half = (std::mismatch(e.begin(), e.end(), a.begin()).first - e.begin()) / 2;
        std::fprintf(stderr, "FAIL stride=%d mask=%d first FP32=%td/%zu FP16=%td/%zu\n",
                     stride, mask, word, ref.count, half, actual.count);
        return 2;
      }
      ++cases;
      if (stride == 2051 && mask == 5) {
        for (int t = 0; t < 4; ++t) {
          float original, fast;
          if (t % 2 == 0) {
            original = time_us(baseline, stream);
            fast = time_us(candidate, stream);
          } else {
            fast = time_us(candidate, stream);
            original = time_us(baseline, stream);
          }
          std::printf("stride=2051 trial=%d scan+merge=%.3f us fast+merge=%.3f us\n",
                      t + 1, original, fast);
        }
      }
    }
  }
  CHECK_FAST(cudaStreamDestroy(stream));
  std::printf("PASS: bitwise FP32 split state and FP16 outputs, %d cases\n", cases);
}
