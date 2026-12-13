// SPDX-License-Identifier: Apache-2.0
// Build this TU alone: include both internal kernels to compare all FP32
// split values (including the running max and norm), not just the FP16 output.
#include "volta_attention.cu"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace mlc::llm::volta_kv;
#define CHECK_SCAN(op) do { cudaError_t e = (op); if (e != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(e)); std::exit(1); } } while (0)

template <class T> struct Buffer {
  T* p;
  size_t count;
  explicit Buffer(size_t n) : count(n) { CHECK_SCAN(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  void upload(const std::vector<T>& v) {
    CHECK_SCAN(cudaMemcpy(p, v.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<unsigned char> bytes() const {
    std::vector<unsigned char> raw(count * sizeof(T));
    CHECK_SCAN(cudaMemcpy(raw.data(), p, raw.size(), cudaMemcpyDeviceToHost));
    return raw;
  }
};

template <class Launch> float time_us(Launch launch) {
  cudaEvent_t begin, end;
  CHECK_SCAN(cudaEventCreate(&begin));
  CHECK_SCAN(cudaEventCreate(&end));
  for (int j = 0; j < 8; ++j) launch();
  CHECK_SCAN(cudaEventRecord(begin));
  for (int j = 0; j < 256; ++j) launch();
  CHECK_SCAN(cudaEventRecord(end));
  CHECK_SCAN(cudaEventSynchronize(end));
  float ms;
  CHECK_SCAN(cudaEventElapsedTime(&ms, begin, end));
  CHECK_SCAN(cudaEventDestroy(begin));
  CHECK_SCAN(cudaEventDestroy(end));
  return ms * 1000 / 256;
}

int main() {
  constexpr int tail = 384, hidden = kQueryHeads * kHeadDim;
  std::mt19937 rng(829);
  Buffer<__half> keys(8320 * kHeadDim), values(keys.count), query(hidden), ref(hidden), got(hidden);
  auto randomize = [&](Buffer<__half>& a) {
    std::vector<__half> data(a.count);
    for (auto& x : data) x = __float2half_rn((int(rng() % 4096) - 2048) / 1024.f);
    a.upload(data);
  };
  randomize(keys); randomize(values); randomize(query);
  const __half *k = keys.p, *v = values.p;
  const int offset = kSink * kHeadDim;
  const int ring = (8320 - tail) * kHeadDim;
  for (int start : {0, 31, 126, 127, 128, 385, 2046, 8192, 8193, 8194, 8319}) {
    const int stride = std::min(2051, start + 1), splits = (stride + 127) / 128;
    Buffer<float> a(attention_workspace(1, stride)), b(a.count);
    Buffer<int32_t> pos(stride);
    std::vector<int32_t> ids(stride);
    for (int i = 0; i < stride; ++i) {
      if (i < 2048) ids[i] = (start > 4096 ? (int(rng() % (start / 4)) * 4 + i % 4) : i);
      else ids[i] = i - 2048 <= start % 4 - 1 ? (start + 1) / 4 * 4 + i - 2048 : -1;
    }
    if (start == 8194) {
      for (int j = 0; j < 128; ++j) ids[j] = -1;
      for (int j = 128; j < stride; j += 7) ids[j] = -1;
    }
    if (start == 8192) ids[2048] = start;
    pos.upload(ids);
    auto baseline = [&] {
      partial_attention<true, 4><<<dim3(1, splits, 2), 128>>>(query.p, pos.p, k + offset,
          v + offset, stride, splits, a.p, start, k, v, k + ring, v + ring, tail);
      merge_attention<<<kQueryHeads, kHeadDim>>>(a.p, splits, ref.p);
    };
    auto candidate = [&] {
      scan_mirrored<<<dim3(splits, kQueryHeads), 256>>>(query.p, pos.p, stride, start, k, v,
          k + ring, v + ring, tail, k + offset, v + offset, b.p);
      merge_attention<<<kQueryHeads, kHeadDim>>>(b.p, splits, got.p);
    };
    baseline(); candidate();
    CHECK_SCAN(cudaGetLastError());
    CHECK_SCAN(cudaDeviceSynchronize());
    auto left = a.bytes(), right = b.bytes();
    if (left != right || ref.bytes() != got.bytes()) {
      const size_t word = (std::mismatch(left.begin(), left.end(), right.begin()).first - left.begin()) / 4;
      std::fprintf(stderr, "FAIL start=%d first FP32 mismatch=%zu (component=%zu)\n", start, word, word % 258);
      return 2;
    }
    if (start == 8192) {
      for (int trial = 1; trial <= 3; ++trial) {
        float original = time_us(baseline), scan = time_us(candidate);
        std::printf("8K trial=%d baseline=%.2f us scan=%.2f us\n", trial, original, scan);
      }
    }
    // A gathered tile is dense in ordinal space even if QSA positions are
    // sparse, out of order or point far beyond the end of the scratch.
    auto gathered = [&] {
      partial_attention<false><<<dim3(1, splits), 256>>>(query.p, pos.p, k, v, stride, splits,
          a.p, 0, nullptr, nullptr, nullptr, nullptr, 0);
      merge_attention<<<kQueryHeads, kHeadDim>>>(a.p, splits, ref.p);
    };
    auto fast = [&] {
      scan_mirrored<true><<<dim3(splits, kQueryHeads), 256>>>(query.p, pos.p, stride, 0,
          nullptr, nullptr, nullptr, nullptr, 0, k, v, b.p);
      merge_attention<<<kQueryHeads, kHeadDim>>>(b.p, splits, got.p);
    };
    gathered(); fast(); CHECK_SCAN(cudaGetLastError());
    if (a.bytes() != b.bytes() || ref.bytes() != got.bytes()) {
      std::fprintf(stderr, "gathered scan mismatch at %d\n", start); return 3;
    }
    if (start == 8192) {
      const float original = time_us(gathered), improved = time_us(fast);
      std::printf("gathered 8K baseline=%.2f us scan=%.2f us\n", original, improved);
    }
  }
  std::puts("PASS: bitwise FP32 split state and FP16 merged outputs, 11 contexts");
}
