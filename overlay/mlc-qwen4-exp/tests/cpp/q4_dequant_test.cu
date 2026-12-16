// SPDX-License-Identifier: Apache-2.0
// From the overlay root:
// nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/gguf_native tests/cpp/q4_dequant_test.cu -lcublas -o dequant
// The benchmark sets MLC_NEXT_DEQUANT=1 before the first public dispatch and
// compares it against the original internal kernel from the exact same TU.
#include "gguf_blas_prefill.cu"

#include <algorithm>
#include <cstdio>
#include <vector>

namespace {
void check(cudaError_t status, int line) {
  if (status != cudaSuccess) {
    std::fprintf(stderr, "CUDA error at line %d: %s\n", line, cudaGetErrorString(status));
    std::exit(1);
  }
}
#define CHECK(call) check((call), __LINE__)

template <class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(std::size_t count) {
    if (count) CHECK(cudaMalloc(&ptr, count * sizeof(T)));
  }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    if (ptr) CHECK(cudaMemcpy(ptr, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  ~Device() { if (ptr) CHECK(cudaFree(ptr)); }
};

enum class Case { Timed, Mixed, Columns, Selected, SkewedScratch, Tail };

void run(int n, int k, GGMLType type, Case test, cudaStream_t stream) {
  const int stride = type == kQ8_0 ? k / 32 * 34 : 2 * k;
  std::vector<uint8_t> packed(n * stride);
  std::vector<int32_t> rows(2 * n), columns, ids;
  unsigned seed = 0xabc123u;
  for (auto& byte : packed) {
    seed = 1664525u * seed + 1013904223u;
    byte = static_cast<uint8_t>(seed >> 24);
  }
  if (type == kQ8_0) {
    // Include both signs of zero, subnormals, max finite, infinities and NaNs.
    const unsigned scales[] = {0, 0x8000, 1, 0x83ff, 0x7bff, 0x7c00, 0xfc00, 0x7e00};
    for (int b = 0; b < 8; ++b) {
      packed[34 * b] = static_cast<uint8_t>(scales[b]);
      packed[34 * b + 1] = static_cast<uint8_t>(scales[b] >> 8);
      packed[34 * b + 2] = 0x80;
      packed[34 * b + 3] = 0;
      packed[34 * b + 4] = 127;
    }
  }
  for (int r = 0; r < n; ++r) {
    rows[2 * r] = r * stride;
    rows[2 * r + 1] = type;
  }
  if (test == Case::Mixed) {
    // Exact same packed size as all-Q8: 8*512 + 15*144 == 23*272 per 256 K.
    int offset = stride;
    for (int r = 1; r <= 23; ++r) {
      rows[2 * r] = offset;
      rows[2 * r + 1] = r <= 8 ? kF16 : kQ4_K;
      offset += (r <= 8 ? 512 : 144) * (k / 256);
    }
    if (offset != 24 * stride) std::exit(2);
    std::swap(rows[2 * 24], rows[2 * 25]);
    rows[2 * 26] = -1;
    rows[2 * 27 + 1] = 999;
    ++rows[2 * 28];  // unaligned Q8 and F16 (ranges still inside packed)
    ++rows[2 * 3];
    rows[2 * 29 + 1] = kQ5_K;
    rows[2 * 30 + 1] = kQ6_K;
    rows[2 * 31 + 1] = kIQ4_XS;
    rows[2 * 32 + 1] = kF32;
    rows[2 * 33 + 1] = kBF16;
  } else if (test == Case::Columns) {
    for (int c = 0; c < k; ++c) columns.push_back(k - 1 - c);
  } else if (test == Case::Selected) {
    for (int r = 0; r < n; ++r) ids.push_back(n - 1 - r);
    ids[3] = -1;
    ids[5] = n;
  }

  Device<uint8_t> p(packed);
  Device<int32_t> desc(rows), perm(columns), selected(ids);
  const std::size_t bytes = gguf_blas_prefill_scratch_bytes(n, k);
  const int guard = test == Case::SkewedScratch ? 9 : 8;
  const int count = n * k + 2 * guard;
  Device<__half> reference(count), candidate(count);
  const auto launch = [&](bool next) {
    if (next) {
      CHECK(gguf_blas_prefill_dequantize(p.ptr, desc.ptr, perm.ptr, selected.ptr, n, n, k,
                                         candidate.ptr + guard, bytes, stream));
      return;
    }
    const dim3 grid(1 + (k - 1) / kTile, n);
    __half* dst = reference.ptr + guard;
    if (perm.ptr) {
      dequantize<true, false><<<grid, kThreads, 0, stream>>>(p.ptr, desc.ptr, perm.ptr, nullptr,
                                                            n, n, k, dst);
    } else if (selected.ptr) {
      dequantize<false, true><<<grid, kThreads, 0, stream>>>(p.ptr, desc.ptr, nullptr, selected.ptr,
                                                            n, n, k, dst);
    } else {
      dequantize<false, false><<<grid, kThreads, 0, stream>>>(p.ptr, desc.ptr, nullptr, nullptr,
                                                             n, n, k, dst);
    }
    CHECK(cudaGetLastError());
  };

  CHECK(cudaMemsetAsync(reference.ptr, 0xa5, count * sizeof(__half), stream));
  CHECK(cudaMemsetAsync(candidate.ptr, 0x5a, count * sizeof(__half), stream));
  launch(false);
  launch(true);
  CHECK(cudaStreamSynchronize(stream));
  std::vector<uint16_t> a(count), b(count);
  CHECK(cudaMemcpy(a.data(), reference.ptr, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(b.data(), candidate.ptr, count * sizeof(uint16_t), cudaMemcpyDeviceToHost));
  for (int i = 0; i < count; ++i) {
    const bool pad = i < guard || i >= count - guard;
    if (pad ? (a[i] != 0xa5a5 || b[i] != 0x5a5a) : (a[i] != b[i])) {
      std::fprintf(stderr, "FAIL %dx%d type=%d case=%d index=%d base=%04x next=%04x\n",
                   n, k, int(type), int(test), i - guard, unsigned(a[i]), unsigned(b[i]));
      std::exit(2);
    }
  }
  if (test != Case::Timed) return;
  if (!next_dequant_shape(n, k)) std::exit(3);

  cudaEvent_t start, end;
  CHECK(cudaEventCreate(&start));
  CHECK(cudaEventCreate(&end));
  constexpr int batches = 9, repeats = 64;
  float us[2][batches];
  for (int i = 0; i < 16; ++i) launch(i & 1);
  for (int batch = 0; batch < batches; ++batch) {
    for (int side = 0; side < 2; ++side) {
      const int next = side ^ (batch & 1);
      CHECK(cudaEventRecord(start, stream));
      for (int j = 0; j < repeats; ++j) launch(next);
      CHECK(cudaEventRecord(end, stream));
      CHECK(cudaEventSynchronize(end));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, start, end));
      us[next][batch] = ms * 1000.f / repeats;
    }
  }
  CHECK(cudaEventDestroy(end));
  CHECK(cudaEventDestroy(start));
  for (auto& times : us) std::sort(times, times + batches);
  const float base = us[0][batches / 2], next = us[1][batches / 2];
  std::printf("%s,%d,%d,%.3f,%.3f,%.3f\n", type == kQ8_0 ? "Q8_0" : "F16", n, k,
              base, next, base / next);
}
}  // namespace

int main() {
  using namespace mlc::llm::gguf_native;
#ifdef _WIN32
  if (_putenv_s("MLC_NEXT_DEQUANT", "1")) return 1;
#else
  if (setenv("MLC_NEXT_DEQUANT", "1", 1)) return 1;
#endif
  if (!next_dequant_enabled()) return 1;
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  run(2048, 256, kQ8_0, Case::Mixed, stream);
  run(512, 2048, kQ8_0, Case::Mixed, stream);
  run(2048, 256, kQ8_0, Case::Columns, stream);
  run(640, 2048, kF16, Case::Selected, stream);
  run(2048, 256, kQ8_0, Case::SkewedScratch, stream);
  run(7, 288, kQ8_0, Case::Tail, stream);
  std::puts("type,n,k,base_us,next_us,speedup");
  run(260, 8192, kQ8_0, Case::Timed, stream);
  run(8192, 256, kQ8_0, Case::Timed, stream);
  run(512, 2048, kQ8_0, Case::Timed, stream);
  run(2048, 256, kQ8_0, Case::Timed, stream);
  run(4608, 2048, kQ8_0, Case::Timed, stream);
  run(8192, 2048, kF16, Case::Timed, stream);
  run(2048, 2048, kF16, Case::Timed, stream);
  run(640, 2048, kF16, Case::Timed, stream);
  CHECK(cudaStreamDestroy(stream));
  std::fprintf(stderr, "PASS: all scratch bits and guard regions match expectations\n");
  return 0;
}
