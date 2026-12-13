// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_exact_q8_test.cu \
//   cpp/gguf_native/{gguf_exact_q8,gguf_exact_tiled,gguf_kernels}.cu -o gguf_exact_q8_test
// Run with --bench 8192 for TP2 dense projection timings after bit comparisons.
#include "gguf_exact_q8.h"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;

void check(cudaError_t err, const char* call) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call)

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
  cudaStream_t s = nullptr;
};

template <typename T>
struct Device {
  explicit Device(std::size_t size) : size(size) { CUDA(cudaMalloc(&ptr, size * sizeof(T))); }
  Device(const std::vector<T>& host, cudaStream_t s) : Device(host.size()) {
    CUDA(cudaMemcpyAsync(ptr, host.data(), size * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> read(cudaStream_t s) const {
    std::vector<T> host(size);
    CUDA(cudaMemcpyAsync(host.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    return host;
  }
  T* ptr = nullptr;
  std::size_t size;
};

template <typename Launch>
float elapsed(cudaStream_t s, Launch run, int runs) {
  cudaEvent_t a, b;
  CUDA(cudaEventCreate(&a));
  CUDA(cudaEventCreate(&b));
  CUDA(run());
  CUDA(cudaEventRecord(a, s));
  for (int i = 0; i < runs; ++i) CUDA(run());
  CUDA(cudaEventRecord(b, s));
  CUDA(cudaEventSynchronize(b));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, a, b));
  CUDA(cudaEventDestroy(a));
  CUDA(cudaEventDestroy(b));
  return ms / runs;
}

uint16_t bits(__half h) { return static_cast<__half_raw>(h).x; }

void put_half(uint8_t* p, float f) {
  const uint16_t v = bits(__float2half_rn(f));
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

void evaluate(cudaStream_t s, int m, int n, int k, bool bench = false, bool mixed = false,
              bool permute = false, bool odd_x = false) {
  std::mt19937 rng(1251 + k);
  std::vector<int32_t> rows(n * 2), columns(k);
  std::vector<__half> x(static_cast<std::size_t>(m) * k + 1);
  for (auto& h : x) h = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
  for (int j = 0; j < k; ++j) columns[j] = k - 1 - j;
  std::vector<uint8_t> packed;
  for (int i = 0; i < n; ++i) {
    const int r = bench ? i : n - 1 - i;
    constexpr int types[] = {kQ8_0, kF16, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kF32, kBF16, -1};
    const int type = mixed && r < 18 ? types[r % 9] : kQ8_0;
    const int width = type == kQ8_0 ? 32 : type == kF16 || type == kF32 || type == kBF16 ? 1 : 256;
    const int bytes = type == kQ8_0 ? 34 : type == kF32 ? 4 : width == 1 ? 2 : type == kQ4_K ? 144
                      : type == kQ5_K ? 176 : type == kQ6_K ? 210 : 136;
    if (mixed && r < 18) packed.push_back(0x9a);
    rows[2 * r] = mixed && r == 12 ? -1 : static_cast<int>(packed.size());
    rows[2 * r + 1] = type;
    const auto start = packed.size();
    packed.resize(start + k / width * bytes);
    for (int b = 0; b < k / width; ++b) {
      auto* p = packed.data() + start + b * bytes;
      for (int j = 0; j < bytes; ++j) p[j] = static_cast<uint8_t>(rng());
      const float d = (1024 + rng() % 1024) * (rng() & 1 ? 0x1p-22f : -0x1p-22f);
      if (type == kF32 || type == kBF16) {
        uint32_t u;
        std::memcpy(&u, &d, sizeof(u));
        if (type == kBF16) u >>= 16;
        std::memcpy(p, &u, bytes);
      } else {
        put_half(p + (type == kQ6_K ? 208 : 0), d);
        if (type == kQ4_K || type == kQ5_K) put_half(p + 2, d * 0.875f);
        if (type == kQ8_0) {
          p[2] = 0x80;
          p[33] = 0x7f;
        }
      }
    }
  }
  const std::size_t count = static_cast<std::size_t>(m) * n;
  Device<__half> dx(x, s), ref(count), out(count + 17);
  Device<int32_t> dr(rows, s), dc(columns, s);
  Device<uint8_t> dp(packed, s);
  // Do not depend on default stream synchronization for pageable H2D copies.
  CUDA(cudaStreamSynchronize(s));
  const auto* cols = permute ? dc.ptr : nullptr;
  const auto* a = dx.ptr + odd_x;
  const auto baseline = [&]() { return linear_exact_tiled(a, dp.ptr, dr.ptr, cols, m, n, k, ref.ptr, s); };
  CUDA(linear(a, dp.ptr, dr.ptr, cols, m, n, k, ref.ptr, s));
  const auto expected = ref.read(s);
  CUDA(baseline());
  const auto base_out = ref.read(s);
  if (std::memcmp(base_out.data(), expected.data(), count * 2)) {
    throw std::runtime_error("original tiled kernel failed reference parity");
  }
  const int runs = m >= 4096 ? 3 : 8;
  const float base = bench ? elapsed(s, baseline, runs) : 0.f;
  constexpr const char* names[] = {"auto", "panel", "wide", "tall", "wide64", "tall64"};
  for (int mode = bench ? 1 : 0; mode <= 5; ++mode) {
    const auto run = [&]() {
      return linear_exact_q8(a, dp.ptr, dr.ptr, cols, m, n, k, out.ptr, s,
                             static_cast<ExactQ8Mode>(mode));
    };
    CUDA(cudaMemsetAsync(out.ptr, 0x5b, out.size * sizeof(__half), s));
    CUDA(run());
    const auto got = out.read(s);
    for (std::size_t i = 0; i < got.size(); ++i) {
      const unsigned want = i < count ? bits(expected[i]) : 0x5b5b;
      if (bits(got[i]) != want) {
        std::fprintf(stderr, "mode=%s M=%d N=%d K=%d token=%zu row=%zu %04x != %04x\n",
                     names[mode], m, n, k, i / n, i % n, bits(got[i]), want);
        throw std::runtime_error("FP16 bits or output guard differ");
      }
    }
    if (bench) {
      const float ms = elapsed(s, run, runs);
      std::printf("M=%d N=%d K=%d mode=%d:%-6s bits=equal tiled=%.4f ms q8=%.4f ms "
                  "speedup=%.3fx TFLOP/s=%.3f\n", m, n, k, mode, names[mode], base, ms,
                  base / ms, 2.0 * m * n * k / ms * 1.e-9);
      std::fflush(stdout);
    }
  }
  if (packed != dp.read(s)) throw std::runtime_error("packed weights modified");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool bench = argc >= 2 && std::string(argv[1]) == "--bench";
    if (argc != 1 && (!bench || argc > 3)) throw std::runtime_error("usage: [--bench [tokens]]");
    const int m = argc == 3 ? std::stoi(argv[2]) : 512;
    if (m < 16 || m > 8192) throw std::runtime_error("tokens must be in [16,8192]");
    const Stream stream;
    const auto s = stream.s;
    evaluate(s, 273, 67, 256);
    evaluate(s, 33, 31, 8192);
    evaluate(s, 17, 37, 2048, false, true);
    evaluate(s, 259, 81, 512, false, true);
    evaluate(s, 39, 33, 256, false, false, true);
    evaluate(s, 97, 17, 512, false, false, false, true);
    evaluate(s, 7, 17, 96);
    std::puts("PASS: all Q8 schedules match linear and exact_tiled bitwise");
    if (bench) {
      evaluate(s, m, 6176, 2048, true);
      evaluate(s, m, 260, 8192, true);
      evaluate(s, m, 8192, 256, true);
      evaluate(s, m, 2048, 2048, true);
      evaluate(s, m, 512, 2048, true);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
