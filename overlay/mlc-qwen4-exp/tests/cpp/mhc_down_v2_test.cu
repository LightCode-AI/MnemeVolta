// SPDX-License-Identifier: Apache-2.0
// Build as ONE TU from the project root (no model, TVM or cuBLAS needed):
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/mhc_down_v2_test.cu -o /tmp/mhc_down_v2_test
// /tmp/mhc_down_v2_test [repeats=32 [trials=5 [variant=0 (all)]]]
// CPU-only check (does not link or load the CUDA runtime):
// g++ -x c++ -DMHC_CPU_ONLY -std=c++17 -O2 -I/usr/local/cuda/include tests/cpp/mhc_down_v2_test.cu -o /tmp/mhc_down_v2_cpu
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include <cuda_fp16.h>
#ifndef MHC_CPU_ONLY
#include "gguf_kernels.cu"
#include "mhc_down_v2.cu"
using namespace mlc::llm::gguf_native;
#endif

namespace {
constexpr int kN = 260, kK = 8192, kBytes = kK / 32 * 34;
constexpr int kCopies = 16;  // 34.5 MiB rotating weights, well over V100 L2.

void Generate(std::vector<uint8_t>& w, std::vector<__half>& x) {
  std::mt19937 gen(471);
  for (size_t i = 0; i < w.size(); i += 34) {
    const float scale = float(int(gen() % 4096) - 2048) * 0x1p-21f;
    const unsigned bits = __half_as_ushort(__float2half_rn(scale));
    w[i] = bits;
    w[i + 1] = bits >> 8;
    for (int j = 2; j < 34; ++j) w[i + j] = gen();
  }
  for (auto& a : x) a = __float2half_rn(float(int(gen() % 8192) - 4096) * 0x1p-13f);
}

#ifdef MHC_CPU_ONLY
// Check the producer mapping and every lane's FP32 result *before* half
// rounding, not just final logits. This is not a GPU correctness claim.
void CheckHost() {
  std::vector<uint8_t> w(kN * kBytes);
  std::vector<__half> x(kK);
  Generate(w, x);
  for (int r = 0; r < kN; ++r) {
    const uint8_t* row = w.data() + r * kBytes;
    float expected[32] = {};
    for (int c = 0; c < kK; ++c) {
      const auto* b = row + (c / 32) * 34;
      const float d = __half2float(__ushort_as_half(b[0] | (unsigned(b[1]) << 8)));
      const int l = c % 32;
      expected[l] = std::fma(d * int8_t(b[2 + l]), __half2float(x[c]), expected[l]);
    }
    for (int groups : {32, 64}) for (int producers : {4, 8}) {
      float result[32] = {};
      for (int base = 0; base < 256; base += groups) {
        float weights[64 * 32], inputs[64 * 32];
        for (int t = 0; t < 32 * producers; ++t) {
          for (int j = 0; j < groups; j += 2 * producers) {
            const auto* b = row + (base + t / 16 + j) * 34;
            uint16_t bits, q;
            std::memcpy(&bits, b, 2);
            std::memcpy(&q, b + 2 + (t % 16) * 2, 2);
            for (int h = 0; h < 2; ++h) {
              const int i = (j * 16 + t) * 2 + h;
              weights[i] = __half2float(__ushort_as_half(bits)) * int8_t(q >> (h * 8));
              inputs[i] = __half2float(x[((base + j) * 16 + t) * 2 + h]);
            }
          }
        }
        for (int i = 0; i < groups * 32; ++i) {
          result[i % 32] = std::fma(weights[i], inputs[i], result[i % 32]);
        }
      }
      if (std::memcmp(expected, result, sizeof(result))) std::exit(2);
    }
  }
  std::puts("CPU producer mapping: 4 layouts x 260 rows x 32 FP32 lane bits equal");
}
#else
#define CHECK(op) do { const cudaError_t rc = (op); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(rc)); std::exit(1); } } while (0)

struct Test {
  uint8_t* w;
  int32_t *d, *perm;
  __half *x, *act, *raw;
  cudaStream_t stream;
  int only;
  static constexpr int stride = 264;
  static constexpr int total = stride * kCopies;

  explicit Test(int only) : only(only) {
    std::vector<uint8_t> weights(kCopies * kN * kBytes);
    std::vector<__half> input(kCopies * kK + 1);
    Generate(weights, input);
    std::vector<int32_t> columns(kK);
    for (int i = 0; i < kK; ++i) columns[i] = (i * 37 + 13) % kK;
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cudaMalloc(&w, weights.size()));
    CHECK(cudaMalloc(&x, input.size() * sizeof(__half)));
    CHECK(cudaMalloc(&d, (2 * kN + 1) * sizeof(int32_t)));
    CHECK(cudaMalloc(&perm, kK * sizeof(int32_t)));
    CHECK(cudaMalloc(&act, total * sizeof(__half)));
    CHECK(cudaMalloc(&raw, total * sizeof(__half)));
    CHECK(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(x, input.data(), input.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(perm, columns.data(), kK * sizeof(int32_t), cudaMemcpyHostToDevice));
    CHECK(cudaDeviceSynchronize());
  }
  ~Test() {
    CHECK(cudaStreamDestroy(stream));
    CHECK(cudaFree(w)); CHECK(cudaFree(x)); CHECK(cudaFree(d));
    CHECK(cudaFree(perm)); CHECK(cudaFree(act)); CHECK(cudaFree(raw));
  }

  void Descriptors(bool mixed, int shift) {
    std::vector<int32_t> rows(kN * 2);
    for (int i = 0; i < kN; ++i) {
      rows[i * 2] = i * kBytes;
      rows[i * 2 + 1] = kQ8_0;
    }
    if (mixed) {
      // Valid aligned/odd Q8_0 rows, a rearranged row, invalid IDs, and
      // each supported non-Q8 type. Reserve enough bytes even for F32.
      rows[0] = kBytes + 1;
      rows[2] = 57 * kBytes;
      rows[4] = -1;
      rows[7] = 999;
      int i = 4;
      for (int t : {kF32, kF16, kBF16, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS}) rows[2 * i++ + 1] = t;
      rows[2 * 259] = 2;
    }
    CHECK(cudaMemcpyAsync(d + shift, rows.data(), rows.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice, stream));
    CHECK(cudaStreamSynchronize(stream));
  }

  void Run(int variant, int n = kN, int copies = kCopies, bool permute = false,
           int dx = 0, int dd = 0) {
    for (int i = 0; i < copies; ++i) {
      auto* a = act + i * stride;
      auto* r = n == kN ? raw + i * stride : nullptr;
      auto* input = x + i * kK + dx;
      auto* packed = w + i * kN * kBytes;
      if (variant) {
        CHECK(mhc_down_v2(input, packed, d + dd, permute ? perm : nullptr, n, a, r, stream, variant));
      } else {
        // Explicitly launch the precise deployed baseline, independent of
        // environment variables and subsequent changes to the dispatcher.
        if (permute) project_wide_single<32, true, true><<<n, 32, 0, stream>>>(
            input, packed, d + dd, kK, a, r, perm);
        else staged_mhc<128, 8><<<n, 256, 0, stream>>>(input, packed, d + dd, kK, a, r, nullptr);
        CHECK(cudaGetLastError());
      }
    }
  }

  void Verify(const char* name, int n, bool mixed = false, bool permute = false,
              int dx = 0, int dd = 0) {
    Descriptors(mixed, dd);
    std::vector<uint16_t> want(total * 2), got(total * 2);
    for (int variant = 0; variant <= kMhcDownV2Variants; ++variant) {
      if (variant && only && variant != only) continue;
      CHECK(cudaMemsetAsync(act, 0x55, total * 2, stream));
      CHECK(cudaMemsetAsync(raw, 0xaa, total * 2, stream));
      Run(variant, n, mixed || permute || dx || dd ? 1 : kCopies, permute, dx, dd);
      CHECK(cudaMemcpyAsync(got.data(), act, total * 2, cudaMemcpyDeviceToHost, stream));
      CHECK(cudaMemcpyAsync(got.data() + total, raw, total * 2, cudaMemcpyDeviceToHost, stream));
      CHECK(cudaStreamSynchronize(stream));
      if (!variant) want = got;
      if (got != want) {
        const auto idx = std::mismatch(got.begin(), got.end(), want.begin()).first - got.begin();
        std::fprintf(stderr, "FAIL %s v=%d %s copy=%d row=%d expected=%04x got=%04x\n",
                     name, variant, idx < total ? "act" : "raw", int(idx % total / stride),
                     int(idx % stride), want[idx], got[idx]);
        std::exit(2);
      }
    }
    std::printf("check=%s n=%d bits=equal\n", name, n);
  }

  void Bench(int repeats, int trials) {
    Descriptors(false, 0);
    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start)); CHECK(cudaEventCreate(&stop));
    std::vector<std::vector<float>> times(kMhcDownV2Variants + 1);
    for (int t = 0; t < trials; ++t) {
      for (int i = 0; i <= kMhcDownV2Variants; ++i) {
        const int v = t % 2 ? kMhcDownV2Variants - i : i;
        if (v && only && v != only) continue;
        Run(v); Run(v);
        CHECK(cudaEventRecord(start, stream));
        for (int j = 0; j < repeats; ++j) Run(v);
        CHECK(cudaEventRecord(stop, stream));
        CHECK(cudaEventSynchronize(stop));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, start, stop));
        times[v].push_back(ms * 1000.f / (repeats * kCopies));
      }
    }
    CHECK(cudaEventDestroy(start)); CHECK(cudaEventDestroy(stop));
    int best = 0;
    for (int v = 0; v <= kMhcDownV2Variants; ++v) {
      if (times[v].empty()) continue;
      std::sort(times[v].begin(), times[v].end());
      const float med = times[v][trials / 2];
      if (med < times[best][trials / 2]) best = v;
      std::printf("variant=%d %s us_median=%.3f min=%.3f max=%.3f speedup=%.3fx\n",
                  v, v ? "v2    " : "staged", med, times[v].front(), times[v].back(),
                  times[0][trials / 2] / med);
    }
    std::printf("best_variant=%d n=260 rotating=%d us_median=%.3f\n", best, kCopies,
                times[best][trials / 2]);
  }
};
#endif
}  // namespace

int main(int argc, char** argv) {
#ifdef MHC_CPU_ONLY
  CheckHost();
#else
  const int repeats = argc > 1 ? std::atoi(argv[1]) : 32;
  const int trials = argc > 2 ? std::atoi(argv[2]) : 5;
  const int only = argc > 3 ? std::atoi(argv[3]) : 0;
  if (argc > 4 || repeats < 0 || repeats > 100000 || trials < 1 || trials > 101 ||
      only < 0 || only > kMhcDownV2Variants) return 64;
  Test test(only);
  test.Verify("all-q8", 260);
  test.Verify("all-q8", 256);
  test.Verify("mixed+odd+bad", 260, true);
  test.Verify("permuted", 260, false, true);
  test.Verify("unaligned-x", 260, false, false, 1);
  test.Verify("unaligned-desc", 260, false, false, 0, 1);
  if (repeats) test.Bench(repeats, trials);
#endif
}
