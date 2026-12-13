// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -arch=sm_70 -std=c++17 -Icpp/gguf_native tests/cpp/q8_direct_v2_test.cu
//   cpp/gguf_native/{q8_direct_v2,gguf_decode_fast}.cu -o q8_direct_v2_test
// g++ -O3 -std=c++17 -x c++ -DQ8_CPU_ONLY -I/usr/local/cuda/include
//   -Icpp/gguf_native tests/cpp/q8_direct_v2_test.cu -o q8_direct_cpu

#include "gguf_decode_fast.h"
#include "gguf_kernels.h"
#include "q8_direct_v2.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;
constexpr int kK = 2048, kRow = 64 * 34;

struct Generator {
  uint32_t state;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  void fill(__half* x, uint8_t* p, int n) {
    for (int i = 0; i < kK; ++i) {
      x[i] = __float2half_rn((int(next() % 8192) - 4096) * 0x1p-11f);
    }
    for (int b = 0; b < n * 64; ++b, p += 34) {
      // Include signed, zero and subnormal scales and the entire s8 range.
      const uint16_t d = (next() & 0x8fff);
      p[0] = d;
      p[1] = d >> 8;
      for (int i = 2; i < 34; i += 4) {
        const uint32_t q = next();
        std::memcpy(p + i, &q, 4);
      }
    }
  }
};

float half_value(unsigned d) { return __half2float(__ushort_as_half(uint16_t(d))); }

float reference(const __half* x, const uint8_t* p) {
  float a[32] = {};
  for (int b = 0; b < 64; ++b, p += 34) {
    const float d = half_value(p[0] | (p[1] << 8));
    for (int i = 0; i < 32; ++i) {
      a[i] = std::fma(d * int8_t(p[i + 2]), __half2float(x[b * 32 + i]), a[i]);
    }
  }
  for (int d = 16; d; d >>= 1) {
    for (int i = 0; i < d; ++i) a[i] += a[i + d];
  }
  return a[0];
}

// Emulate the 17-word split and both halves of the register reduction on CPU.
// Compare at FP32, before the final rounding can hide any arithmetic change.
float model(const __half* x, const uint8_t* p, int lanes) {
  float a[32][4] = {};
  const int width = 32 / lanes;
  for (int b = 0; b < 64; b += 2, p += 68) {
    uint32_t w[17];
    std::memcpy(w, p, sizeof(w));
    const float scale[2] = {half_value(w[0]), half_value(w[8] >> 16)};
    for (int t = 0; t < lanes; ++t) {
      for (int j = 0; j < width; ++j) {
        const int c = t * width + j, l = c / 4;
        const unsigned q[2] = {(w[l] >> 16) | (w[l + 1] << 16), w[l + 9]};
        for (int i = 0; i < 2; ++i) {
          const int8_t v = q[i] >> ((c % 4) * 8);
          a[t][j] = std::fma(scale[i] * v, __half2float(x[(b + i) * 32 + c]), a[t][j]);
        }
      }
    }
  }
  for (int d = lanes / 2; d; d >>= 1) {
    for (int t = 0; t < d; ++t) {
      for (int j = 0; j < width; ++j) a[t][j] += a[t + d][j];
    }
  }
  for (int d = width / 2; d; d >>= 1) {
    for (int j = 0; j < d; ++j) a[0][j] += a[0][j + d];
  }
  return a[0][0];
}

int cpu_check() {
  Generator gen{0x12345678};
  __half x[kK];
  uint8_t p[kRow];
  for (int r = 0; r < 1024; ++r) {
    gen.fill(x, p, 1);
    const float ref = reference(x, p);
    for (int lanes : {8, 16, 32}) {
      const float got = model(x, p, lanes);
      if (std::memcmp(&ref, &got, sizeof(float))) {
        std::fprintf(stderr, "CPU mismatch row=%d lanes=%d\n", r, lanes);
        return 2;
      }
    }
  }
  std::puts("CPU 1024 rows x 2048: 17-word unpack + 8/16/32-lane tree FP32=equal");
  return 0;
}

#ifndef Q8_CPU_ONLY
#define CHECK(expr) do { const auto rc = (expr); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #expr, cudaGetErrorString(rc)); std::exit(1); \
} } while (0)

const char* const names[] = {"baseline", "warp16", "warp64", "pair8", "pair16", "quad4",
                             "quad8", "shuffle4", "shuffle8", "staged4", "staged8"};

struct Trial {
  int mode, threads;
  cudaGraphExec_t exec = nullptr;
  std::vector<float> samples;
};

void bench(int n, bool sweep, bool check_only, cudaStream_t s) {
  const bool mixed = n == 23;
  // At least 8 MiB of distinct packed weights even on the smallest timed
  // shape. The 258 MiB vocabulary shard already dwarfs L2 by itself.
  const int copies = mixed || n == 124160 ? 1 : 8;
  const int repeats = n == 124160 ? 4 : 24;
  const size_t bytes = size_t(n) * kRow;
  std::vector<int32_t> rows(n * 2);
  std::vector<uint8_t> weights(bytes * copies);
  std::vector<__half> inputs(kK * copies);
  Generator gen{unsigned(n + 4451)};
  for (int i = 0; i < copies; ++i) {
    gen.fill(inputs.data() + i * kK, weights.data() + i * bytes, n);
  }
  for (int r = 0; r < n; ++r) {
    rows[2 * r] = (n - 1 - r) * kRow;
    rows[2 * r + 1] = kQ8_0;
  }
  if (mixed) {
    // Offset inversion, odd and 2-mod-4 positions, all row types, invalid
    // descriptors and a tail warp. The buffer has room for a full F32 row.
    rows[0] = 3;
    rows[2] = 2;
    int r = 4;
    for (int type : {kF16, kF32, kBF16, kQ4_K, kQ5_K, kIQ4_XS, kQ6_K}) {
      rows[2 * r] = 1;
      rows[2 * r++ + 1] = type;
    }
    // Limit the exponent range for scalar float data and mixed scales.
    for (int j = 1; j < 1 + kK * 4; ++j) weights[j] &= 0x3f;
    rows[24] = -1;
    rows[27] = 12345;
  }

  __half *x, *out;
  uint8_t* packed;
  int32_t* desc;
  const size_t out_bytes = size_t(n) * copies * 2;
  CHECK(cudaMalloc(&x, inputs.size() * 2));
  CHECK(cudaMalloc(&packed, weights.size()));
  CHECK(cudaMalloc(&out, out_bytes));
  CHECK(cudaMalloc(&desc, rows.size() * 4));
  CHECK(cudaMemcpyAsync(x, inputs.data(), inputs.size() * 2, cudaMemcpyHostToDevice, s));
  CHECK(cudaMemcpyAsync(packed, weights.data(), weights.size(), cudaMemcpyHostToDevice, s));
  CHECK(cudaMemcpyAsync(desc, rows.data(), rows.size() * 4, cudaMemcpyHostToDevice, s));
  std::vector<Trial> trials{{0, 128}};
  for (int m = 1; m <= 10; ++m) {
    if (!sweep && !mixed && n > 2048 && (m <= 2 || m >= 9)) continue;
    trials.push_back({m, m == 10 ? 256 : 128});
    if (sweep && m <= 8 && !mixed) {
      trials.push_back({m, 64});
      trials.push_back({m, 256});
    }
  }

  std::vector<uint16_t> ref(n * copies), got(n * copies);
  for (auto& t : trials) {
    const auto run = [&]() {
      for (int i = 0; i < copies; ++i) {
        if (!t.mode) {
          CHECK(decode_fast(x + i * kK, packed + i * bytes, desc, n, kK, out + i * n, s,
                            n == 512 ? DecodeFastMode::kExactWarp : DecodeFastMode::kExactPair));
        } else {
          CHECK(q8_direct_v2(x + i * kK, packed + i * bytes, desc, n, kK, out + i * n, s,
                             static_cast<Q8DirectMode>(t.mode), t.threads));
        }
      }
    };
    CHECK(cudaMemsetAsync(out, t.mode ? 0x39 : 0x51, out_bytes, s));
    run();
    CHECK(cudaMemcpyAsync(got.data(), out, out_bytes, cudaMemcpyDeviceToHost, s));
    CHECK(cudaStreamSynchronize(s));
    if (!t.mode) {
      ref = got;
      // Spot-check against an independent CPU implementation, including
      // reversed row descriptors in every rotating matrix.
      if (!mixed) {
        for (int i = 0; i < copies; ++i) {
          for (int r : {0, 1, n / 3, n / 2, n - 1}) {
            const float y = reference(inputs.data() + i * kK,
                                      weights.data() + i * bytes + rows[2 * r]);
            if (__half_as_ushort(__float2half_rn(y)) != ref[i * n + r]) {
              std::fprintf(stderr, "CPU/GPU mismatch N=%d copy=%d row=%d\n", n, i, r);
              std::exit(2);
            }
          }
        }
      }
    } else if (ref != got) {
      const auto j = std::mismatch(ref.begin(), ref.end(), got.begin()).first - ref.begin();
      std::fprintf(stderr, "N=%d mode=%s CTA=%d i=%td ref=%04x got=%04x\n",
                   n, names[t.mode], t.threads, j, unsigned(ref[j]), unsigned(got[j]));
      std::exit(2);
    }
    if (mixed || check_only) continue;
    cudaGraph_t graph;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    run();
    CHECK(cudaStreamEndCapture(s, &graph));
    CHECK(cudaGraphInstantiate(&t.exec, graph, nullptr, nullptr, 0));
    CHECK(cudaGraphDestroy(graph));
    CHECK(cudaGraphLaunch(t.exec, s));
  }
  std::printf("N=%d K=2048 copies=%d variants=%zu %s FP16=equal\n", n, copies,
              trials.size() - 1, mixed ? "mixed+tail" : "Q8_0");
  if (!mixed && !check_only) {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    // Rotate trial order so the baseline is not always measured first.
    for (int i = 0; i < 5; ++i) {
      for (size_t j = 0; j < trials.size(); ++j) {
        Trial& t = trials[(j + i * 3) % trials.size()];
        CHECK(cudaGraphLaunch(t.exec, s));
        CHECK(cudaEventRecord(a, s));
        for (int r = 0; r < repeats; ++r) CHECK(cudaGraphLaunch(t.exec, s));
        CHECK(cudaEventRecord(b, s));
        CHECK(cudaEventSynchronize(b));
        float ms;
        CHECK(cudaEventElapsedTime(&ms, a, b));
        t.samples.push_back(ms * 1000.f / (repeats * copies));
      }
    }
    Trial* best = &trials.front();
    for (auto& t : trials) {
      std::sort(t.samples.begin(), t.samples.end());
      const float us = t.samples[2];
      std::printf("N=%d mode=%d:%s CTA=%d us=%.3f speedup=%.3f GB/s=%.1f FP16=equal\n",
                  n, t.mode, names[t.mode], t.threads, us, trials[0].samples[2] / us,
                  bytes / (1000.0 * us));
      if (us < best->samples[2]) best = &t;
      CHECK(cudaGraphExecDestroy(t.exec));
    }
    std::printf("BEST N=%d mode=%d:%s CTA=%d baseline_us=%.3f us=%.3f delta_us=%.3f\n",
                n, best->mode, names[best->mode], best->threads, trials[0].samples[2],
                best->samples[2], trials[0].samples[2] - best->samples[2]);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
  }
  std::fflush(stdout);
  CHECK(cudaFree(desc));
  CHECK(cudaFree(out));
  CHECK(cudaFree(packed));
  CHECK(cudaFree(x));
}
#endif
}  // namespace

#ifdef Q8_CPU_ONLY
int main() { return cpu_check(); }
#else
int main(int argc, char** argv) {
  bool sweep = false, check_only = false;
  int shape = 0;
  for (int i = 1; i < argc; ++i) {
    if (!std::strcmp(argv[i], "--cpu")) return cpu_check();
    if (!std::strcmp(argv[i], "--sweep")) sweep = true;
    else if (!std::strcmp(argv[i], "--check")) check_only = true;
    else if (!std::strncmp(argv[i], "--n=", 4)) {
      shape = std::atoi(argv[i] + 4);
      if (shape != 512 && shape != 2048 && shape != 4608 && shape != 6176 && shape != 124160) {
        std::fprintf(stderr, "Expected --n=512|2048|4608|6176|124160\n");
        return 1;
      }
    } else {
      std::fprintf(stderr, "Usage: %s [--cpu] [--sweep] [--check] [--n=N]\n", argv[0]);
      return 1;
    }
  }
  cudaStream_t s;
  CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  bench(23, sweep, true, s);
  for (int n : {512, 2048, 4608, 6176, 124160}) {
    if (!shape || shape == n) bench(n, sweep, check_only, s);
  }
  CHECK(cudaStreamDestroy(s));
}
#endif
