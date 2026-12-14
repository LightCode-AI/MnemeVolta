// SPDX-License-Identifier: Apache-2.0
// From the overlay root, with the CUDA toolkit:
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/q8fast_test.cu cpp/gguf_native/{q8fast,q8_direct_v2,gguf_decode_fast}.cu -o q8fast_test
// CPU arithmetic check only (no CUDA runtime):
// g++ -O3 -std=c++17 -x c++ -DQ8_CPU_ONLY -I"$CUDA_HOME/include" tests/cpp/q8fast_test.cu -o q8fast_cpu

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifndef Q8_CPU_ONLY
#include <cuda_runtime.h>

#include "gguf_decode_fast.h"
#include "gguf_kernels.h"
#include "q8_direct_v2.h"
#include "q8fast.h"
#endif

namespace {
constexpr int K = 2048, blocks = K / 32, row_bytes = blocks * 34;

// Bit casts in older CUDA headers are device-only.
__half from_bits(uint16_t bits) { return __half_raw{bits}; }

struct Generator {
  uint32_t state;
  uint32_t next() {
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state;
  }
  void activations(__half* x) {
    for (int i = 0; i < K; ++i) x[i] = __float2half_rn((int(next() % 8192) - 4096) / 2048.f);
    x[0] = from_bits(1);
    x[1] = from_bits(0x8000);
  }
  void weights(uint8_t* p, int n) {
    for (int b = 0; b < n * blocks; ++b, p += 34) {
      // Signed finite scales including zero and subnormals; all 256 quant codes.
      const unsigned s = next();
      const uint16_t scale = (s & 0x8000u) | (s % 0x2800u);
      std::memcpy(p, &scale, 2);
      for (int j = 2; j < 34; j += 4) {
        const uint32_t w = next();
        std::memcpy(p + j, &w, 4);
      }
    }
  }
};

float reference(const __half* x, const uint8_t* p) {
  float a[32] = {};
  for (int b = 0; b < blocks; ++b, p += 34) {
    const float s = __half2float(from_bits(p[0] | (p[1] << 8)));
    for (int i = 0; i < 32; ++i) {
      a[i] = std::fma(s * int8_t(p[2 + i]), __half2float(x[32 * b + i]), a[i]);
    }
  }
  for (int d = 16; d; d >>= 1) {
    for (int i = 0; i < d; ++i) a[i] += a[i + d];
  }
  return a[0];
}

// Emulate plane loads, offset-binary conversion and the split reduction tree.
// Compare before FP16 rounding, which could otherwise hide arithmetic changes.
float model(const __half* x, const uint8_t* q, const uint16_t* scales, int lanes) {
  const int width = 32 / lanes;
  float a[32][4] = {};
  for (int b = 0; b < blocks; b += 4) {
    uint64_t d;
    std::memcpy(&d, scales + b, 8);
    for (int i = 0; i < 4; ++i) {
      const float s = __half2float(from_bits(uint16_t(d >> (16 * i))));
      for (int t = 0; t < lanes; ++t) {
        const int pos = (b + i) * 32 + t * width;
        unsigned w = 0;
        std::memcpy(&w, q + pos, width);
        for (int j = 0; j < width; ++j) {
          const unsigned bits = 0x4b000000u | (((w ^ 0x80808080u) >> (8 * j)) & 255u);
          float v;
          std::memcpy(&v, &bits, 4);
          a[t][j] = std::fma(s * (v - 8388736.f), __half2float(x[pos + j]), a[t][j]);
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

void cpu_check() {
  Generator gen{0xacb13571};
  __half x[K];
  uint8_t native[row_bytes], q[K];
  uint16_t scales[blocks];
  for (int r = 0; r < 1024; ++r) {
    gen.activations(x);
    gen.weights(native, 1);
    for (int b = 0; b < blocks; ++b) {
      std::memcpy(scales + b, native + 34 * b, 2);
      std::memcpy(q + 32 * b, native + 34 * b + 2, 32);
    }
    const float ref = reference(x, native);
    for (int lanes : {8, 16, 32}) {
      const float got = model(x, q, scales, lanes);
      if (std::memcmp(&got, &ref, sizeof(float))) {
        std::fprintf(stderr, "CPU mismatch row=%d lanes=%d ref=%a got=%a\n", r, lanes, ref, got);
        std::exit(2);
      }
    }
  }
  std::puts("CPU 1024x2048 planes + offset binary + 8/16/32-lane reductions FP32=equal");
}

#ifndef Q8_CPU_ONLY
using namespace mlc::llm::gguf_native;
#define CHECK(call) do { const auto rc = (call); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); std::exit(1); \
} } while (0)

void gpu_check(int n, cudaStream_t stream) {
  const size_t bytes = size_t(n) * row_bytes;
  std::vector<uint8_t> weights(bytes);
  std::vector<int32_t> rows(2 * n);
  Generator gen{unsigned(0x12345678 + n)};
  gen.weights(weights.data(), n);
  for (int r = 0; r < n; ++r) {
    rows[2 * r] = r * row_bytes;
    rows[2 * r + 1] = kQ8_0;
  }
  std::swap(rows[0], rows[2 * (n - 1)]);  // Include a non-identity row mapping.

  // Separate outputs for native, generic repacked, default and each explicit mode.
  std::vector<uint16_t> result((kQ8FastModes + 3) * n);
  const size_t out_bytes = result.size() * sizeof(uint16_t);
  __half input[K];
  uint8_t *native, *soa;
  __half *x, *out;
  int32_t* desc;
  CHECK(cudaMalloc(&native, bytes));
  CHECK(cudaMalloc(&soa, bytes));
  CHECK(cudaMalloc(&x, sizeof(input)));
  CHECK(cudaMalloc(&out, out_bytes));
  CHECK(cudaMalloc(&desc, rows.size() * sizeof(int32_t)));
  CHECK(cudaMemcpyAsync(native, weights.data(), bytes, cudaMemcpyHostToDevice, stream));
  CHECK(cudaMemcpyAsync(desc, rows.data(), rows.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
  CHECK(decode_fast_q8_repack(native, desc, n, K, soa, bytes, stream));
  CHECK(cudaStreamSynchronize(stream));

  if (q8fast(x + 1, soa, n, K, out, stream) != cudaErrorInvalidValue ||
      q8fast(x, soa + 4, n, K, out, stream) != cudaErrorInvalidValue ||
      q8fast(x, soa, n - 1, K, out, stream) != cudaErrorInvalidValue ||
      q8fast(x, soa, n, K / 2, out, stream) != cudaErrorInvalidValue ||
      q8fast(x, soa, n, K, out, stream, -1) != cudaErrorInvalidValue ||
      q8fast(x, soa, n, K, out, stream, kQ8FastModes + 1) != cudaErrorInvalidValue) {
    std::fprintf(stderr, "N=%d: invalid arguments accepted\n", n);
    std::exit(2);
  }

  const auto direct = n == 2048 ? Q8DirectMode::kPair16 :
                      n == 6176 ? Q8DirectMode::kShuffle4 : Q8DirectMode::kPair8;
  const int threads = n == 2048 || n == 4608 ? 64 : 128;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  CHECK(q8_direct_v2(x, native, desc, n, K, out, stream, direct, threads));
  CHECK(decode_fast_repacked(x, native, desc, n, K, soa, bytes, out + n, stream));
  for (int mode = 0; mode <= kQ8FastModes; ++mode) {
    CHECK(q8fast(x, soa, n, K, out + (mode + 2) * n, stream, mode));
  }
  CHECK(cudaStreamEndCapture(stream, &graph));
  CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CHECK(cudaGraphDestroy(graph));

  for (int replay = 0; replay < 2; ++replay) {
    gen.activations(input);
    CHECK(cudaMemcpyAsync(x, input, sizeof(input), cudaMemcpyHostToDevice, stream));
    CHECK(cudaMemsetAsync(out, 0xff, out_bytes, stream));
    CHECK(cudaGraphLaunch(exec, stream));
    CHECK(cudaMemcpyAsync(result.data(), out, out_bytes, cudaMemcpyDeviceToHost, stream));
    CHECK(cudaStreamSynchronize(stream));
    for (int r : {0, 1, n / 3, n / 2, n - 1}) {
      const __half_raw y = __float2half_rn(reference(input, weights.data() + rows[2 * r]));
      if (y.x != result[r]) {
        std::fprintf(stderr, "CPU/direct mismatch N=%d replay=%d row=%d\n", n, replay, r);
        std::exit(2);
      }
    }
    for (int mode = -1; mode <= kQ8FastModes; ++mode) {
      const auto* got = result.data() + (mode + 2) * n;
      for (int r = 0; r < n; ++r) {
        if (result[r] != got[r]) {
          std::fprintf(stderr, "N=%d replay=%d %s mode=%d row=%d ref=%04x got=%04x\n",
                       n, replay, mode < 0 ? "repacked" : "q8fast", mode, r,
                       unsigned(result[r]), unsigned(got[r]));
          std::exit(2);
        }
      }
    }
  }
  CHECK(cudaGraphExecDestroy(exec));
  CHECK(cudaFree(desc));
  CHECK(cudaFree(out));
  CHECK(cudaFree(x));
  CHECK(cudaFree(soa));
  CHECK(cudaFree(native));
  std::printf("N=%d K=%d modes=0..%d graph replays=2 FP16=equal\n", n, K, kQ8FastModes);
}
#endif
}  // namespace

int main() {
  cpu_check();
#ifndef Q8_CPU_ONLY
  cudaStream_t stream;
  CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  for (int n : {6176, 2048, 4608, 124160}) gpu_check(n, stream);
  CHECK(cudaStreamDestroy(stream));
#endif
}
