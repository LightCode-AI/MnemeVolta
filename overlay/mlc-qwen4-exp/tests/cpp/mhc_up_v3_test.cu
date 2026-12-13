// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/mhc_up_v3_test.cu \
//   cpp/gguf_native/gguf_kernels.cu -o mhc_up_v3_test
// Include, do not also link, the baseline TU. Works before and after integration.
#include "mhc_mix_fast.cu"
namespace mlc::llm::gguf_native {
namespace {
#include "mhc_up_v3.cuh"
}  // namespace
}  // namespace mlc::llm::gguf_native

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;

#define CHECK(op)                                                                             \
  do {                                                                                        \
    const cudaError_t rc = (op);                                                              \
    if (rc != cudaSuccess) {                                                                  \
      std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #op, cudaGetErrorString(rc));          \
      std::exit(1);                                                                           \
    }                                                                                         \
  } while (0)

constexpr int kN = 2048, kR = 4 * kN, kK = 256;
constexpr int kModes = kMhcUpV3Variants + 1;

template <class T>
T* upload(const std::vector<T>& v, cudaStream_t stream) {
  T* d;
  CHECK(cudaMalloc(&d, v.size() * sizeof(T)));
  CHECK(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return d;
}

void test(bool mixed) {
  // Rotate 12 unrelated 2.125 MiB matrices, not one L2-resident weight buffer.
  const int copies = mixed ? 1 : 12;
  const int stride = mixed ? 1028 : 8 * 34;
  const int matrix = stride * kR;
  std::vector<uint8_t> packed(copies * matrix);
  std::vector<__half> act(copies * kK + 1), norm(copies * kR);
  std::vector<int32_t> rows(2 * copies * kR + 1), cols(kK);
  std::mt19937 rng(12321);
  auto noise = [&]() { return (int(rng() % 16384) - 8192) / 8192.f; };
  for (int i = 0; i < kK; ++i) cols[i] = (17 * i + 41) % kK;
  for (auto& h : act) h = __float2half_rn(noise() * 2.f);
  for (auto& h : norm) h = __float2half_rn(noise() * 3.f);
  for (auto& b : packed) b = uint8_t(rng());
  for (int t = 0; t < copies; ++t) {
    for (int r = 0; r < kR; ++r) {
      // Cover all 16 fast/cold masks within individual warps. Test Q8 rows
      // at offsets 1/2/3 as well as non-Q8, invalid IDs and invalid offsets.
      const bool cold = mixed && !((r & 15) & (1 << (r / kN)));
      constexpr int types[] = {kQ8_0, kQ8_0, kQ8_0, kF16, kBF16, kF32,
                               kQ4_K, kQ5_K, kQ6_K, kIQ4_XS};
      const int index = (r / 16) % 10;
      const int type = cold ? types[index] : kQ8_0;
      const int slot = mixed ? (r * 77 + 41) % kR : (r + 23 * t) % kR;
      const int offset = slot * stride + (cold ? 1 + index % 3 : 0);
      rows[2 * (t * kR + r)] = offset;
      rows[2 * (t * kR + r) + 1] = type;
      uint8_t* p = packed.data() + t * matrix + offset;
      auto store_half = [&](int pos, float f) {
        const __half b = __float2half_rn(f);
        std::memcpy(p + pos, &b, sizeof(b));
      };
      if (type == kQ8_0) {
        constexpr float ranges[] = {0x1p-16f, 0x1p-10f, 0x1p-9f, 0x1p-5f};
        for (int i = 0; i < 8; ++i) store_half(i * 34, noise() * ranges[(r / 8 + t) % 4]);
      } else if (type == kF16 || type == kBF16 || type == kF32) {
        for (int i = 0; i < kK; ++i) {
          const float v = noise() * .125f;
          if (type == kF16) store_half(i * 2, v);
          if (type == kBF16) std::memcpy(p + i * 2, reinterpret_cast<const uint8_t*>(&v) + 2, 2);
          if (type == kF32) std::memcpy(p + i * 4, &v, 4);
        }
      } else {
        store_half(type == kQ6_K ? 208 : 0, noise() * 0x1p-13f);
        if (type == kQ4_K || type == kQ5_K) store_half(2, noise() * 0x1p-10f);
      }
    }
  }
  if (mixed) {
    rows[26] = -1;
    rows[39] = 999;
  }

  cudaStream_t s;
  CHECK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  auto *x = upload(act, s), *n = upload(norm, s);
  auto* w = upload(packed, s);
  auto *r = upload(rows, s), *c = upload(cols, s);
  __half* out;
  const size_t bytes = copies * kN * sizeof(__half);
  CHECK(cudaMalloc(&out, bytes));
  CHECK(cudaStreamSynchronize(s));
  std::vector<uint16_t> ref(copies * kN), got(copies * kN);

  auto check = [&](const char* label, const __half* a, const int32_t* desc, const int32_t* perm) {
    auto run = [&](int mode) {
      for (int t = 0; t < copies; ++t) {
        const auto* at = a + t * kK;
        const auto* nt = n + t * kR;
        const auto* wt = w + t * matrix;
        const auto* rt = desc + 2 * t * kR;
        auto* y = out + t * kN;
        if (mode < 0) {
          CHECK(mhc_up_mix(at, nt, wt, rt, perm, y, s));
        } else if (!mode) {
          CHECK((launch<8, true>(at, nt, wt, rt, perm, y, s, 128)));
        } else {
          CHECK(launch_up_v3(at, nt, wt, rt, perm, y, s, mode));
        }
      }
    };
    auto verify = [&](int mode) {
      CHECK(cudaMemcpyAsync(got.data(), out, bytes, cudaMemcpyDeviceToHost, s));
      CHECK(cudaStreamSynchronize(s));
      if (mode < 0) ref = got;
      for (size_t i = 0; i < ref.size(); ++i) {
        if (ref[i] != got[i] || (!mixed && (got[i] & 0x7c00) == 0x7c00)) {
          std::fprintf(stderr, "%s mode=%d copy=%zu feature=%zu ref=%04x got=%04x\n", label,
                       mode, i / kN, i % kN, unsigned(ref[i]), unsigned(got[i]));
          std::exit(2);
        }
      }
    };
    for (int mode = -1; mode < kModes; ++mode) {
      CHECK(cudaMemsetAsync(out, mode < 0 ? 0x31 : 0x57, bytes, s));
      run(mode);
      verify(mode);
    }
    std::printf("check=%s copies=%d bits=equal native,UpMix<8,true>,v3:1..%d\n", label, copies,
                kMhcUpV3Variants);
    if (mixed) return;

    cudaEvent_t start, stop;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));
    cudaGraphExec_t exec[kModes];
    for (int mode = 0; mode < kModes; ++mode) {
      cudaGraph_t graph;
      CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      run(mode);
      CHECK(cudaStreamEndCapture(s, &graph));
      std::vector<cudaGraphNode_t> nodes(copies);
      size_t count = 0;
      CHECK(cudaGraphGetNodes(graph, nullptr, &count));
      if (count != nodes.size()) std::exit(3);
      CHECK(cudaGraphGetNodes(graph, nodes.data(), &count));
      for (const auto node : nodes) {
        cudaKernelNodeParams p{};
        CHECK(cudaGraphKernelNodeGetParams(node, &p));
        const bool baseline = p.func == reinterpret_cast<void*>(UpMix<8, true>);
        if (baseline != (mode == 0) || p.gridDim.x * p.blockDim.x != 32 * kN) {
          std::fprintf(stderr, "unexpected kernel or grid for mode %d\n", mode);
          std::exit(3);
        }
      }
      CHECK(cudaGraphInstantiate(&exec[mode], graph, nullptr, nullptr, 0));
      CHECK(cudaGraphDestroy(graph));
      CHECK(cudaMemsetAsync(out, 0x29, bytes, s));
      for (int j = 0; j < 5; ++j) CHECK(cudaGraphLaunch(exec[mode], s));
      verify(mode);
    }
    // Interleave variants so clock changes affect the baseline as well.
    constexpr int rounds = 9, repeats = 32;
    std::array<float, rounds> times[kModes];
    for (int j = 0; j < rounds; ++j) {
      for (int i = 0; i < kModes; ++i) {
        const int mode = (j + i) % kModes;
        CHECK(cudaEventRecord(start, s));
        for (int it = 0; it < repeats; ++it) CHECK(cudaGraphLaunch(exec[mode], s));
        CHECK(cudaEventRecord(stop, s));
        CHECK(cudaEventSynchronize(stop));
        float elapsed;
        CHECK(cudaEventElapsedTime(&elapsed, start, stop));
        times[mode][j] = 1000.f * elapsed / (copies * repeats);
        if (j == rounds - 1) verify(mode);
      }
    }
    constexpr int mid = rounds / 2;
    int best = 0;
    for (int mode = 0; mode < kModes; ++mode) {
      CHECK(cudaGraphExecDestroy(exec[mode]));
      auto& us = times[mode];
      std::sort(us.begin(), us.end());
      std::printf("variant=%d rotating=%d median_us=%.3f min=%.3f max=%.3f speedup=%.3fx\n",
                  mode, copies, us[mid], us.front(), us.back(), times[0][mid] / us[mid]);
      if (us[mid] < times[best][mid]) best = mode;
    }
    std::printf("best_variant=%d baseline_us=%.3f median_us=%.3f\n", best, times[0][mid],
                times[best][mid]);
    CHECK(cudaEventDestroy(start));
    CHECK(cudaEventDestroy(stop));
  };
  if (mixed) {
    check("mixed+odd+invalid", x, r, nullptr);
    check("columns", x, r, c);
    check("unaligned-act", x + 1, r, nullptr);
    CHECK(cudaMemcpyAsync(r + 1, rows.data(), 2 * kR * sizeof(int32_t), cudaMemcpyHostToDevice, s));
    check("unaligned-rows", x, r + 1, nullptr);
  } else {
    check("Q8_0", x, r, nullptr);
  }
  CHECK(cudaFree(out));
  CHECK(cudaFree(c));
  CHECK(cudaFree(r));
  CHECK(cudaFree(w));
  CHECK(cudaFree(n));
  CHECK(cudaFree(x));
  CHECK(cudaStreamDestroy(s));
}
}  // namespace

int main() {
  test(true);
  test(false);
  return 0;
}
