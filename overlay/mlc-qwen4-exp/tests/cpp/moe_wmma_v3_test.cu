// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/moe_wmma_v3_test.cu \
//   cpp/gguf_native/gguf_prefill.cu -o moe_wmma_v3_test
// No arguments: bit check. --bench [cycles=2] also times the rotating inputs.
// --cpu-only checks routing and tile coverage without a GPU.

// If integrated, guard the optional v3 dispatch in v2_mode with
// #ifndef MLC_WMMA_V3_TEST to retain the original auto reference here.
#define MLC_WMMA_V3_TEST 1
#include "moe_wmma_v2.cu"
#undef MLC_WMMA_V3_TEST
namespace mlc::llm::gguf_native {
#include "moe_wmma_v3.cuh"
}  // namespace mlc::llm::gguf_native

// Reuse v2's GGML test-data generator, CUDA RAII, timing and exact-bit guards.
// Keep the test's anonymous namespace out of global scope: nvcc assigns it
// the same generated name as v2's anonymous namespace in the device stubs.
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace test_v3 {
#define main moe_wmma_v2_test_main
#include "moe_wmma_v2_test.cu"
#undef main

namespace {
constexpr int kTokens = 512, kM = 8 * kTokens, kRotate = 3;
using Launch = decltype(&launch_v3<32, 256, true>);
struct Candidate {
  const char* name;
  Launch run;
};
constexpr Candidate kCandidates[] = {
    {"v2-auto", nullptr},
    {"s32k256", launch_v3<32, 256, false>},
    {"s64k128", launch_v3<64, 128, false>},
    {"d32k256", launch_v3<32, 256, true>},
    {"d64k128", launch_v3<64, 128, true>},
    {"d64k256", launch_v3<64, 256, true>},
};
constexpr int kNum = sizeof(kCandidates) / sizeof(kCandidates[0]);

// A rotation comprises the original v2 hot/empty route, a top-8 drawn without
// replacement, and a deliberately sharp boundary case (0, 8, 16, 17, 32, 33,
// 63, ...; the last expert has one token). Every route totals exactly 4096.
std::vector<int32_t> routes() {
  auto p = route(kTokens);
  std::mt19937 rng(83117);
  std::vector<int32_t> random(kE + 1), edge(kE + 1);
  for (int t = 0; t < kTokens; ++t) {
    bool used[kE] = {};
    for (int j = 0; j < 8; ++j) {
      int e;
      do {
        e = rng() % kE;
      } while (used[e]);
      used[e] = true;
      ++random[e + 1];
    }
  }
  constexpr int pattern[] = {0, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 1, 0, 2, 21, 1};
  for (int e = 0; e < kE; ++e) edge[e + 1] = pattern[e % 16];
  for (auto* v : {&random, &edge}) {
    std::partial_sum(v->begin(), v->end(), v->begin());
    require(v->back() == kM, "wrong routed row count");
    p.insert(p.end(), v->begin(), v->end());
  }
  return p;
}

void check_v3_schedule() {
  check_schedule();
  const auto p = routes();
  for (int i = 0; i < kRotate; ++i) {
    auto first = p.begin() + i * (kE + 1);
    check_route(std::vector<int32_t>(first, first + kE + 1));
  }
  for (int tn : {32, 64}) {
    const int wn = tn / 32, step = 8 * (8 / (2 * wn));
    for (int count = 1; count <= 32; ++count) {
      for (int remaining = count; remaining <= 40; ++remaining) {
        const int first = kM - remaining;
        int partial[2][32][2] = {};
        for (int warp = 0; warp < 8; ++warp) {
          const int wm = warp / (2 * wn) * 8;
          for (int tr = wm; tr < count; tr += step) {
            const int a = std::min(kM - 8, first + tr);
            for (int j = 0; j < 8; ++j) {
              auto& slot = partial[warp & 1][tr + j][warp / 2 % wn];
              require(!slot && a + j < kM, "overlapping warp or invalid direct A load");
              slot = a + j + 1;
            }
          }
        }
        for (int tr = 0; tr < count; ++tr) {
          const int src = tr + std::max(0, first + (tr & ~7) + 8 - kM);
          require(src < 32, "invalid epilogue load");
          for (int wk = 0; wk < 2; ++wk) {
            for (int j = 0; j < wn; ++j) {
              require(partial[wk][src][j] == first + tr + 1, "wrong direct A result row");
            }
          }
        }
      }
    }
  }
  std::puts("PASS CPU: V3 adaptive 8/16/24/32-row coverage, shifted tail and both K chains");
}

void trial(cudaStream_t s, int n, int format, int cycles) {
  const int k = n == 512 ? 2048 : 256;
  const int count = kM * n, allocated = count + 2 * kGuard;
  const auto ptr = routes();
  std::mt19937 rng(8712 + n + format);
  std::vector<int32_t> desc(kRotate * kE * n * 2);
  std::vector<uint8_t> packed;
  packed.reserve(static_cast<std::size_t>(kE) * n * k);
  constexpr int types[] = {kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kQ8_0, kF16, kBF16, kF32};
  for (int i = 0; i < kE * n; ++i) {
    const int c = i % n;
    int type = format;
    if (type < 0) {
      type = n == 512 ? (c < 256 ? kQ4_K : kIQ4_XS) : (c < 1024 ? kQ5_K : kQ6_K);
      if (format == kIrregular && c < 16) {
        type = types[c % 8];
        if (c % 3 == 0) packed.push_back(0xee);
      }
    }
    // Unique packed rows. Rotate expert IDs rather than duplicating hundreds
    // of MB; each projection alone is already many times larger than V100 L2.
    for (int r = 0; r < kRotate; ++r) {
      const int e = (i / n + r * 73) % kE;
      const int pos = 2 * ((r * kE + e) * n + c);
      desc[pos] = format == kIrregular && c == 3 ? -1 : static_cast<int32_t>(packed.size());
      desc[pos + 1] = format == kIrregular && c == 7 ? 12345 : type;
    }
    append_row(packed, type, k, rng);
  }
  std::vector<__half> x(kRotate * kM * k + 8);
  for (auto& v : x) v = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
  Device<__half> dx(x, s), ref(count), out(allocated);
  Device<uint8_t> data(packed, s);
  Device<int32_t> rows(desc, s), p(ptr, s), first(1);
  CUDA(cudaStreamSynchronize(s));
  auto run = [&](int mode, int rot, int bias = 0) {
    const auto* a = dx.ptr + rot * kM * k + bias;
    const auto* offsets = p.ptr + rot * (kE + 1);
    const auto* map = rows.ptr + rot * kE * n * 2;
    if (!mode) {
      return moe_group_prefill_v2_mode(a, offsets, data.ptr, map, nullptr, kM, kE, n, k,
                                        ref.ptr, s, MoeWmmaMode::kAuto);
    }
    return kCandidates[mode].run(a, offsets, data.ptr, map, kM, n, k, out.ptr + kGuard, s);
  };
  for (int rot = 0; rot < kRotate + (format == kIrregular); ++rot) {
    const int r = rot % kRotate, bias = rot == kRotate ? 8 : 0;
    CUDA(cudaMemsetAsync(ref.ptr, 0x77, count * sizeof(__half), s));
    CUDA(run(0, r, bias));
    for (int mode = 1; mode < kNum; ++mode) {
      CUDA(cudaMemsetAsync(out.ptr, 0x55, allocated * sizeof(__half), s));
      CUDA(cudaMemsetAsync(first.ptr, 0x7f, sizeof(int), s));
      CUDA(run(mode, r, bias));
      compare<<<(allocated + 255) / 256, 256, 0, s>>>(ref.ptr, out.ptr, count, first.ptr);
      CUDA(cudaGetLastError());
      int mismatch;
      CUDA(cudaMemcpyAsync(&mismatch, first.ptr, sizeof(int), cudaMemcpyDeviceToHost, s));
      CUDA(cudaStreamSynchronize(s));
      if (mismatch != 0x7f7f7f7f) {
        const int j = mismatch - kGuard;
        unsigned short want = 0x5555, got = 0;
        if (j >= 0 && j < count) CUDA(cudaMemcpy(&want, ref.ptr + j, 2, cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(&got, out.ptr + mismatch, 2, cudaMemcpyDeviceToHost));
        std::fprintf(stderr, "N=%d type=%d mode=%s rot=%d bias=%d row=%d col=%d v2=%04x got=%04x\n",
                     n, format, kCandidates[mode].name, r, bias, j / n, j % n, want, got);
        throw std::runtime_error("FP16 bits or output guards differ");
      }
    }
  }
  std::printf("M=%d N=%d K=%d type=%d rotations=%d bits=equal", kM, n, k, format, kRotate);
  if (cycles && format != kIrregular) {
    std::array<float, 3> ms[kNum];
    for (int pass = 0; pass < 3; ++pass) {
      for (int i = 0; i < kNum; ++i) {
        const int mode = (i + 2 * pass) % kNum;
        int r = kRotate - 1;  // duration() does one warmup before timing.
        ms[mode][pass] = duration(s, [&] { return run(mode, r++ % kRotate); }, kRotate * cycles);
      }
    }
    for (int mode = 0; mode < kNum; ++mode) {
      std::sort(ms[mode].begin(), ms[mode].end());
      std::printf(" %s=%.4fms", kCandidates[mode].name, ms[mode][1]);
      if (mode) std::printf("/%.3fx", ms[0][1] / ms[mode][1]);
    }
  }
  std::puts("");
  std::fflush(stdout);
}
}  // namespace
}  // namespace test_v3

int main(int argc, char** argv) {
  using namespace test_v3;
  try {
    check_v3_schedule();
    if (argc == 2 && std::string(argv[1]) == "--cpu-only") return 0;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const int cycles = argc == 3 ? std::stoi(argv[2]) : 2;
    require(argc == 1 || (bench && argc <= 3 && cycles > 0 && cycles <= 100),
            "usage: [--cpu-only | --bench [cycles=2]]");
    const Stream stream;
    std::puts("Q4_K=12 Q5_K=13 Q6_K=14 IQ4_XS=23 fused=-1 irregular=-2; rotating synthetic top-8");
    const int gate[] = {kQ4_K, kQ5_K, kIQ4_XS, kMixed, kIrregular};
    const int down[] = {kQ5_K, kQ6_K, kMixed, kIrregular};
    for (int t : gate) trial(stream.s, 512, t, bench ? cycles : 0);
    for (int t : down) trial(stream.s, 2048, t, bench ? cycles : 0);
    std::puts("PASS GPU: all candidates bitwise equal to v2-auto, guards intact");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
