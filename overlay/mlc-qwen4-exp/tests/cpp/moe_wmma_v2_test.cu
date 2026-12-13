// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/moe_wmma_v2_test.cu \
//   cpp/gguf_native/{moe_wmma_v2,gguf_prefill}.cu -o moe_wmma_v2_test
// --cpu-only: verify virtual routing, column coverage and K32 grouping without a GPU.
// No args: full GPU bit comparison. --bench [both|512|1024] [iters]: also time kernels.

#include "moe_wmma_v2.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;
constexpr int kE = 256, kGuard = 32;
constexpr int kMixed = -1, kIrregular = -2;
constexpr const char* kModes[] = {"old", "32x32x128", "32x32x256", "32x64x128", "64x32x128"};

void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CUDA(call) check((call), #call)

void require(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(what);
}

// Synthetic top-8 with three hot choices, no duplicate expert per token,
// and deliberately empty leading/interior/trailing expert ranges.
std::vector<int32_t> route(int tokens) {
  std::mt19937 rng(58193 + tokens);
  std::vector<int32_t> p(kE + 1);
  for (int t = 0; t < tokens; ++t) {
    bool used[kE] = {};
    for (int j = 0; j < 8; ++j) {
      int e;
      do {
        e = 1 + rng() % (j < 3 ? 32 : kE - 2);
      } while (e % 23 == 0 || used[e]);
      ++p[1 + e];
      used[e] = true;
    }
  }
  std::partial_sum(p.begin(), p.end(), p.begin());
  return p;
}

void check_route(const std::vector<int32_t>& p) {
  for (int tm : {32, 64}) {
    int total = 0;
    for (int tile = 0; tile < p.back() / tm + kE; ++tile) {
      int group = -8;
      for (int i = 0; i < kE; i += 8) group += 8 * (p[i] / tm + i <= tile);
      int e = group - 1;
      for (int i = group; i < group + 8; ++i) e += p[i] / tm + i <= tile;
      int first = p[e] + (tile - e - p[e] / tm) * tm;
      if (first >= p[e + 1]) continue;
      require(first == total && first >= p[e], "missed/overlapping expert range");
      total += std::min(tm, p[e + 1] - first);
    }
    require(total == p.back(), "incomplete routing coverage");
  }
}

void check_schedule() {
  for (int tokens : {512, 513, 1024, 8192}) check_route(route(tokens));
  std::mt19937 rng(1117);
  for (int rep = 0; rep < 128; ++rep) {
    std::vector<int32_t> p(kE + 1);
    for (int i = 1; i <= kE; ++i) p[i] = p[i - 1] + ((rng() % 3) ? rng() % 171 : 0);
    check_route(p);
  }
  for (int tk : {128, 256}) {
    for (int format : {kQ4_K, kIQ4_XS, kQ6_K}) {
      int smem[256];
      std::fill_n(smem, tk, -1);
      for (int lane = 0; lane < 32; ++lane) {
        const int v = tk / (format == kQ6_K ? 128 : 64), part = lane * v;
        for (int j = 0; j < tk / (v * 32); ++j) {
          const int c = format == kQ4_K ? part / 32 * 64 + j * 32 + part % 32
                        : format == kIQ4_XS ? part / 16 * 32 + j * 16 + part % 16
                                            : part / 32 * 128 + j * 32 + part % 32;
          const int dst = (c / 64) * 32 + c % 32 + (c & 32 ? tk / 2 : 0);
          require(dst >= 0 && dst + v <= tk && dst % v == 0, "bad vector alignment");
          if (format == kQ4_K) require(dst == j * (tk / 2) + part, "bad Q4/Q5 map");
          for (int a = 0; a < v; ++a) smem[dst + a] = c + a;
        }
      }
      for (int wk = 0; wk < 2; ++wk) {
        int next = 0;
        for (int base = 0; base < 2048; base += tk) {
          for (int i = 0; i < tk / 2; ++i, ++next) {
            const int old = next / 32 * 64 + wk * 32 + next % 32;
            require(base + smem[wk * (tk / 2) + i] == old, "changed K32 accumulation order");
          }
        }
      }
    }
  }
  std::puts("PASS CPU: synthetic expert ranges, packed tile coverage, both K32 chains");
}

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
  cudaStream_t s = nullptr;
};

template <typename T>
struct Device {
  explicit Device(std::size_t n) { CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
  Device(const std::vector<T>& v, cudaStream_t s) : Device(v.size()) {
    CUDA(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  T* ptr = nullptr;
};

struct Event {
  Event() { CUDA(cudaEventCreate(&ev)); }
  ~Event() { cudaEventDestroy(ev); }
  cudaEvent_t ev = nullptr;
};

template <typename Launch>
float duration(cudaStream_t s, Launch run, int iters) {
  Event start, end;
  CUDA(run());
  CUDA(cudaEventRecord(start.ev, s));
  for (int i = 0; i < iters; ++i) CUDA(run());
  CUDA(cudaEventRecord(end.ev, s));
  CUDA(cudaEventSynchronize(end.ev));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, start.ev, end.ev));
  return ms / iters;
}

void put_half(uint8_t* p, float v) {
  const uint16_t bits = static_cast<__half_raw>(__float2half_rn(v)).x;
  std::memcpy(p, &bits, 2);
}

// Use full, separate GGML rows (not aliases of a tiny bank of cached rows).
void append_row(std::vector<uint8_t>& packed, int type, int k, std::mt19937& rng) {
  const int width = type == kQ8_0 ? 32 : type == kF16 || type == kBF16 || type == kF32 ? 1 : 256;
  const int bytes = type == kQ4_K ? 144 : type == kQ5_K ? 176 : type == kQ6_K ? 210
                    : type == kIQ4_XS ? 136 : type == kQ8_0 ? 34 : type == kF32 ? 4 : 2;
  const auto offset = packed.size();
  packed.resize(offset + k / width * bytes);
  for (int b = 0; b < k / width; ++b) {
    auto* p = packed.data() + offset + b * bytes;
    for (int i = 0; i < bytes; i += 4) {
      const uint32_t u = rng();
      std::memcpy(p + i, &u, std::min(4, bytes - i));
    }
    const float d = (1 + rng() % 4096) * ((rng() & 1) ? 0x1p-23f : -0x1p-23f);
    if (type == kF32 || type == kBF16) {
      uint32_t bits;
      std::memcpy(&bits, &d, 4);
      if (type == kBF16) bits >>= 16;
      std::memcpy(p, &bits, bytes);
    } else {
      put_half(p + (type == kQ6_K ? 208 : 0), d);
      if (type == kQ4_K || type == kQ5_K) put_half(p + 2, (1 + rng() % 4096) * 0x1p-22f);
    }
  }
}

// Compare every FP16 bit including signed zero, plus a guard at each end.
__global__ void compare(const __half* ref, const __half* got, int count, int* mismatch) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= count + 2 * kGuard) return;
  const unsigned want = j >= kGuard && j < count + kGuard ? __half_as_ushort(ref[j - kGuard]) : 0x5555;
  if (__half_as_ushort(got[j]) != want) atomicMin(mismatch, j);
}

void run_case(cudaStream_t s, int tokens, int n, int k, int format, int iters) {
  const int m = tokens * 8, count = m * n, allocated = count + 2 * kGuard;
  const auto ptr = route(tokens);
  std::mt19937 rng(1531 + n + k);
  std::vector<uint8_t> packed;
  packed.reserve(static_cast<std::size_t>(kE) * n * k);
  std::vector<int32_t> desc(kE * n * 2), cols(k);
  std::iota(cols.rbegin(), cols.rend(), 0);
  constexpr int types[] = {kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kQ8_0, kF16, kBF16, kF32};
  for (int i = 0; i < kE * n; ++i) {
    const int r = format == kIrregular ? kE * n - 1 - i : i;
    const int c = r % n;
    int type = format;
    if (format < 0) {
      // Real fused gate/up can use different quantizations per half.
      type = n == 512 ? (c < 256 ? kQ4_K : kIQ4_XS) : (c < 1024 ? kQ5_K : kQ6_K);
      if (format == kIrregular && c < 16) {
        type = types[c % 8];
        if (c % 3 == 0) packed.push_back(0xee);
      }
    }
    desc[r * 2] = format == kIrregular && c == 3 ? -1 : static_cast<int32_t>(packed.size());
    desc[r * 2 + 1] = format == kIrregular && c == 7 ? 12345 : type;
    append_row(packed, type, k, rng);
  }
  std::vector<__half> x(static_cast<std::size_t>(m) * k + 1);
  for (auto& v : x) v = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
  Device<__half> dx(x, s), ref(count), out(allocated);
  Device<uint8_t> data(packed, s);
  Device<int32_t> rows(desc, s), p(ptr, s), columns(cols, s), first(1);
  CUDA(cudaStreamSynchronize(s));
  const int variants = format == kIrregular ? 3 : 1;
  for (int variant = 0; variant < variants; ++variant) {
    const auto* a = dx.ptr + (variant == 1);
    const auto* map = variant == 2 ? columns.ptr : nullptr;
    auto launch = [&](int mode) {
      if (mode <= 0) {
        const auto fn = mode < 0 ? moe_group_prefill_v2 : moe_group_prefill;
        return fn(a, p.ptr, data.ptr, rows.ptr, map, m, kE, n, k,
                  mode < 0 ? out.ptr + kGuard : ref.ptr, s);
      }
      return moe_group_prefill_v2_mode(a, p.ptr, data.ptr, rows.ptr, map, m, kE, n, k,
                                       out.ptr + kGuard, s, static_cast<MoeWmmaMode>(mode));
    };
    CUDA(cudaMemsetAsync(ref.ptr, 0x77, count * sizeof(__half), s));
    CUDA(launch(0));
    for (int mode : {-1, 1, 2, 3, 4}) {
      if (variant && mode != -1) continue;  // Host fallback for odd X or permuted columns.
      CUDA(cudaMemsetAsync(out.ptr, 0x55, allocated * sizeof(__half), s));
      CUDA(cudaMemsetAsync(first.ptr, 0x7f, sizeof(int), s));
      CUDA(launch(mode));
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
        std::fprintf(stderr, "mode=%d variant=%d type=%d M=%d N=%d K=%d row=%d col=%d old=%04x new=%04x\n",
                     mode, variant, format, m, n, k, j / n, j % n, want, got);
        throw std::runtime_error("FP16 output bits or memory guards differ");
      }
    }
    std::printf("M=%d E=%d N=%d K=%d type=%d variant=%d bits=equal", m, kE, n, k, format, variant);
    if (iters && format != kIrregular) {
      // Median of three rotating passes to reduce startup/clock skew. No
      // H2D/D2H, validation, or allocation in the timed stream interval.
      std::array<float, 3> ms[5];
      for (int pass = 0; pass < 3; ++pass) {
        for (int i = 0; i < 5; ++i) {
          const int mode = (i + 2 * pass) % 5;
          ms[mode][pass] = duration(s, [&] { return launch(mode); }, iters);
        }
      }
      for (int mode = 0; mode < 5; ++mode) {
        std::sort(ms[mode].begin(), ms[mode].end());
        std::printf(" %s=%.4fms", kModes[mode], ms[mode][1]);
        if (mode) std::printf("/%.2fx", ms[0][1] / ms[mode][1]);
      }
    }
    std::puts("");
    std::fflush(stdout);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    check_schedule();
    if (argc == 2 && std::string(argv[1]) == "--cpu-only") return 0;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const std::string which = argc > 2 ? argv[2] : "both";
    const int iters = argc > 3 ? std::stoi(argv[3]) : 5;
    require(argc == 1 || (bench && argc <= 4 && iters >= 1 && iters <= 100 &&
                            (which == "512" || which == "1024" || which == "both")),
            "usage: [--cpu-only | --bench [both|512|1024] [iters=5]]");
    const Stream stream;
    std::puts("types: Q4_K=12 Q5_K=13 Q6_K=14 IQ4_XS=23 fused=-1 irregular=-2; synthetic routes");
    for (int tokens : {512, 1024}) {
      if (which != "both" && which != std::to_string(tokens)) continue;
      const int gate[] = {kQ4_K, kQ5_K, kIQ4_XS, kMixed, kIrregular};
      const int down[] = {kQ5_K, kQ6_K, kMixed, kIrregular};
      for (int t : gate) run_case(stream.s, tokens, 512, 2048, t, bench ? iters : 0);
      for (int t : down) run_case(stream.s, tokens, 2048, 256, t, bench ? iters : 0);
    }
    std::puts("PASS GPU: every WMMA mode matches moe_group_prefill bitwise, guards intact");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
