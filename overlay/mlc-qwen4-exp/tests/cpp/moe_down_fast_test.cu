// SPDX-License-Identifier: Apache-2.0
// nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/gguf_native tests/cpp/moe_down_fast_test.cu
//   cpp/gguf_native/gguf_kernels.cu -o moe_down_fast_test
// Include the implementation to test private launch shapes without extending
// the production ABI. Do not also link moe_down_fast.cu. Run with --bench for
// CUDA-event timing and --sweep to include alternate schedules in all tests.
#include "moe_down_fast.cu"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;

void check(cudaError_t rc, const char* op) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
#define CUDA(op) check((op), #op)

template <class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(size_t n) { CUDA(cudaMalloc(&ptr, n * sizeof(T))); }
  Device(const std::vector<T>& v, cudaStream_t s) : Device(v.size()) {
    CUDA(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
};

struct Schedule {
  int width, threads;
  bool shared;
};

void fill_row(std::vector<uint8_t>& w, int type, std::mt19937& rng) {
  const int size = type == kQ5_K ? 176 : type == kQ6_K ? 210 : type == kQ4_K ? 144 :
                   type == kIQ4_XS ? 136 : type == kQ8_0 ? 272 : type == kF32 ? 1024 : 512;
  const size_t base = w.size();
  w.resize(base + size);
  auto* p = w.data() + base;
  for (int j = 0; j < size; j += 4) {
    const uint32_t v = rng();
    std::memcpy(p + j, &v, std::min(size - j, 4));
  }
  const auto value = [&] { return (int(rng() % 32769) - 16384) * 0x1p-27f; };
  const auto half = [&](int i, float x) {
    const auto bits = __half_as_ushort(__float2half_rn(x));
    std::memcpy(p + i, &bits, 2);
  };
  if (type == kF32 || type == kBF16) {
    for (int i = 0; i < kK; ++i) {
      const float v = value() * 1024.f;
      uint32_t bits;
      std::memcpy(&bits, &v, 4);
      if (type == kBF16) bits >>= 16;
      std::memcpy(p + i * (size / kK), &bits, size / kK);
    }
  } else if (type == kF16 || type == kQ8_0) {
    for (int i = 0; i < size; i += type == kF16 ? 2 : 34) half(i, value() * 8.f);
  } else {
    half(type == kQ6_K ? 208 : 0, value());
    if (type == kQ4_K || type == kQ5_K) half(2, value() * 16.f);
  }
}

template <class Run>
float time_us(Run run, cudaStream_t s, int steps) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin));
  CUDA(cudaEventCreate(&end));
  CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  run();
  CUDA(cudaStreamEndCapture(s, &graph));
  CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA(cudaGraphLaunch(exec, s));
  constexpr int repeats = 16;
  float samples[5];
  for (float& us : samples) {
    CUDA(cudaEventRecord(begin, s));
    for (int i = 0; i < repeats; ++i) CUDA(cudaGraphLaunch(exec, s));
    CUDA(cudaEventRecord(end, s));
    CUDA(cudaEventSynchronize(end));
    CUDA(cudaEventElapsedTime(&us, begin, end));
    us *= 1000.f / (steps * repeats);
  }
  CUDA(cudaEventDestroy(begin));
  CUDA(cudaEventDestroy(end));
  CUDA(cudaGraphExecDestroy(exec));
  CUDA(cudaGraphDestroy(graph));
  std::sort(samples, samples + 5);
  return samples[2];
}

// Rotating 8-way top-k through all 256 experts reads 88 MiB (Q5) / 105 MiB
// (Q6) per graph. Reuse neither weights nor activations across adjacent steps.
void test(cudaStream_t s, int format, bool bench, const std::vector<Schedule>& schedules) {
  constexpr int steps = kExperts / kRoutes;
  constexpr int types[] = {kQ5_K, kQ6_K, kQ4_K, kIQ4_XS, kQ8_0, kF32, kF16, kBF16};
  const bool mixed = format == -1;
  const int count = mixed ? 1 : steps;
  std::mt19937 rng(3319 + format);
  std::vector<int32_t> ids(count * kRoutes), cols(kK);
  if (mixed) ids = {255, 2, 2, 0, 121, -1, 256, 7};
  else {
    std::iota(ids.begin(), ids.end(), 0);
    std::shuffle(ids.begin(), ids.end(), rng);
  }
  std::iota(cols.begin(), cols.end(), 0);
  std::shuffle(cols.begin(), cols.end(), rng);
  std::vector<int32_t> desc(2 * kExperts * kN + 1, -1);
  std::vector<uint8_t> w;
  w.reserve(mixed ? 8 << 20 : 110 << 20);
  for (int e = 0; e < kExperts; ++e) {
    if (mixed && std::find(ids.begin(), ids.end(), e) == ids.end()) continue;
    for (int i = 0; i < kN; ++i) {
      const int r = mixed ? kN - 1 - i : i;
      const int index = 2 * (e * kN + r);
      const int type = mixed ? types[(r + e) % 8] : format;
      if (mixed && i % 3 == 0) w.push_back(0x55);  // exercise odd offsets too
      desc[index] = mixed && r == 51 ? -1 : static_cast<int32_t>(w.size());
      desc[index + 1] = mixed && r == 55 ? 999 : type;
      fill_row(w, type, rng);
    }
  }
  std::vector<__half> x(ids.size() * kK + 1);
  for (auto& v : x) v = __float2half_rn((int(rng() % 65537) - 32768) * 0x1p-14f);
  Device<uint8_t> dw(w, s);
  Device<__half> dx(x, s);
  Device<int32_t> di(ids, s), dr(desc, s), dc(cols, s);
  constexpr int guard = 19;
  const int size = static_cast<int>(ids.size()) * kN + guard;
  Device<__half> ref(size), out(size);
  std::vector<uint16_t> want(size), got(size);
  CUDA(cudaStreamSynchronize(s));  // all pageable H2D copies on this non-blocking stream

  const auto run_case = [&](const char* label, int routes, int x_rows, const int32_t* columns,
                            int odd_x, int odd_rows) {
    const auto run = [&](Schedule mode, __half* y) {
      for (int step = 0; step < count; ++step) {
        const auto* input = dx.ptr + step * kRoutes * kK + odd_x;
        const auto* id = di.ptr + step * kRoutes;
        const auto* rows = dr.ptr + odd_rows;
        auto* dst = y + step * kRoutes * kN;
        if (mode.width <= 0) {
          const auto fn = mode.width < 0 ? moe_gemv : moe_down_fast;
          CUDA(fn(input, id, dw.ptr, rows, columns, routes, x_rows, kExperts, kN, kK, dst, s));
        } else {
          const auto fn = mode.width == 16 ? (mode.shared ? launch<16, true> : launch<16>)
                                           : (mode.shared ? launch<32, true> : launch<32>);
          CUDA(fn(input, id, dw.ptr, rows, columns, routes, x_rows, kExperts, kN, kK, dst, s,
                  mode.threads));
        }
      }
    };
    const Schedule baseline{-1, 0, false};
    CUDA(cudaMemsetAsync(ref.ptr, 0x56, size * 2, s));
    run(baseline, ref.ptr);
    CUDA(cudaMemcpyAsync(want.data(), ref.ptr, size * 2, cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    const bool timed = bench && !mixed;
    const float base = timed ? time_us([&] { run(baseline, ref.ptr); }, s, count) : 0.f;
    for (Schedule mode : schedules) {
      CUDA(cudaMemsetAsync(out.ptr, 0x56, size * 2, s));
      run(mode, out.ptr);
      CUDA(cudaMemcpyAsync(got.data(), out.ptr, size * 2, cudaMemcpyDeviceToHost, s));
      CUDA(cudaStreamSynchronize(s));
      const auto it = std::mismatch(want.begin(), want.end(), got.begin());
      if (it.first != want.end()) {
        const int i = static_cast<int>(it.first - want.begin());
        std::fprintf(stderr, "%s width=%d shared=%d CTA=%d step=%d route=%d row=%d %04x != %04x\n",
                     label, mode.width, mode.shared, mode.threads, i / (kRoutes * kN),
                     (i / kN) % kRoutes, i % kN, want[i], got[i]);
        throw std::runtime_error("FP16 mismatch or output guard overwritten");
      }
      if (timed) {
        const float us = time_us([&] { run(mode, out.ptr); }, s, count);
        std::printf("%s %s width=%d shared=%d CTA=%d steps=%d bits=equal "
                    "moe_gemv=%.3f us fast=%.3f us ratio=%.3fx\n", label,
                    mode.width ? "sweep" : "moe_down_fast", mode.width ? mode.width : kDownWidth,
                    mode.width ? mode.shared : kShareX, mode.width ? mode.threads : kDownThreads,
                    count, base, us, base / us);
        std::fflush(stdout);
      }
    }
    if (!timed) std::printf("%s schedules=%zu FP16 bits=equal\n", label, schedules.size());
  };
  if (mixed) {
    run_case("mixed", 8, 8, nullptr, 0, 0);
    run_case("mixed/offset-x", 8, 8, nullptr, 1, 0);
    run_case("mixed/permuted", 8, 8, dc.ptr, 0, 0);
    run_case("mixed/broadcast", 8, 1, nullptr, 0, 0);
    run_case("mixed/non-8", 7, 7, nullptr, 0, 0);
    CUDA(cudaMemcpyAsync(dr.ptr + 1, desc.data(), (desc.size() - 1) * sizeof(int32_t),
                         cudaMemcpyHostToDevice, s));
    CUDA(cudaStreamSynchronize(s));
    run_case("mixed/offset-rows", 8, 8, nullptr, 0, 1);
  } else {
    run_case(format == kQ5_K ? "Q5_K" : "Q6_K", 8, 8, nullptr, 0, 0);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    bool bench = false, sweep = false;
    for (int i = 1; i < argc; ++i) {
      const std::string flag(argv[i]);
      if (flag == "--bench") bench = true;
      else if (flag == "--sweep") sweep = true;
      else throw std::runtime_error("usage: moe_down_fast_test [--bench] [--sweep]");
    }
    std::vector<Schedule> schedules{{0, 0, false}};
    if (sweep) {
      for (int width : {32, 16}) {
        for (bool shared : {false, true}) {
          for (int t : {64, 128, 256}) schedules.push_back({width, t, shared});
        }
      }
    }
    cudaStream_t s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    test(s, -1, false, schedules);
    test(s, kQ5_K, bench, schedules);
    test(s, kQ6_K, bench, schedules);
    CUDA(cudaStreamDestroy(s));
    std::puts("PASS: all projections and guards bitwise equal to moe_gemv");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
