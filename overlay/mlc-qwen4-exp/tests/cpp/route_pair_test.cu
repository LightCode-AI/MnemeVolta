// SPDX-License-Identifier: Apache-2.0
// From the MLC root (the implementation is included to exercise private launch
// schedules, so do NOT additionally link route_pair.cu):
//   nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/gguf_native tests/cpp/route_pair_test.cu \
//     cpp/gguf_native/gguf_routed_decode.cu -o route_pair_test
//   ./route_pair_test --bench --sweep
#include "route_pair.cu"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;
static_assert(std::is_same_v<decltype(route_pair), decltype(moe_gate_up_swiglu)>);
constexpr int kSteps = 32, kRows = 2 * kFeatures;
static_assert(kSteps * kRoutes == kExperts);

void check(cudaError_t rc, const char* op) {
  if (rc != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(rc));
}
#define CUDA(op) check((op), #op)

void require(bool ok, const char* why) {
  if (!ok) throw std::runtime_error(why);
}

template <class T>
struct Device {
  T* ptr = nullptr;
  explicit Device(size_t n) { CUDA(cudaMalloc(&ptr, sizeof(T) * n)); }
  Device(const std::vector<T>& v, cudaStream_t stream) : Device(v.size()) {
    CUDA(cudaMemcpyAsync(ptr, v.data(), sizeof(T) * v.size(), cudaMemcpyHostToDevice, stream));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
};

struct Schedule {
  int width, unroll, threads;
};

int row_size(int type) {
  switch (type) {
    case kQ4_K: return 8 * 144;
    case kQ5_K: return 8 * 176;
    case kIQ4_XS: return 8 * 136;
    case kQ6_K: return 8 * 210;
    case kQ8_0: return 64 * 34;
    case kF16:
    case kBF16: return kHidden * 2;
    case kF32: return kHidden * 4;
    default: throw std::runtime_error("invalid fixture type");
  }
}

// Random full-width packed fields, but finite scales. Do not round decoded
// weights to half when manufacturing fixtures: exercise the low FP32 bits.
void fill(uint8_t* p, int type, std::mt19937& rng) {
  const int bytes = row_size(type);
  for (int i = 0; i < bytes; i += 4) {
    const uint32_t u = rng();
    std::memcpy(p + i, &u, 4);
  }
  const auto value = [&] { return (int(rng() % 65537) - 32768) * 0x1p-28f; };
  const auto half = [&](int i, float x) {
    const uint16_t u = __half_as_ushort(__float2half_rn(x));
    std::memcpy(p + i, &u, 2);
  };
  if (type == kF32 || type == kBF16) {
    for (int i = 0; i < kHidden; ++i) {
      const float f = value() * 512.f;
      uint32_t bits;
      std::memcpy(&bits, &f, 4);
      if (type == kBF16) bits >>= 16;
      std::memcpy(p + i * (bytes / kHidden), &bits, bytes / kHidden);
    }
  } else if (type == kF16 || type == kQ8_0) {
    for (int i = 0; i < bytes; i += type == kF16 ? 2 : 34) {
      half(i, value() * (type == kF16 ? 512.f : 8.f));
    }
  } else {
    for (int i = 0; i < bytes; i += bytes / 8) {
      half(i + (type == kQ6_K ? 208 : 0), value());
      if (type == kQ4_K || type == kQ5_K) half(i + 2, value() * 12.f);
    }
  }
}

struct Fixture {
  std::vector<int32_t> ids, desc, columns;
  std::vector<uint8_t> packed;
  std::vector<__half> x;

  explicit Fixture(int format) : desc(2 * kExperts * kRows + 1, -1), columns(kHidden) {
    const bool mixed = format < 0;
    std::mt19937 rng(7035);
    if (mixed) {
      ids = {255, 5, 0, 5, 190, -1, kExperts, 37};
      packed.reserve(10 << 20);
    } else {
      ids.resize(kExperts);
      std::iota(ids.begin(), ids.end(), 0);
      std::shuffle(ids.begin(), ids.end(), rng);
      std::array<bool, kExperts> seen{};
      for (int id : ids) {
        require(!seen[id], "repeated expert in a timed graph");
        seen[id] = true;
      }
      packed.reserve(kExperts * kRows * row_size(format));
    }
    std::iota(columns.begin(), columns.end(), 0);
    std::shuffle(columns.begin(), columns.end(), rng);
    x.resize((ids.size() / kRoutes) * kHidden + 1);
    for (auto& v : x) v = __float2half_rn((int(rng() % 65537) - 32768) * 0x1p-15f);
    constexpr int types[] = {kQ4_K, kQ5_K, kIQ4_XS, kQ6_K, kQ8_0, kF16, kBF16, kF32};
    // Like the packer, write a separate slab per source tensor, not contiguous
    // gate/up halves per expert. Reverse order for the mixed descriptor test.
    for (int branch : {0, 1}) {
      for (int e = 0; e < kExperts; ++e) {
        if (mixed && std::find(ids.begin(), ids.end(), e) == ids.end()) continue;
        for (int i = 0; i < kFeatures; ++i) {
          const int r = mixed ? kRows - 1 - (branch * kFeatures + i) : branch * kFeatures + i;
          const int index = 2 * (e * kRows + r);
          const int type = mixed ? types[(r + e + r / kFeatures) & 7] : format;
          if (mixed) {
            const int misalignment = (r / 8) & 3;
            packed.resize(((packed.size() + 15) & ~size_t(15)) + misalignment, 0x5a);
          }
          const size_t base = packed.size();
          desc[index] = mixed && r == 10 ? -1 : static_cast<int32_t>(base);
          desc[index + 1] = mixed && r == kFeatures + 20 ? 99 : type;
          packed.resize(base + row_size(type));
          fill(packed.data() + base, type, rng);
        }
      }
    }
    if (!mixed) require(packed.size() == size_t(kExperts * kRows * row_size(format)),
                        "timed graph does not cover a full matrix");
  }
};

template <class Run>
float time_us(cudaStream_t stream, Run run) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  run();
  CUDA(cudaStreamEndCapture(stream, &graph));
  CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA(cudaGraphLaunch(exec, stream));  // graph upload and warm-up outside timing
  constexpr int repeats = 8;
  std::array<float, 5> samples;
  for (auto& us : samples) {
    CUDA(cudaEventRecord(start, stream));
    for (int r = 0; r < repeats; ++r) CUDA(cudaGraphLaunch(exec, stream));
    CUDA(cudaEventRecord(stop, stream));
    CUDA(cudaEventSynchronize(stop));
    CUDA(cudaEventElapsedTime(&us, start, stop));
    us *= 1000.f / (kSteps * repeats);
  }
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaGraphExecDestroy(exec));
  CUDA(cudaGraphDestroy(graph));
  std::sort(samples.begin(), samples.end());
  return samples[samples.size() / 2];
}

void test(cudaStream_t s, int format, bool bench, const std::vector<Schedule>& modes) {
  const bool mixed = format < 0;
  const int steps = mixed ? 1 : kSteps;
  const Fixture f(format);
  Device<uint8_t> packed(f.packed, s);
  Device<__half> x(f.x, s);
  Device<int32_t> ids(f.ids, s), rows(f.desc, s), columns(f.columns, s);
  constexpr int guard = 19;
  const int count = steps * kRoutes * kFeatures, size = count + 2 * guard;
  Device<__half> out(size);
  std::vector<uint16_t> want(size), got(size);
  CUDA(cudaStreamSynchronize(s));

  const auto verify = [&](const char* name, const int32_t* map, int x_offset, int rows_offset) {
    const auto run = [&](Schedule mode) {
      for (int step = 0; step < steps; ++step) {
        const auto* input = x.ptr + step * kHidden + x_offset;
        const auto* route = ids.ptr + step * kRoutes;
        const auto* desc = rows.ptr + rows_offset;
        auto* dst = out.ptr + guard + step * kRoutes * kFeatures;
        if (!mode.width) {
          const auto fn = mode.threads ? route_pair : moe_gate_up_swiglu;
          CUDA(fn(input, route, packed.ptr, desc, map, dst, s));
        } else {
          const auto fn = mode.width == 16
                              ? (mode.unroll == 1 ? launch_pair<16, 1> : launch_pair<16, 2>)
                              : (mode.unroll == 1 ? launch_pair<8, 1> : launch_pair<8, 2>);
          CUDA(fn(input, route, packed.ptr, desc, map, dst, s, mode.threads));
        }
      }
    };
    const auto download = [&](Schedule mode, std::vector<uint16_t>& result) {
      CUDA(cudaMemsetAsync(out.ptr, 0x56, size * 2, s));
      if (mode.threads) CUDA(cudaMemsetAsync(out.ptr + guard, 0xa3, count * 2, s));
      run(mode);
      CUDA(cudaMemcpyAsync(result.data(), out.ptr, size * 2, cudaMemcpyDeviceToHost, s));
      CUDA(cudaStreamSynchronize(s));
      for (int i = 0; i < guard; ++i) {
        require(result[i] == 0x5656 && result[guard + count + i] == 0x5656, "guard overwritten");
      }
    };
    const Schedule baseline{0, 0, 0};
    download(baseline, want);
    for (int i = 0; i < count; ++i) {
      const int id = f.ids[i / kFeatures], feature = i % kFeatures;
      const bool invalid = id < 0 || id >= kExperts || (mixed && (feature == 10 || feature == 20));
      require(((want[guard + i] & 0x7fff) > 0x7c00) == invalid, "unexpected reference NaN mask");
    }
    const bool timed = bench && !mixed;
    const float base = timed ? time_us(s, [&] { run(baseline); }) : 0.f;
    for (Schedule mode : modes) {
      download(mode, got);
      const auto it = std::mismatch(want.begin(), want.end(), got.begin());
      if (it.first != want.end()) {
        const int i = static_cast<int>(it.first - want.begin()) - guard;
        std::fprintf(stderr, "%s width=%d unroll=%d CTA=%d step=%d slot=%d feature=%d "
                             "old=%04x new=%04x\n", name, mode.width, mode.unroll, mode.threads,
                     i / (kRoutes * kFeatures), i / kFeatures % kRoutes, i % kFeatures,
                     *it.first, *it.second);
        throw std::runtime_error("FP16 bits differ");
      }
      if (timed) {
        const float us = time_us(s, [&] { run(mode); });
        std::printf("%s %s width=%d unroll=%d CTA=%d steps=%d weights=%zuMiB bits=equal "
                    "old=%.3fus new=%.3fus speedup=%.3fx\n", name, mode.width ? "sweep" : "route_pair",
                    mode.width ? mode.width : kWidth, mode.unroll, mode.threads, steps,
                    f.packed.size() >> 20, base, us, base / us);
        std::fflush(stdout);
      }
    }
    if (!timed) std::printf("%s steps=%d schedules=%zu bits=equal\n", name, steps, modes.size());
  };
  if (mixed) {
    verify("mixed", nullptr, 0, 0);
    verify("mixed/permuted", columns.ptr, 0, 0);
    verify("mixed/offset-x", nullptr, 1, 0);
    CUDA(cudaMemcpyAsync(rows.ptr + 1, f.desc.data(), (f.desc.size() - 1) * sizeof(int32_t),
                         cudaMemcpyHostToDevice, s));
    verify("mixed/offset-rows", nullptr, 0, 1);
  } else {
    verify(format == kQ4_K ? "Q4_K" : format == kQ5_K ? "Q5_K" : "IQ4_XS", nullptr, 0, 0);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    bool bench = false, sweep = false;
    for (int i = 1; i < argc; ++i) {
      const std::string opt = argv[i];
      if (opt == "--bench") bench = true;
      else if (opt == "--sweep") sweep = true;
      else throw std::runtime_error("usage: route_pair_test [--bench] [--sweep]");
    }
    require(route_pair(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) ==
                cudaErrorInvalidValue, "null inputs should fail before launch");
    std::vector<Schedule> modes{{0, kUnroll, kThreads}};
    if (sweep) {
      for (int width : {16, 8}) {
        for (int unroll : {1, 2}) {
          for (int cta : {64, 128, 256}) {
            if (width == kWidth && unroll == kUnroll && cta == kThreads) continue;
            modes.push_back({width, unroll, cta});
          }
        }
      }
    }
    cudaStream_t s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    for (int format : std::array<int, 4>{-1, kQ4_K, kQ5_K, kIQ4_XS}) test(s, format, bench, modes);
    CUDA(cudaStreamDestroy(s));
    std::puts("PASS: all FP16 bits including NaNs and guards match moe_gate_up_swiglu");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
