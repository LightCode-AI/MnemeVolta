// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 parity/benchmark executable. From the repository root:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_exact_tiled_test.cu \
//     cpp/gguf_native/gguf_exact_tiled.cu cpp/gguf_native/gguf_kernels.cu -o gguf_exact_tiled_test
// Default: CPU and CUDA parity checks. --cpu-only: no GPU; --bench [tokens]:
// also compare CUDA event times and every result bit at TP2 projection sizes.
#include "gguf_exact_tiled.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;

void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
  }
}
#define CUDA(call) check((call), #call)

void require(bool condition, const char* msg) {
  if (!condition) throw std::runtime_error(msg);
}

uint16_t bits(__half h) { return static_cast<__half_raw>(h).x; }

void put16(uint8_t* p, unsigned v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

void put_half(uint8_t* p, float v) { put16(p, bits(__float2half_rn(v))); }

// Simulate the 31 simultaneous XOR exchanges and compare to independent
// 16,8,4,2,1 lane-zero trees. Vary exponents so re-association is observable.
void host_reduction() {
  std::mt19937 rng(1947283);
  for (int trial = 0; trial < 256; ++trial) {
    float lane[32][32], ref[32][32];
    for (int i = 0; i < 32; ++i) {
      for (int j = 0; j < 32; ++j) {
        const float v = static_cast<int>(rng() % 8193) - 4096;
        lane[i][j] = ref[j][i] = std::ldexp(v, static_cast<int>(rng() % 60) - 30);
      }
    }
    for (int d = 16; d > 0; d /= 2) {
      for (auto& dot : ref) {
        for (int i = 0; i < d; ++i) dot[i] += dot[i + d];
      }
      for (int j = 0; j < d; ++j) {
        float send[32];
        for (int i = 0; i < 32; ++i) send[i] = lane[i][i & d ? j : j + d];
        for (int i = 0; i < 32; ++i) {
          const float peer = send[i ^ d];
          lane[i][j] = i & d ? peer + lane[i][j + d] : lane[i][j] + peer;
        }
      }
    }
    for (int j = 0; j < 32; ++j) {
      require(std::memcmp(&lane[j][0], &ref[j][0], sizeof(float)) == 0,
              "parallel XOR reduction changed the FP32 tree");
    }
  }
}

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

struct Event {
  Event() { CUDA(cudaEventCreate(&ptr)); }
  ~Event() { cudaEventDestroy(ptr); }
  cudaEvent_t ptr = nullptr;
};

template <typename T>
struct Device {
  explicit Device(std::size_t size) : size(size) { CUDA(cudaMalloc(&ptr, size * sizeof(T))); }
  Device(const std::vector<T>& src, cudaStream_t s) : Device(src.size()) {
    CUDA(cudaMemcpyAsync(ptr, src.data(), size * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> read(cudaStream_t s) const {
    std::vector<T> dst(size);
    CUDA(cudaMemcpyAsync(dst.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    return dst;
  }
  T* ptr = nullptr;
  std::size_t size;
};

struct Fixture {
  Fixture(int n, int k, std::vector<int32_t> ptr, const std::vector<int>& types,
          bool unaligned = false, bool invalid = false)
      : n(n), k(k), m(ptr.back()), e(static_cast<int>(ptr.size()) - 1),
        ptr(std::move(ptr)), x(static_cast<std::size_t>(m) * k + 1), rows(e * n * 2), columns(k) {
    std::mt19937 rng(17 + n + k);
    for (auto& v : x) {
      v = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
    }
    for (int c = 0; c < k; ++c) columns[c] = (k - c + 13) % k;
    // Vary physical order as well as row alignment; offsets need not be affine.
    for (int i = 0; i < e * n; ++i) {
      const int r = unaligned ? e * n - 1 - i : i;
      const int type = types[r % types.size()];
      if (unaligned) packed.insert(packed.end(), 1 + i % 5, 0x89);
      const std::size_t offset = packed.size();
      rows[2 * r] = static_cast<int32_t>(offset);
      rows[2 * r + 1] = type;
      const int width = type == kQ8_0 ? 32 : type == kF32 || type == kF16 || type == kBF16 ? 1 : 256;
      const int bytes = type == kQ8_0 ? 34 : type == kQ4_K ? 144 : type == kQ5_K ? 176
                        : type == kQ6_K ? 210 : type == kIQ4_XS ? 136 : type == kF32 ? 4 : 2;
      const int blocks = k / width;
      packed.resize(offset + static_cast<std::size_t>(blocks) * bytes);
      for (int b = 0; b < blocks; ++b) {
        auto* p = packed.data() + offset + b * bytes;
        if (width == 1) {
          const float v = (static_cast<int>(rng() % 65537) - 32768) * 0x1p-17f;
          uint32_t value;
          std::memcpy(&value, &v, sizeof(value));
          if (type == kF16) put_half(p, v);
          if (type == kBF16) put16(p, value >> 16);
          if (type == kF32) {
            put16(p, value);
            put16(p + 2, value >> 16);
          }
        } else {
          for (int j = 0; j < bytes; ++j) p[j] = static_cast<uint8_t>(rng());
          const float d = (1024 + (rng() % 1024)) * ((rng() & 1) ? 0x1p-23f : -0x1p-23f);
          put_half(p + (type == kQ6_K ? 208 : 0), d);
          if (type == kQ4_K || type == kQ5_K) put_half(p + 2, (1 + rng() % 4095) * 0x1p-21f);
          if (type == kQ8_0) {
            p[2] = 0x80;
            p[33] = 0x7f;
          }
        }
      }
      if (invalid && r % n == 5) rows[2 * r] = -1;
      if (invalid && r % n == n - 1) rows[2 * r + 1] = 902;
    }
  }
  int n, k, m, e;
  std::vector<int32_t> ptr;
  std::vector<__half> x;
  std::vector<int32_t> rows, columns;
  std::vector<uint8_t> packed;
};

template <typename Launch>
float time_ms(cudaStream_t s, Launch launch, int iterations) {
  Event start, stop;
  CUDA(launch());
  CUDA(cudaEventRecord(start.ptr, s));
  for (int i = 0; i < iterations; ++i) CUDA(launch());
  CUDA(cudaEventRecord(stop.ptr, s));
  CUDA(cudaEventSynchronize(stop.ptr));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, start.ptr, stop.ptr));
  return ms / iterations;
}

void compare(cudaStream_t s, const Fixture& f, bool permuted = false, int x_offset = 0,
             const char* bench = nullptr, bool directed = false) {
  const int n = f.n, k = f.k, m = f.m, e = f.e;
  const std::size_t count = static_cast<std::size_t>(m) * n;
  Device<__half> x(f.x, s), ref(count), out(count + 31);
  Device<uint8_t> packed(f.packed, s);
  Device<int32_t> rows(f.rows, s), ptr(f.ptr, s), columns(f.columns, s);
  const auto* cols = permuted ? columns.ptr : nullptr;
  CUDA(cudaMemsetAsync(out.ptr, 0x69, out.size * sizeof(__half), s));
  CUDA(cudaMemsetAsync(ref.ptr, 0x76, ref.size * sizeof(__half), s));
  // All H2D operations use this nonblocking stream, not the legacy default
  // stream. Also explicitly finish staging before the parity and timing runs.
  CUDA(cudaStreamSynchronize(s));
  const auto run = [&](bool tiled) {
    if (e == 1) {
      const auto fn = tiled ? linear_exact_tiled : linear;
      return fn(x.ptr + x_offset, packed.ptr, rows.ptr, cols, m, n, k, tiled ? out.ptr : ref.ptr, s);
    }
    const auto fn = tiled ? moe_group_exact_tiled : moe_group;
    return fn(x.ptr + x_offset, ptr.ptr, packed.ptr, rows.ptr, cols, m, e, n, k,
              tiled ? out.ptr : ref.ptr, s);
  };
  CUDA(run(false));
  CUDA(run(true));
  const auto expected = ref.read(s);
  const auto got = out.read(s);
  for (std::size_t i = 0; i < count; ++i) {
    if (bits(got[i]) != bits(expected[i])) {
      std::fprintf(stderr, "m=%d e=%d n=%d k=%d perm=%d x+%d token=%zu row=%zu: %04x != %04x\n",
                   m, e, n, k, permuted, x_offset, i / n, i % n, bits(got[i]), bits(expected[i]));
      throw std::runtime_error("reference FP16 bits differ");
    }
    if (directed) {
      const float v = i % n % 2 == 0 ? -0x1p-13f : 0.f;
      require(bits(got[i]) == bits(__float2half_rn(v)), "Q8 cancellation or reduction order");
    }
  }
  for (std::size_t i = count; i < got.size(); ++i) {
    require(bits(got[i]) == 0x6969, "output guard overwritten");
  }
  if (!bench) {
    require(f.packed == packed.read(s), "native packed weights changed");
    return;
  }
  const int runs = m / e >= 2048 || m >= 16384 ? 3 : 8;
  const float base = time_ms(s, [&] { return run(false); }, runs);
  const float tile = time_ms(s, [&] { return run(true); }, runs);
  std::printf("%-20s M=%d E=%d N=%d K=%d bits=equal native=%.4f ms tiled=%.4f ms "
              "speedup=%.3fx tiled=%.3f TFLOP/s\n", bench, m, e, n, k, base, tile,
              base / tile, 2.0 * m * n * k / tile * 1.e-9);
  std::fflush(stdout);
}

void directed_q8(cudaStream_t s) {
  Fixture f(16, 256, {0, 16}, {kQ8_0});
  std::fill(f.x.begin(), f.x.end(), __float2half_rn(128.f));
  std::fill(f.packed.begin(), f.packed.end(), 0);
  for (int r = 0; r < f.n; ++r) {
    auto* p = f.packed.data() + f.rows[2 * r];
    if (r % 2 == 0) {
      // Half-rounding 1001*3 to 3004 before multiplying by x loses -2^-13.
      put_half(p, 1001.f * 0x1p-20f);
      p[2] = 3;
      put_half(p + 34, -3004.f * 0x1p-20f);
      p[36] = 1;
    } else {
      // lane0 + lane16 rounds away 1, then lane8 cancels lane0. Combining
      // lanes 0 and 8 first instead would leave 1.
      put_half(p, 32768.f);
      p[2] = 64;
      p[10] = static_cast<uint8_t>(-64);
      put_half(p + 34, 0x1p-7f);
      p[36 + 16] = 1;
    }
  }
  compare(s, f, false, 0, nullptr, true);
}

void parity(cudaStream_t s) {
  const std::vector<int> mixed{kQ8_0, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kBF16, kF32, kF16};
  directed_q8(s);
  compare(s, Fixture(33, 8192, {0, 31}, {kQ8_0}));
  compare(s, Fixture(17, 512, {0, 19}, {kQ8_0}, true), false, 1);
  compare(s, Fixture(21, 2048, {0, 48}, mixed, true, true), true);
  compare(s, Fixture(35, 512, {0, 0, 1, 1, 18, 42, 68, 68}, mixed, true, true));
  compare(s, Fixture(49, 256, {0, 17, 17, 65}, mixed, true), true);
  compare(s, Fixture(16, 768, {0, 8, 18}, {kQ8_0}));
  compare(s, Fixture(29, 256, {0, 7}, mixed));  // small-batch fallback
  compare(s, Fixture(17, 96, {0, 23}, {kQ8_0, kF32}));  // non-superblock fallback
  compare(s, Fixture(19, 512, {0, 1, 2, 2, 4}, mixed));  // sparse route fallback
  CUDA(linear_exact_tiled(nullptr, nullptr, nullptr, nullptr, 0, 1, 256, nullptr, s));
  CUDA(moe_group_exact_tiled(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, 1, 256, nullptr, s));
  require(linear_exact_tiled(nullptr, nullptr, nullptr, nullptr, 16, 16, 256, nullptr, s) ==
              cudaErrorInvalidValue, "null input accepted");
  require(moe_group_exact_tiled(nullptr, nullptr, nullptr, nullptr, nullptr, 16, 0, 1, 256,
                                nullptr, s) == cudaErrorInvalidValue, "invalid expert count accepted");
}

void benchmark(cudaStream_t s, int tokens) {
  compare(s, Fixture(6176, 2048, {0, tokens}, {kQ8_0}), false, 0, "Q8 GDN input");
  compare(s, Fixture(260, 8192, {0, tokens}, {kQ8_0}), false, 0, "Q8 mHC down");
  compare(s, Fixture(8192, 256, {0, tokens}, {kQ8_0}), false, 0, "Q8 mHC up");
  std::vector<int32_t> ptr(257);
  std::mt19937 rng(39015);
  for (int i = 0; i < tokens * 8; ++i) ++ptr[1 + rng() % 256];
  for (int i = 0; i < 256; ++i) ptr[i + 1] += ptr[i];
  compare(s, Fixture(512, 2048, ptr, {kIQ4_XS}), false, 0, "IQ4_XS MoE gate/up");
  compare(s, Fixture(2048, 256, ptr, {kQ5_K}), false, 0, "Q5_K MoE down");
}

}  // namespace

int main(int argc, char** argv) {
  try {
    host_reduction();
    std::puts("PASS: 8192 FP32 dot trees (CPU simulation)");
    if (argc == 2 && std::string(argv[1]) == "--cpu-only") return 0;
    const bool bench = argc >= 2 && std::string(argv[1]) == "--bench";
    require(argc == 1 || (bench && argc <= 3), "usage: [--cpu-only | --bench [tokens]]");
    const int tokens = argc == 3 ? std::stoi(argv[2]) : 512;
    require(tokens >= 256 && tokens <= 8192, "benchmark tokens must be in [256,8192]");
    const Stream s;
    parity(s.ptr);
    std::puts("PASS: CUDA bit parity vs linear/moe_group, cancellation, tails and guards");
    if (bench) benchmark(s.ptr, tokens);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
