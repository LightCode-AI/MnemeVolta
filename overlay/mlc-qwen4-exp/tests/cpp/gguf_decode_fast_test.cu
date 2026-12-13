// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 parity test and optional (--bench) CUDA-graph microbenchmark:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_decode_fast_test.cu \
//      cpp/gguf_native/gguf_decode_fast.cu cpp/gguf_native/gguf_kernels.cu -o gguf_decode_fast_test
#include "gguf_decode_fast.h"
#include "gguf_kernels.h"

#include <cuda_runtime.h>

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

void check(cudaError_t err, const char* call) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call)

void require(bool good, const char* reason) {
  if (!good) throw std::runtime_error(reason);
}

template <typename T>
struct Device {
  explicit Device(std::size_t count) : count(count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
  explicit Device(const std::vector<T>& host) : Device(host.size()) {
    CUDA(cudaMemcpy(ptr, host.data(), count * sizeof(T), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  std::vector<T> read() const {
    std::vector<T> host(count);
    CUDA(cudaMemcpy(host.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    return host;
  }
  T* ptr = nullptr;
  std::size_t count;
};

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

void put16(uint8_t* p, uint16_t bits) {
  p[0] = bits;
  p[1] = bits >> 8;
}

// Half bit-cast intrinsics are device-only in older CUDA headers.
uint16_t half_bits(__half h) { return static_cast<__half_raw>(h).x; }

void put_half(uint8_t* p, float v) { put16(p, half_bits(__float2half_rn(v))); }

struct Fixture {
  Fixture(int n, int k, bool mixed, bool odd) : n(n), k(k), x(k + 1), rows(n * 2) {
    std::mt19937 rng(24 + k);
    const auto jitter = [&] { return (static_cast<int>(rng() % 1023) - 511) / 1024.f; };
    for (auto& a : x) a = __float2half_rn(jitter());
    constexpr int32_t types[] = {kQ8_0, kQ4_K, kQ5_K, kQ6_K, kF32, kF16, kBF16, kIQ4_XS,
                                 kQ8_0, -1, kQ8_0};
    constexpr int nt = sizeof(types) / sizeof(types[0]);
    // Reverse logical rows to ensure that descriptor offsets are honored.
    for (int r = n - 1; r >= 0; --r) {
      const int type = mixed ? types[r % nt] : kQ8_0;
      rows[r * 2 + 1] = type;
      if (mixed && r % nt == nt - 1) {
        rows[r * 2] = -1;
        continue;
      }
      const int cols = type == kQ8_0 ? 32 : type >= kQ4_K && type != kBF16 ? 256 : 1;
      const int bytes = type == kQ8_0 ? 34 : type == kQ4_K ? 144 : type == kQ5_K ? 176
                       : type == kQ6_K ? 210 : type == kIQ4_XS ? 136 : type == kF32 ? 4 : 2;
      if (odd && (r % 2) != (packed.size() % 2)) packed.push_back(0x51);
      const std::size_t row_offset = packed.size();
      rows[r * 2] = static_cast<int32_t>(row_offset);
      packed.resize(row_offset + (k / cols) * bytes);
      for (int b = 0; b < k / cols; ++b) {
        uint8_t* p = packed.data() + row_offset + b * bytes;
        if (type == kQ8_0) {
          // Both signed scale/quant extrema and nontrivial mantissas.
          put_half(p, (1 + b % 23) * ((r + b) & 1 ? -1.f : 1.f) / 65536.f);
          for (int j = 0; j < 32; ++j) {
            p[2 + j] = j == 0 ? 0x80 : j == 31 ? 0x7f : static_cast<uint8_t>(rng());
          }
        } else if (cols == 256) {
          for (int j = 0; j < bytes; ++j) p[j] = static_cast<uint8_t>(rng());
          put_half(p + (type == kQ6_K ? 208 : 0), jitter() / 256);
          if (type == kQ4_K || type == kQ5_K) put_half(p + 2, jitter() / 256);
        } else if (type == kF16) {
          put_half(p, jitter());
        } else {
          const float value = jitter();
          uint32_t bits;
          std::memcpy(&bits, &value, sizeof(bits));
          if (type == kF32) {
            put16(p, bits);
            p += 2;
          }
          put16(p, bits >> 16);
        }
      }
      // Invalid K for block formats must produce NaN, not consume fake data.
      if (packed.size() == row_offset) packed.push_back(0x52);
    }
  }

  uint16_t q8_oracle(int r, int x_offset, bool split4) const {
    float sums[4] = {};
    const int groups = k / 32;
    const int stride = split4 ? 4 : 1;
    const auto* row = packed.data() + rows[2 * r];
    for (int warp = 0; warp < stride; ++warp) {
      float acc[32] = {};
      for (int b = warp; b < groups; b += stride) {
        const auto* q = row + 34 * b;
        const float scale = __half2float(__half(__half_raw{static_cast<uint16_t>(q[0] | (q[1] << 8))}));
        for (int l = 0; l < 32; ++l) {
          const int quant = q[2 + l] < 128 ? q[2 + l] : q[2 + l] - 256;
          acc[l] = std::fma(scale * quant, __half2float(x[x_offset + 32 * b + l]), acc[l]);
        }
      }
      for (int d = 16; d > 0; d /= 2) {
        for (int l = 0; l < d; ++l) acc[l] += acc[l + d];
      }
      sums[warp] = acc[0];
    }
    const float out = split4 ? ((0.f + sums[0]) + sums[1]) + sums[2] + sums[3] : sums[0];
    return half_bits(__float2half_rn(out));
  }

  int n, k;
  std::vector<__half> x;
  std::vector<int32_t> rows;
  std::vector<uint8_t> packed;
};

bool half_nan(uint16_t bits) { return (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff); }

void compare_bits(uint16_t actual, uint16_t expected, int r, const char* what) {
  if (actual == expected || (half_nan(actual) && half_nan(expected))) return;
  std::fprintf(stderr, "%s row %d: got %04x expected %04x\n", what, r, actual, expected);
  throw std::runtime_error("half bit mismatch");
}

void parity_case(int n, int k, bool mixed, bool odd, int x_offset, Stream& stream) {
  Fixture f(n, k, mixed, odd);
  Device<__half> x(f.x), out(n), ref(n);
  Device<int32_t> rows(f.rows);
  Device<uint8_t> packed(f.packed);
  // cudaMemcpy from pageable memory may return after staging. Explicitly
  // order the default-stream H2D copies before using a nonblocking stream.
  CUDA(cudaStreamSynchronize(nullptr));
  CUDA(linear(x.ptr + x_offset, packed.ptr, rows.ptr, nullptr, 1, n, k, ref.ptr, stream.ptr));
  CUDA(cudaStreamSynchronize(stream.ptr));
  const auto expected = ref.read();
  for (auto mode : {DecodeFastMode::kExact, DecodeFastMode::kExactWarp, DecodeFastMode::kExactPair}) {
    CUDA(decode_fast(x.ptr + x_offset, packed.ptr, rows.ptr, n, k, out.ptr, stream.ptr, mode));
    CUDA(cudaStreamSynchronize(stream.ptr));
    const auto got = out.read();
    for (int r = 0; r < n; ++r) {
      const auto bits = half_bits(got[r]);
      const auto ref_bits = half_bits(expected[r]);
      if (bits != ref_bits && !(half_nan(bits) && half_nan(ref_bits))) {
        std::fprintf(stderr, "n=%d k=%d type=%d offset=%d activation_offset=%d mode=%d\n", n, k,
                     f.rows[2 * r + 1], f.rows[2 * r], x_offset, static_cast<int>(mode));
      }
      if (f.rows[2 * r] >= 0 && f.rows[2 * r + 1] == kQ8_0 && k % 32 == 0) {
        compare_bits(bits, f.q8_oracle(r, x_offset, false), r, "Q8 host exact oracle");
      }
      compare_bits(bits, ref_bits, r, "original exact order");
    }
  }
  if (k % 256 == 0) {
    CUDA(decode_fast(x.ptr + x_offset, packed.ptr, rows.ptr, n, k, out.ptr, stream.ptr,
                     DecodeFastMode::kWideSplit4));
    CUDA(cudaStreamSynchronize(stream.ptr));
    const auto got = out.read();
    for (int r = 0; r < n; ++r) {
      if (f.rows[2 * r] >= 0 && f.rows[2 * r + 1] == kQ8_0) {
        compare_bits(half_bits(got[r]), f.q8_oracle(r, x_offset, true), r, "Q8 split4 oracle");
      }
    }
  }
  const std::size_t bytes = decode_fast_q8_repack_size(n, k);
  if (k % 32 != 0) {
    require(bytes == 0, "invalid Q8 repack width accepted");
    return;
  }
  require(bytes == static_cast<std::size_t>(n) * (k / 32) * 34, "repack exceeds native Q8 bytes");
  Device<uint8_t> repacked(bytes);
  require(decode_fast_q8_repack(packed.ptr, rows.ptr, n, k, repacked.ptr, bytes - 1, stream.ptr) ==
              cudaErrorInvalidValue,
          "short repack buffer accepted");
  require(decode_fast_q8_repack(packed.ptr, rows.ptr, n, k, packed.ptr, bytes, stream.ptr) ==
              cudaErrorInvalidValue,
          "overwriting native packed weights allowed");
  CUDA(cudaMemsetAsync(repacked.ptr, 0xac, bytes, stream.ptr));
  CUDA(decode_fast_q8_repack(packed.ptr, rows.ptr, n, k, repacked.ptr, bytes, stream.ptr));
  CUDA(decode_fast_repacked(x.ptr + x_offset, packed.ptr, rows.ptr, n, k, repacked.ptr, bytes,
                            out.ptr, stream.ptr));
  CUDA(cudaStreamSynchronize(stream.ptr));
  const auto got = out.read();
  const auto shuffled = repacked.read();
  const std::size_t scale_offset = static_cast<std::size_t>(n) * k;
  for (int r = 0; r < n; ++r) {
    compare_bits(half_bits(got[r]), half_bits(expected[r]), r, "repack exact order");
    for (int b = 0; b < k / 32; ++b) {
      const uint8_t* scale = shuffled.data() + scale_offset + (r * (k / 32) + b) * 2;
      const uint8_t* quants = shuffled.data() + r * k + b * 32;
      if (f.rows[2 * r] >= 0 && f.rows[2 * r + 1] == kQ8_0) {
        const uint8_t* native = f.packed.data() + f.rows[2 * r] + b * 34;
        require(std::memcmp(scale, native, 2) == 0, "scale bits changed in repack");
        require(std::memcmp(quants, native + 2, 32) == 0, "quant bytes changed in repack");
      } else {
        require(scale[0] == 0xac && scale[1] == 0xac && quants[0] == 0xac,
                "non-Q8 rows should remain untouched in diagnostic layout");
      }
    }
  }
  require(packed.read() == f.packed, "native packed bytes changed");
}

template <typename Launch>
float time_graph(cudaStream_t stream, Launch launch) {
  constexpr int kNodes = 24, kRuns = 6;
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  for (int i = 0; i < kNodes; ++i) CUDA(launch());
  CUDA(cudaStreamEndCapture(stream, &graph));
  CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  CUDA(cudaGraphLaunch(exec, stream));
  CUDA(cudaEventRecord(start, stream));
  for (int i = 0; i < kRuns; ++i) CUDA(cudaGraphLaunch(exec, stream));
  CUDA(cudaEventRecord(stop, stream));
  CUDA(cudaEventSynchronize(stop));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, start, stop));
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaEventDestroy(start));
  CUDA(cudaGraphExecDestroy(exec));
  CUDA(cudaGraphDestroy(graph));
  return ms * 1000 / (kNodes * kRuns);
}

void bench(int n, int k, bool mixed, Stream& stream) {
  Fixture f(n, k, mixed, false);
  Device<__half> x(f.x), out(n);
  Device<int32_t> rows(f.rows);
  Device<uint8_t> packed(f.packed), repacked(decode_fast_q8_repack_size(n, k));
  CUDA(cudaStreamSynchronize(nullptr));
  CUDA(decode_fast_q8_repack(packed.ptr, rows.ptr, n, k, repacked.ptr, repacked.count, stream.ptr));
  CUDA(cudaStreamSynchronize(stream.ptr));
  const auto baseline = [&] {
    return linear(x.ptr, packed.ptr, rows.ptr, nullptr, 1, n, k, out.ptr, stream.ptr);
  };
  const auto time_mode = [&](DecodeFastMode mode) {
    return time_graph(stream.ptr, [&] {
      return decode_fast(x.ptr, packed.ptr, rows.ptr, n, k, out.ptr, stream.ptr, mode);
    });
  };
  const float base = time_graph(stream.ptr, baseline);
  const float native_warp = time_mode(DecodeFastMode::kExactWarp);
  const float native_pair = time_mode(DecodeFastMode::kExactPair);
  const float split4 = n <= 512 ? time_mode(DecodeFastMode::kWideSplit4) : 0;
  const float repack = time_graph(stream.ptr, [&] {
    return decode_fast_repacked(x.ptr, packed.ptr, rows.ptr, n, k, repacked.ptr, repacked.count,
                                out.ptr, stream.ptr);
  });
  std::printf("%6d x %-4d %-5s us: linear %.2f, warp %.2f, pair %.2f, repack %.2f",
              n, k, mixed ? "mixed" : "Q8_0", base, native_warp, native_pair, repack);
  if (split4 != 0) std::printf(", split4 %.2f", split4);
  std::printf("\n");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    // Baseline linear() can otherwise substitute the different HC split4 tree.
    const char* wide = std::getenv("MLC_NATIVE_WIDE_DOT");
    require(wide == nullptr || std::strcmp(wide, "1") != 0,
            "unset MLC_NATIVE_WIDE_DOT=1 for original-order reference");
    Stream stream;
    parity_case(13, 205, true, true, 1, stream);
    parity_case(17, 224, true, true, 0, stream);
    parity_case(513, 256, true, true, 0, stream);
    parity_case(515, 2048, true, true, 1, stream);
    parity_case(260, 8192, false, false, 0, stream);
    parity_case(6176, 2048, false, false, 0, stream);
    std::puts("gguf_decode_fast: parity passed (all supported row types, Q8 CPU oracle, repack bits)");
    if (argc > 1 && std::string(argv[1]) == "--bench") {
      bench(260, 8192, false, stream);
      bench(6176, 2048, false, stream);
      bench(6176, 2048, true, stream);
      bench(124160, 2048, false, stream);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gguf_decode_fast: %s\n", e.what());
    return 1;
  }
}
