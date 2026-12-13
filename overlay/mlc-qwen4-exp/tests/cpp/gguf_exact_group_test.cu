// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_exact_group_test.cu \
//   cpp/gguf_native/{gguf_exact_group,gguf_exact_tiled,gguf_kernels}.cu -o gguf_exact_group_test
// --cpu-only: exercise virtual tile routing without CUDA. --bench 8192: also
// time all five TP2 expert projection formats with 65536 sorted route rows.
#include "gguf_exact_group.h"

#include <cuda_runtime.h>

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

void check(cudaError_t err, const char* call) {
  if (err != cudaSuccess) throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(err));
}
#define CUDA(call) check((call), #call)

// Deterministic synthetic top-8 histogram, not a checkpoint trace. Unique
// experts per token, hot experts, cold experts and a trailing empty group.
std::vector<int32_t> histogram(int tokens) {
  std::mt19937 rng(73941);
  std::vector<int32_t> ptr(257);
  for (int t = 0; t < tokens; ++t) {
    bool used[256] = {};
    for (int j = 0; j < 8; ++j) {
      int i;
      do {
        i = rng() % (j < 3 ? 32 : 255);
      } while (used[i]);
      used[i] = true;
      ++ptr[i + 1];
    }
  }
  std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
  return ptr;
}

void check_routes(const std::vector<int32_t>& ptr) {
  const int e = static_cast<int>(ptr.size()) - 1;
  for (int tm : {16, 32}) {
    int total = 0;
    for (int tile = 0; tile < ptr.back() / tm + e; ++tile) {
      int first = 0;
      for (int j = 0; j < e; j += 32) {
        if (ptr[j] / tm + j <= tile) first = j;
      }
      int expert = first;
      for (int i = first; i < std::min(e, first + 32); ++i) {
        if (ptr[i] / tm + i <= tile) expert = i;
      }
      const int start = ptr[expert];
      const int pos = start + (tile - expert - start / tm) * tm;
      if (pos >= ptr[expert + 1]) continue;
      if (pos != total || std::upper_bound(ptr.begin(), ptr.end(), pos) - ptr.begin() != expert + 1) {
        throw std::runtime_error("virtual tile crossed expert boundary or missed a route");
      }
      total += std::min(tm, ptr[expert + 1] - pos);
    }
    if (total != ptr.back()) throw std::runtime_error("missing route at tail");
  }
}

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(s); }
  cudaStream_t s = nullptr;
};

template <typename T>
struct Device {
  explicit Device(std::size_t count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
  Device(const std::vector<T>& v, cudaStream_t s) : Device(v.size()) {
    CUDA(cudaMemcpyAsync(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, s));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  T* ptr = nullptr;
};

template <typename Launch>
float time_ms(cudaStream_t s, Launch launch) {
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  CUDA(launch());
  CUDA(cudaEventRecord(start, s));
  for (int i = 0; i < 4; ++i) CUDA(launch());
  CUDA(cudaEventRecord(stop, s));
  CUDA(cudaEventSynchronize(stop));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, start, stop));
  CUDA(cudaEventDestroy(start));
  CUDA(cudaEventDestroy(stop));
  return ms / 4;
}

void put_half(uint8_t* p, float v) {
  const uint16_t bits = static_cast<__half_raw>(__float2half_rn(v)).x;
  std::memcpy(p, &bits, 2);
}

void make_row(std::vector<uint8_t>& packed, int type, int k, std::mt19937& rng) {
  const int width = type == kQ8_0 ? 32 : type == kF32 || type == kF16 || type == kBF16 ? 1 : 256;
  const int bytes = type == kQ4_K ? 144 : type == kQ5_K ? 176 : type == kQ6_K ? 210
                    : type == kIQ4_XS ? 136 : type == kQ8_0 ? 34 : type == kF32 ? 4 : 2;
  const auto offset = packed.size();
  packed.resize(offset + k / width * bytes);
  for (int b = 0; b < k / width; ++b) {
    auto* p = packed.data() + offset + b * bytes;
    for (int i = 0; i < bytes; i += 4) {
      const uint32_t v = rng();
      std::memcpy(p + i, &v, std::min(4, bytes - i));
    }
    const float d = (1024 + rng() % 1024) * (rng() & 1 ? 0x1p-23f : -0x1p-23f);
    if (type == kF32 || type == kBF16) {
      uint32_t u;
      std::memcpy(&u, &d, 4);
      if (type == kBF16) u >>= 16;
      std::memcpy(p, &u, bytes);
    } else {
      put_half(p + (type == kQ6_K ? 208 : 0), d);
      if (type == kQ4_K || type == kQ5_K) put_half(p + 2, (1 + rng() % 4095) * 0x1p-22f);
    }
  }
}

// Do the full comparison on the device; the large down projection has over
// 134 million outputs. Only return the first mismatch, not a sample or hash.
__global__ void compare(const __half* expected, const __half* actual, int count, int* first) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < count + 19) {
    const unsigned want = j < count ? __half_as_ushort(expected[j]) : 0x5353;
    if (__half_as_ushort(actual[j]) != want) atomicMin(first, j);
  }
}

void run_case(cudaStream_t s, const std::vector<int32_t>& ptr, int n, int k,
              int format = -1, bool permute = false, bool odd_x = false) {
  const int e = static_cast<int>(ptr.size()) - 1, m = ptr.back(), count = m * n;
  const bool bench = format >= 0;
  std::mt19937 rng(724 + n + k);
  std::vector<int32_t> rows(e * n * 2), columns(k);
  std::vector<uint8_t> packed;
  if (bench) packed.reserve(static_cast<std::size_t>(e) * n * k);
  for (int c = 0; c < k; ++c) columns[c] = (k - 1 - c + 13) % k;
  constexpr int types[] = {kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kQ8_0, kF32, kF16, kBF16};
  for (int i = 0; i < e * n; ++i) {
    const int row = bench ? i : e * n - i - 1;
    if (!bench) packed.push_back(0x7b);
    const int type = bench ? format : types[row % 8];
    rows[row * 2] = !bench && row % n == 7 ? -1 : static_cast<int>(packed.size());
    rows[row * 2 + 1] = !bench && row % n == 12 ? 999 : type;
    make_row(packed, type, k, rng);
  }
  std::vector<__half> x(static_cast<std::size_t>(m) * k + 1);
  for (auto& v : x) v = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
  Device<__half> dx(x, s), ref(count), out(count + 19);
  Device<int32_t> route(ptr, s), desc(rows, s), col(columns, s), first(1);
  Device<uint8_t> data(packed, s);
  CUDA(cudaStreamSynchronize(s));  // all pageable H2D copies use the same nonblocking stream
  const auto* a = dx.ptr + odd_x;
  const auto* map = permute ? col.ptr : nullptr;
  CUDA(moe_group(a, route.ptr, data.ptr, desc.ptr, map, m, e, n, k, ref.ptr, s));
  const auto run = [&](int mode) {
    if (mode < 1) {
      const auto fn = mode < 0 ? moe_group_exact_tiled : moe_group_exact_fast;
      return fn(a, route.ptr, data.ptr, desc.ptr, map, m, e, n, k, out.ptr, s);
    }
    return moe_group_exact_fast_mode(a, route.ptr, data.ptr, desc.ptr, map, m, e, n, k,
                                     out.ptr, s, static_cast<ExactGroupMode>(mode));
  };
  float base = 0;
  for (int mode = -1; mode <= 3; ++mode) {
    CUDA(cudaMemsetAsync(first.ptr, 0x7f, sizeof(int), s));
    CUDA(cudaMemsetAsync(out.ptr, 0x53, (count + 19) * sizeof(__half), s));
    CUDA(run(mode));
    compare<<<(count + 19 + 255) / 256, 256, 0, s>>>(ref.ptr, out.ptr, count, first.ptr);
    CUDA(cudaGetLastError());
    int mismatch;
    CUDA(cudaMemcpyAsync(&mismatch, first.ptr, sizeof(int), cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    if (mismatch != 0x7f7f7f7f) {
      std::fprintf(stderr, "mode=%d type=%d M=%d E=%d N=%d K=%d token=%d row=%d\n",
                   mode, format, m, e, n, k, mismatch / n, mismatch % n);
      throw std::runtime_error("moe_group result bits or output guard differ");
    }
    if (bench && mode != 0) {
      const float ms = time_ms(s, [&] { return run(mode); });
      if (mode < 0) {
        base = ms;
      } else {
        std::printf("type=%d M=%d E=%d N=%d K=%d mode=%d bits=equal tiled=%.4f ms "
                    "fast=%.4f ms speedup=%.3fx TFLOP/s=%.3f\n", format, m, e, n, k, mode,
                    base, ms, base / ms, 2.0 * m * n * k / ms * 1.e-9);
        std::fflush(stdout);
      }
    }
  }
}
}  // namespace

// Dense twin: the only reference is the accepted exact tiling. The fixture
// uses one virtual expert, so the fast path must never consult indptr.
namespace {
void dense_case(cudaStream_t s, int m, int n, int k, int format = -1, bool odd_x = false) {
  const bool bench = format >= 0;
  std::mt19937 rng(991 + n + k + m);
  std::vector<int32_t> rows(n * 2);
  std::vector<uint8_t> packed;
  if (bench) packed.reserve(static_cast<std::size_t>(n) * k);
  constexpr int types[] = {kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kQ8_0, kF32, kF16, kBF16};
  for (int i = 0; i < n; ++i) {
    const int row = bench ? i : n - i - 1;
    if (!bench) packed.push_back(0x7b);
    rows[row * 2] = !bench && row % n == 5 ? -1 : static_cast<int>(packed.size());
    rows[row * 2 + 1] = !bench && row % n == 9 ? 999 : (bench ? format : types[row % 8]);
    make_row(packed, bench ? format : types[row % 8], k, rng);
  }
  std::vector<__half> x(static_cast<std::size_t>(m) * k + 1);
  for (auto& v : x) v = __float2half_rn((static_cast<int>(rng() % 65537) - 32768) * 0x1p-16f);
  Device<__half> dx(x, s), ref(m * n), out(m * n + 19);
  Device<int32_t> desc(rows, s), first(1);
  Device<uint8_t> data(packed, s);
  CUDA(cudaStreamSynchronize(s));
  const auto* a = dx.ptr + odd_x;
  auto reference = [&] {
    return linear_exact_tiled(a, data.ptr, desc.ptr, nullptr, m, n, k, ref.ptr, s);
  };
  auto candidate = [&] {
    return linear_exact_fast(a, data.ptr, desc.ptr, nullptr, m, n, k, out.ptr, s);
  };
  int mismatch;
  for (int rep = 0; rep < 2; ++rep) {
    CUDA(cudaMemsetAsync(ref.ptr, 0x3a, m * n * 2, s));
    CUDA(cudaMemsetAsync(out.ptr, 0x53, (m * n + 19) * 2, s));
    CUDA(cudaMemsetAsync(first.ptr, 0x7f, 4, s));
    CUDA(reference());
    CUDA(candidate());
    compare<<<(m * n + 19 + 255) / 256, 256, 0, s>>>(ref.ptr, out.ptr, m * n, first.ptr);
    CUDA(cudaMemcpyAsync(&mismatch, first.ptr, 4, cudaMemcpyDeviceToHost, s));
    CUDA(cudaStreamSynchronize(s));
    if (mismatch != 0x7f7f7f7f) {
      std::fprintf(stderr, "dense M=%d N=%d K=%d type=%d odd=%d mismatch=%d\n", m, n, k, format, odd_x, mismatch);
      throw std::runtime_error("dense fast result bits or output guard differ");
    }
  }
  if (bench) {
    const float base = time_ms(s, reference), fast = time_ms(s, candidate);
    std::printf("dense type=%d M=%d N=%d K=%d bits=equal tiled=%.4f ms fast=%.4f ms speedup=%.3fx\n",
                format, m, n, k, base, fast, base / fast);
    std::fflush(stdout);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const std::vector<int32_t> uneven{0, 0, 1, 1, 17, 49, 50, 50, 193, 193};
    check_routes(uneven);
    check_routes(histogram(8192));
    for (int e : {1, 31, 32, 33, 255, 256, 257, 1023, 1024}) {
      std::vector<int32_t> p(e + 1, 0);
      for (int i = 1; i <= e; ++i) p[i] = p[i - 1] + (i % 6 ? (i * 47) % 91 : 0);
      check_routes(p);
    }
    std::puts("PASS: virtual tiles cover sorted expert intervals exactly once (CPU)");
    if (argc == 2 && std::string(argv[1]) == "--cpu-only") return 0;
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    if (argc != 1 && (!bench || argc > 3)) throw std::runtime_error("usage: [--cpu-only | --bench [tokens]]");
    const int tokens = argc == 3 ? std::stoi(argv[2]) : 512;
    if (tokens < 512 || tokens > 8192) throw std::runtime_error("expected 512..8192 tokens");
    Stream stream;
    const auto s = stream.s;
    run_case(s, uneven, 35, 512);
    run_case(s, uneven, 17, 256);
    run_case(s, uneven, 33, 2048);
    run_case(s, uneven, 33, 512, -1, true);
    run_case(s, uneven, 31, 256, -1, false, true);
    run_case(s, {0, 0, 3, 7, 12}, 16, 512);
    run_case(s, histogram(512), 19, 256);
    std::puts("PASS: exact grouped MoE matches moe_group, including empty/uneven experts and mixed rows");
    dense_case(s, 33, 512, 2048);
    dense_case(s, 17, 260, 8192);
    dense_case(s, 32, 2048, 256);
    dense_case(s, 61, 4608, 2048, -1, true);
    dense_case(s, 64, 640, 2048, kQ4_K, true);  // unaligned x: fallback
    std::puts("PASS: dense fast mixed rows match linear_exact_tiled (fallbacks included)");
    if (bench) {
      const auto ptr = histogram(tokens);
      for (int type : {kQ4_K, kQ5_K, kIQ4_XS}) run_case(s, ptr, 512, 2048, type);
      for (int type : {kQ5_K, kQ6_K}) run_case(s, ptr, 2048, 256, type);
      for (int type : {kQ4_K, kQ5_K, kIQ4_XS, kQ6_K}) {
        dense_case(s, tokens, 4608, 2048, type);
        dense_case(s, tokens, 2048, 2048, type);
        dense_case(s, tokens, 640, 2048, type);
        dense_case(s, tokens, 512, 2048, type);
      }
      dense_case(s, tokens, 2048, 256, kQ5_K);
      dense_case(s, tokens, 2048, 256, kQ6_K);
    }
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
