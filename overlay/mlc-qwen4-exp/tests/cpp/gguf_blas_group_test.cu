// SPDX-License-Identifier: Apache-2.0
// From the project root:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_blas_group_test.cu \
//     cpp/gguf_native/gguf_blas_group.cu cpp/gguf_native/gguf_blas_prefill.cu \
//     cpp/gguf_native/gguf_prefill.cu -lcublas -o gguf_blas_group_test
//   ./gguf_blas_group_test [--host-only | --bench]
// --host-only does not initialize CUDA; --bench additionally measures native TP2 geometries.

#include "gguf_blas_group.h"
#include "gguf_prefill.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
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
void check(cublasStatus_t status, const char* call) {
  if (status != CUBLAS_STATUS_SUCCESS) {
    throw std::runtime_error(std::string(call) + ": " + std::to_string(status));
  }
}
#define CHECK(call) check((call), #call)

void require(bool result, const char* description) {
  if (!result) throw std::runtime_error(description);
}

template <typename T>
struct Device {
  explicit Device(std::size_t count) : count(count) { CHECK(cudaMalloc(&p, bytes())); }
  explicit Device(const std::vector<T>& src) : Device(src.size()) {
    CHECK(cudaMemcpy(p, src.data(), bytes(), cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(p); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::size_t bytes() const { return count * sizeof(T); }
  std::vector<T> read() const {
    std::vector<T> r(count);
    CHECK(cudaMemcpy(r.data(), p, bytes(), cudaMemcpyDeviceToHost));
    return r;
  }
  T* p = nullptr;
  const std::size_t count;
};

struct Context {
  Context() {
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(cublasCreate(&handle));
    CHECK(gguf_blas_prefill_configure(handle, stream));
  }
  ~Context() {
    cudaStreamSynchronize(stream);
    cublasDestroy(handle);
    cudaStreamDestroy(stream);
  }
  cudaStream_t stream = nullptr;
  cublasHandle_t handle = nullptr;
};

struct Event {
  Event() { CHECK(cudaEventCreate(&p)); }
  ~Event() { cudaEventDestroy(p); }
  cudaEvent_t p = nullptr;
};

std::vector<int32_t> histogram(int tokens, int e) {
  std::mt19937 rng(1197);
  std::vector<int32_t> indptr(e + 1);
  // Top-8 never sends two routes from the same token to the same expert.
  require(e >= 8, "top-8 benchmark requires at least 8 experts");
  for (int i = 0; i < tokens; ++i) {
    int chosen[8];
    for (int r = 0; r < 8; ++r) {
      int id;
      do {
        id = rng() % e;
      } while (std::find(chosen, chosen + r, id) != chosen + r);
      chosen[r] = id;
      ++indptr[id + 1];
    }
  }
  std::partial_sum(indptr.begin(), indptr.end(), indptr.begin());
  return indptr;
}

// Validate the virtual-start proof independently of CUDA for balanced and highly skewed
// routing, including empty experts and tile multiples. Each real route is written once,
// and each scratch C matrix is used exactly once (cuBLAS requires no overlap).
void schedule(const std::vector<int32_t>& ptr, int tile) {
  const int m = ptr.back(), e = static_cast<int>(ptr.size()) - 1;
  const int batches = m / tile + e;
  const int c_slots = e + std::min(m / tile, e * (tile - 1) / tile);
  std::vector<int> routes(m), c(c_slots);
  int current = 0;
  int seen_full = 0;
  for (int batch = 0; batch < batches; ++batch) {
    while (current + 1 < e && ptr[current + 1] / tile + current + 1 <= batch) ++current;
    const int lo = ptr[current], hi = ptr[current + 1];
    const int slot = batch - (lo / tile + current);
    const int from = lo + slot * tile;
    for (int row = from; row < hi && row < from + tile; ++row) ++routes[row];
    if (hi - from >= tile) {
      ++seen_full;
    } else {
      const int pos = batch - seen_full;
      require(pos >= 0 && pos < c_slots && c[pos]++ == 0, "scratch C slot overlap or OOB");
    }
  }
  require(std::all_of(routes.begin(), routes.end(), [](int x) { return x == 1; }),
          "virtual schedule lost or duplicated a routed row");
}

void host_tests() {
  constexpr auto cap = 768ull * 1024 * 1024;
  for (int t : {16, 32, 64}) {
    for (int tokens : {1024, 2048}) {
      auto gate = gguf_blas_group_scratch_bytes(tokens * 8, 256, 512, 2048, t);
      auto down = gguf_blas_group_scratch_bytes(tokens * 8, 256, 2048, 256, t);
      require(gate > (512ull << 20) && gate < cap && down > (256ull << 20) && down < cap,
              "unexpected TP2 scratch allocation");
      std::printf("tokens=%d tile=%d gate/up=%.3f MiB down=%.3f MiB\n", tokens, t,
                  gate / 1048576.0, down / 1048576.0);
      schedule(histogram(tokens, 256), t);
    }
    schedule({0, 0, 1, 1, 17, 20, 84, 87, 157, 157}, t);
    schedule({0, 0, 16384, 16384}, t);
    schedule({0, t - 1, t, 2 * t - 1, 3 * t - 1, 4 * t - 2}, t);
    schedule({0, 0, 0}, t);
  }
  require(gguf_blas_group_scratch_bytes(99, 257, 8, 8, 16) == 0, "accepted too many experts");
  require(gguf_blas_group_scratch_bytes(99, 256, 9, 8, 16) == 0, "accepted odd weight height");
  require(gguf_blas_group_scratch_bytes(99, 256, 8, 8, 17) == 0, "accepted unknown tile");
  CHECK(gguf_blas_group(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 0, 16, 8, 8, 16,
                         nullptr, nullptr, 0));
}

void put16(uint8_t* bytes, uint16_t x) {
  bytes[0] = x & 255;
  bytes[1] = x >> 8;
}

void numerical(const Context& ctx) {
  constexpr int n = 24, k = 64, e = 9;
  const std::vector<int32_t> ptr{0, 0, 1, 1, 17, 20, 84, 87, 157, 157};
  const int m = ptr.back();
  std::vector<int32_t> columns(k), rows(2 * e * n);
  std::vector<__half> x(m * k);
  std::vector<int> w(e * n * k);
  std::vector<uint8_t> packed(1 + w.size() * 2);
  for (int i = 0; i < k; ++i) columns[i] = (7 + 13 * i) % k;
  for (int i = 0; i < m * k; ++i) x[i] = __float2half_rn(((i * 53 + i / k) % 17 - 8) / 32.f);
  for (int r = 0; r < e * n; ++r) {
    rows[2 * r] = 1 + 2 * r * k;
    rows[2 * r + 1] = kF16;
    for (int c = 0; c < k; ++c) {
      w[r * k + c] = (r * 479 + c * 373) % 19 - 9;
      const auto h = __float2half_rn(w[r * k + c] / 32.f);
      put16(packed.data() + rows[2 * r] + 2 * c, static_cast<__half_raw>(h).x);
    }
  }
  const Device<__half> input(x), baseline(m * n), output(m * n + 13);
  const Device<int32_t> descriptors(rows), indptr(ptr), perm(columns);
  const Device<uint8_t> weight(packed), scratch(gguf_blas_group_scratch_bytes(m, e, n, k, 64));
  CHECK(moe_group_prefill(input.p, indptr.p, weight.p, descriptors.p, perm.p, m, e, n, k,
                           baseline.p, ctx.stream));
  CHECK(cudaStreamSynchronize(ctx.stream));
  const auto ref = baseline.read();
  for (int t : {64, 16, 32}) {
    CHECK(cudaMemsetAsync(output.p, 0x55, output.bytes(), ctx.stream));
    CHECK(gguf_blas_group(ctx.handle, input.p, indptr.p, weight.p, descriptors.p, nullptr, m, e,
                           n, k, t, output.p, scratch.p, scratch.bytes()));
    // Reuse scratch with no intervening host synchronization.
    CHECK(gguf_blas_group(ctx.handle, input.p, indptr.p, weight.p, descriptors.p, perm.p, m, e,
                           n, k, t, output.p, scratch.p, scratch.bytes()));
    CHECK(cudaStreamSynchronize(ctx.stream));
    const auto got = output.read();
    for (int expert = 0; expert < e; ++expert) {
      for (int i = ptr[expert]; i < ptr[expert + 1]; ++i) {
        for (int r = 0; r < n; ++r) {
          float want = 0.f;
          for (int c = 0; c < k; ++c) {
            want += (w[(expert * n + r) * k + c] / 32.f) * __half2float(x[i * k + columns[c]]);
          }
          const float actual = __half2float(got[i * n + r]);
          require(actual == __half2float(__float2half_rn(want)), "routing/precision mismatch");
          require(actual == __half2float(ref[i * n + r]), "WMMA comparison mismatch");
        }
      }
    }
    for (std::size_t i = m * n; i < got.size(); ++i) {
      require(static_cast<__half_raw>(got[i]).x == 0x5555, "grouped projection wrote past output");
    }
  }
}

template <typename Launch>
float time_ms(cudaStream_t stream, const Launch& run) {
  constexpr int repeats = 8;
  const Event start, end;
  run();
  run();
  CHECK(cudaEventRecord(start.p, stream));
  for (int i = 0; i < repeats; ++i) run();
  CHECK(cudaEventRecord(end.p, stream));
  CHECK(cudaEventSynchronize(end.p));
  float ms;
  CHECK(cudaEventElapsedTime(&ms, start.p, end.p));
  return ms / repeats;
}

void benchmark(const Context& ctx, const char* label, int tokens, int n, int k) {
  constexpr int e = 256;
  const int m = tokens * 8;
  const int blocks = k / 256;
  constexpr int block_bytes = 144;
  std::vector<uint8_t> packed(static_cast<std::size_t>(e) * n * blocks * block_bytes);
  std::vector<int32_t> rows(e * n * 2);
  for (int r = 0; r < e * n; ++r) {
    rows[2 * r] = r * blocks * block_bytes;
    rows[2 * r + 1] = kQ4_K;
    for (int b = 0; b < blocks; ++b) {
      uint8_t* block = packed.data() + rows[2 * r] + b * block_bytes;
      for (int j = 4; j < block_bytes; ++j) block[j] = (j * 3 + r * 13 + b * 19) & 255;
      put16(block, 0x1800);
      put16(block + 2, 0x1400);
    }
  }
  const Device<int32_t> indptr(histogram(tokens, e)), descriptors(rows);
  const Device<uint8_t> p(packed), scratch(gguf_blas_group_scratch_bytes(m, e, n, k, 64));
  const Device<__half> x(static_cast<std::size_t>(m) * k), out(static_cast<std::size_t>(m) * n);
  CHECK(cudaMemsetAsync(x.p, 0x33, x.bytes(), ctx.stream));
  const float wmma = time_ms(ctx.stream, [&] {
    CHECK(moe_group_prefill(x.p, indptr.p, p.p, descriptors.p, nullptr, m, e, n, k, out.p,
                             ctx.stream));
  });
  const float dequant = time_ms(ctx.stream, [&] {
    CHECK(gguf_blas_prefill_dequantize(p.p, descriptors.p, nullptr, nullptr, e * n, e * n, k,
                                       reinterpret_cast<__half*>(scratch.p), scratch.bytes(),
                                       ctx.stream));
  });
  for (int t : {16, 32, 64}) {
    const float blas = time_ms(ctx.stream, [&] {
      CHECK(gguf_blas_group(ctx.handle, x.p, indptr.p, p.p, descriptors.p, nullptr, m, e, n, k, t,
                             out.p, scratch.p, scratch.bytes()));
    });
    std::printf("%s %d tokens/%d routes tile=%d: WMMA %.3f ms, dequant %.3f ms, "
                "cuBLAS incl. dequant %.3f ms (%.2fx)\n", label, tokens, m, t, wmma, dequant,
                blas, wmma / blas);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    host_tests();
    if (argc == 2 && std::string(argv[1]) == "--host-only") return 0;
    const Context ctx;
    numerical(ctx);
    std::puts("PASS: bounded grouped cuBLAS matched CPU and WMMA for ragged routes");
    if (argc == 2 && std::string(argv[1]) == "--bench") {
      for (int tokens : {1024, 2048}) {
        benchmark(ctx, "gate/up Q4_K", tokens, 512, 2048);
        benchmark(ctx, "down Q4_K", tokens, 2048, 256);
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
