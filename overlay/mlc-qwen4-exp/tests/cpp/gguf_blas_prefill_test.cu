// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 numerical test and opt-in microbenchmark, from the project root:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_blas_prefill_test.cu \
//     cpp/gguf_native/gguf_blas_prefill.cu cpp/gguf_native/gguf_prefill.cu \
//     -lcublas -o gguf_blas_prefill_test
//   ./gguf_blas_prefill_test [--bench]

#include "gguf_blas_prefill.h"
#include "gguf_prefill.h"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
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

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

template <typename T>
struct Device {
  explicit Device(std::size_t count) : count(count) { CHECK(cudaMalloc(&ptr, bytes())); }
  explicit Device(const std::vector<T>& values) : Device(values.size()) {
    CHECK(cudaMemcpy(ptr, values.data(), bytes(), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  std::size_t bytes() const { return count * sizeof(T); }
  std::vector<T> read() const {
    std::vector<T> result(count);
    CHECK(cudaMemcpy(result.data(), ptr, bytes(), cudaMemcpyDeviceToHost));
    return result;
  }
  T* ptr = nullptr;
  const std::size_t count;
};

struct Stream {
  Stream() { CHECK(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

struct Blas {
  Blas() { CHECK(cublasCreate(&ptr)); }
  ~Blas() { cublasDestroy(ptr); }
  cublasHandle_t ptr = nullptr;
};

struct Event {
  Event() { CHECK(cudaEventCreate(&ptr)); }
  ~Event() { cudaEventDestroy(ptr); }
  cudaEvent_t ptr = nullptr;
};

void put16(uint8_t* p, unsigned v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

uint16_t half_bits(__half v) { return static_cast<__half_raw>(v).x; }

void put_half(uint8_t* p, float f) { put16(p, half_bits(__float2half_rn(f))); }

int block_width(GGMLType type) {
  return type == kQ8_0 ? 32 : (type <= kF16 || type == kBF16 ? 1 : 256);
}

int block_bytes(GGMLType type) {
  switch (type) {
    case kF32: return 4;
    case kF16:
    case kBF16: return 2;
    case kQ8_0: return 34;
    case kQ4_K: return 144;
    case kQ5_K: return 176;
    case kQ6_K: return 210;
    case kIQ4_XS: return 136;
  }
  throw std::logic_error("invalid test fixture GGML type");
}

// Generate logical quant values/scales independently from the decoder, then pack them.
// Small power-of-two multiples keep intermediate products exact in FP32 (including FMA).
void make_block(GGMLType type, int seed, uint8_t* p, __half* w) {
  const float d = (1 + seed % 89) * 0x1p-17f;
  const float dm = (1 + seed % 47) * 0x1p-16f;
  const auto rounded = [](float x) { return __float2half_rn(x == 0.f ? 0.f : x); };
  if (block_width(type) == 1) {
    float f = (seed % 70141 - 35070) * 0x1p-16f;
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if (type == kBF16) {
      put16(p, bits >> 16);
      bits &= 0xffff0000u;
      std::memcpy(&f, &bits, sizeof(bits));
    } else if (type == kF16) {
      put_half(p, f);
    } else {
      put16(p, bits);
      put16(p + 2, bits >> 16);
    }
    *w = rounded(f);
  } else if (type == kQ8_0) {
    put_half(p, d);
    for (int i = 0; i < 32; ++i) {
      const int q = (seed + 13 * i) % 256 - 128;
      p[2 + i] = static_cast<uint8_t>(q);
      w[i] = rounded(d * q);
    }
  } else if (type == kQ4_K || type == kQ5_K) {
    const bool has_high = type == kQ5_K;
    put_half(p, d);
    put_half(p + 2, dm);
    for (int g = 0; g < 8; ++g) {
      const int scale = (seed + 17 * g) % 64;
      const int minimum = (3 * seed + 23 * g) % 64;
      if (g < 4) {
        p[4 + g] |= scale;
        p[8 + g] |= minimum;
      } else {
        p[g] |= (scale / 16) * 64;
        p[g + 4] |= (minimum / 16) * 64;
        p[g + 8] = minimum % 16 * 16 + scale % 16;
      }
      for (int j = 0; j < 32; ++j) {
        const int q = (seed + 13 * j + 7 * g) % (has_high ? 32 : 16);
        p[(has_high ? 48 : 16) + g / 2 * 32 + j] |= (q % 16) << (g % 2 * 4);
        if (has_high) p[16 + j] |= (q / 16) << g;
        w[g * 32 + j] = rounded(d * (scale * q) - dm * minimum);
      }
    }
  } else if (type == kQ6_K) {
    put_half(p + 208, d);
    for (int i = 0; i < 256; ++i) {
      const int s = (seed + 31 * (i / 16)) % 256 - 128;
      const int q = (seed + 11 * i + 19 * (i / 32)) % 64;
      const int half = i / 128, group = (i / 32) % 4, lane = i % 32;
      p[192 + i / 16] = static_cast<uint8_t>(s);
      p[half * 64 + (group % 2) * 32 + lane] |= (q % 16) << ((group / 2) * 4);
      p[128 + half * 32 + lane] |= (q / 16) << (group * 2);
      w[i] = rounded(d * (s * (q - 32)));
    }
  } else {
    constexpr int lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,    13,   25,  38,  53,  69,  89, 113};
    put_half(p, d);
    unsigned msb = 0;
    for (int g = 0; g < 8; ++g) {
      const int s = (seed + 13 * g) % 64;
      msb |= (s / 16) << (2 * g);
      p[4 + g / 2] |= (s % 16) << ((g % 2) * 4);
      for (int j = 0; j < 16; ++j) {
        const int q0 = (seed + j + g) % 16, q1 = (seed + 15 - j + 3 * g) % 16;
        p[8 + 16 * g + j] = q0 + 16 * q1;
        w[32 * g + j] = rounded(d * ((s - 32) * lut[q0]));
        w[32 * g + j + 16] = rounded(d * ((s - 32) * lut[q1]));
      }
    }
    put16(p + 2, msb);
  }
}

struct Matrix {
  Matrix(int n, int k, const std::vector<GGMLType>& types) : rows(2 * n), w(n * k) {
    for (int r = 0; r < n; ++r) {
      const auto type = types[r % types.size()];
      packed.insert(packed.end(), 1 + r % 3, 0xb5);  // Exercise byte-aligned source rows.
      rows[2 * r] = static_cast<int32_t>(packed.size());
      rows[2 * r + 1] = type;
      for (int c = 0; c < k; c += block_width(type)) {
        const auto start = packed.size();
        packed.resize(start + block_bytes(type), 0);
        make_block(type, 113 * r + 193 * c + 99, packed.data() + start, w.data() + r * k + c);
      }
    }
  }

  std::vector<int32_t> rows;
  std::vector<__half> w;
  std::vector<uint8_t> packed;
};

std::vector<__half> activation(int m, int k) {
  std::vector<__half> x(static_cast<std::size_t>(m) * k);
  uint32_t state = 1387;
  for (auto& v : x) {
    state = 1664525u * state + 1013904223u;
    v = __float2half_rn((static_cast<int>((state >> 16) % 257) - 128) * 0x1p-10f);
  }
  return x;
}

void exact_weight(__half got, __half want) {
  const auto a = half_bits(got), b = half_bits(want);
  // Signed zero is immaterial for GEMM and can arise from a negative GGML scale.
  require(a == b || ((a | b) == 0x8000 && !(a & 0x7fff) && !(b & 0x7fff)),
          "decoded FP16 weight did not match CPU oracle");
}

void dense(const Blas& blas, cudaStream_t stream, int m, int n, int k,
           const std::vector<GGMLType>& types) {
  Matrix weights(n, k, types);
  weights.rows[2 * (n - 2)] = -1;
  weights.rows[2 * (n - 1) + 1] = -17;
  const auto x = activation(m, k);
  std::vector<int32_t> columns(k);
  for (int i = 0; i < k; ++i) columns[i] = (k - 1 - i + 7) % k;
  const Device<uint8_t> packed(weights.packed);
  const Device<int32_t> rows(weights.rows), permutation(columns);
  const std::size_t out_count = static_cast<std::size_t>(m) * n;
  const std::size_t w_count = static_cast<std::size_t>(n) * k;
  const Device<__half> input(x), scratch(w_count + 13), wmma(out_count);
  const Device<__half> identity(out_count + 9), permuted(out_count + 9);
  const auto scratch_bytes = gguf_blas_prefill_scratch_bytes(n, k);
  require(scratch_bytes == w_count * sizeof(__half), "incorrect scratch sizing");
  CHECK(cudaMemsetAsync(scratch.ptr, 0x55, scratch.bytes(), stream));
  CHECK(cudaMemsetAsync(identity.ptr, 0x55, identity.bytes(), stream));
  CHECK(cudaMemsetAsync(permuted.ptr, 0x55, permuted.bytes(), stream));

  // Same scratch, back-to-back with no host synchronization; verify both outputs.
  CHECK(gguf_blas_prefill_linear(blas.ptr, input.ptr, packed.ptr, rows.ptr, nullptr, m, n, k,
                                 identity.ptr, scratch.ptr, scratch_bytes));
  CHECK(gguf_blas_prefill_linear(blas.ptr, input.ptr, packed.ptr, rows.ptr, permutation.ptr, m, n, k,
                                 permuted.ptr, scratch.ptr, scratch_bytes));
  CHECK(linear_prefill(input.ptr, packed.ptr, rows.ptr, permutation.ptr, m, n, k, wmma.ptr,
                        stream));
  CHECK(cudaStreamSynchronize(stream));
  const auto got_w = scratch.read();
  const auto got_wmma = wmma.read();
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      const auto got = got_w[r * k + columns[c]];
      if (r >= n - 2) {
        require(std::isnan(__half2float(got)), "invalid descriptor did not decode to NaN");
      } else {
        exact_weight(got, weights.w[r * k + c]);
      }
    }
  }
  for (std::size_t i = w_count; i < got_w.size(); ++i) {
    require(half_bits(got_w[i]) == 0x5555, "dequant wrote outside scratch matrix");
  }
  for (const bool perm : {false, true}) {
    const auto got = perm ? permuted.read() : identity.read();
    for (int i = 0; i < m; ++i) {
      for (int r = 0; r < n; ++r) {
        const auto pos = static_cast<std::size_t>(i) * n + r;
        const float actual = __half2float(got[pos]);
        if (r >= n - 2) {
          require(std::isnan(actual), "invalid weight row did not yield NaN output column");
          continue;
        }
        double want = 0., magnitude = 0.;
        for (int c = 0; c < k; ++c) {
          const double product = __half2float(weights.w[r * k + c]) *
                                 __half2float(x[i * k + (perm ? columns[c] : c)]);
          want += product;
          magnitude += std::abs(product);
        }
        const float expected = __half2float(__float2half_rn(static_cast<float>(want)));
        const double tolerance = 2e-6 + 2e-6 * magnitude + 0.000977 * std::abs(expected);
        if (!(std::abs(actual - expected) <= tolerance)) {
          std::fprintf(stderr, "M=%d N=%d K=%d perm=%d i=%d r=%d: got %.9g expected %.9g\n",
                       m, n, k, perm, i, r, actual, expected);
          throw std::runtime_error("cuBLAS did not match CPU oracle");
        }
        if (perm) {
          require(std::abs(actual - __half2float(got_wmma[pos])) <= 2 * tolerance,
                  "cuBLAS did not match WMMA");
        }
      }
    }
    for (std::size_t i = out_count; i < got.size(); ++i) {
      require(half_bits(got[i]) == 0x5555, "GEMM wrote outside output matrix");
    }
  }
  require(packed.read() == weights.packed, "packed bytes were modified");
}

void selected_rows(const Blas& blas, cudaStream_t stream) {
  constexpr int k = 67, source_n = 5, n = 6;
  Matrix matrix(source_n, k, {kF16, kBF16, kF32});
  matrix.rows[2] = 0;
  matrix.rows[3] = kQ8_0;  // Unsupported partial GGML block.
  const std::vector<int32_t> ids{2, 4, 2, 1, -1, source_n};
  const Device<uint8_t> packed(matrix.packed);
  const Device<int32_t> rows(matrix.rows), selected(ids);
  const Device<__half> scratch(n * k);
  CHECK(gguf_blas_prefill_dequantize(packed.ptr, rows.ptr, nullptr, selected.ptr, source_n, n, k,
                                     scratch.ptr, scratch.bytes(), stream));
  CHECK(cudaStreamSynchronize(stream));
  const auto got = scratch.read();
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < k; ++c) {
      if (r < 3) {
        exact_weight(got[r * k + c], matrix.w[ids[r] * k + c]);
      } else {
        require(std::isnan(__half2float(got[r * k + c])), "invalid selected row was not NaN");
      }
    }
  }

  require(gguf_blas_prefill_scratch_bytes(0, k) == 0, "invalid scratch size accepted");
  require(gguf_blas_prefill_dequantize(packed.ptr, rows.ptr, nullptr, nullptr, source_n, n, k,
                                       scratch.ptr, scratch.bytes(), stream) == cudaErrorInvalidValue,
          "implicit source row range out of bounds");
  require(gguf_blas_prefill_dequantize(packed.ptr, rows.ptr, nullptr, selected.ptr, source_n, n, k,
                                       scratch.ptr, scratch.bytes() - 1, stream) == cudaErrorInvalidValue,
          "insufficient scratch accepted");
  const Device<__half> x(activation(1, k)), out(n);
  require(gguf_blas_prefill_linear(blas.ptr, x.ptr, packed.ptr, rows.ptr, nullptr, 1, source_n, k,
                                    out.ptr, scratch.ptr, source_n * k * sizeof(__half) - 1) ==
              CUBLAS_STATUS_INVALID_VALUE,
          "GEMM accepted insufficient scratch");
  CHECK(gguf_blas_prefill_linear(nullptr, nullptr, nullptr, nullptr, nullptr, 0, n, k, nullptr,
                                 nullptr, 0));
}

template <typename Launch>
float time(cudaStream_t stream, const Launch& run) {
  const Event start, end;
  constexpr int repeats = 16;
  for (int i = 0; i < 3; ++i) run();
  CHECK(cudaEventRecord(start.ptr, stream));
  for (int i = 0; i < repeats; ++i) run();
  CHECK(cudaEventRecord(end.ptr, stream));
  CHECK(cudaEventSynchronize(end.ptr));
  float ms;
  CHECK(cudaEventElapsedTime(&ms, start.ptr, end.ptr));
  return ms / repeats;
}

void benchmark(const Blas& blas, cudaStream_t stream, int m) {
  constexpr int n = 6176, k = 2048;
  // Full packed matrix, not aliased rows, so load traffic is representative of TP2 GDN.
  const Matrix weights(n, k, {kQ8_0});
  const Device<uint8_t> packed(weights.packed);
  const Device<int32_t> rows(weights.rows);
  const Device<__half> input(activation(m, k)), out(static_cast<std::size_t>(m) * n),
      scratch(static_cast<std::size_t>(n) * k);
  const float wmma_ms = time(stream, [&] {
    CHECK(linear_prefill(input.ptr, packed.ptr, rows.ptr, nullptr, m, n, k, out.ptr, stream));
  });
  const float decode_ms = time(stream, [&] {
    CHECK(gguf_blas_prefill_dequantize(packed.ptr, rows.ptr, nullptr, nullptr, n, n, k, scratch.ptr,
                                       scratch.bytes(), stream));
  });
  const float blas_ms = time(stream, [&] {
    CHECK(gguf_blas_prefill_linear(blas.ptr, input.ptr, packed.ptr, rows.ptr, nullptr, m, n, k,
                                   out.ptr, scratch.ptr, scratch.bytes()));
  });
  std::printf("GDN Q8_0 [%d,%d,%d]: WMMA %.3f ms, dequant %.3f ms, dequant+cuBLAS %.3f ms "
              "(%.2fx)\n", m, n, k, wmma_ms, decode_ms, blas_ms, wmma_ms / blas_ms);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const Stream stream;
    const Blas blas;
    CHECK(gguf_blas_prefill_configure(blas.ptr, stream.ptr));
    const std::vector<GGMLType> mixed{kQ4_K, kQ8_0, kQ5_K, kQ6_K, kIQ4_XS, kF16, kBF16, kF32};
    dense(blas, stream.ptr, 128, 64, 512, mixed);
    dense(blas, stream.ptr, 37, 23, 1280, mixed);
    dense(blas, stream.ptr, 13, 17, 96, {kQ8_0, kF16, kBF16, kF32});
    dense(blas, stream.ptr, 19, 11, 67, {kF16, kBF16, kF32});
    selected_rows(blas, stream.ptr);
    std::puts("PASS: GGUF scratch dequantization and cuBLAS prefill match CPU and WMMA oracles");
    if (argc == 2 && std::string(argv[1]) == "--bench") {
      for (int m : {128, 1024, 2048}) benchmark(blas, stream.ptr, m);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
