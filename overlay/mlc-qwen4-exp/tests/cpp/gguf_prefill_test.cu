// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 numerical test and optional synthetic microbenchmark:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gguf_prefill_test.cu \
//     cpp/gguf_native/gguf_prefill.cu cpp/gguf_native/gguf_kernels.cu -o gguf_prefill_test
//   ./gguf_prefill_test [--bench]

#include "gguf_prefill.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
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

template <typename T>
struct Device {
  explicit Device(std::size_t size) : size(size) { CUDA(cudaMalloc(&ptr, bytes())); }
  explicit Device(const std::vector<T>& values) : Device(values.size()) {
    CUDA(cudaMemcpy(ptr, values.data(), bytes(), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  std::size_t bytes() const { return size * sizeof(T); }
  T* ptr = nullptr;
  std::size_t size;
};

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

int block_width(GGMLType t) { return t == kQ8_0 ? 32 : (t <= kF16 || t == kBF16 ? 1 : 256); }

int block_bytes(GGMLType t) {
  switch (t) {
    case kF32: return 4;
    case kF16:
    case kBF16: return 2;
    case kQ8_0: return 34;
    case kQ4_K: return 144;
    case kQ5_K: return 176;
    case kQ6_K: return 210;
    case kIQ4_XS: return 136;
  }
  throw std::logic_error("unsupported fixture type");
}

void put16(uint8_t* p, unsigned v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

void put_half(uint8_t* p, float f) { put16(p, __half_as_ushort(__float2half_rn(f))); }

// Generate logical quants/scales first, then pack them separately. The CPU matmul oracle
// consumes the original values (rounded to FP16) without using a device decoder or bit indices.
void fixture_block(GGMLType t, std::mt19937& rng, uint8_t* block, float* w) {
  const auto pick = [&](int max) { return static_cast<int>(rng() % max); };
  const float d = (pick(2) ? 1.f : -1.f) * (1 + pick(251)) / 524288.f;
  if (block_width(t) == 1) {
    float f = (pick(32768) - 16384) / 32768.f;
    uint32_t bits;
    std::memcpy(&bits, &f, sizeof(bits));
    if (t == kF32) {
      put16(block, bits);
      put16(block + 2, bits >> 16);
    } else if (t == kF16) {
      put_half(block, f);
      f = __half2float(__float2half_rn(f));
    } else {
      put16(block, bits >> 16);
      bits &= 0xffff0000u;
      std::memcpy(&f, &bits, sizeof(bits));
    }
    *w = f;
  } else if (t == kQ8_0) {
    put_half(block, d);
    for (int i = 0; i < 32; ++i) {
      const int q = pick(256) - 128;
      block[2 + i] = static_cast<uint8_t>(q);
      w[i] = d * q;
    }
  } else if (t == kQ4_K || t == kQ5_K) {
    const bool q5 = t == kQ5_K;
    const float dm = (1 + pick(251)) / 524288.f;
    put_half(block, d);
    put_half(block + 2, dm);
    for (int g = 0; g < 8; ++g) {
      const int scale = pick(64), minimum = pick(64);
      if (g < 4) {
        block[4 + g] |= scale;
        block[8 + g] |= minimum;
      } else {
        block[g] |= (scale / 16) * 64;
        block[g + 4] |= (minimum / 16) * 64;
        block[g + 8] = minimum % 16 * 16 + scale % 16;
      }
      for (int i = 0; i < 32; ++i) {
        const int q = pick(q5 ? 32 : 16);
        block[(q5 ? 48 : 16) + g / 2 * 32 + i] |= (q % 16) << (g % 2 * 4);
        if (q5) block[16 + i] |= (q / 16) << g;
        w[g * 32 + i] = d * (scale * q) - dm * minimum;
      }
    }
  } else if (t == kQ6_K) {
    put_half(block + 208, d);
    for (int region = 0; region < 16; ++region) {
      const int scale = pick(256) - 128;
      const int half = region / 8;
      const int g = region / 2 % 4;
      block[192 + region] = static_cast<uint8_t>(scale);
      for (int l = 0; l < 16; ++l) {
        const int q = pick(64);
        const int i = region % 2 * 16 + l;
        block[half * 64 + g % 2 * 32 + i] |= (q % 16) << (g / 2 * 4);
        block[128 + half * 32 + i] |= (q / 16) << (g * 2);
        w[region * 16 + l] = d * (scale * (q - 32));
      }
    }
  } else {
    constexpr int lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                              1,    13,   25,  38,  53,  69,  89, 113};
    put_half(block, d);
    unsigned msb = 0;
    for (int g = 0; g < 8; ++g) {
      const int scale = pick(64);
      msb |= (scale / 16) << (g * 2);
      block[4 + g / 2] |= (scale % 16) << (g % 2 * 4);
      for (int i = 0; i < 16; ++i) {
        const int q0 = (i + g) % 16, q1 = (15 - i + 3 * g) % 16;
        block[8 + 16 * g + i] = q0 + 16 * q1;
        w[g * 32 + i] = d * ((scale - 32) * lut[q0]);
        w[g * 32 + 16 + i] = d * ((scale - 32) * lut[q1]);
      }
    }
    put16(block + 2, msb);
  }
}

struct Matrix {
  Matrix(int n, int k, const std::vector<GGMLType>& types, bool unaligned = true)
      : desc(n * 2), weights(static_cast<std::size_t>(n) * k) {
    std::mt19937 rng(927073);
    for (int r = 0; r < n; ++r) {
      const auto t = types[r % types.size()];
      if (unaligned) packed.insert(packed.end(), 1 + r % 5, 0xbd);
      desc[2 * r] = static_cast<int32_t>(packed.size());
      desc[2 * r + 1] = t;
      for (int j = 0; j < k; j += block_width(t)) {
        const auto start = packed.size();
        packed.resize(start + block_bytes(t), 0);
        fixture_block(t, rng, packed.data() + start,
                      weights.data() + static_cast<std::size_t>(r) * k + j);
      }
    }
  }
  std::vector<int32_t> desc;
  std::vector<float> weights;
  std::vector<uint8_t> packed;
};

std::vector<__half> activations(int m, int k) {
  std::mt19937 rng(19082);
  std::vector<__half> x(static_cast<std::size_t>(m) * k);
  for (auto& h : x) h = __float2half_rn((static_cast<int>(rng() % 601) - 300) / 1024.f);
  return x;
}

void correctness(cudaStream_t s, int n, int k, const std::vector<int32_t>& indptr,
                 const std::vector<GGMLType>& types, bool grouped) {
  const int e = static_cast<int>(indptr.size()) - 1;
  const int m = indptr.back();
  Matrix weights(e * n, k, types);
  // A negative offset and a bad type both affect only the designated output column.
  weights.desc[0] = -1;
  weights.desc[2 * (e * n - 1) + 1] = -17;
  const auto x = activations(m, k);
  std::vector<int32_t> permutation(k);
  for (int i = 0; i < k; ++i) permutation[i] = (k - 1 - i + 17) % k;
  const Device<__half> a(x), out(static_cast<std::size_t>(m) * n + 19);
  const Device<uint8_t> bytes(weights.packed);
  const Device<int32_t> desc(weights.desc), ptr(indptr), perm(permutation);
  for (bool permuted : {false, true}) {
    const auto cols = permuted ? perm.ptr : nullptr;
    CUDA(cudaMemsetAsync(out.ptr, 0x55, out.bytes(), s));
    if (grouped) {
      CUDA(moe_group_prefill(a.ptr, ptr.ptr, bytes.ptr, desc.ptr, cols, m, e, n, k, out.ptr, s));
    } else {
      CUDA(linear_prefill(a.ptr, bytes.ptr, desc.ptr, cols, m, n, k, out.ptr, s));
    }
    CUDA(cudaStreamSynchronize(s));
    std::vector<__half> got(out.size);
    CUDA(cudaMemcpy(got.data(), out.ptr, out.bytes(), cudaMemcpyDeviceToHost));
    for (int expert = 0; expert < e; ++expert) {
      for (int i = indptr[expert]; i < indptr[expert + 1]; ++i) {
        for (int r = 0; r < n; ++r) {
          const int row = expert * n + r;
          const float v = __half2float(got[static_cast<std::size_t>(i) * n + r]);
          if (weights.desc[2 * row] < 0 || weights.desc[2 * row + 1] < 0) {
            if (!std::isnan(v)) throw std::runtime_error("invalid descriptor was not NaN");
            continue;
          }
          double want = 0., abs_products = 0.;
          const float* w = weights.weights.data() + static_cast<std::size_t>(row) * k;
          const __half* inp = x.data() + static_cast<std::size_t>(i) * k;
          for (int c = 0; c < k; ++c) {
            const float rounded = __half2float(__float2half_rn(w[c]));
            const double product = rounded * __half2float(inp[permuted ? permutation[c] : c]);
            want += product;
            abs_products += std::abs(product);
          }
          const float h = __half2float(__float2half_rn(static_cast<float>(want)));
          // SM70 tensor cores group products and accumulate in a different order than the CPU.
          const double tolerance = 2e-6 + 2e-6 * abs_products + 0.000977 * std::abs(h);
          if (!(std::abs(v - h) <= tolerance)) {
            std::fprintf(stderr, "%s expert %d i=%d r=%d, perm=%d: got %.9g expected %.9g\n",
                         grouped ? "group" : "linear", expert, i, r, permuted, v, h);
            throw std::runtime_error("FP16 tile decode/FP32 accumulate differs from CPU oracle");
          }
        }
      }
    }
    for (std::size_t i = static_cast<std::size_t>(m) * n; i < got.size(); ++i) {
      if (__half_as_ushort(got[i]) != 0x5555) throw std::runtime_error("epilogue wrote past tile");
    }
  }
}

void invalid_width(cudaStream_t s) {
  constexpr int k = 67, n = 5, m = 3;
  const Device<uint8_t> p(std::vector<uint8_t>{0});
  const Device<int32_t> desc(std::vector<int32_t>{0, kQ8_0, 0, kQ4_K, 0, kQ5_K, 0, kQ6_K,
                                                  0, kIQ4_XS});
  const Device<__half> a(activations(m, k)), out(m * n);
  CUDA(linear_prefill(a.ptr, p.ptr, desc.ptr, nullptr, m, n, k, out.ptr, s));
  CUDA(cudaStreamSynchronize(s));
  std::vector<__half> got(out.size);
  CUDA(cudaMemcpy(got.data(), out.ptr, out.bytes(), cudaMemcpyDeviceToHost));
  for (auto v : got) {
    if (!std::isnan(__half2float(v))) throw std::runtime_error("accepted a partial GGML block");
  }
  CUDA(linear_prefill(nullptr, nullptr, nullptr, nullptr, 0, n, k, nullptr, s));
  CUDA(moe_group_prefill(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 3, n, k, nullptr, s));
  if (linear_prefill(nullptr, nullptr, nullptr, nullptr, -1, n, k, nullptr, s) !=
          cudaErrorInvalidValue ||
      moe_group_prefill(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, n, k, nullptr, s) !=
          cudaErrorInvalidValue) {
    throw std::runtime_error("invalid prefill arguments were accepted");
  }
}

template <typename Launch>
float time(cudaStream_t s, const Launch& launch) {
  constexpr int kIters = 12;
  Event start, end;
  for (int i = 0; i < 3; ++i) CUDA(launch());
  CUDA(cudaEventRecord(start.ptr, s));
  for (int i = 0; i < kIters; ++i) CUDA(launch());
  CUDA(cudaEventRecord(end.ptr, s));
  CUDA(cudaEventSynchronize(end.ptr));
  float ms;
  CUDA(cudaEventElapsedTime(&ms, start.ptr, end.ptr));
  return ms / kIters;
}

void benchmark(cudaStream_t s, const char* label, GGMLType type, int m, int e, int n, int k) {
  const Matrix seed(37, k, {type}, /*unaligned=*/false);
  const int row_bytes = k / block_width(type) * block_bytes(type);
  std::vector<uint8_t> weight_bytes(static_cast<std::size_t>(e) * n * row_bytes);
  std::vector<int32_t> descriptors(static_cast<std::size_t>(e) * n * 2);
  for (int i = 0; i < e * n; ++i) {
    descriptors[2 * i] = i * row_bytes;
    descriptors[2 * i + 1] = type;
    std::memcpy(weight_bytes.data() + i * row_bytes,
                seed.packed.data() + (i % 37) * row_bytes, row_bytes);
  }
  std::vector<int32_t> indptr(e + 1), columns(k);
  std::mt19937 rng(98015);
  // Random but deterministic histogram, including empty experts and variable group lengths.
  for (int i = 0; i < m; ++i) ++indptr[1 + rng() % e];
  for (int i = 1; i <= e; ++i) indptr[i] += indptr[i - 1];
  for (int i = 0; i < k; ++i) columns[i] = i;
  const Device<uint8_t> packed(weight_bytes);
  const Device<int32_t> rows(descriptors), route(indptr), cols(columns);
  const Device<__half> x(activations(m, k)), out(static_cast<std::size_t>(m) * n);
  const float simd = time(s, [&] {
    return e == 1 ? linear(x.ptr, packed.ptr, rows.ptr, cols.ptr, m, n, k, out.ptr, s)
                  : moe_group(x.ptr, route.ptr, packed.ptr, rows.ptr, cols.ptr, m, e, n, k,
                              out.ptr, s);
  });
  const float tensor = time(s, [&] {
    return e == 1 ? linear_prefill(x.ptr, packed.ptr, rows.ptr, cols.ptr, m, n, k, out.ptr, s)
                  : moe_group_prefill(x.ptr, route.ptr, packed.ptr, rows.ptr, cols.ptr, m, e, n,
                                      k, out.ptr, s);
  });
  std::printf("%-22s M=%d E=%d N=%d K=%d SIMD %.3f ms WMMA %.3f ms %.2fx\n", label, m, e, n,
              k, simd, tensor, simd / tensor);
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const Stream stream;
    const std::vector<GGMLType> mixed{kQ4_K, kQ8_0, kQ5_K, kQ6_K, kIQ4_XS, kF16, kBF16, kF32};
    correctness(stream.ptr, 37, 512, {0, 35}, mixed, false);
    correctness(stream.ptr, 133, 512, {0, 0, 1, 1, 9, 24, 44, 44}, mixed, true);
    correctness(stream.ptr, 67, 512, {0, 0, 27, 27, 55}, mixed, true);
    correctness(stream.ptr, 67, 512, {0, 0, 39, 73, 73}, mixed, true);
    correctness(stream.ptr, 1025, 96, {0, 65}, {kQ8_0, kF16, kBF16, kF32}, false);
    correctness(stream.ptr, 17, 67, {0, 17}, {kF16, kBF16, kF32}, false);
    invalid_width(stream.ptr);
    std::puts("PASS: GGUF WMMA dense and grouped prefill match FP16/FP32 CPU oracle");
    if (argc == 2 && std::string(argv[1]) == "--bench") {
      benchmark(stream.ptr, "Q8_0 GDN input", kQ8_0, 128, 1, 6176, 2048);
      benchmark(stream.ptr, "IQ4_XS expert gate/up", kIQ4_XS, 1024, 256, 512, 2048);
      benchmark(stream.ptr, "Q5_K expert down", kQ5_K, 1024, 256, 2048, 256);
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
