// SPDX-License-Identifier: Apache-2.0
// From the repository root, compile with:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native \
//     tests/cpp/gguf_prefill_precise_test.cu cpp/gguf_native/gguf_prefill_precise.cu \
//     cpp/gguf_native/gguf_prefill.cu -o gguf_prefill_precise_test
// Pass --cpu-only for the host residual-scale checks without using a CUDA device.

#include "gguf_prefill.h"
#include "gguf_prefill_precise.h"

#include <cuda_runtime.h>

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
  explicit Device(std::size_t count) : size(count) { CUDA(cudaMalloc(&ptr, size * sizeof(T))); }
  explicit Device(const std::vector<T>& values) : Device(values.size()) {
    CUDA(cudaMemcpy(ptr, values.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> download() const {
    std::vector<T> out(size);
    CUDA(cudaMemcpy(out.data(), ptr, size * sizeof(T), cudaMemcpyDeviceToHost));
    return out;
  }
  T* ptr = nullptr;
  std::size_t size;
};

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

void put16(uint8_t* p, unsigned bits) {
  p[0] = static_cast<uint8_t>(bits);
  p[1] = static_cast<uint8_t>(bits >> 8);
}

void put_half(uint8_t* p, float f) { put16(p, __half_as_ushort(__float2half_rn(f))); }

void put_float(uint8_t* p, float f) {
  uint32_t bits;
  std::memcpy(&bits, &f, sizeof(bits));
  put16(p, bits);
  put16(p + 2, bits >> 16);
}

float rn16(float w) { return __half2float(__float2half_rn(w)); }

struct Block {
  int width, bytes;
};

Block block_shape(GGMLType t) {
  switch (t) {
    case kF32: return {1, 4};
    case kF16:
    case kBF16: return {1, 2};
    case kQ8_0: return {32, 34};
    case kQ4_K: return {256, 144};
    case kQ5_K: return {256, 176};
    case kQ6_K: return {256, 210};
    case kIQ4_XS: return {256, 136};
  }
  throw std::logic_error("unsupported fixture format");
}

// Independently pack the logical scales/quants; the double dot-product oracle
// below consumes their original FP32 weights, not a decoder or an FP16 oracle.
void make_block(GGMLType t, std::mt19937& rng, uint8_t* p, float* w) {
  const auto sample = [&](int count) { return static_cast<int>(rng() % count); };
  const float d = (sample(2) ? 1 : -1) * (1024 + sample(1024)) * 0x1p-22f;
  if (t == kF32) {
    *w = (sample(131072) - 65536) * 0x1p-18f;
    put_float(p, *w);
  } else if (t == kF16) {
    *w = d * 512;
    put_half(p, *w);
  } else if (t == kBF16) {
    const unsigned bits = (sample(2) ? 0x8000 : 0) | ((119 + sample(7)) << 7) | sample(128);
    put16(p, bits);
    const uint32_t expanded = bits << 16;
    std::memcpy(w, &expanded, sizeof(expanded));
  } else if (t == kQ8_0) {
    put_half(p, d);
    for (int i = 0; i < 32; ++i) {
      const int q = sample(256) - 128;
      p[2 + i] = static_cast<uint8_t>(q);
      w[i] = d * q;
    }
  } else if (t == kQ4_K || t == kQ5_K) {
    const bool q5 = t == kQ5_K;
    const float dm = (1024 + sample(1024)) * 0x1p-24f;
    put_half(p, d);
    put_half(p + 2, dm);
    int scale[8], min[8];
    for (int g = 0; g < 8; ++g) {
      scale[g] = sample(64);
      min[g] = sample(64);
    }
    for (int g = 0; g < 4; ++g) {
      p[4 + g] = scale[g] + (scale[g + 4] / 16) * 64;
      p[8 + g] = min[g] + (min[g + 4] / 16) * 64;
      p[12 + g] = scale[g + 4] % 16 + (min[g + 4] % 16) * 16;
    }
    for (int i = 0; i < 32; ++i) {
      for (int g = 0; g < 8; ++g) {
        const int q = sample(q5 ? 32 : 16);
        p[(q5 ? 48 : 16) + g / 2 * 32 + i] |= (q % 16) << ((g % 2) * 4);
        if (q5) p[16 + i] |= (q / 16) << g;
        w[g * 32 + i] = d * (q * scale[g]) - dm * min[g];
      }
    }
  } else if (t == kQ6_K) {
    put_half(p + 208, d);
    for (int i = 0; i < 256; i += 16) {
      const int scale = sample(256) - 128;
      const int stripe = i / 32 % 4;
      const int half = i / 128;
      p[192 + i / 16] = static_cast<uint8_t>(scale);
      for (int j = 0; j < 16; ++j) {
        const int q = sample(64), lane = i % 32 + j;
        p[half * 64 + stripe % 2 * 32 + lane] |= (q % 16) << (stripe / 2 * 4);
        p[128 + half * 32 + lane] |= (q / 16) << (stripe * 2);
        w[i + j] = d * (scale * (q - 32));
      }
    }
  } else {
    constexpr int lut[] = {-127, -104, -83, -65, -49, -35, -22, -10,
                           1,    13,   25,  38,  53,  69,  89, 113};
    put_half(p, d);
    unsigned scale_high = 0;
    for (int g = 0; g < 8; ++g) {
      const int scale = sample(64);
      scale_high |= (scale / 16) << (2 * g);
      p[4 + g / 2] |= (scale % 16) << (4 * (g % 2));
      for (int i = 0; i < 16; ++i) {
        const int q0 = sample(16), q1 = sample(16);
        p[8 + 16 * g + i] = q0 + 16 * q1;
        w[g * 32 + i] = d * ((scale - 32) * lut[q0]);
        w[g * 32 + 16 + i] = d * ((scale - 32) * lut[q1]);
      }
    }
    put16(p + 2, scale_high);
  }
}

void mixed_oracle(cudaStream_t s, int n, int k, const std::vector<int32_t>& indptr,
                  const std::vector<GGMLType>& types, bool grouped, bool permuted) {
  const int e = static_cast<int>(indptr.size()) - 1, m = indptr.back();
  std::mt19937 rng(1039887);
  std::vector<int32_t> rows(e * n * 2), columns(k);
  std::vector<float> weights(static_cast<std::size_t>(e) * n * k);
  std::vector<uint8_t> packed;
  std::vector<__half> x(m * k);
  for (auto& v : x) v = __float2half_rn((static_cast<int>(rng() % 1025) - 512) * 0x1p-11f);
  for (int i = 0; i < k; ++i) columns[i] = (k - 1 - i + 13) % k;
  for (int r = 0; r < e * n; ++r) {
    const GGMLType type = types[r % types.size()];
    packed.insert(packed.end(), 1 + r % 5, 0xde);
    rows[2 * r] = static_cast<int32_t>(packed.size());
    rows[2 * r + 1] = type;
    const auto block = block_shape(type);
    for (int c = 0; c < k; c += block.width) {
      const auto start = packed.size();
      packed.resize(start + block.bytes, 0);
      make_block(type, rng, packed.data() + start, weights.data() + r * k + c);
    }
  }
  // Negative offset and unknown type must not affect adjacent columns.
  rows[0] = -1;
  rows[2 * e * n - 1] = -9;
  const Device<__half> a(x), out(static_cast<std::size_t>(m) * n + 7);
  const Device<uint8_t> p(packed);
  const Device<int32_t> r(rows), perm(columns), routes(indptr);
  const auto cols = permuted ? perm.ptr : nullptr;
  CUDA(cudaMemsetAsync(out.ptr, 0x69, out.size * sizeof(__half), s));
  if (grouped) {
    CUDA(moe_group_prefill_precise(a.ptr, routes.ptr, p.ptr, r.ptr, cols, m, e, n, k, out.ptr, s));
  } else {
    CUDA(linear_prefill_precise(a.ptr, p.ptr, r.ptr, cols, m, n, k, out.ptr, s));
  }
  CUDA(cudaStreamSynchronize(s));
  const auto got = out.download();
  for (int expert = 0; expert < e; ++expert) {
    for (int i = indptr[expert]; i < indptr[expert + 1]; ++i) {
      for (int j = 0; j < n; ++j) {
        const int row = expert * n + j;
        const float v = __half2float(got[i * n + j]);
        if (rows[2 * row] < 0 || rows[2 * row + 1] < 0) {
          if (!std::isnan(v)) throw std::runtime_error("invalid descriptor was not NaN");
          continue;
        }
        double sum = 0., l1 = 0.;
        for (int c = 0; c < k; ++c) {
          const double term = static_cast<double>(weights[row * k + c]) *
                              __half2float(x[i * k + (permuted ? columns[c] : c)]);
          sum += term;
          l1 += std::abs(term);
        }
        // Different reduction order and the final FP16 cast do not imply bitwise equality.
        const float expected = rn16(static_cast<float>(sum));
        const double bound = 2e-6 + 3e-6 * l1 + 0.000977 * std::abs(expected);
        if (!(std::abs(v - expected) <= bound)) {
          std::fprintf(stderr, "grouped=%d e=%d m=%d n=%d perm=%d: got %.9g expected %.9g\n",
                       grouped, expert, i, j, permuted, v, expected);
          throw std::runtime_error("precise prefill differs from FP32-weight CPU oracle");
        }
      }
    }
  }
  for (std::size_t j = static_cast<std::size_t>(m) * n; j < got.size(); ++j) {
    if (__half_as_ushort(got[j]) != 0x6969) throw std::runtime_error("out-of-bounds write");
  }
}

void directed_residual(cudaStream_t s) {
  constexpr int m = 5, n = 3, e = 3, k = 256;
  constexpr int q_offset = 1, f_offset = q_offset + 144, tiny_offset = f_offset + 4 * k;
  std::vector<uint8_t> packed(tiny_offset + 4 * k, 0);
  uint8_t* q4 = packed.data() + 1;
  // Q4_K: w[0] = 3 * 1001/2^20 (rounds up to 3004/2^20);
  // w[48] = -3004/2^20 (exact FP16). The two K partitions' high products cancel.
  put_half(q4, 1001.f * 0x1p-20f);
  put_half(q4 + 2, 3004.f * 0x1p-20f);
  q4[4] = 1;
  q4[9] = 1;
  q4[16] = 3;
  // F32: both independent residual products contribute (with opposite signs).
  put_float(packed.data() + f_offset, 1.f + 0x1p-12f);
  put_float(packed.data() + f_offset + 48 * 4, -1.f - 0x1p-13f);
  // Without residual scaling, the final +2^-26 disappears when lo is rounded to half.
  put_float(packed.data() + tiny_offset, 0x1p-7f + 0x1p-20f + 0x1p-26f);
  put_float(packed.data() + tiny_offset + 48 * 4, -0x1p-7f);
  const Device<uint8_t> p(packed);
  const std::vector<int32_t> valid_rows{q_offset, kQ4_K, f_offset, kF32, tiny_offset, kF32};
  std::vector<int32_t> expert_rows(2 * e * n, -1);
  for (int i = 0; i < 2 * n; ++i) expert_rows[2 * n + i] = valid_rows[i];
  const Device<int32_t> rows(valid_rows), group_rows(expert_rows);
  const Device<int32_t> routing(std::vector<int32_t>{0, 0, m, m});
  std::vector<__half> x(m * k, __float2half_rn(0.f));
  for (int i = 0; i < m; ++i) x[i * k] = x[i * k + 48] = __float2half_rn(128.f);
  const Device<__half> a(x), precise(m * n), low_precision(m * n);
  CUDA(linear_prefill_precise(a.ptr, p.ptr, rows.ptr, nullptr, m, n, k, precise.ptr, s));
  CUDA(linear_prefill(a.ptr, p.ptr, rows.ptr, nullptr, m, n, k, low_precision.ptr, s));
  CUDA(cudaStreamSynchronize(s));
  const auto dense = precise.download();
  CUDA(moe_group_prefill_precise(a.ptr, routing.ptr, p.ptr, group_rows.ptr, nullptr, m, e, n, k,
                                precise.ptr, s));
  CUDA(cudaStreamSynchronize(s));
  const auto grouped = precise.download();
  const auto baseline = low_precision.download();
  constexpr float expected[] = {-0x1p-13f, 0x1p-6f, 0x1p-13f + 0x1p-19f};
  for (int i = 0; i < m * n; ++i) {
    if (__half2float(dense[i]) != expected[i % n] || __half2float(grouped[i]) != expected[i % n] ||
        __half2float(baseline[i]) != 0.f) {
      throw std::runtime_error("separate WMMA residual products did not recover cancellation");
    }
  }
}

void width_and_launch_contract(cudaStream_t s) {
  constexpr int m = 2, n = 5, k = 33;
  // No allocation large enough for these claimed block types; validate K before decode.
  const Device<uint8_t> p(std::vector<uint8_t>{0});
  const Device<__half> a(std::vector<__half>(m * k, __float2half_rn(1.f))), out(m * n);
  const Device<int32_t> rows(std::vector<int32_t>{0, kQ8_0, 0, kQ4_K, 0, kQ5_K, 0, kQ6_K, 0, kIQ4_XS});
  CUDA(linear_prefill_precise(a.ptr, p.ptr, rows.ptr, nullptr, m, n, k, out.ptr, s));
  CUDA(cudaStreamSynchronize(s));
  for (const __half v : out.download()) {
    if (!std::isnan(__half2float(v))) throw std::runtime_error("invalid quantized K was accepted");
  }
  CUDA(linear_prefill_precise(nullptr, nullptr, nullptr, nullptr, 0, n, k, nullptr, s));
  CUDA(moe_group_prefill_precise(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, n, k, nullptr, s));
  if (linear_prefill_precise(nullptr, nullptr, nullptr, nullptr, m, n, k, nullptr, s) !=
          cudaErrorInvalidValue ||
      moe_group_prefill_precise(nullptr, nullptr, nullptr, nullptr, nullptr, m, 0, n, k, nullptr, s) !=
          cudaErrorInvalidValue) {
    throw std::runtime_error("invalid arguments were accepted");
  }
}

void cpu_residual_contract() {
  const float w = 0x1.00002p-7f;
  const float hi = rn16(w), residual = w - hi;
  if (rn16(residual) != 0.f || hi + rn16(2048.f * residual) / 2048.f != w) {
    throw std::runtime_error("scaled residual failed to recover a value lost at FP16 conversion");
  }
  // RN16(65520) overflows, but the largest FP32 value below that threshold
  // cannot make the scaled residual overflow.
  const float near_max = std::nextafter(65520.f, 0.f);
  if (rn16(near_max) != 65504.f || !std::isinf(rn16(65520.f)) ||
      !std::isfinite(rn16(2048.f * (near_max - rn16(near_max))))) {
    throw std::runtime_error("unexpected FP16 split range");
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    cpu_residual_contract();
    if (argc == 2 && std::string(argv[1]) == "--cpu-only") {
      std::puts("PASS: host residual-scale and finite-range checks (no CUDA device used)");
      return 0;
    }
    const Stream s;
    const std::vector<GGMLType> mixed{kQ4_K, kQ8_0, kQ5_K, kQ6_K, kIQ4_XS, kF16, kBF16, kF32};
    directed_residual(s.ptr);
    mixed_oracle(s.ptr, 37, 512, {0, 35}, mixed, false, true);
    mixed_oracle(s.ptr, 133, 512, {0, 0, 1, 1, 9, 24, 44, 44}, mixed, true, false);
    mixed_oracle(s.ptr, 67, 512, {0, 0, 27, 27, 55}, mixed, true, true);
    mixed_oracle(s.ptr, 1025, 96, {0, 65}, {kQ8_0, kF16, kBF16, kF32}, false, false);
    mixed_oracle(s.ptr, 17, 67, {0, 17}, {kF16, kBF16, kF32}, false, true);
    width_and_launch_contract(s.ptr);
    std::puts("PASS: precise GGUF dense/grouped WMMA matches the FP32-weight oracle");
    return 0;
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL: %s\n", ex.what());
    return 1;
  }
}
