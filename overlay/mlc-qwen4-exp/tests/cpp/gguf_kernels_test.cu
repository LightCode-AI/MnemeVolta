// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 test (run --bench to additionally time synthetic projections):
//   nvcc -O3 -std=c++17 -arch=sm_70 -I cpp/gguf_native tests/cpp/gguf_kernels_test.cu \
//        cpp/gguf_native/gguf_kernels.cu -o gguf_kernels_test
#include "gguf_kernels.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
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
  explicit Device(size_t count) : count(count) { CUDA(cudaMalloc(&ptr, count * sizeof(T))); }
  explicit Device(const std::vector<T>& src) : Device(src.size()) {
    CUDA(cudaMemcpy(ptr, src.data(), bytes(), cudaMemcpyHostToDevice));
  }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  ~Device() { cudaFree(ptr); }
  size_t bytes() const { return count * sizeof(T); }
  T* ptr = nullptr;
  size_t count;
};

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

void write16(uint8_t* dst, unsigned bits) {
  dst[0] = bits & 255;
  dst[1] = (bits >> 8) & 255;
}

void write_half(uint8_t* dst, float h) { write16(dst, __half_as_ushort(__float2half_rn(h))); }

// These fixtures start with logical integer quants and scales and generate the on-disk bytes.
// The CPU oracle works only in logical order on those original integers, not on GPU decoding
// code or recovered indices. All scales are exactly representable in half precision.
int block_cols(GGMLType t) { return t == kQ8_0 ? 32 : (t <= kF16 || t == kBF16 ? 1 : 256); }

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
  throw std::runtime_error("bad fixture type");
}

void encode(GGMLType t, std::mt19937& rng, uint8_t* b, float* expected) {
  const auto pick = [&](int count) { return static_cast<int>(rng() % count); };
  const float d = (1 + pick(19)) / 65536.f;
  if (block_cols(t) == 1) {
    // F32/F16/BF16 have different exponent and sign layouts. Use exactly representable values.
    const float w = (pick(255) - 127) / 128.f;
    if (t == kF16) {
      write_half(b, w);
    } else {
      uint32_t bits;
      std::memcpy(&bits, &w, sizeof(bits));
      if (t == kF32) {
        write16(b, bits);
        b += 2;
      }
      write16(b, bits >> 16);
    }
    expected[0] = w;
    return;
  }
  if (t == kQ8_0) {
    write_half(b, d);
    for (int j = 0; j < 32; ++j) {
      const int q = j == 0 ? -128 : (j == 31 ? 127 : pick(256) - 128);
      b[2 + j] = static_cast<uint8_t>(q);
      expected[j] = d * q;
    }
    return;
  }
  if (t == kQ4_K || t == kQ5_K) {
    const float dm = (1 + pick(9)) / 65536.f;
    write_half(b, d);
    write_half(b + 2, dm);
    const bool five = t == kQ5_K;
    uint8_t* nibbles = b + (five ? 48 : 16);
    for (int j = 0; j < 8; ++j) {
      const int scale = pick(64), minimum = pick(64);
      if (j < 4) {
        b[4 + j] |= scale;
        b[8 + j] |= minimum;
      } else {
        b[j] |= (scale & 48) << 2;
        b[j + 4] |= (minimum & 48) << 2;
        b[j + 8] = ((minimum & 15) << 4) | (scale & 15);
      }
      for (int l = 0; l < 32; ++l) {
        const int q = pick(five ? 32 : 16);
        nibbles[l] |= (q & 15) << (j % 2 ? 4 : 0);
        if (five && q >= 16) b[16 + l] |= 1 << j;
        expected[32 * j + l] = d * (scale * q) - dm * minimum;
      }
      if (j % 2) nibbles += 32;
    }
    return;
  }
  const float signed_d = pick(2) ? d : -d;
  if (t == kQ6_K) {
    write_half(b + 208, signed_d);
    for (int half = 0; half < 2; ++half) {
      uint8_t* low = b + 64 * half;
      uint8_t* high = b + 128 + 32 * half;
      for (int quad = 0; quad < 4; ++quad) {
        for (int sub = 0; sub < 2; ++sub) {
          const int scale = pick(256) - 128;
          b[192 + 8 * half + 2 * quad + sub] = static_cast<uint8_t>(scale);
          for (int j = 0; j < 16; ++j) {
            const int q = pick(64) - 32;
            unsigned lane = sub * 16 + j;
            unsigned raw = q + 32;
            low[(quad % 2) * 32 + lane] |= (raw % 16) * (quad < 2 ? 1 : 16);
            high[lane] |= (raw / 16) << (2 * quad);
            *expected++ = signed_d * (scale * q);
          }
        }
      }
    }
    return;
  }
  // IQ4_NL codebook used by IQ4_XS (GGML wire format).
  constexpr int codebook[16] = {-127, -104, -83, -65, -49, -35, -22, -10,
                                1, 13, 25, 38, 53, 69, 89, 113};
  write_half(b, signed_d);
  unsigned high = 0;
  for (int j = 0; j < 8; ++j) {
    const int scale = pick(64) - 32;
    const unsigned raw = scale + 32;
    high |= (raw / 16) << (2 * j);
    b[4 + j / 2] |= (raw % 16) << (j % 2 ? 4 : 0);
    for (int h = 0; h < 2; ++h) {
      for (int lane = 0; lane < 16; ++lane) {
        const int code = (lane + j * 3 + h * 5) % 16;  // Every nibble, in both halves.
        b[8 + j * 16 + lane] |= code << (h * 4);
        *expected++ = signed_d * (scale * codebook[code]);
      }
    }
  }
  write16(b + 2, high);
}

constexpr std::array<GGMLType, 8> kMixed = {kQ4_K, kQ6_K, kQ8_0, kQ5_K, kIQ4_XS, kF16, kF32, kBF16};

struct Rows {
  Rows(int n, int k, const std::vector<GGMLType>& types, bool unaligned = true)
      : values(n * k), desc(n * 2), cols(k) {
    std::mt19937 rng(20260502);
    for (int r = 0; r < n; ++r) {
      const auto t = types[r % types.size()];
      if (unaligned) packed.insert(packed.end(), 1 + r % 3, 0xcd);
      desc[2 * r] = packed.size();
      desc[2 * r + 1] = t;
      for (int j = 0; j < k; j += block_cols(t)) {
        const size_t offset = packed.size();
        packed.resize(offset + block_bytes(t), 0);
        encode(t, rng, packed.data() + offset, values.data() + r * k + j);
      }
    }
    for (int c = 0; c < k; ++c) cols[c] = (c * (k == 512 ? 157 : 1) + 11) % k;
  }
  std::vector<float> values;
  std::vector<int32_t> desc, cols;
  std::vector<uint8_t> packed;
};

std::vector<__half> activations(int m, int k) {
  std::mt19937 rng(873);
  std::vector<__half> out(m * k);
  for (auto& x : out) x = __float2half_rn((static_cast<int>(rng() % 257) - 128) / 256.f);
  return out;
}

void compare(const char* name, const Device<__half>& out, const std::vector<float>& want,
             cudaStream_t stream, bool exact = false) {
  std::vector<__half> got(want.size());
  CUDA(cudaStreamSynchronize(stream));
  CUDA(cudaMemcpy(got.data(), out.ptr, got.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  for (size_t i = 0; i < got.size(); ++i) {
    const float g = __half2float(got[i]);
    const float w = __half2float(__float2half_rn(want[i]));
    const bool good = std::isnan(w) ? std::isnan(g)
                                   : (exact ? g == w : std::abs(g - w) <= 2e-6f + 0.00098f * std::abs(w));
    if (!good) {
      std::fprintf(stderr, "%s[%zu]: got %.9g expected %.9g (unrounded %.9g)\n", name, i, g, w,
                   want[i]);
      throw std::runtime_error("GPU and CPU oracle disagree");
    }
  }
}

std::vector<float> reference(const Rows& rows, const std::vector<__half>& x, int k, int n,
                             const std::vector<int32_t>& experts, int x_rows, bool permuted) {
  std::vector<float> out(experts.size() * n, std::numeric_limits<float>::quiet_NaN());
  for (size_t i = 0; i < experts.size(); ++i) {
    for (int r = 0; r < n; ++r) {
      const int row = experts[i] * n + r;
      if (experts[i] < 0 || row >= static_cast<int>(rows.desc.size() / 2) || rows.desc[2 * row] < 0 ||
          rows.desc[2 * row + 1] < 0) continue;
      double sum = 0;
      for (int c = 0; c < k; ++c) {
        const int logical = permuted ? rows.cols[c] : c;
        sum += rows.values[row * k + c] * __half2float(x[(x_rows == 1 ? 0 : i) * k + logical]);
      }
      out[i * n + r] = static_cast<float>(sum);
    }
  }
  return out;
}

void correctness(cudaStream_t s) {
  constexpr int n = 11, e = 7, k = 512, max_m = 29;
  Rows rows(e * n, k, {kMixed.begin(), kMixed.end()});
  rows.desc[2 * (n - 2)] = -1;
  rows.desc[2 * (n - 1) + 1] = -7;
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const auto x = activations(max_m, k);
  const Device<uint8_t> p(rows.packed);
  const Device<int32_t> d(rows.desc), c(rows.cols);
  const Device<__half> a(x), out(max_m * k);
  for (const bool permuted : {false, true}) {
    const auto cols = permuted ? c.ptr : nullptr;
    const auto clear = [&] { CUDA(cudaMemsetAsync(out.ptr, 0x7b, out.bytes(), s)); };
    const std::vector<int32_t> ids = {7, 0, 1, 2, 3, 4, 5, 6, 5, n - 1, n, n - 2, -1, n + 17};
    const Device<int32_t> i(ids);
    std::vector<float> gathered(ids.size() * k, nan);
    for (size_t t = 0; t < ids.size(); ++t) {
      if (ids[t] < 0 || ids[t] >= n - 2) continue;
      for (int j = 0; j < k; ++j) {
        gathered[t * k + (permuted ? rows.cols[j] : j)] = rows.values[ids[t] * k + j];
      }
    }
    clear();
    CUDA(embedding(i.ptr, p.ptr, d.ptr, cols, ids.size(), n, k, out.ptr, s));
    compare("embedding exact decode", out, gathered, s, /*exact=*/true);
    for (int m : {1, 2, 4, 5, max_m}) {
      clear();
      CUDA(linear(a.ptr, p.ptr, d.ptr, cols, m, n, k, out.ptr, s));
      compare("linear", out, reference(rows, x, k, n, std::vector<int32_t>(m, 0), m, permuted), s);
    }
    const std::vector<int32_t> routes = {e - 1, 0, 3, 2, e - 1, e, -1};
    const Device<int32_t> r(routes);
    for (const int x_rows : {1, static_cast<int>(routes.size())}) {
      clear();
      CUDA(moe_gemv(a.ptr, r.ptr, p.ptr, d.ptr, cols, routes.size(), x_rows, e, n, k, out.ptr, s));
      compare("routed GEMV", out, reference(rows, x, k, n, routes, x_rows, permuted), s);
    }
    for (const std::vector<int32_t>& ends : {std::vector<int32_t>{0, 0, 1, 1, 5, 5, 11, 11},
                                             std::vector<int32_t>{0, 0, 1, 1, 6, 15, 29, 29}}) {
      const Device<int32_t> ptr(ends);
      const int m = ends.back();
      std::vector<int32_t> sorted;
      for (int j = 0; j < e; ++j) sorted.insert(sorted.end(), ends[j + 1] - ends[j], j);
      clear();
      CUDA(moe_group(a.ptr, ptr.ptr, p.ptr, d.ptr, cols, m, e, n, k, out.ptr, s));
      compare("grouped MoE", out, reference(rows, x, k, n, sorted, m, permuted), s);
    }
  }
  // Invalid block widths must not read even the first byte. Valid scalar rows have no block
  // restriction (including width one past a K-block), tested separately on the same stream.
  Rows short_rows(3, 257, {kF32, kF16, kBF16});
  const Device<uint8_t> sp(short_rows.packed);
  const Device<int32_t> sd(short_rows.desc), short_ids(std::vector<int32_t>{0, 1, 2});
  CUDA(embedding(short_ids.ptr, sp.ptr, sd.ptr, nullptr, 3, 3, 257, out.ptr, s));
  compare("non-block scalar width", out, short_rows.values, s, /*exact=*/true);
  const Device<uint8_t> too_small(std::vector<uint8_t>{0});
  std::vector<int32_t> invalid_rows;
  for (auto t : {kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kQ8_0}) {
    invalid_rows.insert(invalid_rows.end(), {0, t});
  }
  const Device<int32_t> ir(invalid_rows), qi(std::vector<int32_t>{0, 1, 2, 3, 4});
  CUDA(cudaMemsetAsync(out.ptr, 0x7b, out.bytes(), s));
  CUDA(embedding(qi.ptr, too_small.ptr, ir.ptr, nullptr, 5, 5, 257, out.ptr, s));
  compare("embedding rejects partial blocks", out, std::vector<float>(5 * 257, nan), s);
  CUDA(cudaMemsetAsync(out.ptr, 0x7b, out.bytes(), s));
  CUDA(linear(a.ptr, too_small.ptr, ir.ptr, nullptr, 1, 5, 257, out.ptr, s));
  compare("linear rejects partial blocks", out, std::vector<float>(5, nan), s);
  CUDA(linear(nullptr, nullptr, nullptr, nullptr, 0, 1, 1, nullptr, s));
  CUDA(embedding(nullptr, nullptr, nullptr, nullptr, 0, 1, 1, nullptr, s));
  CUDA(moe_gemv(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 1, 1, 1, nullptr, s));
  CUDA(moe_group(nullptr, nullptr, nullptr, nullptr, nullptr, 0, 1, 1, 1, nullptr, s));
}

void large_grid(cudaStream_t s) {
  // Force project() to stride past gridDim.y=65535 and across an expert boundary.
  constexpr int m = 4 * 65535 + 5;
  Rows rows(2, 1, {kF16});
  const auto x = activations(m, 1);
  const Device<uint8_t> p(rows.packed);
  const Device<int32_t> d(rows.desc), ptr(std::vector<int32_t>{0, m - 3, m});
  const Device<__half> a(x), out(m);
  std::vector<int32_t> sorted(m, 0);
  CUDA(cudaMemsetAsync(out.ptr, 0x7b, out.bytes(), s));
  CUDA(linear(a.ptr, p.ptr, d.ptr, nullptr, m, 1, 1, out.ptr, s));
  compare("linear grid y stride", out, reference(rows, x, 1, 1, sorted, m, false), s, true);
  std::fill(sorted.end() - 3, sorted.end(), 1);
  CUDA(cudaMemsetAsync(out.ptr, 0x7b, out.bytes(), s));
  CUDA(moe_group(a.ptr, ptr.ptr, p.ptr, d.ptr, nullptr, m, 2, 1, 1, out.ptr, s));
  compare("group grid y stride", out, reference(rows, x, 1, 1, sorted, m, false), s, true);
}

void wide_dot(cudaStream_t s) {
  // Run with MLC_NATIVE_WIDE_DOT=1 to exercise the specialized HC shape.
  constexpr int k = 8192, n = 260;
  Rows rows(n, k, {kQ8_0, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kF16, kBF16, kF32});
  const auto x = activations(1, k);
  const Device<uint8_t> p(rows.packed);
  const Device<int32_t> d(rows.desc);
  const Device<__half> a(x), out(n);
  CUDA(linear(a.ptr, p.ptr, d.ptr, nullptr, 1, n, k, out.ptr, s));
  compare("short-wide native dot", out, reference(rows, x, k, n, {0}, 1, false), s);
}

__global__ void HalfSiluEpilogue(const __half* projection, __half* activation) {
  const int i = threadIdx.x;
  const __half scaled = projection[i] * __float2half_rn(.25f);
  const __half one = __float2half_rn(1.f);
  const __half sigmoid = one / (one + hexp(-scaled));
  activation[i] = scaled * sigmoid;
}

__global__ void HalfMixEpilogue(const __half* projection, const __half* normed, __half* output) {
  const int i = blockIdx.x * 128 + threadIdx.x;
  const __half one = __float2half_rn(1.f);
  __half sum;
  #pragma unroll
  for (int c = 0; c < 4; ++c) {
    const int j = i + c * 2048;
    const __half s = one / (one + hexp(-projection[j]));
    if (c == 0) sum = __hmul(s, normed[j]);
    else sum = __hfma(s, normed[j], sum);
  }
  output[i] = __hmul(sum, __float2half_rn(.25f));
}

void fused_mhc(cudaStream_t s) {
  // The fused path uses the old unsplit order, regardless of the generic
  // wide-dot flag. The remote test invocation must also select unsplit.
  const char* mode = std::getenv("MLC_NATIVE_WIDE_DOT");
  if (mode && std::string(mode) == "1") return;
  constexpr int k = 8192;
  for (int n : {256, 260}) {
    const Rows rows(n, k, {kQ8_0, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS}, false);
    const Device<uint8_t> p(rows.packed);
    const Device<int32_t> d(rows.desc), columns(rows.cols);
    const Device<__half> x(activations(1, k)), projection(n), expected(256), output(256), raw(4);
    CUDA(cudaStreamSynchronize(nullptr));
    for (const int32_t* map : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(columns.ptr)}) {
      CUDA(linear(x.ptr, p.ptr, d.ptr, map, 1, n, k, projection.ptr, s));
      HalfSiluEpilogue<<<1, 256, 0, s>>>(projection.ptr, expected.ptr);
      CUDA(cudaGetLastError());
      CUDA(mhc_down_silu(x.ptr, p.ptr, d.ptr, map, n, output.ptr, n == 260 ? raw.ptr : nullptr, s));
      CUDA(cudaStreamSynchronize(s));
      std::vector<uint16_t> a(256), b(256);
      CUDA(cudaMemcpy(a.data(), expected.ptr, 512, cudaMemcpyDeviceToHost));
      CUDA(cudaMemcpy(b.data(), output.ptr, 512, cudaMemcpyDeviceToHost));
      if (a != b) throw std::runtime_error("fused mHC SiLU changes FP16 bits");
      if (n == 260) {
        uint16_t r1[4], r2[4];
        CUDA(cudaMemcpy(r1, projection.ptr + 256, sizeof(r1), cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(r2, raw.ptr, sizeof(r2), cudaMemcpyDeviceToHost));
        if (std::memcmp(r1, r2, sizeof(r1))) throw std::runtime_error("fused mHC changes raw injection");
      }
    }
  }
  std::puts("PASS: fused mHC SiLU and raw injection are FP16 bit-exact (device oracle)");
}

void fused_mhc_up(cudaStream_t s) {
  constexpr int k = 256, n = 8192, h = 2048;
  const Rows rows(n, k, {kQ8_0, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS}, false);
  const Device<uint8_t> p(rows.packed);
  const Device<int32_t> d(rows.desc), columns(rows.cols);
  const Device<__half> act(activations(1, k)), normed(activations(1, n));
  const Device<__half> projection(n), expected(h), output(h);
  CUDA(cudaStreamSynchronize(nullptr));
  for (const int32_t* map : {static_cast<const int32_t*>(nullptr), static_cast<const int32_t*>(columns.ptr)}) {
    CUDA(linear(act.ptr, p.ptr, d.ptr, map, 1, n, k, projection.ptr, s));
    HalfMixEpilogue<<<16, 128, 0, s>>>(projection.ptr, normed.ptr, expected.ptr);
    CUDA(cudaGetLastError());
    CUDA(mhc_up_mix(act.ptr, normed.ptr, p.ptr, d.ptr, map, output.ptr, s));
    CUDA(cudaStreamSynchronize(s));
    std::vector<uint16_t> a(h), b(h);
    CUDA(cudaMemcpy(a.data(), expected.ptr, h * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(b.data(), output.ptr, h * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    if (a != b) throw std::runtime_error("fused mHC up/mix changes FP16 bits");
  }
  std::puts("PASS: fused mHC up/mix uses the original FP16 HMUL/HFMA left fold");
}

struct Event {
  Event() { CUDA(cudaEventCreate(&ptr)); }
  ~Event() { cudaEventDestroy(ptr); }
  cudaEvent_t ptr = nullptr;
};

template <typename F>
void time(const char* name, int m, int n, int k, cudaStream_t s, const F& launch) {
  constexpr int iters = 30;
  Event start, end;
  for (int i = 0; i < 5; ++i) CUDA(launch());
  CUDA(cudaEventRecord(start.ptr, s));
  for (int i = 0; i < iters; ++i) CUDA(launch());
  CUDA(cudaEventRecord(end.ptr, s));
  CUDA(cudaEventSynchronize(end.ptr));
  float total_ms;
  CUDA(cudaEventElapsedTime(&total_ms, start.ptr, end.ptr));
  std::printf("%-20s M=%2d N=%4d K=%4d %.4f ms\n", name, m, n, k, total_ms / iters);
}

void benchmarks(cudaStream_t s) {
  constexpr int k = 3072, n = 8192, experts = 16, expert_n = 768;
  const Device<__half> a(activations(64, k)), out(64 * n);
  for (auto t : {kQ4_K, kQ6_K}) {
    // Repeat representative compressed rows; unlike the correctness fixture this does not
    // allocate a full host FP32 matrix. The device payload exceeds V100's L2 cache.
    const Rows seed(31, k, {t}, /*unaligned=*/false);
    const int row_bytes = k / block_cols(t) * block_bytes(t);
    const int count = t == kQ4_K ? experts * expert_n : n;
    std::vector<uint8_t> bytes(count * row_bytes);
    std::vector<int32_t> desc(count * 2);
    for (int r = 0; r < count; ++r) {
      desc[2 * r] = r * row_bytes;
      desc[2 * r + 1] = t;
      std::memcpy(bytes.data() + r * row_bytes, seed.packed.data() + (r % 31) * row_bytes, row_bytes);
    }
    const Device<uint8_t> p(bytes);
    const Device<int32_t> d(desc);
    for (int m : {1, 4, 32}) {
      time(t == kQ4_K ? "Q4_K linear" : "Q6_K linear", m, n, k, s,
           [&] { return linear(a.ptr, p.ptr, d.ptr, nullptr, m, n, k, out.ptr, s); });
    }
    if (t == kQ4_K) {
      for (int m : {8, 64}) {
        std::vector<int32_t> indptr(experts + 1);
        for (int e = 0; e <= experts; ++e) indptr[e] = e * m / experts;
        const Device<int32_t> dl(indptr);
        time("Q4_K group", m, expert_n, k, s, [&] {
          return moe_group(a.ptr, dl.ptr, p.ptr, d.ptr, nullptr, m, experts, expert_n, k, out.ptr, s);
        });
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    Stream s;
    correctness(s.ptr);
    large_grid(s.ptr);
    wide_dot(s.ptr);
    fused_mhc(s.ptr);
    fused_mhc_up(s.ptr);
    std::puts("PASS: mixed GGUF embedding, linear, routed GEMV and group (CPU oracle)");
    if (argc == 2 && std::string(argv[1]) == "--bench") benchmarks(s.ptr);
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
