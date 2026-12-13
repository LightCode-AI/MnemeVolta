// SPDX-License-Identifier: Apache-2.0
// Standalone test, from the MLC root (a device is only needed without --host-only):
//   nvcc -O3 -std=c++17 -arch=sm_70 -I cpp/gguf_native tests/cpp/gguf_routed_decode_test.cu \
//     cpp/gguf_native/gguf_routed_decode.cu cpp/gguf_native/gguf_kernels.cu -o /tmp/routed_test
//   /tmp/routed_test --host-only
//   /tmp/routed_test
#include "gguf_routed_decode.h"

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "gguf_kernels.h"

namespace {
using namespace mlc::llm::gguf_native;

constexpr int kHidden = 2048;
constexpr int kIntermediate = 256;
constexpr int kExperts = 256;
constexpr int kRoutes = 8;
constexpr int kGu = 2 * kIntermediate;
// Router order deliberately is neither sorted nor contiguous. Duplicate IDs
// must broadcast the same x and write independent route slots.
constexpr std::array<int32_t, kRoutes> kIds{255, 17, 0, 92, 17, 180, 4, 64};
constexpr std::array<GGMLType, 8> kTypes{kQ4_K, kQ6_K, kQ5_K, kIQ4_XS, kQ8_0, kF16, kBF16, kF32};
// Formats read from the checkpoint's GGUF metadata. The real checkpoint has
// same-type gate/up halves per layer; the second fixture exercises mixed pairs.
constexpr std::array<GGMLType, 3> kCheckpointGateUp{kQ4_K, kQ5_K, kIQ4_XS};
constexpr std::array<GGMLType, 2> kCheckpointDown{kQ5_K, kQ6_K};

void check(cudaError_t e, const char* expr) {
  if (e != cudaSuccess) throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(e));
}
#define CUDA(expr) check((expr), #expr)

void require(bool pred, const char* msg) {
  if (!pred) throw std::runtime_error(msg);
}

uint16_t bits(__half h) { return static_cast<__half_raw>(h).x; }

void write16(uint8_t* p, uint16_t v) {
  p[0] = static_cast<uint8_t>(v);
  p[1] = static_cast<uint8_t>(v >> 8);
}

void write32(uint8_t* p, float x) {
  uint32_t v;
  std::memcpy(&v, &x, sizeof(v));
  write16(p, static_cast<uint16_t>(v));
  write16(p + 2, static_cast<uint16_t>(v >> 16));
}

struct Fixture {
  Fixture(int n, int k) : n(n), k(k), desc(kExperts * n * 2, -1) {}

  // Append one deterministic byte-addressed packed row. Quant data spans the
  // full bit fields; scales are finite, and descriptors deliberately are odd.
  void add(int expert, int row, GGMLType type, uint32_t seed) {
    uint8_t* p = make_row(expert, row, type);
    const auto [width, bytes] = block_layout(type);
    for (int c = 0; c < k; c += width, p += bytes) {
      for (int i = 0; i < bytes; ++i) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        p[i] = static_cast<uint8_t>(seed >> 24);
      }
      const float d = static_cast<float>(1 + (seed % 131)) / 262144.f;
      const float dm = static_cast<float>(1 + ((seed >> 8) % 53)) / 262144.f;
      const float w = static_cast<float>(static_cast<int>(seed % 32767) - 16383) / 262144.f;
      switch (type) {
        case kF32: write32(p, w); break;
        case kF16: write16(p, bits(__float2half_rn(w))); break;
        case kBF16: write_bf16(p, w); break;
        case kQ4_K:
        case kQ5_K:
          write16(p, bits(__float2half_rn(d)));
          write16(p + 2, bits(__float2half_rn(dm)));
          break;
        case kQ8_0:
        case kIQ4_XS: write16(p, bits(__float2half_rn((seed & 1) ? d : -d))); break;
        case kQ6_K: write16(p + 208, bits(__float2half_rn((seed & 1) ? d : -d))); break;
      }
    }
  }

  void witness_row(int expert, int row, float w) { write32(make_row(expert, row, kF32), w); }

  int n, k;
  std::vector<int32_t> desc;
  std::vector<uint8_t> packed;

 private:
  static std::pair<int, int> block_layout(GGMLType type) {
    switch (type) {
      case kF32: return {1, 4};
      case kF16:
      case kBF16: return {1, 2};
      case kQ8_0: return {32, 34};
      case kQ4_K: return {256, 144};
      case kQ5_K: return {256, 176};
      case kQ6_K: return {256, 210};
      case kIQ4_XS: return {256, 136};
    }
    throw std::runtime_error("unsupported fixture type");
  }

  static void write_bf16(uint8_t* p, float w) {
    uint32_t raw;
    std::memcpy(&raw, &w, sizeof(raw));
    write16(p, static_cast<uint16_t>(raw >> 16));
  }

  uint8_t* make_row(int expert, int row, GGMLType type) {
    const auto [width, bytes] = block_layout(type);
    require(k % width == 0, "invalid fixture width");
    const size_t off = packed.size() | 1u;
    packed.resize(off + (k / width) * bytes, 0);
    desc[(expert * n + row) * 2] = static_cast<int32_t>(off);
    desc[(expert * n + row) * 2 + 1] = type;
    return packed.data() + off;
  }
};

struct RoundingWitness {
  float gate;
  float up;
  uint16_t expected;
};

constexpr RoundingWitness kRounding[] = {
    // These distinguish projection rounding, half sigmoid, half SiLU, and
    // x * rounded_sigmoid(x) vs x / rounded_denom(x), respectively.
    {0x1.6074p-1f, -0x1.3d2dp+0f, 0xb88c},
    {0x1.3ea0p-4f, 0x1.5142p-1f, 0x26cf},
    {-0x1.1d88p-1f, -0x1.2020p-5f, 0x1f50},
};
constexpr int kWitnesses = sizeof(kRounding) / sizeof(kRounding[0]);

template <size_t N>
Fixture gate_up_fixture(const std::array<GGMLType, N>& types, bool invalid) {
  Fixture p(kGu, kHidden);
  for (int expert : kIds) {
    if (p.desc[expert * kGu * 2] >= 0) continue;
    // Pack up before gate, independent of logical row order in descriptors.
    for (int i = 0; i < kGu; ++i) {
      const int r = (i + kIntermediate) % kGu;
      const int t = invalid ? r + (r >= kIntermediate ? 1 : 0) + expert : expert;
      p.add(expert, r, types[t % types.size()], 1u + expert * kGu + r);
    }
  }
  if (invalid) {
    // A bad gate offset and a bad up type affect exactly one channel each.
    p.desc[(92 * kGu + 123) * 2] = -1;
    p.desc[(180 * kGu + kIntermediate + 245) * 2 + 1] = 99;
    for (int i = 0; i < kWitnesses; ++i) {
      p.witness_row(0, i, kRounding[i].gate);
      p.witness_row(0, kIntermediate + i, kRounding[i].up);
    }
  }
  return p;
}

Fixture down_fixture() {
  Fixture p(kHidden, kIntermediate);
  for (int expert : kIds) {
    if (p.desc[expert * kHidden * 2] >= 0) continue;
    for (int r = 0; r < kHidden; ++r) {
      p.add(expert, r, kCheckpointDown[(expert + r) % kCheckpointDown.size()],
            1u + r + expert * kHidden);
    }
  }
  return p;
}

void host_test(const Fixture& mixed, const Fixture& checkpoint, const Fixture& down) {
  const auto half = [](float v) { return __half2float(__float2half_rn(v)); };
  for (const auto& w : kRounding) {
    const float gate = half(w.gate), up = half(w.up);
    const float denom = half(1.f + half(std::exp(-gate)));
    const float sigmoid = half(1.f / denom);
    require(bits(__float2half_rn(half(gate * sigmoid) * up)) == w.expected,
            "rounding witness does not match FP16 stages");
  }
  // Check expert, branch, and row fixture separation before launching any work.
  require(checkpoint.desc.size() == 256 * 512 * 2 && down.desc.size() == 256 * 2048 * 2,
          "not testing real rank-local shapes");
  require(checkpoint.desc[(17 * kGu + 255) * 2 + 1] == kIQ4_XS &&
              checkpoint.desc[(17 * kGu + kIntermediate + 255) * 2 + 1] == kIQ4_XS &&
              checkpoint.desc[17 * kGu * 2] > checkpoint.desc[(17 * kGu + kIntermediate) * 2],
          "checkpoint type pair or nonmonotonic row offsets missing");
  require(mixed.desc[(17 * kGu + 255) * 2 + 1] !=
              mixed.desc[(17 * kGu + kIntermediate + 255) * 2 + 1],
          "mixed-type gate/up pair missing");
  require((mixed.desc[255 * kGu * 2] & 1) == 1 && mixed.desc[200 * kGu * 2] == -1,
          "unaligned/unused descriptors missing");
  require(moe_gate_up_swiglu(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) ==
              cudaErrorInvalidValue,
          "null arguments should fail before launch");
}

template <typename T>
struct Device {
  explicit Device(size_t n) : n(n) { CUDA(cudaMalloc(&ptr, sizeof(T) * n)); }
  Device(const std::vector<T>& src, cudaStream_t stream) : Device(src.size()) {
    CUDA(cudaMemcpyAsync(ptr, src.data(), sizeof(T) * n, cudaMemcpyHostToDevice, stream));
  }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  std::vector<T> to_host() const {
    std::vector<T> result(n);
    CUDA(cudaMemcpy(result.data(), ptr, sizeof(T) * n, cudaMemcpyDeviceToHost));
    return result;
  }
  T* ptr = nullptr;
  size_t n;
};

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

// Stand-in for the pinned TVM CUDA lowering; it reads the materialized, rounded
// moe_gemv output and implements the expression with CUDA's half operators.
__global__ void separate_swiglu(const __half* projected, __half* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int route = i / kIntermediate;
  const int feat = i % kIntermediate;
  const __half x1 = projected[route * kGu + feat];
  const __half x2 = projected[route * kGu + kIntermediate + feat];
  const __half zero = __float2half_rn(0.f), one = __float2half_rn(1.f);
  out[i] = (x1 * (one / (one + hexp(zero - x1)))) * x2;
}

void compare(const char* name, const std::vector<__half>& got, const std::vector<__half>& want) {
  for (size_t i = 0; i < got.size(); ++i) {
    if (std::isnan(__half2float(want[i])) ? std::isnan(__half2float(got[i]))
                                         : bits(got[i]) == bits(want[i])) {
      continue;
    }
    std::fprintf(stderr, "%s[%zu]: got %04x, expected %04x\n", name, i,
                 static_cast<unsigned>(bits(got[i])), static_cast<unsigned>(bits(want[i])));
    throw std::runtime_error("fused and separate output bits disagree");
  }
}

void gpu_test(const Fixture& weights, const Fixture& down, bool invalid, bool permuted) {
  Stream stream;
  std::vector<__half> x(kHidden);
  std::vector<int32_t> cols(kHidden), ids(kIds.begin(), kIds.end());
  if (invalid) {
    ids[6] = -1;
    ids[7] = kExperts;
  }
  for (int c = 0; c < kHidden; ++c) {
    x[c] = __float2half_rn(static_cast<float>(c ? ((c * 479) % 227) - 113 : 128) / 128.f);
    cols[c] = (c * 157 + 11) % kHidden;
  }
  Device<__half> dx(x, stream.ptr), projected(kRoutes * kGu), want(kRoutes * kIntermediate),
      got(want.n), a(kRoutes * kHidden), b(a.n);
  Device<uint8_t> packed(weights.packed, stream.ptr), down_packed(down.packed, stream.ptr);
  Device<int32_t> rows(weights.desc, stream.ptr), expert_ids(ids, stream.ptr), map(cols, stream.ptr),
      down_rows(down.desc, stream.ptr);
  const int32_t* columns = permuted ? map.ptr : nullptr;

  // Pageable host copies may return before the physical transfer. Complete all
  // uploads on the same nonblocking stream before enqueueing the first kernel.
  CUDA(cudaStreamSynchronize(stream.ptr));
  CUDA(moe_gemv(dx.ptr, expert_ids.ptr, packed.ptr, rows.ptr, columns, kRoutes, 1, kExperts,
                kGu, kHidden, projected.ptr, stream.ptr));
  separate_swiglu<<<kRoutes * kIntermediate / 128, 128, 0, stream.ptr>>>(projected.ptr, want.ptr);
  CUDA(cudaGetLastError());
  CUDA(moe_gate_up_swiglu(dx.ptr, expert_ids.ptr, packed.ptr, rows.ptr, columns, got.ptr,
                          stream.ptr));
  CUDA(cudaStreamSynchronize(stream.ptr));
  const auto fused = got.to_host();
  compare("gate/up + SwiGLU", fused, want.to_host());
  if (invalid) {
    require(std::isnan(__half2float(fused[3 * kIntermediate + 123])) &&
                std::isnan(__half2float(fused[5 * kIntermediate + 245])) &&
                std::isnan(__half2float(fused[6 * kIntermediate])) &&
                std::isnan(__half2float(fused[7 * kIntermediate])),
            "malformed route or descriptor should produce NaN");
    if (!permuted) {
      for (int i = 0; i < kWitnesses; ++i) {
        require(bits(fused[2 * kIntermediate + i]) == kRounding[i].expected,
                "GPU FP16 rounding witness differs");
      }
    }
  }

  // Consume [8,256] as-is through the existing downstream expert projection.
  CUDA(moe_gemv(want.ptr, expert_ids.ptr, down_packed.ptr, down_rows.ptr, nullptr, kRoutes,
                kRoutes, kExperts, kHidden, kIntermediate, a.ptr, stream.ptr));
  CUDA(moe_gemv(got.ptr, expert_ids.ptr, down_packed.ptr, down_rows.ptr, nullptr, kRoutes,
                kRoutes, kExperts, kHidden, kIntermediate, b.ptr, stream.ptr));
  CUDA(cudaStreamSynchronize(stream.ptr));
  compare("original expert-down GEMV", b.to_host(), a.to_host());
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const auto mixed = gate_up_fixture(kTypes, true);
    const auto checkpoint = gate_up_fixture(kCheckpointGateUp, false);
    const auto down = down_fixture();
    host_test(mixed, checkpoint, down);
    std::puts("routed decode host checks passed");
    if (argc == 2 && std::strcmp(argv[1], "--host-only") == 0) return 0;
    require(argc == 1, "usage: routed_test [--host-only]");
    gpu_test(checkpoint, down, false, false);
    gpu_test(mixed, down, true, false);
    gpu_test(mixed, down, true, true);
    std::puts("routed decode and original down projection parity passed");
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
}
