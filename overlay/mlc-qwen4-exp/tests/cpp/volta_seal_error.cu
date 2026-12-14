// SPDX-License-Identifier: Apache-2.0
// Offline, synthetic reconstruction check. Not an inference or retrieval benchmark.
#include "../../cpp/sealkv/cptc_table.h"
#include "../../cpp/sealkv/volta_seal_codec.h"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
constexpr int blocks = 128;
constexpr int tokens = blocks * VSC_BLOCK_TOKENS;
constexpr int values = tokens * VSC_HEAD_DIM;
static_assert(VSC_HEAD_DIM == 256 && VSC_BLOCK_TOKENS == 16);

void Check(cudaError_t e) {
  if (e != cudaSuccess) {
    std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
    std::exit(1);
  }
}

template <class T>
struct Buffer {
  T* p = nullptr;
  explicit Buffer(size_t n) { Check(cudaMalloc(&p, n * sizeof(T))); }
  ~Buffer() { cudaFree(p); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
};

struct Side {
  Buffer<uint8_t> codes{values / 2};
  Buffer<__half> scales{tokens * 2}, means{blocks * VSC_MEAN_HALF_WORDS};
  vsc_side_buf view() const { return {codes.p, scales.p, means.p, 4}; }
};

// Numerical round trips for the 32-value GGML reference formats, without
// nibble packing or optional engine-level transforms. See docs/SEAL4.md.
float Half(float x) { return __half2float(__float2half_rn(x)); }

void Report(const char* sample, const std::vector<__half>& x, const std::vector<__half>& decoded) {
  double energy = 0, err4 = 0, err8 = 0, seal = 0;
  auto sq = [](double a) { return a * a; };
  for (size_t i = 0; i < x.size(); i += 32) {
    float peak = 0;
    for (int j = 0; j < 32; ++j) {
      const float a = __half2float(x[i + j]);
      if (std::abs(a) > std::abs(peak)) peak = a;
    }
    const float d4 = -peak / 8.f, d8 = std::abs(peak) / 127.f;
    const float inv4 = peak == 0 ? 0 : 1.f / d4, inv8 = peak == 0 ? 0 : 1.f / d8;
    for (int j = 0; j < 32; ++j) {
      const float a = __half2float(x[i + j]);
      const int q4 = std::min(15, static_cast<int>(a * inv4 + 8.5f)) - 8;
      const float q8 = std::round(a * inv8);
      energy += sq(a);
      err4 += sq(double(a) - Half(q4 * Half(d4)));
      err8 += sq(double(a) - Half(q8 * Half(d8)));
      seal += sq(double(a) - __half2float(decoded[i + j]));
    }
  }
  if (!(energy > 0) || !std::isfinite(energy + err4 + err8 + seal)) std::exit(2);
  auto pct = [energy](double err) { return 100 * std::sqrt(err / energy); };
  std::printf("%s,%zu,%.6f,%.6f,%.6f\n", sample, x.size(), pct(err4), pct(seal), pct(err8));
}
}  // namespace

int main() {
  const auto table = mlc::llm::volta_kv::MakeCPTCTable();
  const auto signs = mlc::llm::volta_kv::MakeCPTCSigns();
  std::vector<__half> cb;
  for (float level : table) cb.push_back(__float2half_rn(level));
  Buffer<__half> lut(cb.size()), input(values * 2), output(values * 2);
  Buffer<int8_t> sign(signs.size());
  Check(cudaMemcpy(lut.p, cb.data(), cb.size() * sizeof(__half), cudaMemcpyHostToDevice));
  Check(cudaMemcpy(sign.p, signs.data(), signs.size(), cudaMemcpyHostToDevice));
  Side k, v;
  vsc_pool pool{blocks, k.view(), v.view(), lut.p, sign.p};
  std::vector<__half> x(values * 2), decoded(x.size());
  std::puts("synthetic,scalars,Q4_0_rel_L2_pct,Seal4_rel_L2_pct,Q8_0_rel_L2_pct");
  for (int kind = 0; kind < 3; ++kind) {
    std::mt19937 rng(20261214), offset_rng(17);
    auto draw = [](std::mt19937& gen, int count) {
      int sum = 0;
      for (int i = 0; i < count; ++i) sum += int(gen() >> 16) * 2 - 65535;
      return sum / 131072.f;
    };
    for (int b = 0; b < 2 * blocks; ++b) {
      float offset[VSC_HEAD_DIM];
      for (auto& a : offset) a = kind == 1 ? draw(offset_rng, 12) : 0.f;
      for (int t = 0; t < VSC_BLOCK_TOKENS; ++t) {
        for (int d = 0; d < VSC_HEAD_DIM; ++d) {
          const int i = (b * VSC_BLOCK_TOKENS + t) * VSC_HEAD_DIM + d;
          x[i] = __float2half_rn(draw(rng, kind == 2 ? 1 : 12) + offset[d]);
        }
      }
    }
    Check(cudaMemcpy(input.p, x.data(), x.size() * sizeof(__half), cudaMemcpyHostToDevice));
    Check(vsc_encode_blocks(&pool, nullptr, input.p, input.p + values, 0, blocks));
    Check(vsc_decode_range(&pool, nullptr, VSC_SIDE_K, 0, tokens, output.p));
    Check(vsc_decode_range(&pool, nullptr, VSC_SIDE_V, 0, tokens, output.p + values));
    Check(cudaMemcpy(decoded.data(), output.p, x.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    Report(kind == 0 ? "iid" : kind == 1 ? "shared_offset" : "uniform", x, decoded);
  }
}
