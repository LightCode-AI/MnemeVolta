// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_SEALKV_CPTC_TABLE_H_
#define MLC_LLM_SEALKV_CPTC_TABLE_H_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>

namespace mlc::llm::volta_kv {

// Independently generated from SealKV (Yang et al., arXiv:2612.02036), Appendix F.
inline unsigned CPTCHash(unsigned word) {
  return ((word * 0x39c0u & 0xffffu) >> 10) + ((word * 0x4e00u & 0xffffu) >> 10);
}

inline double NormalPdfAtQuantile(double p) {
  if (p <= 0.0 || p >= 1.0) return 0.0;
  double lo = -12.0, hi = 12.0;
  for (int i = 0; i < 64; ++i) {
    double mid = (lo + hi) / 2.0;
    if (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p) lo = mid;
    else hi = mid;
  }
  double z = (lo + hi) / 2.0;
  return std::exp(-z * z / 2.0) / std::sqrt(2.0 * std::acos(-1.0));
}

inline float RoundE2M5(double x) {
  double error = std::numeric_limits<double>::infinity();
  double best = 0.0;
  for (int e = 0; e <= 3; ++e) {
    for (int m = 0; m < 32; ++m) {
      double candidate = e == 0 ? m / 32.0 : std::ldexp(1.0 + m / 32.0, e - 1);
      if (std::abs(x - candidate) < error) {
        error = std::abs(x - candidate);
        best = candidate;
      }
    }
  }
  return static_cast<float>(best);
}

inline std::array<float, 1024> MakeCPTCTable() {
  std::array<int, 127> count{};
  for (unsigned w = 0; w < 1024; ++w) ++count[CPTCHash(w)];
  std::array<double, 128> cdf{};
  for (int h = 0; h < 127; ++h) cdf[h + 1] = cdf[h] + count[h] / 1024.0;
  std::array<float, 127> decoded{};
  for (int h = 0; h < 63; ++h) {
    const double lo = (cdf[h] + 1.0 - cdf[127 - h]) / 2.0;
    const double hi = (cdf[h + 1] + 1.0 - cdf[126 - h]) / 2.0;
    const double m = hi > lo ? 2.0 * (NormalPdfAtQuantile(hi) - NormalPdfAtQuantile(lo)) /
                                 (hi - lo) : 0.0;
    decoded[h] = RoundE2M5(m);
    decoded[126 - h] = -decoded[h];
  }
  std::array<float, 1024> table{};
  for (unsigned w = 0; w < table.size(); ++w) table[w] = decoded[CPTCHash(w)];
  return table;
}

inline std::array<int8_t, 256> MakeCPTCSigns() {
  std::array<int8_t, 256> signs{};
  std::mt19937 rng(0);
  for (int h = 0; h < 2; ++h) {
    auto begin = signs.begin() + 128 * h;
    std::fill_n(begin, 64, 1);
    std::fill_n(begin + 64, 64, -1);
    std::shuffle(begin, begin + 128, rng);
  }
  return signs;
}

}  // namespace mlc::llm::volta_kv
#endif
