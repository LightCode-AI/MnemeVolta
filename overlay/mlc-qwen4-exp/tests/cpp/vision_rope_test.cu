// SPDX-License-Identifier: Apache-2.0
// From the MLC root, no TVM or model needed:
// nvcc -std=c++17 -arch=sm_70 -Icpp/sealkv tests/cpp/vision_rope_test.cu cpp/sealkv/volta_attention.cu -o vision_rope_test
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "volta_attention.h"

namespace {
using namespace mlc::llm::volta_kv;
constexpr int kRows = 384, kRing = 389, kRotary = 64;
constexpr int kTable = 32768 + 512;
constexpr float kTheta = 10000000.f;

void check(cudaError_t result) {
  if (result != cudaSuccess) {
    std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
    std::exit(1);
  }
}

template <typename T>
T* allocate(int count) {
  T* p = nullptr;
  check(cudaMallocManaged(&p, sizeof(T) * count));
  return p;
}

// Independently compute the 512x512 image's T,H,W coordinates on the CPU.
double expected(const __half* row, int d, int pos, int first) {
  if (d >= 64) return __half2float(row[d]);
  const int j = d < 32 ? d : d - 32;
  int coord = pos;
  if (first >= 0 && pos >= first) {
    const int patch = pos - first;
    const int thw[] = {first, first + patch / 16, first + patch % 16};
    coord = patch < 256 ? thw[j % 3] : first + 16 + (patch - 256);
  }
  const double phase = coord / std::pow(double(kTheta), j / 32.0);
  const double x = __half2float(row[j]), y = __half2float(row[j + 32]);
  return d < 32 ? x * std::cos(phase) - y * std::sin(phase)
                : y * std::cos(phase) + x * std::sin(phase);
}

// A short window at an arbitrary physical offset, starting on a group boundary.
// Exercise split QSA groups, the sink/tail boundary, ring wrap and singleton decode.
std::vector<__half> run(int start, int first, const float* table) {
  constexpr int nq = kQueryHeads * kHeadDim, ni = kIndexHeads * kIndexDim;
  auto q = allocate<__half>(kRows * nq);
  auto iq = allocate<__half>(kRows * ni);
  auto k = allocate<__half>(kRows * kHeadDim);
  auto v = allocate<__half>(kRows * kHeadDim);
  auto ik = allocate<__half>(kRows * kIndexDim);
  auto weight = allocate<__half>(kIndexDim);
  auto qr = allocate<__half>(kRows * nq);
  auto ir = allocate<__half>(kRows * ni);
  auto ks = allocate<__half>(kSink * kHeadDim), vs = allocate<__half>(kSink * kHeadDim);
  auto kt = allocate<__half>(kRing * kHeadDim), vt = allocate<__half>(kRing * kHeadDim);
  auto raw = allocate<__half>(kRing * kIndexDim);
  auto pool = allocate<__half>((start + kRows) / 4 * kIndexDim);
  for (int i = 0; i < kRows * nq; ++i) q[i] = __float2half((i % 23 - 11) / 16.f);
  for (int i = 0; i < kRows * ni; ++i) iq[i] = __float2half((i % 19 - 9) / 16.f);
  for (int i = 0; i < kRows * kHeadDim; ++i) {
    k[i] = __float2half((i % 31 - 15) / 16.f);
    v[i] = __float2half(float(i / kHeadDim + 1));
  }
  std::fill_n(weight, kIndexDim, __float2half(1.f));
  // Uniform within each physical group; RMS normalization rounds back to +/-1.
  for (int i = 0; i < kRows * kIndexDim; ++i) {
    ik[i] = __float2half(((i / kIndexDim / 4 + i % kIndexDim) % 3) ? 1.f : -1.f);
  }
  int r = 0;
  for (int n : {224, 32, 10, 1, 1, 115, 1}) {
    const float* sc = start + r + n <= kTable ? table : nullptr;
    prepare_qkv(q + r * nq, k + r * kHeadDim, v + r * kHeadDim, qr + r * nq,
                ks, vs, kt, vt, start + r, n, kRing, kRotary, kTheta, 0, sc, first);
    prepare_index(iq + r * ni, ik + r * kIndexDim, weight, ir + r * ni, raw, pool,
                  start + r, n, kRing, kRotary, kTheta, 1e-6f, 0, sc, first);
    check(cudaGetLastError());
    r += n;
  }
  check(cudaDeviceSynchronize());
  if (r != kRows) std::exit(1);

  std::vector<__half> result;
  double worst = 0;
  for (int row = 0; row < kRows; ++row) {
    const int p = start + row;
    auto verify = [&](const char* label, const __half* got, const __half* src, int dim,
                      bool rotated = true) {
      for (int d = 0; d < dim; ++d) {
        const double ref = rotated ? expected(src, d, p, first) : __half2float(src[d]);
        const double err = std::abs(__half2float(got[d]) - ref);
        if (!(err <= (rotated && d < 64 ? 0.00051 : 0.0))) {
          std::fprintf(stderr, "FAIL %s p=%d first=%d d=%d got=%f ref=%f\n",
                       label, p, first, d, double(__half2float(got[d])), ref);
          std::exit(1);
        }
        worst = std::max(worst, err);
      }
      result.insert(result.end(), got, got + dim);
    };
    for (int h = 0; h < kQueryHeads; ++h) {
      const int i = row * nq + h * kHeadDim;
      verify("GQA Q", qr + i, q + i, kHeadDim);
    }
    const int j = (p < kSink ? p : p % kRing) * kHeadDim;
    verify("GQA K", (p < kSink ? ks : kt) + j, k + row * kHeadDim, kHeadDim);
    verify("GQA V", (p < kSink ? vs : vt) + j, v + row * kHeadDim, kHeadDim, false);
    for (int h = 0; h < kIndexHeads; ++h) {
      const int i = row * ni + h * kIndexDim;
      verify("QSA Q", ir + i, iq + i, kIndexDim);
    }
    verify("QSA raw", raw + p % kRing * kIndexDim, ik + row * kIndexDim, kIndexDim, false);
    if (p % 4 == 0) verify("QSA K", pool + p / 4 * kIndexDim, ik + row * kIndexDim, kIndexDim);
  }
  for (auto ptr : {q, iq, k, v, ik, weight, qr, ir, ks, vs, kt, vt, raw, pool}) check(cudaFree(ptr));
  std::printf("start=%d first=%d table=%d max_abs=%.8f\n", start, first, table != nullptr, worst);
  return result;
}
}  // namespace

int main() {
  float* table = allocate<float>(kTable * kRotary);
  check(mlc::llm::volta_kv::make_rope_table(table, kTable, kRotary, kTheta, 0));
  check(cudaDeviceSynchronize());
  auto compare = [&](int start, int first) {
    const auto a = run(start, first, nullptr), b = run(start, first, table);
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(__half))) {
      std::fprintf(stderr, "FAIL cached/direct mismatch start=%d first=%d\n", start, first);
      std::exit(1);
    }
  };
  compare(0, 11);   // two singleton launches at last patch and first text token
  compare(0, 0);    // independent origin, same table
  compare(0, -1);   // text after an image
  compare(kTable - 256, kTable - 149);  // table -> direct in the middle of the image
  check(cudaFree(table));
  run(524288 - kRows, 524288 - kRows + 73, nullptr);
  run(524288 - kRows, 11, nullptr);  // final legal decode row, long after the image
  std::puts("PASS M-RoPE GQA/QSA, physical positions and cached/direct parity");
}
