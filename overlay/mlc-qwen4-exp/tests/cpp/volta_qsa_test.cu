// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 check: QSA selection matches a CPU reference, and attention over the selected
// positions matches a CPU softmax. Build (from the MLC root):
//   nvcc -std=c++17 -arch=sm_70 -I cpp/sealkv tests/cpp/volta_qsa_test.cu cpp/sealkv/volta_attention.cu
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "volta_attention.h"

using namespace mlc::llm::volta_kv;

#define CHECK(call)                                                                      \
  do {                                                                                   \
    cudaError_t e_ = (call);                                                             \
    if (e_ != cudaSuccess) {                                                             \
      std::printf("FAIL %s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));         \
      return 1;                                                                          \
    }                                                                                    \
  } while (0)

static float f(__half h) { return __half2float(h); }

int main() {
  const int rows = 9, groups = 40, start = 14, top = 4, stride = top * 4 + 3;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<__half> q(rows * 4 * 128), pool(groups * 128);
  for (auto& x : q) x = __float2half(nd(rng));
  for (auto& x : pool) x = __float2half(nd(rng));

  __half *dq = nullptr, *dpool = nullptr;
  int32_t* dpos = nullptr;
  void* scratch = nullptr;
  const std::size_t sb = select_scratch_bytes(rows, groups);
  CHECK(cudaMalloc(&dq, q.size() * sizeof(__half)));
  CHECK(cudaMalloc(&dpool, pool.size() * sizeof(__half)));
  CHECK(cudaMalloc(&dpos, rows * stride * sizeof(int32_t)));
  CHECK(cudaMalloc(&scratch, sb));
  CHECK(cudaMemcpy(dq, q.data(), q.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dpool, pool.data(), pool.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(select_positions(dq, dpool, start, rows, groups, top, stride, scratch, sb, dpos, 0));
  CHECK(cudaDeviceSynchronize());

  std::vector<int32_t> got(rows * stride);
  CHECK(cudaMemcpy(got.data(), dpos, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
  int bad = 0;
  for (int r = 0; r < rows; ++r) {
    const int p = start + r, vis = (p + 1) / 4;
    if (vis <= top) {
      for (int j = 0; j < stride; ++j) {
        if (got[r * stride + j] != (j <= p ? j : -1)) {
          if (bad < 8) std::printf("row %d dense/sparse crossover is not in causal order\n", r);
          ++bad;
        }
      }
      continue;
    }
    std::vector<std::pair<float, int>> sc(groups);
    for (int b = 0; b < groups; ++b) {
      float s = -INFINITY;
      if (b < vis) {
        s = 0.f;
        for (int h = 0; h < 4; ++h) {
          float dot = 0.f;
          for (int d = 0; d < 128; ++d) dot += f(q[(r * 4 + h) * 128 + d]) * f(pool[b * 128 + d]);
          s += std::max(dot, 0.f);
        }
        s /= std::sqrt(128.f);
      }
      sc[b] = {s, b};
    }
    std::stable_sort(sc.begin(), sc.end(), [](const std::pair<float, int>& a,
                                              const std::pair<float, int>& b) {
      return a.first > b.first;
    });
    const int chosen = std::min(vis, top);
    std::vector<int> want(stride, -1);
    for (int j = 0; j < top * 4; ++j) {
      const int slot = j / 4;
      if (slot < chosen) want[j] = sc[slot].second * 4 + j % 4;
    }
    for (int t = 0; t < 3; ++t) {
      const int tail = vis * 4 + t;
      if (tail <= p) want[top * 4 + t] = tail;
    }
    // Compare as sets over the selected groups: the GPU emits them in score order, and ties in
    // the reference are resolved arbitrarily. Tail entries and padding must match exactly.
    std::vector<int> want_groups, got_groups;
    for (int j = 0; j < top * 4; j += 4) {
      if (want[j] >= 0) want_groups.push_back(want[j] / 4);
      if (got[r * stride + j] >= 0) got_groups.push_back(got[r * stride + j] / 4);
    }
    std::sort(want_groups.begin(), want_groups.end());
    std::sort(got_groups.begin(), got_groups.end());
    if (want_groups != got_groups) {
      if (bad < 8) std::printf("row %d selected groups differ\n", r);
      ++bad;
    }
    for (int j = top * 4; j < stride; ++j) {
      if (want[j] != got[r * stride + j]) {
        if (bad < 8) std::printf("row %d tail slot %d want %d got %d\n", r, j, want[j], got[r * stride + j]);
        ++bad;
      }
    }
    for (int j = 0; j < top * 4; ++j) {
      if (got[r * stride + j] >= 0 && got[r * stride + j] % 4 != j % 4) {
        if (bad < 8) std::printf("row %d slot %d lane mismatch\n", r, j);
        ++bad;
      }
    }
  }
  std::printf("selection mismatches: %d\n", bad);

  std::vector<__half> K(rows * stride * 256), V(rows * stride * 256), qa(rows * 8 * 256);
  for (auto& x : K) x = __float2half(nd(rng));
  for (auto& x : V) x = __float2half(nd(rng));
  for (auto& x : qa) x = __float2half(nd(rng));
  __half *dK = nullptr, *dV = nullptr, *dqa = nullptr, *dout = nullptr;
  float* work = nullptr;
  CHECK(cudaMalloc(&dK, K.size() * sizeof(__half)));
  CHECK(cudaMalloc(&dV, V.size() * sizeof(__half)));
  CHECK(cudaMalloc(&dqa, qa.size() * sizeof(__half)));
  CHECK(cudaMalloc(&dout, rows * 8 * 256 * sizeof(__half)));
  CHECK(cudaMalloc(&work, attention_workspace(rows, stride) * sizeof(float)));
  CHECK(cudaMemcpy(dK, K.data(), K.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dV, V.data(), V.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dqa, qa.data(), qa.size() * sizeof(__half), cudaMemcpyHostToDevice));
  attention(dqa, dpos, dK, dV, rows, stride, work, dout, 0);
  CHECK(cudaDeviceSynchronize());
  std::vector<__half> out(rows * 8 * 256);
  CHECK(cudaMemcpy(out.data(), dout, out.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  double max_err = 0.0;
  for (int r = 0; r < rows; ++r) {
    for (int h = 0; h < 8; ++h) {
      std::vector<double> w;
      std::vector<int> idx;
      for (int j = 0; j < stride; ++j) {
        if (got[r * stride + j] < 0) continue;
        double s = 0.0;
        for (int d = 0; d < 256; ++d) s += f(qa[(r * 8 + h) * 256 + d]) * f(K[(r * stride + j) * 256 + d]);
        w.push_back(s / 16.0);
        idx.push_back(r * stride + j);
      }
      double m = -1e30;
      for (double x : w) m = std::max(m, x);
      double z = 0.0;
      for (double& x : w) { x = std::exp(x - m); z += x; }
      for (int d = 0; d < 256; ++d) {
        double acc = 0.0;
        for (std::size_t i = 0; i < w.size(); ++i) acc += w[i] / z * f(V[idx[i] * 256 + d]);
        max_err = std::max(max_err, std::fabs(acc - f(out[(r * 8 + h) * 256 + d])));
      }
    }
  }
  std::printf("attention max abs error: %.5f\n", max_err);
  // Validate the final legal position without another model prefill. At this
  // depth, rounding the rotary angle itself to FP32 can lose hundredths of a radian.
  std::vector<__half> rope_input(8 * 256, __float2half(0.f));
  for (int h = 0; h < 8; ++h) rope_input[h * 256 + 1] = __float2half(1.f);
  __half *rope_q = nullptr, *rope_out = nullptr, *rope_tail = nullptr;
  CHECK(cudaMalloc(&rope_q, rope_input.size() * sizeof(__half)));
  CHECK(cudaMalloc(&rope_out, rope_input.size() * sizeof(__half)));
  CHECK(cudaMalloc(&rope_tail, 2 * 256 * sizeof(__half)));
  CHECK(cudaMemcpy(rope_q, rope_input.data(), rope_input.size() * sizeof(__half), cudaMemcpyHostToDevice));
  prepare_qkv(rope_q, rope_q, rope_q, rope_out, nullptr, nullptr, rope_tail, rope_tail + 256,
              524287, 1, 1, 64, 10'000'000.0f, 0);
  CHECK(cudaGetLastError());
  CHECK(cudaMemcpy(rope_input.data(), rope_out, rope_input.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  float* rope_table = nullptr;
  CHECK(cudaMalloc(&rope_table, 524288ULL * 64 * sizeof(float)));
  CHECK(make_rope_table(rope_table, 524288, 64, 10'000'000.0f, 0));
  prepare_qkv(rope_q, rope_q, rope_q, rope_out, nullptr, nullptr, rope_tail, rope_tail + 256,
              524287, 1, 1, 64, 10'000'000.0f, 0, rope_table);
  CHECK(cudaGetLastError());
  std::vector<__half> cached(rope_input.size());
  CHECK(cudaMemcpy(cached.data(), rope_out, cached.size() * sizeof(__half), cudaMemcpyDeviceToHost));
  const bool rope_cached_equal = std::memcmp(cached.data(), rope_input.data(),
                                             cached.size() * sizeof(__half)) == 0;
  CHECK(cudaFree(rope_table));
  const double phase = 524287.0 * std::pow(10'000'000.0, -2.0 / 64.0);
  double rope_error = 0.0;
  for (int h = 0; h < 8; ++h) {
    rope_error = std::max(rope_error, std::abs(f(rope_input[h * 256 + 1]) - std::cos(phase)));
    rope_error = std::max(rope_error, std::abs(f(rope_input[h * 256 + 33]) - std::sin(phase)));
  }
  std::printf("last-position RoPE max abs error: %.5f\n", rope_error);

  // The last 4-token group is invisible at position 524286 but becomes
  // eligible at 524287. Use a distinctive key to make this observable.
  constexpr int max_groups = 524288 / 4;
  constexpr int edge_rows = 2, edge_top = 1, edge_stride = 7;
  __half* edge_pool = nullptr;
  void* edge_scratch = nullptr;
  const std::size_t edge_bytes = select_scratch_bytes(edge_rows, max_groups);
  CHECK(cudaMalloc(&edge_pool, max_groups * 128 * sizeof(__half)));
  CHECK(cudaMalloc(&edge_scratch, edge_bytes));
  CHECK(cudaMemset(edge_pool, 0, max_groups * 128 * sizeof(__half)));
  std::vector<__half> one_q(edge_rows * 4 * 128, __float2half(1.f));
  std::vector<__half> one_key(128, __float2half(1.f));
  CHECK(cudaMemcpy(dq, one_q.data(), one_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(edge_pool + (max_groups - 1) * 128, one_key.data(),
                   one_key.size() * sizeof(__half), cudaMemcpyHostToDevice));
  CHECK(select_positions(dq, edge_pool, 524286, edge_rows, max_groups, edge_top, edge_stride,
                         edge_scratch, edge_bytes, dpos, 0));
  int32_t edge[edge_rows * edge_stride];
  CHECK(cudaMemcpy(edge, dpos, sizeof(edge), cudaMemcpyDeviceToHost));
  const int32_t expected_edge[] = {0, 1, 2, 3, 524284, 524285, 524286,
                                  524284, 524285, 524286, 524287, -1, -1, -1};
  const bool edge_ok = std::equal(edge, edge + edge_rows * edge_stride, expected_edge);
  std::printf("last-group visibility: %s\n", edge_ok ? "PASS" : "FAIL");
  CHECK(cudaFree(edge_pool));
  CHECK(cudaFree(edge_scratch));
  std::printf("cached RoPE final position equals direct: %s\n", rope_cached_equal ? "PASS" : "FAIL");
  const bool ok = bad == 0 && max_err < 2e-2 && rope_error < 0.00025 && edge_ok && rope_cached_equal;
  std::printf(ok ? "PASS volta qsa selection and attention\n" : "FAIL volta qsa\n");
  return ok ? 0 : 1;
}
