// SPDX-License-Identifier: Apache-2.0
#include "router_topk.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

int main() {
  constexpr int rows = 41, columns = 256, selected = 8;
  std::vector<__half> input(rows * columns);
  std::mt19937 rng(24812);
  for (auto& h : input) h = __float2half(static_cast<int>(rng() % 29) - 14);
  for (int i = 0; i < columns; ++i) input[i] = __float2half(i & 1 ? -0.f : 0.f);
  __half* logits = nullptr;
  float* scores = nullptr;
  int32_t* ids = nullptr;
  const auto check = [](cudaError_t e) {
    if (e == cudaSuccess) return true;
    std::cerr << cudaGetErrorString(e) << '\n';
    return false;
  };
  if (!check(cudaMalloc(&logits, input.size() * sizeof(__half))) ||
      !check(cudaMalloc(&scores, rows * selected * sizeof(float))) ||
      !check(cudaMalloc(&ids, rows * selected * sizeof(int32_t))) ||
      !check(cudaMemcpy(logits, input.data(), input.size() * sizeof(__half), cudaMemcpyHostToDevice)) ||
      !check(mlc::llm::gguf_native::router_topk(logits, rows, scores, ids, nullptr))) return 1;
  std::vector<int32_t> got(rows * selected);
  std::vector<float> got_scores(rows * selected);
  if (!check(cudaMemcpy(got.data(), ids, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost)) ||
      !check(cudaMemcpy(got_scores.data(), scores, got_scores.size() * sizeof(float), cudaMemcpyDeviceToHost))) {
    return 1;
  }
  for (int row = 0; row < rows; ++row) {
    int expected[columns];
    std::iota(expected, expected + columns, 0);
    std::stable_sort(expected, expected + columns, [&](int a, int b) {
      return __half2float(input[row * columns + a]) > __half2float(input[row * columns + b]);
    });
    for (int i = 0; i < selected; ++i) {
      const int j = row * selected + i;
      if (got[j] != expected[i] || got_scores[j] != __half2float(input[row * columns + expected[i]])) {
        std::cerr << "mismatch at row " << row << ", rank " << i << '\n';
        return 2;
      }
    }
  }
  const auto expected_ids = got;
  const auto expected_scores = got_scores;
  cudaStream_t stream;
  if (!check(cudaStreamCreate(&stream))) return 1;
  cudaGraph_t graph;
  cudaGraphExec_t exe;
  if (!check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal))) return 1;
  for (int i = 0; i < rows; ++i) {
    if (!check(mlc::llm::gguf_native::router_topk(logits + i*columns, 1, scores + i*selected,
                                                 ids + i*selected, stream))) return 1;
  }
  if (!check(cudaStreamEndCapture(stream, &graph)) ||
      !check(cudaGraphInstantiate(&exe, graph, nullptr, nullptr, 0)) ||
      !check(cudaMemsetAsync(scores, 0xaa, rows * selected * sizeof(float), stream)) ||
      !check(cudaMemsetAsync(ids, 0x55, rows * selected * sizeof(int32_t), stream)) ||
      !check(cudaGraphLaunch(exe, stream)) || !check(cudaStreamSynchronize(stream))) return 1;
  if (!check(cudaMemcpy(got.data(), ids, got.size() * sizeof(int32_t), cudaMemcpyDeviceToHost)) ||
      !check(cudaMemcpy(got_scores.data(), scores, got_scores.size() * sizeof(float), cudaMemcpyDeviceToHost))) return 1;
  if (got != expected_ids || std::memcmp(got_scores.data(), expected_scores.data(), got_scores.size() * 4)) return 3;
  cudaEvent_t a, b;
  if (!check(cudaEventCreate(&a)) || !check(cudaEventCreate(&b))) return 1;
  for (int t=0; t<3; ++t) {
    if (!check(cudaEventRecord(a,stream))) return 1;
    for (int j=0; j<128; ++j) if (!check(cudaGraphLaunch(exe,stream))) return 1;
    float ms;
    if (!check(cudaEventRecord(b,stream)) || !check(cudaEventSynchronize(b)) ||
        !check(cudaEventElapsedTime(&ms,a,b))) return 1;
    std::cout << "decode router trial=" << t+1 << " us=" << ms * 1000 / (rows * 128) << '\n';
  }
  cudaEventDestroy(a); cudaEventDestroy(b);
  cudaGraphExecDestroy(exe); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
  cudaFree(ids);
  cudaFree(scores);
  cudaFree(logits);
  std::cout << "PASS: router logits, sorted IDs, and stable FP16 ties\n";
}
