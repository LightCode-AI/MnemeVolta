// SPDX-License-Identifier: Apache-2.0
// Link only gguf_kernels.cu; directly instantiate private decode specializations.
// Cycle through eight projections in the graph to exercise the real HBM path.
#include "gguf_decode_fast.cu"
#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

using namespace mlc::llm::gguf_native;
#define DENSE_CUDA(op) do { const auto rc = (op); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(rc)); std::exit(1); } } while (0)

template<int K>
void bench(int n) {
  constexpr int copies = 8, repeats = 24;
  const size_t bytes = decode_fast_q8_repack_size(n, K);
  std::mt19937 gen(993 + n);
  std::vector<uint8_t> packed(bytes * copies);
  std::vector<__half> input(K * copies);
  std::vector<int32_t> rows(n * 2);
  for (int r = 0; r < n; ++r) {
    rows[2 * r] = (n - 1 - r) * (K / 32) * 34;
    rows[2 * r + 1] = kQ8_0;
  }
  for (auto& v : input) v = __float2half_rn((int(gen() % 8192) - 4096) / 2048.f);
  for (size_t j = 0; j < packed.size(); j += 34) {
    auto scale = __half_as_ushort(__float2half_rn((int(gen() % 2048) - 1024) * 0x1p-21f));
    packed[j] = scale; packed[j + 1] = scale >> 8;
    for (int i = 2; i < 34; ++i) packed[j + i] = gen();
  }
  __half *x, *out;
  uint8_t *weights, *soa;
  int32_t* desc;
  cudaStream_t s;
  DENSE_CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  DENSE_CUDA(cudaMalloc(&x, input.size() * 2));
  DENSE_CUDA(cudaMalloc(&out, copies * n * 2));
  DENSE_CUDA(cudaMalloc(&weights, packed.size()));
  DENSE_CUDA(cudaMalloc(&soa, packed.size()));
  DENSE_CUDA(cudaMalloc(&desc, n * 8));
  DENSE_CUDA(cudaMemcpyAsync(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice, s));
  DENSE_CUDA(cudaMemcpyAsync(weights, packed.data(), packed.size(), cudaMemcpyHostToDevice, s));
  DENSE_CUDA(cudaMemcpyAsync(desc, rows.data(), n * 8, cudaMemcpyHostToDevice, s));
  for (int i = 0; i < copies; ++i) {
    DENSE_CUDA(decode_fast_q8_repack(weights + i * bytes, desc, n, K, soa + i * bytes, bytes, s));
  }
  DENSE_CUDA(cudaStreamSynchronize(s));
  std::vector<uint16_t> ref(copies * n), got(copies * n);
  cudaEvent_t a, b;
  DENSE_CUDA(cudaEventCreate(&a)); DENSE_CUDA(cudaEventCreate(&b));
  for (int mode : {0, 32, 16, 8}) {
    for (int t : {32, 64, 128, 256}) {
      if (!mode && t != 32) continue;
      const int ctas = !mode ? 0 : (n + t / mode - 1) / (t / mode);
      auto run = [&] {
        for (int i = 0; i < copies; ++i) {
          const auto* w = weights + i * bytes;
          auto* y = out + n * i;
          if (!mode) {
            DENSE_CUDA(linear(x + K * i, w, desc, nullptr, 1, n, K, y, s));
          } else if (mode == 32) {
            exact_project<K, 32><<<ctas, t, 0, s>>>(x + K * i, w, desc, n, K, nullptr, y);
          } else if (mode == 16) {
            exact_project<K, 16><<<ctas, t, 0, s>>>(x + K * i, w, desc, n, K, nullptr, y);
          } else {
            exact_project<K, 8, true><<<ctas, t, 0, s>>>(x + K * i, w, desc, n, K, soa + i * bytes, y);
          }
        }
      };
      DENSE_CUDA(cudaMemsetAsync(out, 0x39, got.size() * 2, s));
      run();
      DENSE_CUDA(cudaGetLastError());
      DENSE_CUDA(cudaMemcpyAsync(got.data(), out, got.size() * 2, cudaMemcpyDeviceToHost, s));
      DENSE_CUDA(cudaStreamSynchronize(s));
      if (!mode) ref = got;
      if (got != ref) { std::fprintf(stderr, "bit mismatch n=%d k=%d mode=%d\n", n, K, mode); std::exit(2); }
      cudaGraph_t graph;
      cudaGraphExec_t exec;
      DENSE_CUDA(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
      run();
      DENSE_CUDA(cudaStreamEndCapture(s, &graph));
      DENSE_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      DENSE_CUDA(cudaGraphLaunch(exec, s));
      float samples[3];
      for (float& us : samples) {
        DENSE_CUDA(cudaEventRecord(a, s));
        for (int i = 0; i < repeats; ++i) DENSE_CUDA(cudaGraphLaunch(exec, s));
        DENSE_CUDA(cudaEventRecord(b, s)); DENSE_CUDA(cudaEventSynchronize(b));
        DENSE_CUDA(cudaEventElapsedTime(&us, a, b));
        us *= 1000.f / (repeats * copies);
      }
      std::sort(samples, samples + 3);
      std::printf("N=%d K=%d mode=%d CTA=%d us=%.3f FP16=equal\n", n, K, mode, t, samples[1]);
      DENSE_CUDA(cudaGraphExecDestroy(exec)); DENSE_CUDA(cudaGraphDestroy(graph));
    }
  }
  DENSE_CUDA(cudaEventDestroy(a)); DENSE_CUDA(cudaEventDestroy(b));
  DENSE_CUDA(cudaStreamDestroy(s));
  DENSE_CUDA(cudaFree(x)); DENSE_CUDA(cudaFree(weights)); DENSE_CUDA(cudaFree(soa));
  DENSE_CUDA(cudaFree(out)); DENSE_CUDA(cudaFree(desc));
}

int main() {
  for (int n : {512, 2048, 4608, 6176}) bench<2048>(n);
  bench<256>(2048);
  bench<256>(8192);
}
