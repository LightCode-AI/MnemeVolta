// SPDX-License-Identifier: Apache-2.0
// Build this test as one translation unit. Rotate distinct projections to
// avoid citing a 2.26 MB warm-L2 loop as sustained decode performance.
#include "gguf_kernels.cu"
#include <cstdio>
#include <random>
#include <vector>

using namespace mlc::llm::gguf_native;
#define TEST_CUDA(op) do { const auto ec = (op); if (ec != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #op, cudaGetErrorString(ec)); std::exit(1); } } while (0)

int main() {
  constexpr int rows = 260, k = 8192, bytes = k / 32 * 34;
  constexpr int copies = 16, outputs = copies * rows, repeats = 32;
  std::mt19937 gen(471);
  std::vector<int32_t> desc(2 * rows);
  std::vector<uint8_t> weights(copies * rows * bytes);
  std::vector<__half> input(k * copies);
  for (int i = 0; i < rows; ++i) {
    desc[2 * i] = bytes * i;
    desc[2 * i + 1] = kQ8_0;
  }
  for (size_t i = 0; i < weights.size(); i += 34) {
    const auto d = __half_as_ushort(__float2half_rn((int(gen() % 2048) - 1024) * 0x1p-20f));
    weights[i] = d; weights[i + 1] = d >> 8;
    for (int j = 2; j < 34; ++j) weights[i + j] = gen();
  }
  for (auto& x : input) x = __float2half_rn((int(gen() % 2048) - 1024) / 2048.f);
  uint8_t* w;
  __half *x, *y;
  int32_t* d;
  TEST_CUDA(cudaMalloc(&w, weights.size()));
  TEST_CUDA(cudaMalloc(&x, input.size() * 2));
  TEST_CUDA(cudaMalloc(&y, outputs * 2));
  TEST_CUDA(cudaMalloc(&d, desc.size() * 4));
  TEST_CUDA(cudaMemcpy(w, weights.data(), weights.size(), cudaMemcpyHostToDevice));
  TEST_CUDA(cudaMemcpy(x, input.data(), input.size() * 2, cudaMemcpyHostToDevice));
  TEST_CUDA(cudaMemcpy(d, desc.data(), desc.size() * 4, cudaMemcpyHostToDevice));
  TEST_CUDA(cudaDeviceSynchronize());
  std::vector<uint16_t> want(outputs), got(outputs);
  cudaEvent_t a, b;
  TEST_CUDA(cudaEventCreate(&a)); TEST_CUDA(cudaEventCreate(&b));
  for (int depth : {0, 16, 32, 64, -64, -128, -256}) {
    auto kernel = depth == 16 ? project_wide_single<32, true, false, 16>
                : depth == 32 ? project_wide_single<32, true, false, 32>
                : depth == 64 ? project_wide_single<32, true, false, 64>
                : depth == -64 ? staged_mhc<64, 4>
                : depth == -128 ? staged_mhc<128, 8>
                : depth == -256 ? staged_mhc<256, 16>
                              : project_wide_single<32, true>;
    const int threads = depth >= 0 ? 32 : -depth * 2;
    auto run = [&] {
      for (int i = 0; i < copies; ++i) {
        auto* out = y + i * rows;
        kernel<<<rows, threads>>>(x + i * k, w + i * rows * bytes, d, k, out, out + 256, nullptr);
      }
    };
    TEST_CUDA(cudaMemset(y, 0xac, outputs * 2));
    run();
    TEST_CUDA(cudaGetLastError());
    TEST_CUDA(cudaMemcpy(got.data(), y, outputs * 2, cudaMemcpyDeviceToHost));
    if (!depth) want = got;
    if (want != got) { std::fprintf(stderr, "mismatch for unroll %d\n", depth); return 2; }
    for (int n = 0; n < 3; ++n) {
      TEST_CUDA(cudaEventRecord(a));
      for (int i = 0; i < repeats; ++i) run();
      TEST_CUDA(cudaEventRecord(b)); TEST_CUDA(cudaEventSynchronize(b));
      float ms;
      TEST_CUDA(cudaEventElapsedTime(&ms, a, b));
      std::printf("pipeline=%d trial=%d us=%.3f bits=equal\n", depth, n+1, ms * 1000 / (repeats * copies));
    }
  }
  TEST_CUDA(cudaEventDestroy(a)); TEST_CUDA(cudaEventDestroy(b));
  TEST_CUDA(cudaFree(x)); TEST_CUDA(cudaFree(y)); TEST_CUDA(cudaFree(d)); TEST_CUDA(cudaFree(w));
}
