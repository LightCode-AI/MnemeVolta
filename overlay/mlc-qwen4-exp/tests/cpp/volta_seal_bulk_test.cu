// SPDX-License-Identifier: Apache-2.0
// Build this translation unit alone, so the reference is the original kernel.
#include "volta_seal_codec.cu"
#include <cstdio>
#include <random>
#include <vector>

#define CHECK_BULK(call) do { const auto rc = (call); if (rc != cudaSuccess) { \
  std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rc)); std::exit(1); } } while (0)

namespace {
constexpr int slots = 16;
constexpr size_t code_bytes = slots * 2 * 16 * 64;
constexpr size_t scale_bytes = slots * 2 * 16 * sizeof(__half);
constexpr size_t side_bytes = code_bytes + scale_bytes + slots * VSC_MEAN_BYTES_PER_BLOCK;

vsc_side_buf side(uint8_t* addr) {
  return {addr, reinterpret_cast<__half*>(addr + code_bytes),
          reinterpret_cast<__half*>(addr + code_bytes + scale_bytes), 4};
}

template<class F> float measure(F run) {
  cudaEvent_t a, b;
  CHECK_BULK(cudaEventCreate(&a)); CHECK_BULK(cudaEventCreate(&b));
  run();
  CHECK_BULK(cudaEventRecord(a));
  for (int i = 0; i < 48; ++i) run();
  CHECK_BULK(cudaEventRecord(b)); CHECK_BULK(cudaEventSynchronize(b));
  float ms;
  CHECK_BULK(cudaEventElapsedTime(&ms, a, b));
  CHECK_BULK(cudaEventDestroy(a)); CHECK_BULK(cudaEventDestroy(b));
  return ms * 1e3f / 48;
}
}  // namespace

int main() {
  constexpr int side_elems = 14 * 16 * 256;
  std::vector<__half> src(2 * side_elems + 1024);
  std::vector<int8_t> signs(256);
  std::mt19937 rng(728);
  std::normal_distribution<float> normal(0.f, 2.f);
  for (auto& x : src) x = __float2half_rn(normal(rng));
  for (auto& x : signs) x = (rng() & 1) ? 1 : -1;
  for (int j = 0; j < 16 * 256; ++j) src[j] = __float2half_rn(0.f);
  __half* input;
  int8_t* sig;
  uint8_t *origin, *candidate;
  CHECK_BULK(cudaMalloc(&input, src.size() * 2));
  CHECK_BULK(cudaMalloc(&sig, signs.size()));
  CHECK_BULK(cudaMalloc(&origin, 2 * side_bytes));
  CHECK_BULK(cudaMalloc(&candidate, 2 * side_bytes));
  CHECK_BULK(cudaMemcpy(input, src.data(), src.size() * 2, cudaMemcpyHostToDevice));
  CHECK_BULK(cudaMemcpy(sig, signs.data(), signs.size(), cudaMemcpyHostToDevice));
  vsc_pool base{slots, side(origin), side(origin + side_bytes), input + 2 * side_elems, sig};
  vsc_pool next{slots, side(candidate), side(candidate + side_bytes), input + 2 * side_elems, sig};
  std::vector<uint8_t> a(2 * side_bytes), b(2 * side_bytes);
  for (int n = 1; n <= 14; ++n) {
    for (int sides : {1, 2, 3}) {
      const auto* k = (sides & 1) ? input : nullptr;
      const auto* v = (sides & 2) ? input + side_elems : nullptr;
      const auto original = [&] {
        EncodeBlocks<4, 4><<<dim3(n, sides == 3 ? 2 : 1), 128>>>(base, k, v, 1);
      };
      const auto split = [&] { CHECK_BULK(vsc_encode_blocks(&next, nullptr, k, v, 1, n)); };
      CHECK_BULK(cudaMemset(origin, 0xab, a.size()));
      CHECK_BULK(cudaMemset(candidate, 0xab, b.size()));
      original(); split();
      CHECK_BULK(cudaMemcpy(a.data(), origin, a.size(), cudaMemcpyDeviceToHost));
      CHECK_BULK(cudaMemcpy(b.data(), candidate, b.size(), cudaMemcpyDeviceToHost));
      if (a != b) { std::fprintf(stderr, "mismatch n=%d sides=%d\n", n, sides); return 2; }
      if (sides == 3) {
        const auto before = measure(original), after = measure(split);
        std::printf("blocks=%d reference=%.2f us split=%.2f us speedup=%.2fx\n", n, before, after, before/after);
      }
    }
  }
  std::puts("PASS: 42 batches, Seal4 wire bytes, scales, means and surrounding guards");
  CHECK_BULK(cudaFree(candidate)); CHECK_BULK(cudaFree(origin));
  CHECK_BULK(cudaFree(sig)); CHECK_BULK(cudaFree(input));
}
