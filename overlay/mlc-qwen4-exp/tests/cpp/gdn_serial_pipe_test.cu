// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -arch=sm_70 -std=c++17 -Icpp/gguf_native tests/cpp/gdn_serial_pipe_test.cu \
//   cpp/gguf_native/gdn_serial_pipe.cu -o gdn_serial_pipe_test
// ./gdn_serial_pipe_test [--bench]  # --bench also times the two kernels at T=8192

#include "gdn_serial_pipe.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using mlc::llm::gguf_native::gdn_serial_pipe;
constexpr int kD = 128, kKH = 8, kVH = 16, kSlotSize = kVH * kD * kD;

// Independent transcription of create_gated_delta_net_func_inplace (tile=16),
// with the operand association verified against the real SM70 cubin: the
// carried state stays raw, k*coef is a separately rounded FMUL and the decay
// is an exact operand of the state FFMA. No time interleaving or shared
// broadcast.
__global__ void two_pass(const __half* __restrict__ q, const __half* __restrict__ k,
                         const __half* __restrict__ v, const float* __restrict__ gate,
                         const float* __restrict__ beta, float* __restrict__ storage,
                         const int32_t* __restrict__ seq_slot, const int32_t* __restrict__ hist_slot,
                         int tokens, int history, float* __restrict__ out) {
  const int batch = blockIdx.y;
  const int head = blockIdx.x / 8, col = blockIdx.x % 8 * 16 + threadIdx.x;
  const int from = seq_slot[batch] * history + hist_slot[batch];
  const int to = seq_slot[batch] * history + (hist_slot[batch] + 1) % history;
  float s[kD];
#pragma unroll
  for (int row = 0; row < kD; ++row) {
    s[row] = storage[((from * kVH + head) * kD + row) * kD + col];
  }
#pragma unroll 1
  for (int t = 0; t < tokens; ++t) {
    const int token = batch * tokens + t;
    const int kh = (token * kKH + head / 2) * kD;
    const int vh = token * kVH + head;
    float sk = 0.f;
#pragma unroll
    for (int row = 0; row < kD; ++row) {
      sk = __fmaf_rn(__fmul_rn(s[row], gate[vh]), __half2float(k[kh + row]), sk);
    }
    const float coef = beta[vh] * (__half2float(v[vh * kD + col]) - sk);
    float sq = 0.f;
#pragma unroll
    for (int row = 0; row < kD; ++row) {
      s[row] = __fmaf_rn(s[row], gate[vh], __fmul_rn(__half2float(k[kh + row]), coef));
      sq = __fmaf_rn(s[row], __half2float(q[kh + row]), sq);
    }
    out[vh * kD + col] = sq * 0x1.6a09e6p-4f;  // 1/sqrt(128)
  }
#pragma unroll
  for (int row = 0; row < kD; ++row) {
    storage[((to * kVH + head) * kD + row) * kD + col] = s[row];
  }
}

void check(cudaError_t code, const char* expr) {
  if (code != cudaSuccess) {
    throw std::runtime_error(std::string(expr) + ": " + cudaGetErrorString(code));
  }
}
#define CUDA(call) check((call), #call)

template <typename T>
struct Buffer {
  explicit Buffer(std::size_t count) : bytes(count * sizeof(T)) { CUDA(cudaMalloc(&ptr, bytes)); }
  ~Buffer() { cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const std::vector<T>& input, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(ptr, input.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
  T* ptr = nullptr;
  std::size_t bytes;
};

void compare(const char* name, const Buffer<float>& ref, const Buffer<float>& got,
             cudaStream_t stream) {
  std::vector<float> a(ref.bytes / sizeof(float)), b(a.size());
  CUDA(cudaMemcpyAsync(a.data(), ref.ptr, ref.bytes, cudaMemcpyDeviceToHost, stream));
  CUDA(cudaMemcpyAsync(b.data(), got.ptr, got.bytes, cudaMemcpyDeviceToHost, stream));
  CUDA(cudaStreamSynchronize(stream));
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (!std::isfinite(a[i]) || std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
      uint32_t expected, actual;
      std::memcpy(&expected, &a[i], sizeof(float));
      std::memcpy(&actual, &b[i], sizeof(float));
      std::fprintf(stderr, "%s[%zu] two_pass=0x%08x pipe=0x%08x\n", name, i, expected, actual);
      throw std::runtime_error("GDN bitwise comparison failed");
    }
  }
}

// Alternate launch order. With history > 1 both kernels always read the same
// untouched initial slot, so no resets or host copies are inside the timings.
template <typename Launch>
void measure(cudaStream_t stream, Launch launch) {
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  constexpr int kTrials = 9;
  float ms[2][kTrials];
  for (int i = -2; i < kTrials; ++i) {
    for (int j = 0; j < 2; ++j) {
      const int which = (i + 2 + j) % 2;
      CUDA(cudaEventRecord(start, stream));
      launch(which != 0);
      CUDA(cudaEventRecord(stop, stream));
      CUDA(cudaEventSynchronize(stop));
      if (i >= 0) CUDA(cudaEventElapsedTime(&ms[which][i], start, stop));
    }
  }
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaEventDestroy(start));
  for (auto& samples : ms) std::sort(samples, samples + kTrials);
  const float ref = ms[0][kTrials / 2], pipe = ms[1][kTrials / 2];
  std::printf("CUDA events B=1 T=8192 H=2 trials=%d median ms/layer: two_pass=%.4f "
              "serial_pipe=%.4f speedup=%.3fx (min %.4f/%.4f)\n",
              kTrials, ref, pipe, ref / pipe, ms[0][0], ms[1][0]);
}

void run(int batch, int tokens, int history, bool bench = false) {
  const int n = batch * tokens;
  const int slots = batch + 1;
  std::vector<int32_t> seq(batch), hist(batch);
  for (int b = 0; b < batch; ++b) {
    seq[b] = batch - b;  // Non-identity mapping with sequence slot zero untouched.
    hist[b] = history - 1 - b % history;
  }
  std::vector<__half> q(n * kKH * kD), k(q.size()), v(n * kVH * kD);
  std::vector<float> gate(n * kVH), beta(gate.size()), storage(slots * history * kSlotSize);
  std::mt19937 rng(23407 + tokens);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (auto* tensor : {&q, &k}) {
    for (std::size_t offset = 0; offset < q.size(); offset += kD) {
      float row[kD], norm = 0.f;
      for (float& x : row) {
        x = dist(rng);
        norm += x * x;
      }
      norm = std::sqrt(norm);
      for (int r = 0; r < kD; ++r) (*tensor)[offset + r] = __float2half_rn(row[r] / norm);
    }
  }
  for (auto& x : v) x = __float2half_rn(dist(rng));
  for (float& x : storage) x = 0.375f * dist(rng);
  for (int i = 0; i < n * kVH; ++i) {
    const int head = i % kVH, t = i / kVH % tokens;
    gate[i] = 0.995f + 0.00499f * dist(rng);
    beta[i] = 0.5f + 0.5f * dist(rng);
    if (head == 0) gate[i] = 1.f;
    if (head == 1 && t % 7 == 2) gate[i] = 0.f;
    if (head == 2) beta[i] = 0.f;
    if (head == 3) beta[i] = 1.f;
    if (head == 4 && t == 0) gate[i] = 0x1p-126f;
  }
  q[0] = __float2half_rn(-0.f);
  k[1] = __float2half_rn(0x1p-24f);

  cudaStream_t stream;
  CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  Buffer<__half> dq(q.size()), dk(k.size()), dv(v.size());
  Buffer<int32_t> dseq(batch), dhist(batch);
  Buffer<float> dg(gate.size()), db(beta.size()), ref_state(storage.size()), state(storage.size());
  Buffer<float> ref_out(v.size()), out(v.size());
  dq.upload(q, stream);
  dk.upload(k, stream);
  dv.upload(v, stream);
  dg.upload(gate, stream);
  db.upload(beta, stream);
  dseq.upload(seq, stream);
  dhist.upload(hist, stream);
  ref_state.upload(storage, stream);
  state.upload(storage, stream);
  CUDA(cudaMemsetAsync(ref_out.ptr, 0xff, ref_out.bytes, stream));
  CUDA(cudaMemsetAsync(out.ptr, 0x7f, out.bytes, stream));
  auto launch = [&](bool pipe) {
    if (pipe) {
      CUDA(gdn_serial_pipe(dq.ptr, dk.ptr, dv.ptr, dg.ptr, db.ptr, state.ptr, dseq.ptr, dhist.ptr,
                           batch, tokens, history, out.ptr, stream));
    } else {
      two_pass<<<dim3(kVH * 8, batch), 16, 0, stream>>>(
          dq.ptr, dk.ptr, dv.ptr, dg.ptr, db.ptr, ref_state.ptr, dseq.ptr, dhist.ptr, tokens,
          history, ref_out.ptr);
      CUDA(cudaGetLastError());
    }
  };
  launch(false);
  launch(true);
  compare("output", ref_out, out, stream);
  compare("storage", ref_state, state, stream);  // Includes every untouched slot.
  std::printf("PASS bitwise B=%d T=%d H=%d outputs=%zu storage=%zu\n", batch, tokens, history,
              v.size(), storage.size());
  if (bench) measure(stream, launch);
  CUDA(cudaStreamDestroy(stream));
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) throw std::runtime_error("usage: gdn_serial_pipe_test [--bench]");
    run(1, 1, 1);       // Prologue + epilogue only; in-place slot.
    run(2, 2, 5);       // Exactly one steady-state step; wrap and non-wrap.
    run(3, 3, 3);       // Last valid lookahead (t+2), then clamped lookahead.
    run(2, 17, 5);      // Reuse every shared row repeatedly.
    run(1, 257, 1);     // Long state carry with aliased final write.
    run(1, 8192, 2, bench);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
