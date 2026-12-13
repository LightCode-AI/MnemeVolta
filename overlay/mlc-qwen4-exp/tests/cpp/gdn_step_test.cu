// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -arch=sm_70 -std=c++17 -Icpp/gguf_native tests/cpp/gdn_step_test.cu -o gdn_step_test
// ./gdn_step_test [--bench]

#include "gdn_step.cuh"
// Pin the baseline to the original 32-column T=1 path even when an optimized
// step is enabled in gdn_serial_pipe's public dispatcher. Do not link it twice.
#include "gdn_serial_pipe.cu"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace native = mlc::llm::gguf_native;
constexpr int kD = 128, kHeads = 16, kValues = kHeads * kD, kState = kValues * kD;
constexpr int kModes = 7;  // Including pipe32.
constexpr const char* kLabels[kModes] = {"pipe32", "32x128-r4", "16x128-r4", "32x256-r4",
                                        "16x256-r4", "32x128-r1", "16x128-r1"};

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}
#define CUDA(expr) check((expr), #expr)

template <typename T>
struct Buffer {
  T* data = nullptr;
  std::size_t bytes;
  explicit Buffer(std::size_t size) : bytes(size * sizeof(T)) { CUDA(cudaMalloc(&data, bytes)); }
  ~Buffer() { cudaFree(data); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void upload(const std::vector<T>& src, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(data, src.data(), bytes, cudaMemcpyHostToDevice, stream));
  }
  std::vector<T> download(cudaStream_t stream) const {
    std::vector<T> dst(bytes / sizeof(T));
    CUDA(cudaMemcpyAsync(dst.data(), data, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA(cudaStreamSynchronize(stream));
    return dst;
  }
};

void compare(const char* tensor, int mode, const std::vector<float>& ref,
             const std::vector<float>& got) {
  for (std::size_t i = 0; i < ref.size(); ++i) {
    if (!std::isfinite(ref[i]) || std::memcmp(&ref[i], &got[i], sizeof(float))) {
      uint32_t a, b;
      std::memcpy(&a, &ref[i], sizeof(a));
      std::memcpy(&b, &got[i], sizeof(b));
      std::fprintf(stderr, "mode=%d %s[%zu] pipe32=0x%08x step=0x%08x\n", mode, tensor, i, a, b);
      throw std::runtime_error("GDN T=1 comparison failed");
    }
  }
}

// Batch launches into a graph so that CPU enqueue cost does not set a lower
// bound on the measured latency. No resets inside the timing: history=2, an
// immutable source and a separate destination per layer. Rotate the order of
// the graph replays and measure both hot and larger-than-V100-L2 state sets.
template <class Launch>
void measure(cudaStream_t stream, int layers, Launch launch) {
  constexpr int kRepeats = 64, kTrials = 9;
  cudaGraphExec_t exec[kModes];
  for (int mode = 0; mode < kModes; ++mode) {
    cudaGraph_t graph;
    CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < kRepeats; ++i) launch(mode, i % layers);
    CUDA(cudaStreamEndCapture(stream, &graph));
    CUDA(cudaGraphInstantiate(&exec[mode], graph, nullptr, nullptr, 0));
    CUDA(cudaGraphDestroy(graph));
  }
  cudaEvent_t start, stop;
  CUDA(cudaEventCreate(&start));
  CUDA(cudaEventCreate(&stop));
  std::array<std::array<float, kTrials>, kModes> samples;
  for (int t = -2; t < kTrials; ++t) {
    for (int j = 0; j < kModes; ++j) {
      const int mode = (t + 2 + j) % kModes;
      CUDA(cudaEventRecord(start, stream));
      CUDA(cudaGraphLaunch(exec[mode], stream));
      CUDA(cudaEventRecord(stop, stream));
      CUDA(cudaEventSynchronize(stop));
      if (t >= 0) {
        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));
        samples[mode][t] = ms * 1000.f / kRepeats;
      }
    }
  }
  CUDA(cudaEventDestroy(stop));
  CUDA(cudaEventDestroy(start));
  std::printf("CUDA graph/events B=1 T=1 H=2 state_layers=%d trials=%d launches/trial=%d\n",
              layers, kTrials, kRepeats);
  for (int mode = 0; mode < kModes; ++mode) {
    CUDA(cudaGraphExecDestroy(exec[mode]));
    auto& times = samples[mode];
    std::sort(times.begin(), times.end());
    const float median = times[kTrials / 2];
    std::printf("  mode=%d %-10s us/layer median=%.3f min=%.3f vs_pipe32=%.3fx under12us=%s\n",
                mode, kLabels[mode], median, times[0], samples[0][kTrials / 2] / median,
                median < 12.f ? "yes" : "no");
  }
}

void run(cudaStream_t stream, int batch, int history, bool bench = false) {
  const int slots = batch + 1;
  std::vector<int32_t> seq(batch), hist(batch);
  for (int b = 0; b < batch; ++b) {
    seq[b] = batch - b;  // Slot zero remains untouched, even at B=1.
    hist[b] = history - 1 - b % history;
  }
  std::vector<__half> q(batch * kValues / 2), k(q.size()), v(batch * kValues);
  std::vector<float> gate(batch * kHeads), beta(gate.size()), storage(slots * history * kState);
  std::mt19937 rng(23947 + batch * 100 + history);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (auto* tensor : {&q, &k}) {
    for (std::size_t pos = 0; pos < q.size(); pos += kD) {
      float row[kD], norm = 0.f;
      for (float& x : row) {
        x = dist(rng);
        norm += x * x;
      }
      norm = std::sqrt(norm);
      for (int r = 0; r < kD; ++r) (*tensor)[pos + r] = __float2half_rn(row[r] / norm);
    }
  }
  for (auto& x : v) x = __float2half_rn(dist(rng));
  for (float& x : gate) x = 0.995f + 0.00499f * dist(rng);
  for (float& x : beta) x = 0.5f + 0.5f * dist(rng);
  for (float& x : storage) x = 0.375f * dist(rng);
  gate[0] = 1.f;
  gate[1] = 0.f;
  beta[2] = 0.f;
  beta[3] = 1.f;
  gate[4] = 0x1p-126f;
  beta[4] = 0.f;
  q[0] = __float2half_rn(-0.f);
  k[1] = __float2half_rn(0x1p-24f);

  Buffer<__half> dq(q.size()), dk(k.size()), dv(v.size());
  Buffer<float> dg(gate.size()), db(beta.size()), state(storage.size()), out(v.size());
  Buffer<int32_t> dseq(batch), dhist(batch);
  dq.upload(q, stream);
  dk.upload(k, stream);
  dv.upload(v, stream);
  dg.upload(gate, stream);
  db.upload(beta, stream);
  dseq.upload(seq, stream);
  dhist.upload(hist, stream);
  auto launch = [&](int mode, float* state_ptr) {
    if (mode == 0) {
      CUDA(native::launch_pipe<32>(dq.data, dk.data, dv.data, dg.data, db.data, state_ptr,
                                   dseq.data, dhist.data, batch, 1, history, out.data, stream));
    } else {
      CUDA(native::gdn_step(dq.data, dk.data, dv.data, dg.data, db.data, state_ptr, dseq.data,
                            dhist.data, batch, history, out.data, stream, mode));
    }
  };
  state.upload(storage, stream);
  CUDA(cudaMemsetAsync(out.data, 0xff, out.bytes, stream));
  launch(0, state.data);
  const auto ref_out = out.download(stream), ref_state = state.download(stream);
  for (int mode = 1; mode < kModes; ++mode) {
    state.upload(storage, stream);
    CUDA(cudaMemsetAsync(out.data, 0x7f, out.bytes, stream));
    launch(mode, state.data);
    compare("out", mode, ref_out, out.download(stream));
    compare("storage", mode, ref_state, state.download(stream));  // Includes untouched slots.
  }
  std::printf("PASS bitwise vs pipe32 B=%d T=1 H=%d modes=%d outputs=%zu storage=%zu\n", batch,
              history, kModes - 1, v.size(), storage.size());
  if (bench) {
    constexpr int kLayers = 16;
    Buffer<float> rotating(kLayers * storage.size());
    for (int i = 0; i < kLayers; ++i) {
      CUDA(cudaMemcpyAsync(rotating.data + i * storage.size(), state.data, state.bytes,
                           cudaMemcpyDeviceToDevice, stream));
    }
    CUDA(cudaStreamSynchronize(stream));
    auto replay = [&](int mode, int layer) { launch(mode, rotating.data + layer * storage.size()); };
    measure(stream, 1, replay);
    measure(stream, kLayers, replay);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) throw std::runtime_error("usage: gdn_step_test [--bench]");
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    run(stream, 1, 1);  // In-place.
    run(stream, 2, 5);  // Simultaneous wrap and non-wrap with remapped slots.
    run(stream, 3, 3);
    run(stream, 1, 2, bench);
    CUDA(cudaStreamDestroy(stream));
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
