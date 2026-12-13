// SPDX-License-Identifier: Apache-2.0
// From the repository root:
//   nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/gdn_prefill_test.cu \
//     cpp/gguf_native/gdn_prefill.cu -o gdn_prefill_test
//   ./gdn_prefill_test           # all GPU numerical/ring checks
//   ./gdn_prefill_test --cpu     # scalar arithmetic/ring fixtures only, no CUDA calls
//   ./gdn_prefill_test --bench   # synthetic CUDA-event timings, preprocessing included

#include "gdn_prefill.h"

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
using namespace mlc::llm::gguf_native;
constexpr int kKH = 8, kVH = 16, kD = 128, kState = kVH * kD * kD;
constexpr GdnPrefillMath kModes[] = {GdnPrefillMath::kTwoPass, GdnPrefillMath::kProjected,
                                    GdnPrefillMath::kLazyDecay};
constexpr GdnPrefillHistory kHistories[] = {GdnPrefillHistory::kFinal,
                                          GdnPrefillHistory::kPerToken};
constexpr const char* kModeNames[] = {"two-pass", "projected", "lazy-decay"};

void check(cudaError_t status, const char* call) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
  }
}
#define CUDA(call) check((call), #call)

template <typename T>
struct Device {
  explicit Device(std::size_t size) { CUDA(cudaMalloc(&ptr, size * sizeof(T))); }
  ~Device() { cudaFree(ptr); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void load(const std::vector<T>& src, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(ptr, src.data(), src.size() * sizeof(T), cudaMemcpyHostToDevice,
                         stream));
  }
  void read(std::vector<T>& dst, cudaStream_t stream) {
    CUDA(cudaMemcpyAsync(dst.data(), ptr, dst.size() * sizeof(T), cudaMemcpyDeviceToHost,
                         stream));
  }
  T* ptr = nullptr;
};

struct Stream {
  Stream() { CUDA(cudaStreamCreateWithFlags(&ptr, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(ptr); }
  cudaStream_t ptr = nullptr;
};

struct Event {
  Event() { CUDA(cudaEventCreate(&ptr)); }
  ~Event() { cudaEventDestroy(ptr); }
  cudaEvent_t ptr = nullptr;
};

struct Fixture {
  Fixture(int b, int t, int h, bool stress = true)
      : batch(b), tokens(t), history(h), slots(b + 1), q(b * t * kKH * kD), k(q.size()),
        v(b * t * kVH * kD), gate(b * t * kVH), beta(gate.size()), storage(slots * h * kState),
        seq_slot(b), hist_slot(b) {
    // Reverse batch-to-sequence mapping, and leave sequence slot zero untouched.
    for (int i = 0; i < b; ++i) {
      seq_slot[i] = b - i;
      hist_slot[i] = (h - 1 - i % h);
    }
    std::mt19937 rng(90713);
    std::uniform_real_distribution<float> signed_unit(-1.f, 1.f);
    const auto normalized = [&](std::vector<__half>* dst) {
      for (std::size_t o = 0; o < dst->size(); o += kD) {
        float row[kD], norm = 0.f;
        for (float& x : row) {
          x = signed_unit(rng);
          norm += x * x;
        }
        norm = std::sqrt(norm);
        for (int r = 0; r < kD; ++r) (*dst)[o + r] = __float2half_rn(row[r] / norm);
      }
    };
    normalized(&q);
    normalized(&k);
    for (__half& x : v) x = __float2half_rn(signed_unit(rng));
    for (float& x : storage) x = 0.125f * signed_unit(rng);
    for (int i = 0; i < b * t * kVH; ++i) {
      const int head = i % kVH, token = (i / kVH) % t;
      gate[i] = 0.999f - 0.002f * (head % 4);
      beta[i] = 0.5f + 0.499f * signed_unit(rng);
      if (stress) {
        // Force no decay, a reset, the renormalization boundary, and beta=0.
        if (head == 0) gate[i] = 1.f;
        if (head == 1 && token % 5 == 0) gate[i] = 0.f;
        if (head == 2) gate[i] = 0.125f;
        if (head == 3) beta[i] = 0.f;
      }
    }
  }

  int batch, tokens, history, slots;
  std::vector<__half> q, k, v;
  std::vector<float> gate, beta, storage;
  std::vector<int32_t> seq_slot, hist_slot;
};

struct Result {
  explicit Result(const Fixture& f) : output(f.v.size()), storage(f.storage) {}
  std::vector<float> output, storage;
};

// The FP64 reference directly decays S, takes its dot with K, applies the
// update, and only then projects onto Q. It scatters *all* post-token states
// sequentially so its ring check does not depend on the kernel's skip guard.
// Float instantiations also exercise scalar versions of the projected modes
// to check the algebra on a CUDA-free host; they do not emulate warp rounding.
template <typename Real, GdnPrefillMath Math>
Result scalar(const Fixture& f, GdnPrefillHistory history) {
  Result result(f);
  std::vector<Real> state(kState / kVH);
  for (int b = 0; b < f.batch; ++b) {
    for (int head = 0; head < kVH; ++head) {
      const auto slot_base = [&](int h) {
        return ((f.seq_slot[b] * f.history + h) * kVH + head) * kD * kD;
      };
      const int initial = slot_base(f.hist_slot[b]);
      std::copy_n(f.storage.data() + initial, state.size(), state.data());
      Real scale = 1;
      for (int t = 0; t < f.tokens; ++t) {
        const int token = b * f.tokens + t;
        const int vh = token * kVH + head, kh = (token * kKH + head / 2) * kD;
        const Real s = scale * f.gate[vh];
        Real q[kD], k[kD], qk = 0;
        for (int r = 0; r < kD; ++r) {
          q[r] = __half2float(f.q[kh + r]);
          k[r] = __half2float(f.k[kh + r]);
          qk += q[r] * k[r];
        }
        const bool lazy = Math == GdnPrefillMath::kLazyDecay && s >= Real(0.125);
        for (int c = 0; c < kD; ++c) {
          Real sk = 0, sq = 0;
          for (int r = 0; r < kD; ++r) {
            Real& x = state[r * kD + c];
            if constexpr (Math == GdnPrefillMath::kTwoPass) {
              x *= s;
            } else {
              sq += q[r] * x;
            }
            sk += k[r] * x;
          }
          if constexpr (Math != GdnPrefillMath::kTwoPass) sk *= s;
          const Real delta = f.beta[vh] * (__half2float(f.v[vh * kD + c]) - sk);
          const Real update = lazy ? delta / s : delta;
          for (int r = 0; r < kD; ++r) {
            Real& x = state[r * kD + c];
            if constexpr (Math == GdnPrefillMath::kTwoPass) {
              x += k[r] * update;
              sq += q[r] * x;
            } else {
              x = (lazy ? x : s * x) + k[r] * update;
            }
          }
          if constexpr (Math != GdnPrefillMath::kTwoPass) sq = s * sq + qk * delta;
          result.output[vh * kD + c] = static_cast<float>(sq / std::sqrt(Real(kD)));
        }
        scale = lazy ? s : Real(1);
        if (history == GdnPrefillHistory::kPerToken || t == f.tokens - 1) {
          const int shift = history == GdnPrefillHistory::kPerToken ? t + 1 : 1;
          const int base = slot_base((f.hist_slot[b] + shift) % f.history);
          for (std::size_t i = 0; i < state.size(); ++i) {
            result.storage[base + i] = static_cast<float>(state[i] * scale);
          }
        }
      }
    }
  }
  return result;
}

void compare(const Fixture& f, GdnPrefillHistory history, const Result& got, const Result& want,
             const char* label) {
  const auto near = [&](const float* a, const float* b, std::size_t n, const char* kind) {
    for (std::size_t i = 0; i < n; ++i) {
      if (!(std::abs(a[i] - b[i]) <= 1.5e-5f + std::abs(b[i]) * 2e-5f)) {
        throw std::runtime_error(std::string(label) + " " + kind + " index " +
                                 std::to_string(i) + ": got " + std::to_string(a[i]) +
                                 ", expected " + std::to_string(b[i]));
      }
    }
  };
  near(got.output.data(), want.output.data(), got.output.size(), "output");
  std::vector<bool> touched(f.slots * f.history, false);
  for (int b = 0; b < f.batch; ++b) {
    const int count = history == GdnPrefillHistory::kPerToken ? f.tokens : 1;
    for (int d = 1; d <= count; ++d) {
      touched[f.seq_slot[b] * f.history + (f.hist_slot[b] + d) % f.history] = true;
    }
  }
  for (std::size_t s = 0; s < touched.size(); ++s) {
    const std::size_t base = s * kState;
    if (touched[s]) {
      near(got.storage.data() + base, want.storage.data() + base, kState, "state");
    } else if (std::memcmp(got.storage.data() + base, f.storage.data() + base,
                           kState * sizeof(float)) != 0) {
      throw std::runtime_error(std::string(label) + " modified untouched ring slot " +
                               std::to_string(s));
    }
  }
}

struct CudaFixture {
  explicit CudaFixture(const Fixture& f)
      : q(f.q.size()), k(f.k.size()), v(f.v.size()), gate(f.gate.size()), beta(f.beta.size()),
        storage(f.storage.size()), scratch(f.batch * f.tokens * kKH), out(f.v.size()),
        seq_slot(f.batch), hist_slot(f.batch) {
    q.load(f.q, stream.ptr);
    k.load(f.k, stream.ptr);
    v.load(f.v, stream.ptr);
    gate.load(f.gate, stream.ptr);
    beta.load(f.beta, stream.ptr);
    seq_slot.load(f.seq_slot, stream.ptr);
    hist_slot.load(f.hist_slot, stream.ptr);
  }
  void launch(const Fixture& f, GdnPrefillHistory history, GdnPrefillMath math) {
    CUDA(gdn_prefill(q.ptr, k.ptr, v.ptr, gate.ptr, beta.ptr, storage.ptr, seq_slot.ptr,
                     hist_slot.ptr, f.batch, f.tokens, f.history, history, math,
                     math == GdnPrefillMath::kTwoPass ? nullptr : scratch.ptr, out.ptr,
                     stream.ptr));
  }
  Stream stream;
  Device<__half> q, k, v;
  Device<float> gate, beta, storage, scratch, out;
  Device<int32_t> seq_slot, hist_slot;
};

void numerical(bool cpu_only, int b, int t, int h) {
  const Fixture f(b, t, h);
  for (GdnPrefillHistory history : kHistories) {
    const Result ref = scalar<double, GdnPrefillMath::kTwoPass>(f, history);
    if (cpu_only) {
      compare(f, history, scalar<float, GdnPrefillMath::kTwoPass>(f, history), ref, "two-pass");
      compare(f, history, scalar<float, GdnPrefillMath::kProjected>(f, history), ref, "projected");
      compare(f, history, scalar<float, GdnPrefillMath::kLazyDecay>(f, history), ref, "lazy-decay");
    } else {
      CudaFixture gpu(f);
      for (GdnPrefillMath math : kModes) {
        gpu.storage.load(f.storage, gpu.stream.ptr);
        gpu.launch(f, history, math);
        Result got(f);
        gpu.out.read(got.output, gpu.stream.ptr);
        gpu.storage.read(got.storage, gpu.stream.ptr);
        CUDA(cudaStreamSynchronize(gpu.stream.ptr));
        compare(f, history, got, ref, kModeNames[static_cast<int>(math)]);
      }
    }
  }
  std::printf("PASS %s B=%d T=%d H=%d, both history modes\n", cpu_only ? "scalar" : "CUDA", b, t, h);
}

void bench(int t, int h, GdnPrefillHistory history) {
  const Fixture f(1, t, h, false);
  CudaFixture gpu(f);
  Event start, end;
  constexpr int repeats = 12;
  for (GdnPrefillMath math : kModes) {
    gpu.storage.load(f.storage, gpu.stream.ptr);
    for (int i = 0; i < 3; ++i) gpu.launch(f, history, math);
    CUDA(cudaEventRecord(start.ptr, gpu.stream.ptr));
    for (int i = 0; i < repeats; ++i) gpu.launch(f, history, math);
    CUDA(cudaEventRecord(end.ptr, gpu.stream.ptr));
    CUDA(cudaEventSynchronize(end.ptr));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, start.ptr, end.ptr));
    ms /= repeats;
    std::printf("T=%4d H=%2d %-9s %-10s %8.3f ms/layer, %8.2f us/token extrapolated to 30 layers\n",
                t, h, history == GdnPrefillHistory::kFinal ? "final" : "per-token",
                kModeNames[static_cast<int>(math)], ms, 30000.f * ms / t);
  }
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
      for (int t : {128, 512, 2048}) bench(t, 1, GdnPrefillHistory::kFinal);
      bench(2048, 64, GdnPrefillHistory::kPerToken);
      return 0;
    }
    const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu") == 0;
    if (argc != 1 && !cpu_only) throw std::runtime_error("usage: gdn_prefill_test [--cpu|--bench]");
    numerical(cpu_only, 1, 1, 1);
    numerical(cpu_only, 2, 2, 5);    // Nonempty input, untouched history and sequence slots.
    numerical(cpu_only, 2, 7, 3);    // Non-power-of-two, multiple wraps, permuted sequence IDs.
    numerical(cpu_only, 2, 7, 7);    // Exact wrap, overwrite the input state only after preload.
    numerical(cpu_only, 1, 257, 1);  // Aliased final flush, persistent updates/renormalizations.
    if (!cpu_only) numerical(false, 1, 2048, 64);  // Production chunk/ring dimensions.
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
  }
  return 0;
}
