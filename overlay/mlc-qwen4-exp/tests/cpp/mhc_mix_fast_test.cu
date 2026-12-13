// SPDX-License-Identifier: Apache-2.0
// nvcc -O3 -std=c++17 -arch=sm_70 -Icpp/gguf_native tests/cpp/mhc_mix_fast_test.cu \
//      cpp/gguf_native/gguf_kernels.cu -o mhc_mix_fast_test
// Include implementation for test-only instantiations; do not link mhc_mix_fast.cu twice.
#include "mhc_mix_fast.cu"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace mlc::llm::gguf_native;

#define CHECK_CUDA(op)                                                                    \
  do {                                                                                    \
    const cudaError_t rc = (op);                                                          \
    if (rc != cudaSuccess) {                                                              \
      std::fprintf(stderr, "line %d %s: %s\n", __LINE__, #op, cudaGetErrorString(rc));     \
      std::exit(1);                                                                       \
    }                                                                                     \
  } while (0)

constexpr int kCopies = 12, kRows = 8192, kK = 256, kOut = 2048, kBytes = 8 * 34;

// Every copy has independent original blocks, activations, norms, and descriptors.
// Mixed test rows use padded slots to include valid misaligned offsets. The timed
// case is dense (exactly 272 bytes per row), not a padded benchmark.
struct Data {
  const int copies, slot;
  std::vector<uint8_t> packed;
  std::vector<__half> x, norm;
  std::vector<int32_t> rows, columns;

  explicit Data(bool mixed)
      : copies(mixed ? 1 : kCopies), slot(mixed ? 1028 : kBytes),
        packed(copies * kRows * slot), x(copies * kK + 1), norm(copies * kRows),
        rows(copies * kRows * 2 + 1), columns(kK) {
    std::mt19937 gen(2009);
    auto rand_float = [&]() { return (int(gen() % 16384) - 8192) / 8192.f; };
    for (int i = 0; i < kK; ++i) columns[i] = (i * 29 + 87) % kK;
    for (auto& v : x) v = __float2half_rn(rand_float() * 2.f);
    for (auto& v : norm) v = __float2half_rn(rand_float() * 3.f);
    for (auto& v : packed) v = uint8_t(gen());
    constexpr int types[] = {kQ8_0, kQ4_K, kQ5_K, kQ6_K, kIQ4_XS, kF16, kBF16, kF32};
    for (int t = 0; t < copies; ++t) {
      for (int r = 0; r < kRows; ++r) {
        const int i = t * kRows + r;
        const int type = mixed ? types[(r + r / kOut + r / 64) % 8] : kQ8_0;
        const int storage = mixed ? ((r * 137 + 81) % kRows) : (r + t * 23) % kRows;
        const int offset = storage * slot + (mixed ? (r / 8) % 4 : 0);
        rows[2 * i] = offset;
        rows[2 * i + 1] = type;
        auto* p = packed.data() + t * kRows * slot + offset;
        auto put16 = [&](int off, float v) {
          const auto bits = __half_as_ushort(__float2half_rn(v));
          std::memcpy(p + off, &bits, 2);
        };
        if (type == kQ8_0) {
          // Include small cancelling, ordinary and saturating logits.
          constexpr float scales[] = {0x1p-16f, 0x1p-10f, 0x1p-9f, 0x1p-5f};
          for (int g = 0; g < 8; ++g) put16(g * 34, rand_float() * scales[(t + r / 16) % 4]);
        } else if (type == kF16 || type == kBF16 || type == kF32) {
          for (int j = 0; j < kK; ++j) {
            const float f = rand_float() * .125f;
            if (type == kF16) put16(j * 2, f);
            if (type == kF32) std::memcpy(p + j * 4, &f, 4);
            if (type == kBF16) std::memcpy(p + j * 2, reinterpret_cast<const uint8_t*>(&f) + 2, 2);
          }
        } else {
          put16(type == kQ6_K ? 208 : 0, rand_float() * 0x1p-13f);
          if (type == kQ4_K || type == kQ5_K) put16(2, rand_float() * 0x1p-10f);
        }
      }
    }
    if (mixed) {
      rows[2 * 39] = -1;
      rows[2 * 157 + 1] = 999;
    }
  }
};

template <typename T>
T* upload(const std::vector<T>& v, cudaStream_t stream) {
  T* d;
  CHECK_CUDA(cudaMalloc(&d, v.size() * sizeof(T)));
  CHECK_CUDA(cudaMemcpyAsync(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice, stream));
  return d;
}

struct Mode {
  const char* name;
  int threads;
  decltype(&launch<16>) fn;
};

// A timing or equality check alone cannot distinguish the intended fast path
// from an accidental fallback. Inspect every captured default dispatch.
void check_default(cudaGraph_t graph) {
  std::array<cudaGraphNode_t, kCopies> nodes;
  size_t n = 0;
  CHECK_CUDA(cudaGraphGetNodes(graph, nullptr, &n));
  if (n != nodes.size()) {
    std::fprintf(stderr, "unexpected number of default dispatches: %zu\n", n);
    std::exit(3);
  }
  CHECK_CUDA(cudaGraphGetNodes(graph, nodes.data(), &n));
  for (auto node : nodes) {
    cudaKernelNodeParams p{};
    CHECK_CUDA(cudaGraphKernelNodeGetParams(node, &p));
    if (p.func != reinterpret_cast<void*>(UpMix<8, true>) || p.blockDim.x != 128 ||
        p.gridDim.x != kOut / 4) {
      std::fprintf(stderr, "default must launch vector8 CTA=128 grid=512\n");
      std::exit(3);
    }
  }
  std::printf("default vector8 CTA=128 grid=512 verified nodes=%zu\n", n);
}

void test(bool mixed) {
  Data data(mixed);
  cudaStream_t stream;
  CHECK_CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  auto* x = upload(data.x, stream);
  auto* norm = upload(data.norm, stream);
  auto* packed = upload(data.packed, stream);
  auto* rows = upload(data.rows, stream);
  auto* columns = upload(data.columns, stream);
  // Do not race pageable H2D staging against a non-blocking stream or capture.
  CHECK_CUDA(cudaStreamSynchronize(stream));
  __half* out;
  const size_t bytes = data.copies * kOut * sizeof(__half);
  CHECK_CUDA(cudaMalloc(&out, bytes));
  std::vector<uint16_t> ref(data.copies * kOut), got(ref.size());
  cudaEvent_t begin, end;
  CHECK_CUDA(cudaEventCreate(&begin));
  CHECK_CUDA(cudaEventCreate(&end));
  auto compare = [&](const char* label, const __half* act, const int32_t* desc,
                     const int32_t* cols, bool timing) {
    const std::array<Mode, 12> modes = {{
        {"original", 128, nullptr}, {"mhc_mix_fast", 128, nullptr},
        {"pair16", 64, launch<16>}, {"pair16", 128, launch<16>}, {"pair16", 256, launch<16>},
        {"stripe8", 64, launch<8>}, {"stripe8", 128, launch<8>}, {"stripe8", 256, launch<8>},
        {"vector8", 64, launch<8, true>}, {"vector8", 128, launch<8, true>},
        {"vector8", 256, launch<8, true>}, {"vector8", 32, launch<8, true>},
    }};
    for (size_t m = 0; m < modes.size(); ++m) {
      const auto& mode = modes[m];
      auto run = [&]() {
        for (int t = 0; t < data.copies; ++t) {
          const auto* a = act + t * kK;
          const auto* n = norm + t * kRows;
          const auto* w = packed + t * kRows * data.slot;
          const auto* r = desc + 2 * t * kRows;
          auto* y = out + t * kOut;
          if (mode.fn) {
            CHECK_CUDA(mode.fn(a, n, w, r, cols, y, stream, mode.threads));
          } else {
            const auto fn = m == 0 ? mhc_up_mix : mhc_mix_fast;
            CHECK_CUDA(fn(a, n, w, r, cols, y, stream));
          }
        }
      };
      auto verify = [&]() {
        CHECK_CUDA(cudaMemcpyAsync(got.data(), out, bytes, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        if (!m) ref = got;
        for (size_t j = 0; j < ref.size(); ++j) {
          if (got[j] != ref[j] || (!mixed && (got[j] & 0x7c00) == 0x7c00)) {
            std::fprintf(stderr, "%s mode=%s CTA=%d i=%zu ref=%04x got=%04x\n", label,
                         mode.name, mode.threads, j, unsigned(ref[j]), unsigned(got[j]));
            std::exit(2);
          }
        }
      };
      CHECK_CUDA(cudaMemsetAsync(out, m ? 0x53 : 0x3a, bytes, stream));
      run();
      verify();
      if (!timing) continue;
      cudaGraph_t graph;
      cudaGraphExec_t exe;
      CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      run();
      CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
      if (m == 1) check_default(graph);
      CHECK_CUDA(cudaGraphInstantiate(&exe, graph, nullptr, nullptr, 0));
      CHECK_CUDA(cudaMemsetAsync(out, 0x37, bytes, stream));
      for (int i = 0; i < 5; ++i) CHECK_CUDA(cudaGraphLaunch(exe, stream));
      verify();
      constexpr int repeats = 32;
      std::array<float, 5> samples;
      for (float& us : samples) {
        CHECK_CUDA(cudaEventRecord(begin, stream));
        for (int i = 0; i < repeats; ++i) CHECK_CUDA(cudaGraphLaunch(exe, stream));
        CHECK_CUDA(cudaEventRecord(end, stream));
        CHECK_CUDA(cudaEventSynchronize(end));
        CHECK_CUDA(cudaEventElapsedTime(&us, begin, end));
        us *= 1000.f / (data.copies * repeats);
      }
      verify();
      std::sort(samples.begin(), samples.end());
      std::printf("%s copies=%d mode=%-12s CTA=%d bits=equal median_us=%.3f min=%.3f max=%.3f\n",
                  label, data.copies, mode.name, mode.threads, samples[2], samples[0], samples[4]);
      CHECK_CUDA(cudaGraphExecDestroy(exe));
      CHECK_CUDA(cudaGraphDestroy(graph));
    }
    if (!timing) std::printf("%s bits=equal all variants\n", label);
  };
  if (mixed) {
    compare("mixed+odd+bad", x, rows, nullptr, false);
    compare("permuted", x, rows, columns, false);
    compare("unaligned-x", x + 1, rows, nullptr, false);
    // Move the same logical descriptors to a 4-byte-aligned address.
    CHECK_CUDA(cudaMemcpyAsync(rows + 1, data.rows.data(), 2 * kRows * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    compare("unaligned-rows", x, rows + 1, nullptr, false);
  } else {
    compare("Q8_0", x, rows, nullptr, true);
  }
  CHECK_CUDA(cudaEventDestroy(begin));
  CHECK_CUDA(cudaEventDestroy(end));
  CHECK_CUDA(cudaFree(out));
  CHECK_CUDA(cudaFree(columns));
  CHECK_CUDA(cudaFree(rows));
  CHECK_CUDA(cudaFree(packed));
  CHECK_CUDA(cudaFree(norm));
  CHECK_CUDA(cudaFree(x));
  CHECK_CUDA(cudaStreamDestroy(stream));
}
}  // namespace

int main() {
  test(true);
  test(false);
  return 0;
}
