// SPDX-License-Identifier: Apache-2.0
// From the MLC root (route_pair.cu is already included by the old test):
//   nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/gguf_native tests/cpp/route_pair_v3_test.cu \
//     cpp/gguf_native/gguf_routed_decode.cu -o route_pair_v3_test
//   ./route_pair_v3_test --bench --sweep
// Reuse the original full-size GGUF fixtures, device buffers, and graph timer.
// Pin the old schedule explicitly even when route_pair() itself switches to v3.
#include <cuda_fp16.h>
// The old fixture calls a device-only intrinsic on CUDA 12.1 hosts. Use its
// host-safe bit cast locally, after (and not inside) the CUDA header.
#define __half_as_ushort(v) static_cast<__half_raw>(v).x
#define main route_pair_v1_test_main
#include "route_pair_test.cu"
#undef main
#undef __half_as_ushort

namespace mlc::llm::gguf_native {
#include "route_pair_v3.cuh"
}  // namespace mlc::llm::gguf_native

namespace {
using Project = decltype(&moe_gate_up_swiglu);

cudaError_t baseline(const __half* x, const int32_t* ids, const uint8_t* packed,
                     const int32_t* rows, const int32_t* columns, __half* out, cudaStream_t s) {
  return launch_pair<8, 2>(x, ids, packed, rows, columns, out, s, 128);
}

struct Candidate {
  const char* name;
  Project project;
  double weighted_us = 0;
};

// Keep the original shuffled 256 unique ids, activation vectors and gate slab.
// Give every expert a separate second slab of the requested type, optionally
// varying the choice by expert to force multiple formats in the same grid.
void mixed_slabs(Fixture& f, bool rotate) {
  std::mt19937 rng(7281);
  f.packed.resize(kExperts * kFeatures * row_size(kQ4_K));
  f.packed.reserve(f.packed.size() + kExperts * kFeatures * row_size(kQ5_K));
  for (int e = 0; e < kExperts; ++e) {
    const int type = !rotate || e % 3 == 0 ? kIQ4_XS : e % 3 == 1 ? kQ5_K : kQ4_K;
    for (int i = 0; i < kFeatures; ++i) {
      const int index = 2 * (e * kRows + kFeatures + i);
      const size_t base = f.packed.size();
      f.desc[index] = static_cast<int32_t>(base);
      f.desc[index + 1] = type;
      f.packed.resize(base + row_size(type));
      fill(f.packed.data() + base, type, rng);
    }
  }
}

void run_case(cudaStream_t s, const char* name, int format, int layers, bool bench,
              std::vector<Candidate>& candidates) {
  const bool irregular = format == -1;
  Fixture f(format < -1 ? static_cast<int>(kQ4_K) : format);
  if (format < -1) mixed_slabs(f, format == -3);
  const int steps = irregular ? 1 : kSteps;
  constexpr int guard = 19;
  const int count = steps * kRoutes * kFeatures, size = count + 2 * guard;
  Device<uint8_t> packed(f.packed, s);
  Device<int32_t> rows(f.desc, s), ids(f.ids, s), cols(f.columns, s);
  Device<__half> x(f.x, s), out(size);
  std::vector<uint16_t> want(size), got(size);
  const auto check_view = [&](const char* view, const int32_t* columns, int xo, int ro) {
    const auto run = [&](Project project) {
      for (int step = 0; step < steps; ++step) {
        CUDA(project(x.ptr + step * kHidden + xo, ids.ptr + step * kRoutes, packed.ptr,
                     rows.ptr + ro, columns, out.ptr + guard + step * kRoutes * kFeatures, s));
      }
    };
    const auto download = [&](Project project, std::vector<uint16_t>& values) {
      CUDA(cudaMemsetAsync(out.ptr, 0x56, size * sizeof(__half), s));
      if (project != moe_gate_up_swiglu) {
        CUDA(cudaMemsetAsync(out.ptr + guard, 0xa3, count * sizeof(__half), s));
      }
      run(project);
      CUDA(cudaMemcpyAsync(values.data(), out.ptr, size * sizeof(__half), cudaMemcpyDeviceToHost, s));
      CUDA(cudaStreamSynchronize(s));
      for (int i = 0; i < guard; ++i) {
        require(values[i] == 0x5656 && values[guard + count + i] == 0x5656, "overwrote guard");
      }
    };
    // The oracle uses a full warp per row, not either paired implementation.
    download(moe_gate_up_swiglu, want);
    for (int i = 0; i < count; ++i) {
      const int id = f.ids[i / kFeatures], feature = i % kFeatures;
      const bool invalid = id < 0 || id >= kExperts || (irregular && (feature == 10 || feature == 20));
      require(((want[guard + i] & 0x7fff) > 0x7c00) == invalid, "unexpected reference NaN mask");
    }
    for (const auto& c : candidates) {
      download(c.project, got);
      const auto mismatch = std::mismatch(want.begin(), want.end(), got.begin());
      if (mismatch.first != want.end()) {
        const int i = static_cast<int>(mismatch.first - want.begin()) - guard;
        std::fprintf(stderr, "%s/%s %s step=%d slot=%d feature=%d want=%04x got=%04x\n",
                     name, view, c.name, i / (kRoutes * kFeatures), i / kFeatures % kRoutes,
                     i % kFeatures, *mismatch.first, *mismatch.second);
        throw std::runtime_error("FP16 bits differ");
      }
    }
    std::printf("%s/%s steps=%d weights=%.2fMiB schedules=%zu bits=equal\n", name, view,
                steps, f.packed.size() / 1048576., candidates.size());
    if (bench && !irregular) {
      // Warm up and time only the 32-step, 256-expert graph, not the copies,
      // memset, comparisons, fixture construction, or the independent oracle.
      float base = 0;
      for (auto& c : candidates) {
        const float us = time_us(s, [&] { run(c.project); });
        if (c.project == baseline) base = us;
        c.weighted_us += layers * us;
        std::printf("%s %s old=%.3fus new=%.3fus speedup=%.3fx\n", name, c.name, base, us, base / us);
      }
    }
    std::fflush(stdout);
  };
  check_view("native", nullptr, 0, 0);
  if (irregular) {
    check_view("permuted", cols.ptr, 0, 0);
    check_view("offset-x", nullptr, 1, 0);
    CUDA(cudaMemcpyAsync(rows.ptr + 1, f.desc.data(), (f.desc.size() - 1) * sizeof(int32_t),
                         cudaMemcpyHostToDevice, s));
    check_view("offset-rows", nullptr, 0, 1);
  }
}
}  // namespace

int main(int argc, char** argv) {
  try {
    bool bench = false, sweep = false;
    for (int i = 1; i < argc; ++i) {
      const std::string opt = argv[i];
      if (opt == "--bench") bench = true;
      else if (opt == "--sweep") sweep = true;
      else throw std::runtime_error("usage: route_pair_v3_test [--bench] [--sweep]");
    }
    std::vector<Candidate> modes{{"v1:8,2,128", baseline}, {"v3:128,2,1,0,0", launch_pair_v3<>}};
    // Names encode <Threads, Unroll, StageX, Split, ByteFloat> in call order.
    if (sweep) {
      modes.push_back({"v3:128,2,0,0,0", launch_pair_v3<128, 2, false>});
      modes.push_back({"v3:128,2,0,0,1", launch_pair_v3<128, 2, false, false, true>});
      modes.push_back({"v3:128,2,1,0,1", launch_pair_v3<128, 2, true, false, true>});
      modes.push_back({"v3:128,2,1,1,0", launch_pair_v3<128, 2, true, true>});
      modes.push_back({"v3:128,2,1,1,1", launch_pair_v3<128, 2, true, true, true>});
      modes.push_back({"v3:128,1,1,0,0", launch_pair_v3<128, 1>});
      modes.push_back({"v3:128,4,1,0,0", launch_pair_v3<128, 4>});
      modes.push_back({"v3:64,2,1,0,0", launch_pair_v3<64>});
      modes.push_back({"v3:256,2,1,0,0", launch_pair_v3<256>});
    }
    for (const auto& c : modes) {
      require(c.project(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr) ==
                  cudaErrorInvalidValue, "null inputs must fail before launch");
    }
    cudaStream_t s;
    CUDA(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    run_case(s, "irregular", -1, 0, false, modes);
    run_case(s, "Q4_K", kQ4_K, 24, bench, modes);
    run_case(s, "Q5_K", kQ5_K, 8, bench, modes);
    run_case(s, "IQ4_XS", kIQ4_XS, 8, bench, modes);
    run_case(s, "Q4_K+IQ4_XS", -2, 0, bench, modes);
    run_case(s, "mixed-routes", -3, 0, bench, modes);
    CUDA(cudaStreamDestroy(s));
    // Synthetic mix inferred from 144/176/136 MiB gate-up tensor counts in
    // mlc-native-q4km-layout.json; not a whole-model latency measurement.
    if (bench) {
      for (const auto& c : modes) {
        std::printf("weighted(24:8:8) %s us/layer=%.3f speedup=%.3fx\n", c.name,
                    c.weighted_us / 40., modes.front().weighted_us / c.weighted_us);
      }
    }
    std::puts("PASS: v1 and v3 match moe_gate_up_swiglu including NaN bits and guards");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}
