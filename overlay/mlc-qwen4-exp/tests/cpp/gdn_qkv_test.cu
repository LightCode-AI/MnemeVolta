// SPDX-License-Identifier: Apache-2.0
// Compare the fused path to nine kernels extracted from the 8K SM70 baseline.
// Build with nvcc -O3 -arch=sm_70 -std=c++17 -lcuda and gdn_qkv.cu.
#include "gdn_qkv.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(CUresult code) {
  if (code == CUDA_SUCCESS) return;
  const char* msg = nullptr;
  cuGetErrorString(code, &msg);
  std::fprintf(stderr, "driver: %s\n", msg ? msg : "unknown");
  std::exit(1);
}
void check(cudaError_t code) {
  if (code == cudaSuccess) return;
  std::fprintf(stderr, "runtime: %s\n", cudaGetErrorString(code));
  std::exit(1);
}
template <typename... Args>
void run(CUfunction f, int grid, int threads, cudaStream_t s, Args... args) {
  void* argv[] = {static_cast<void*>(&args)...};
  check(cuLaunchKernel(f, grid, 1, 1, threads, 1, 1, 0, s, argv, nullptr));
}
template <class F> float us(cudaStream_t s, F fn) {
  cudaGraph_t graph;
  cudaGraphExec_t exec;
  cudaEvent_t a, b;
  check(cudaEventCreate(&a)); check(cudaEventCreate(&b));
  check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  for (int i=0; i<32; ++i) fn();
  check(cudaStreamEndCapture(s, &graph));
  check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
  check(cudaGraphLaunch(exec, s));
  check(cudaEventRecord(a, s));
  for (int i=0; i<32; ++i) check(cudaGraphLaunch(exec, s));
  check(cudaEventRecord(b, s)); check(cudaEventSynchronize(b));
  float ms;
  check(cudaEventElapsedTime(&ms, a, b));
  check(cudaEventDestroy(a)); check(cudaEventDestroy(b));
  check(cudaGraphExecDestroy(exec)); check(cudaGraphDestroy(graph));
  return ms * 1000 / 1024;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 2;
  check(cudaSetDevice(0));
  cudaStream_t s;
  check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  CUmodule mod;
  check(cuModuleLoad(&mod, argv[1]));
  auto get = [&](const char* name) {
    CUfunction f;
    check(cuModuleGetFunction(&f, mod, name));
    return f;
  };
  auto split_q = get("fused_silu_split1_kernel");
  auto split_k = get("fused_silu_split1_kernel_1");
  auto split_v = get("fused_silu_split1_kernel_2");
  auto cast = get("fused_reshape10_cast_kernel");
  auto sum = get("fused_multiply_sum_kernel");
  auto norm = get("fused_add_tir_sqrt_divide_cast1_kernel");
  __half *x, *y, *ref, *tmp;
  float *f32, *ssq;
  check(cudaMalloc(&x, 8192)); check(cudaMalloc(&ref, 8192));
  check(cudaMalloc(&y, 8192)); check(cudaMalloc(&tmp, 4096));
  check(cudaMalloc(&f32, 4096)); check(cudaMalloc(&ssq, 32));
  auto original = [&] {
    run(split_q, 1, 1024, s, tmp, x);
    run(split_k, 1, 1024, s, tmp + 1024, x);
    run(split_v, 2, 1024, s, ref + 2048, x);
    for (int j : {0, 1024}) {
      run(cast, 1, 1024, s, f32, tmp + j);
      run(sum, 8, 128, s, f32, ssq);
      run(norm, 1, 1024, s, f32, ref + j, ssq);
    }
  };
  auto fused = [&] { check(mlc::llm::gguf_native::gdn_qkv(x, y, y+1024, y+2048, s)); };
  std::mt19937 gen(2008);
  std::vector<unsigned short> input(4096), a(4096), b(4096);
  for (int trial=0; trial<128; ++trial) {
    for (int i=0; i<4096; ++i) {
      if (trial < 16) {
        unsigned bits = trial*4096+i;
        input[i] = (bits & 0x7c00) == 0x7c00 ? 0 : bits;
      } else {
        float value = (int(gen() % 8192)-4096) / 512.f;
        input[i] = __half_as_ushort(__float2half_rn(trial == 16 ? 0.f : value));
      }
    }
    check(cudaMemcpyAsync(x, input.data(), 8192, cudaMemcpyHostToDevice, s));
    check(cudaMemsetAsync(ref, 0x55, 8192, s)); check(cudaMemsetAsync(y, 0xaa, 8192, s));
    original(); fused();
    check(cudaMemcpyAsync(a.data(), ref, 8192, cudaMemcpyDeviceToHost, s));
    check(cudaMemcpyAsync(b.data(), y, 8192, cudaMemcpyDeviceToHost, s));
    check(cudaStreamSynchronize(s));
    if (a != b) {
      auto at = std::mismatch(a.begin(), a.end(), b.begin()).first - a.begin();
      std::fprintf(stderr, "trial=%d index=%td input=%04x old=%04x new=%04x\n", trial, at,
                   input[at], a[at], b[at]);
      return 3;
    }
  }
  std::puts("PASS: 128 x 4096 half outputs bit-identical to the original SM70 cubin");
  for (int i=0; i<3; ++i) {
    const float base = us(s, original), candidate = us(s, fused);
    std::printf("trial=%d nine_kernels=%.3f us fused=%.3f us\n", i+1, base, candidate);
  }
  check(cuModuleUnload(mod)); check(cudaStreamDestroy(s));
  check(cudaFree(x)); check(cudaFree(ref)); check(cudaFree(tmp)); check(cudaFree(y));
  check(cudaFree(f32)); check(cudaFree(ssq));
}
