// SPDX-License-Identifier: Apache-2.0
// nvcc -std=c++17 -O3 -arch=sm_70 -Icpp/sealkv tests/cpp/attention_bulk_fast_test.cu -o /tmp/bulk
// One translation unit: compare against the original internal kernels even
// when the public entry point has been switched to the new implementation.
#include "volta_attention.cu"
namespace mlc::llm::volta_kv {
namespace {
#include "attention_bulk_fast.cuh"
}  // namespace
}  // namespace mlc::llm::volta_kv

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using namespace mlc::llm::volta_kv;
namespace {
void check(cudaError_t rc, const char* op, int line) {
  if (rc == cudaSuccess) return;
  std::fprintf(stderr, "line %d: %s: %s\n", line, op, cudaGetErrorString(rc));
  std::exit(1);
}
#define CUDA_CHECK(op) check((op), #op, __LINE__)

template <typename T>
struct Buffer {
  const size_t size;
  T* ptr;
  explicit Buffer(size_t n) : size(n) { CUDA_CHECK(cudaMalloc(&ptr, size * sizeof(T))); }
  ~Buffer() { cudaFree(ptr); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  void write(const std::vector<T>& data) {
    CUDA_CHECK(cudaMemcpy(ptr, data.data(), size * sizeof(T), cudaMemcpyHostToDevice));
  }
  std::vector<unsigned char> bytes() const {
    std::vector<unsigned char> out(size * sizeof(T));
    CUDA_CHECK(cudaMemcpy(out.data(), ptr, out.size(), cudaMemcpyDeviceToHost));
    return out;
  }
};

void compare(const char* name, const char* part, int start, int rows, int stride,
             const std::vector<unsigned char>& ref, const std::vector<unsigned char>& got) {
  const auto wrong = std::mismatch(ref.begin(), ref.end(), got.begin());
  if (wrong.first == ref.end()) return;
  std::fprintf(stderr, "%s %s mismatch start=%d rows=%d stride=%d byte=%zu expected=%02x got=%02x\n",
               name, part, start, rows, stride, size_t(wrong.first - ref.begin()),
               unsigned(*wrong.first), unsigned(*wrong.second));
  std::exit(2);
}

template <typename Run>
float time_us(Run run, cudaStream_t stream) {
  cudaEvent_t a, b;
  CUDA_CHECK(cudaEventCreate(&a));
  CUDA_CHECK(cudaEventCreate(&b));
  run();
  constexpr int reps = 8;
  float samples[5];
  for (float& us : samples) {
    CUDA_CHECK(cudaEventRecord(a, stream));
    for (int i = 0; i < reps; ++i) run();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(b, stream));
    CUDA_CHECK(cudaEventSynchronize(b));
    CUDA_CHECK(cudaEventElapsedTime(&us, a, b));
    us *= 1000.f / reps;
  }
  CUDA_CHECK(cudaEventDestroy(a));
  CUDA_CHECK(cudaEventDestroy(b));
  std::sort(samples, samples + 5);
  return samples[2];
}
}  // namespace

int main() {
  constexpr int tail = 496, hidden = kQueryHeads * kHeadDim, budget = 512;
  constexpr int max_rows = 224, max_pos = 32768;
  cudaStream_t stream;
  CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
  std::mt19937 rng(72519);
  Buffer<__half> q(max_rows * hidden), ks(kSink * kHeadDim), vs(ks.size), kt(tail * kHeadDim),
      vt(kt.size), km((max_pos - kSink) * kHeadDim), vm(km.size);
  // Nonaliasing buffers with different data: choosing the wrong visibility
  // boundary or mistaking the unpacked prefix for a gathered row must fail.
  for (auto* buf : {&q, &ks, &vs, &kt, &vt, &km, &vm}) {
    std::vector<__half> data(buf->size);
    for (auto& x : data) x = __float2half_rn((int(rng() % 4096) - 2048) / 1024.f);
    buf->write(data);
  }
  auto run_case = [&](int start, int rows, bool holes, bool bench) {
    const int stride = std::min(start + rows, budget * kIndexGroup + kIndexGroup - 1);
    const int splits = (stride + kTokensPerSplit - 1) / kTokensPerSplit;
    Buffer<int32_t> ids(rows * stride), groups(rows * budget);
    Buffer<float> work(attention_workspace(rows, stride));
    Buffer<__half> out(rows * hidden);
    std::vector<int32_t> selected(rows * budget, -1);
    for (int row = 0; row < rows; ++row) {
      const int visible = (start + row + 1) / kIndexGroup;
      if (visible <= budget) continue;
      std::vector<int32_t> order(visible);
      std::iota(order.begin(), order.end(), 0);
      std::shuffle(order.begin(), order.end(), rng);
      std::copy_n(order.begin(), budget, selected.begin() + row * budget);
    }
    groups.write(selected);
    make_positions(ids.ptr, groups.ptr, start, rows, budget, stride, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (holes) {
      std::vector<int32_t> pos(ids.size);
      CUDA_CHECK(cudaMemcpy(pos.data(), ids.ptr, ids.size * sizeof(int32_t), cudaMemcpyDeviceToHost));
      for (int i = 0; i < rows * stride; ++i) {
        if (i < stride || i % stride / 128 == 2 || rng() % 5 == 0) pos[i] = -1;
      }
      ids.write(pos);
    }
    auto reference = [&] {
      partial_attention<true><<<dim3(rows, splits), kWarp * kWarps, 0, stream>>>(
          q.ptr, ids.ptr, km.ptr, vm.ptr, stride, splits, work.ptr, start,
          ks.ptr, vs.ptr, kt.ptr, vt.ptr, tail);
      merge_attention<<<rows * kQueryHeads, kHeadDim, 0, stream>>>(work.ptr, splits, out.ptr);
    };
    reference();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaStreamSynchronize(stream));
    const auto ref_fp32 = work.bytes(), ref_fp16 = out.bytes();
    const float baseline = bench ? time_us(reference, stream) : 0.f;
    auto candidate = [&](const char* name, auto launch) {
      auto run = [&] {
        launch(q.ptr, ids.ptr, start, ks.ptr, vs.ptr, kt.ptr, vt.ptr, tail, km.ptr, vm.ptr,
               rows, stride, work.ptr, out.ptr, stream);
      };
      CUDA_CHECK(cudaMemsetAsync(work.ptr, 0xa5, work.size * sizeof(float), stream));
      CUDA_CHECK(cudaMemsetAsync(out.ptr, 0x5a, out.size * sizeof(__half), stream));
      run();
      CUDA_CHECK(cudaGetLastError());
      CUDA_CHECK(cudaStreamSynchronize(stream));
      compare(name, "split FP32", start, rows, stride, ref_fp32, work.bytes());
      compare(name, "merged FP16", start, rows, stride, ref_fp16, out.bytes());
      if (bench) {
        const float us = time_us(run, stream);
        std::printf("GQA %s start=%d rows=%d stride=%d ref_us=%.3f us=%.3f speedup=%.3fx\n",
                    name, start, rows, stride, baseline, us, baseline / us);
      }
    };
    candidate("default", launch_attention_bulk_fast<>);
    candidate("h8w4u4", launch_attention_bulk_fast<8, 4, 4>);
    candidate("h4w4u4", launch_attention_bulk_fast<4, 4, 4>);
    candidate("h4w8u4", launch_attention_bulk_fast<4, 8, 4>);
    std::printf("PASS start=%d rows=%d stride=%d holes=%d: split FP32 + merged FP16 bitwise\n",
                start, rows, stride, int(holes));
  };
  run_case(0, 1, false, false);
  run_case(0, 224, false, false);
  run_case(255, 129, false, false);
  run_case(384, 64, false, false);
  run_case(1952, 224, false, false);
  run_case(4093, 19, true, false);
  for (int end : {8192, 32768}) {
    for (int rows : {64, 224}) run_case(end - rows, rows, false, true);
  }
  CUDA_CHECK(cudaStreamDestroy(stream));
}
