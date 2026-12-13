// SPDX-License-Identifier: Apache-2.0
#ifndef MLC_LLM_GGUF_NATIVE_GDN_STEP_CUH_
#define MLC_LLM_GGUF_NATIVE_GDN_STEP_CUH_

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mlc::llm::gguf_native {
namespace gdn_step_detail {

constexpr int kD = 128, kHeads = 16, kKeyHeads = 8;
constexpr int kValues = kHeads * kD, kStateSize = kValues * kD;

struct Args {
  const __half* q;
  const __half* k;
  const __half* v;
  const float* gate;
  const float* beta;
  float* storage;
  const int32_t* seq_slot;
  const int32_t* hist_slot;
  int max_history;
  float* out;
};

// Group consecutive key rows for vectorized shared-memory reads in the two
// serial dots. Global loads/stores always span adjacent value columns.
template <int Rows>
struct alignas(sizeof(float) * Rows) Pack {
  float x[Rows];
};

template <int Columns, int Rows>
__device__ __forceinline__ float dot(const Pack<Rows> (&tile)[kD / Rows][Columns],
                                     const float (&vector)[kD], int column) {
  float sum = 0.f;
#pragma unroll
  for (int group = 0; group < kD / Rows; ++group) {
    const Pack<Rows> values = tile[group][column];
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      sum = __fmaf_rn(values.x[j], vector[group * Rows + j], sum);
    }
  }
  return sum;
}

// One CTA owns Columns full columns. Workers split the memory traffic and
// independent state updates, NOT either FP32 reduction. The first Columns
// threads each keep a single accumulator in strictly ascending row order.
template <int Columns, int Threads, int Rows>
__global__ void step(Args args) {
  constexpr int kWorkers = Threads / Columns;
  constexpr int kPacks = kD / (Rows * kWorkers);
  static_assert(kD % Columns == 0 && Threads % Columns == 0);
  static_assert(kD % (Rows * kWorkers) == 0 && Threads >= kD);
  const int tid = threadIdx.x;
  const int worker = tid / Columns, lane = tid % Columns;
  const int batch = blockIdx.y, head = blockIdx.x / (kD / Columns);
  const int column = (blockIdx.x % (kD / Columns)) * Columns + lane;
  const int kh = (batch * kKeyHeads + head / 2) * kD;
  const int vh = batch * kHeads + head;
  const int hist = args.hist_slot[batch];
  const int next = hist + 1 == args.max_history ? 0 : hist + 1;
  const std::size_t base = static_cast<std::size_t>(args.seq_slot[batch]) * args.max_history;
  float* origin = args.storage + head * kD * kD + column;
  const float* input = origin + (base + hist) * kStateSize;
  float* output = origin + (base + next) * kStateSize;
  const float gate = args.gate[vh];

  __shared__ Pack<Rows> tile[kD / Rows][Columns];
  __shared__ __align__(16) float keys[kD], queries[kD];
  __shared__ float coefficient[Columns];
  if (tid < kD) {
    keys[tid] = __half2float(args.k[kh + tid]);
    queries[tid] = __half2float(args.q[kh + tid]);
  }

  // Keep raw state private for the second pass. Only the K projection
  // consumes the separately rounded decay product.
  Pack<Rows> raw[kPacks];
#pragma unroll
  for (int i = 0; i < kPacks; ++i) {
    const int group = i * kWorkers + worker;
    Pack<Rows> decayed;
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      raw[i].x[j] = input[(group * Rows + j) * kD];
      decayed.x[j] = __fmul_rn(raw[i].x[j], gate);
    }
    tile[group][lane] = decayed;
  }
  __syncthreads();
  if (worker == 0) {
    const float value = __half2float(args.v[vh * kD + column]);
    const float beta = args.beta[vh];
    const float sk = dot(tile, keys, lane);
    coefficient[lane] = __fmul_rn(beta, __fsub_rn(value, sk));
  }
  __syncthreads();  // Publish coefficients; all reads of the old tile are done.
  const float coef = coefficient[lane];
#pragma unroll
  for (int i = 0; i < kPacks; ++i) {
    const int group = i * kWorkers + worker;
    Pack<Rows> updated;
#pragma unroll
    for (int j = 0; j < Rows; ++j) {
      const int row = group * Rows + j;
      const float delta = __fmul_rn(keys[row], coef);
      updated.x[j] = __fmaf_rn(raw[i].x[j], gate, delta);
      output[row * kD] = updated.x[j];
    }
    tile[group][lane] = updated;
  }
  __syncthreads();
  if (worker == 0) {
    const float sq = dot(tile, queries, lane);
    args.out[vh * kD + column] = __fmul_rn(sq, 0x1.6a09e6p-4f);  // 1/sqrt(128)
  }
}

template <int Columns, int Threads, int Rows>
inline cudaError_t launch(Args args, int batch, cudaStream_t stream) {
  step<Columns, Threads, Rows><<<dim3(kValues / Columns, batch), Threads, 0, stream>>>(args);
  return cudaGetLastError();
}

}  // namespace gdn_step_detail

// Same layouts and slot contract as gdn_serial_pipe, for exactly one token.
// Unique sequence slots per batch, caller-owned indices. max_history=1 is safe:
// every input element is read before its owner overwrites it. No global scratch.
inline cudaError_t gdn_step(const __half* q, const __half* k, const __half* v, const float* gate,
                            const float* beta, float* storage, const int32_t* seq_slot,
                            const int32_t* hist_slot, int batch, int max_history, float* out,
                            cudaStream_t stream, int mode = 1) {
  if (!q || !k || !v || !gate || !beta || !storage || !seq_slot || !hist_slot || !out ||
      batch <= 0 || batch > 65535 || max_history <= 0) {
    return cudaErrorInvalidValue;
  }
  const gdn_step_detail::Args args{q, k, v, gate, beta, storage, seq_slot, hist_slot, max_history,
                                    out};
  using gdn_step_detail::launch;
  switch (mode) {
    case 1: return launch<32, 128, 4>(args, batch, stream);
    case 2: return launch<16, 128, 4>(args, batch, stream);
    case 3: return launch<32, 256, 4>(args, batch, stream);
    case 4: return launch<16, 256, 4>(args, batch, stream);
    case 5: return launch<32, 128, 1>(args, batch, stream);
    case 6: return launch<16, 128, 1>(args, batch, stream);
    default: return cudaErrorInvalidValue;
  }
}

}  // namespace mlc::llm::gguf_native
#endif  // MLC_LLM_GGUF_NATIVE_GDN_STEP_CUH_
