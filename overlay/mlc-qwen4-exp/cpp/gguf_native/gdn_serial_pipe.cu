#include <cstdint>
static thread_local int64_t gdn48_count = 0;
extern "C" int64_t gdn48_calls() {return gdn48_count;}
// SPDX-License-Identifier: Apache-2.0
#include "gdn_serial_pipe.h"
#include "gdn_step.cuh"

#include <cuda_runtime.h>

#include <cstdlib>
#include <cstddef>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {

constexpr int kD = 128, kHeads = 16, kKeyHeads = 8;
constexpr int kQStride = kKeyHeads * kD, kVStride = kHeads * kD;
constexpr int kStateSize = kHeads * kD * kD;
constexpr float kScale = 0.08838834764831844f;  // FP32(1/sqrt(128))

// All columns in a block use the same Q and K. Cooperatively load each row
// once, then broadcast it from shared memory, leaving registers for the state.
struct alignas(16) Row {
  float data[kD];
};

// Keep the three broadcasts together. Left ungrouped, the SM70 scheduler
// hoists nearly all 128 updates ahead of the projections and serializes the
// two dependency chains. Vectorize loads only, never the reduction itself.
struct FourRows {
  float k[4], q[4], next[4];

  __device__ __forceinline__ void load(const Row& keys, const Row& queries,
                                       const Row& next_keys, int r) {
    asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%12];\n\t"
                 "ld.volatile.shared.v4.f32 {%4,%5,%6,%7}, [%13];\n\t"
                 "ld.volatile.shared.v4.f32 {%8,%9,%10,%11}, [%14];"
                 : "=f"(k[0]), "=f"(k[1]), "=f"(k[2]), "=f"(k[3]),
                   "=f"(q[0]), "=f"(q[1]), "=f"(q[2]), "=f"(q[3]),
                   "=f"(next[0]), "=f"(next[1]), "=f"(next[2]), "=f"(next[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(keys.data + r))),
                   "r"(static_cast<unsigned>(__cvta_generic_to_shared(queries.data + r))),
                   "r"(static_cast<unsigned>(__cvta_generic_to_shared(next_keys.data + r)))
                 : "memory");
  }
};

template <int Columns>
struct Strip {
  __half data[kD / Columns];

  __device__ __forceinline__ void load(const __half* src) {
#pragma unroll
    for (int i = 0; i < kD / Columns; ++i) {
      // Order prefetches ahead of the volatile shared reads; otherwise ptxas
      // can defer them until just before publish(), exposing GMEM latency.
      unsigned short bits;
      asm volatile("ld.volatile.global.u16 %0, [%1];"
                   : "=h"(bits)
                    : "l"(src + i * Columns + threadIdx.x)
                   : "memory");
      data[i] = __ushort_as_half(bits);
    }
  }

  __device__ __forceinline__ void publish(Row& row) const {
#pragma unroll
    for (int i = 0; i < kD / Columns; ++i) {
      row.data[i * Columns + threadIdx.x] = __half2float(data[i]);
    }
  }
};

// The per-column arithmetic order is independent of `Columns`; it only sets
// how many columns (threads) share one block's broadcast rows. 16 = a half
// warp (128 blocks for one batch), 32 = a full warp (64 blocks).
template <int Columns>
__global__ void serial_pipe(const __half* __restrict__ q, const __half* __restrict__ k,
                            const __half* __restrict__ v, const float* __restrict__ gate,
                            const float* __restrict__ beta, float* __restrict__ storage,
                            const int32_t* __restrict__ seq_slot,
                            const int32_t* __restrict__ hist_slot, int seq_len, int max_history,
                            float* __restrict__ out) {
  constexpr int kColumns = Columns;
  constexpr unsigned kMask = 0xffffffffu >> (32 - Columns);
  const int head = blockIdx.x / (kD / kColumns);
  const int col = blockIdx.x % (kD / kColumns) * kColumns + threadIdx.x;
  const int hist = hist_slot[blockIdx.y];
  const int next = hist + 1 == max_history ? 0 : hist + 1;
  const std::size_t base = static_cast<std::size_t>(seq_slot[blockIdx.y]) * max_history;
  float* column = storage + head * kD * kD + col;
  const float* input = column + (base + hist) * kStateSize;
  float* output = column + (base + next) * kStateSize;
  const std::size_t token = static_cast<std::size_t>(blockIdx.y) * seq_len;
  const std::size_t kh = token * kQStride + (head / 2) * kD;
  const std::size_t vh = token * kHeads + head;
  q += kh;
  k += kh;
  v += vh * kD + col;
  out += vh * kD + col;
  gate += vh;
  beta += vh;

  // While using K[t], K[t+1] and Q[t], stage K[t+2] and Q[t+1] into disjoint
  // rows. Power-of-two rings need only one publishing barrier per iteration.
  __shared__ Row keys[4], queries[2];
  Strip<Columns> qs, ks;
  qs.load(q);
  ks.load(k);
  qs.publish(queries[0]);
  ks.publish(keys[0]);
  float gate_t = gate[0];
  float next_gate = 0.f;
  if (seq_len > 1) {
    ks.load(k + kQStride);
    ks.publish(keys[1]);
    next_gate = gate[kHeads];
  }
  __syncwarp(kMask);

  // Prologue: first serial K dot. Each lane owns the *entire* column; no
  // inter-lane reduction or partial sums enter either dot. The carried
  // state stays raw (undecayed) until the delta update of its own token,
  // exactly as the TIR two-pass recurrence: the decay product is an
  // operand of the state FFMA and is never rounded on its own.
  float state[kD];
  float sk = 0.f;
#pragma unroll
  for (int r = 0; r < kD; ++r) {
    state[r] = input[r * kD];
    sk = __fmaf_rn(__fmul_rn(state[r], gate_t), keys[0].data[r], sk);
  }
  float coef = __fmul_rn(beta[0], __fsub_rn(__half2float(v[0]), sk));

#pragma unroll 1
  for (int t = 0; t < seq_len - 1; ++t) {
    // Preload while the independent FP32 chains run. Clamp the last unused
    // lookahead so neither the prologue nor the tail reads beyond the prompt.
    // decay_next is g_{t+1}, published by the previous iteration (or the
    // prologue). Reload the lookahead for the following iteration only.
    const float decay_next = next_gate;
    const int ahead = (t + 2 < seq_len) ? 2 : 1;
    next_gate = static_cast<const volatile float*>(gate)[ahead * kHeads];
    const float b = static_cast<const volatile float*>(beta)[kHeads];
    const float value = __half2float(v[kVStride]);
    qs.load(q + kQStride);
    ks.load(k + ahead * kQStride);

    // Same operations and operand association as the generated SM70 TIR
    // kernel, but transpose the two adjacent passes across rows. At entry
    // `state` is the raw S_t, `coef` is beta_t*(v_t - S_t*g_t.k_t) and
    // `gate_t` is g_t. The update is S_{t+1} = fma(S_t, g_t, k_t*coef_t):
    // the decay product is an exact FFMA operand, while k_t*coef_t is a
    // separately rounded FMUL. Q[t] sees S_{t+1}; only K[t+1] sees the
    // next decay. Both accumulators traverse 0..127 in their own order.
    float sq = 0.f, sk_next = 0.f;
#pragma unroll
    for (int r = 0; r < kD; r += 4) {
      FourRows rows;
      rows.load(keys[t & 3], queries[t & 1], keys[(t + 1) & 3], r);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float delta = __fmul_rn(rows.k[i], coef);
        const float post = __fmaf_rn(state[r + i], gate_t, delta);
        sq = __fmaf_rn(post, rows.q[i], sq);
        state[r + i] = post;
        sk_next = __fmaf_rn(__fmul_rn(post, decay_next), rows.next[i], sk_next);
      }
    }
    out[0] = __fmul_rn(sq, kScale);
    coef = __fmul_rn(b, __fsub_rn(value, sk_next));
    gate_t = decay_next;
    qs.publish(queries[(t + 1) & 1]);
    ks.publish(keys[(t + 2) & 3]);
    __syncwarp(kMask);
    q += kQStride;
    k += kQStride;
    v += kVStride;
    gate += kHeads;
    beta += kHeads;
    out += kVStride;
  }

  // Epilogue (also the T=1 path): the last token still applies its own
  // decay inside the state FFMA; no K[t+1] projection follows. All initial
  // column reads precede this flush, including when the two slots alias.
  float sq = 0.f;
#pragma unroll
  for (int r = 0; r < kD; ++r) {
    const float delta = __fmul_rn(keys[(seq_len - 1) & 3].data[r], coef);
    const float post = __fmaf_rn(state[r], gate_t, delta);
    sq = __fmaf_rn(post, queries[(seq_len - 1) & 1].data[r], sq);
    output[r * kD] = post;
  }
  out[0] = __fmul_rn(sq, kScale);
}

// Warp 0 streams inputs one step ahead. Frame t pairs K[t] with Q[t-1]
// because both dots project the same raw state S[t]. The dummy Q dot in
// frame zero is discarded; frame T duplicates the last in-bounds K/V/gates.
struct PipeFrame {
  Row keys, queries;
  float value[32];
  float gate, beta;

  __device__ __forceinline__ void publish(const Strip<32>& qs, const Strip<32>& ks, float x,
                                          float decay, float rate) {
    qs.publish(queries);
    ks.publish(keys);
    value[threadIdx.x] = x;
    if (threadIdx.x == 0) {
      gate = decay;
      beta = rate;
    }
  }

  __device__ __forceinline__ void load(const __half* q, const __half* k, const __half* v,
                                        const float* g, const float* b) {
    Strip<32> qs, ks;
    qs.load(q);
    ks.load(k);
    const float x = __half2float(v[threadIdx.x]);
    const float decay = *g, rate = *b;
    publish(qs, ks, x, decay, rate);
  }
};

// SM70 has no cp.async. Carry one frame in loader-warp registers across
// the block barrier so the global loads and the FP16 conversions are not
// back-to-back. Only publish to shared once that slot is free of readers.
struct PendingFrame {
  Strip<32> qs, ks;
  __half value;
  float decay, rate;

  // Fetch frame t+1: Q[t] and K/V/gates[min(t+1,T-1)].
  __device__ __forceinline__ void fetch(const __half* q, const __half* k, const __half* v,
                                        const float* gate, const float* beta, std::size_t t,
                                        std::size_t length) {
    const std::size_t next = t + 1 < length ? t + 1 : t;
    qs.load(q + t * kQStride);
    ks.load(k + next * kQStride);
    value = v[next * kVStride + threadIdx.x];
    decay = static_cast<const volatile float*>(gate)[next * kHeads];
    rate = static_cast<const volatile float*>(beta)[next * kHeads];
  }

  __device__ __forceinline__ void publish(PipeFrame& frame) const {
    frame.publish(qs, ks, __half2float(value), decay, rate);
  }
};

// Each edge has its own barrier ID (1..Stages-1); ID 0 is reserved for
// __syncthreads. Only the two complete adjacent warps participate. Use the
// non-.aligned PTX form for this warp-divergent control flow on SM70.
__device__ __forceinline__ void pipe_edge(int edge) {
  asm volatile("barrier.sync %0, 64;" : : "r"(edge) : "memory");
}

// Unlike a parallel reduction, the next warp RESUMES two live FP32 sums,
// never adds a separately rounded partial sum. Other warps can prepare all
// their state updates, decay products and broadcast operands concurrently.
template <int Stages, bool Last>
__device__ __forceinline__ float2 pipe_project(int stage, int lane, float2* handoff,
                                               const PipeFrame& frame, const float* state,
                                               float* key) {
  constexpr int n = kD / Stages;
  // With two stages, keeping all of state, key, query and decayed live
  // across pipe_edge would require 256 registers before any bookkeeping.
  // Preload just the first 16 queries and stream the rest during the dots.
  constexpr int preload = Stages == 2 && !Last ? 16 : n;
  float query[n], decayed[n];
#pragma unroll
  for (int r = 0; r < n; ++r) {
    if (r < preload) query[r] = frame.queries.data[stage * n + r];
    if constexpr (!Last) {
      key[r] = frame.keys.data[stage * n + r];
      decayed[r] = __fmul_rn(state[r], frame.gate);
    }
  }
  float2 sums = make_float2(0.f, 0.f);
  if (stage > 0) {
    pipe_edge(stage);
    sums = handoff[lane];
  }
#pragma unroll
  for (int r = 0; r < n; ++r) {
    if (r >= preload) query[r] = frame.queries.data[stage * n + r];
    sums.x = __fmaf_rn(state[r], query[r], sums.x);
    if constexpr (!Last) sums.y = __fmaf_rn(decayed[r], key[r], sums.y);
  }
  if (stage < Stages - 1) {
    handoff[lane] = sums;
    pipe_edge(stage + 1);
  }
  return sums;
}

template <int Stages, bool Paired = false>
__global__ void serial_pipe_staged(const __half* __restrict__ q, const __half* __restrict__ k,
                                    const __half* __restrict__ v, const float* __restrict__ gate,
                                    const float* __restrict__ beta, float* __restrict__ storage,
                                    const int32_t* __restrict__ seq_slot,
                                    const int32_t* __restrict__ hist_slot, int seq_len,
                                    int max_history, float* __restrict__ out) {
  static_assert(Stages == 2 || Stages == 4 || Stages == 8);
  constexpr int n = kD / Stages;
  const int stage = static_cast<int>(threadIdx.x / 32) - 1;
  const int lane = threadIdx.x & 31;
  const int head = blockIdx.x / (kD / 32), col0 = blockIdx.x % (kD / 32) * 32;
  const std::size_t token = static_cast<std::size_t>(blockIdx.y) * seq_len;
  const std::size_t kh = token * kQStride + (head / 2) * kD;
  const std::size_t vh = token * kHeads + head;
  q += kh;
  k += kh;
  v += vh * kD + col0;
  gate += vh;
  beta += vh;
  out += vh * kD + col0 + lane;

  __shared__ PipeFrame frames[2];
  __shared__ float2 handoff[32];
  __shared__ float coefficient[32];
  PendingFrame pending[2];
  float state[n];
  float* output = nullptr;
  if (stage < 0) {
    if constexpr (Paired) pending[1].fetch(q, k, v, gate, beta, 0, seq_len);
    frames[0].load(q, k, v, gate, beta);
  } else {
    const int hist = hist_slot[blockIdx.y];
    const int next = hist + 1 == max_history ? 0 : hist + 1;
    const std::size_t base = static_cast<std::size_t>(seq_slot[blockIdx.y]) * max_history;
    float* column = storage + (head * kD + stage * n) * kD + col0 + lane;
    const float* input = column + (base + hist) * kStateSize;
    output = column + (base + next) * kStateSize;
#pragma unroll
    for (int r = 0; r < n; ++r) state[r] = input[r * kD];
  }
  __syncthreads();

  constexpr int steps = Paired ? 2 : 1;
  const int groups = (seq_len - 1) / steps + 1;
#pragma unroll 1
  for (int group = 0; group < groups; ++group) {
#pragma unroll
    for (int i = 0; i < steps; ++i) {
      const int t = group * steps + i;
      if (i != 0 && t == seq_len) continue;  // Uniform odd-length tail.
      const int slot = Paired ? i : (t & 1);
      float key[n], decay;
      if (stage < 0) {
        if constexpr (Paired) {
          // While computing frame t, issue t+2 into registers and publish
          // the already prefetched t+1. Unrolling fixes both slot offsets.
          if (t + 1 < seq_len) pending[i].fetch(q, k, v, gate, beta, t + 1, seq_len);
          pending[1 - i].publish(frames[1 - i]);
        } else {
          const int ahead = t + 1 < seq_len ? 1 : 0;
          k += ahead * kQStride;
          v += ahead * kVStride;
          gate += ahead * kHeads;
          beta += ahead * kHeads;
          frames[(t + 1) & 1].load(q, k, v, gate, beta);
          q += ahead * kQStride;
        }
      } else {
        const PipeFrame& frame = frames[slot];
        decay = frame.gate;
        const float2 sums = pipe_project<Stages, false>(stage, lane, handoff, frame, state, key);
        if (stage == Stages - 1) {
          coefficient[lane] = __fmul_rn(frame.beta, __fsub_rn(frame.value[lane], sums.y));
          if (t > 0) {
            out[0] = __fmul_rn(sums.x, kScale);
            out += kVStride;
          }
        }
      }
      // Publish both coef[t] and frame[t+1]. Each edge is finished before
      // handoff is reused, and the next coefficient cannot be written until
      // every stage has consumed this one and passed on the next live sums.
      __syncthreads();
      if (stage >= 0) {
        const float coef = coefficient[lane];
#pragma unroll
        for (int r = 0; r < n; ++r) {
          state[r] = __fmaf_rn(state[r], decay, __fmul_rn(key[r], coef));
        }
      }
    }
  }

  if (stage >= 0) {
    const float2 sums = pipe_project<Stages, true>(stage, lane, handoff, frames[seq_len & 1],
                                                   state, nullptr);
    if (stage == Stages - 1) out[0] = __fmul_rn(sums.x, kScale);
#pragma unroll
    for (int r = 0; r < n; ++r) output[r * kD] = state[r];
  }
}

// SPDX-License-Identifier: Apache-2.0
// Insert inside the anonymous namespace after serial_pipe_staged.
// Four warp roles per CTA. Each lane always owns a single value column.
struct SplitPipe {
  PipeFrame ring[3];
  float coef[2][32];
  float partial[32];
};

// All four warps visit the same hardware barrier T+1 times, once per frame
// and once for the final coefficient. Different PCs require non-.aligned
// PTX on SM70. Barrier 1 belongs to the two K warps, 0 remains reserved.
__device__ __forceinline__ void split_tick() {
  asm volatile("barrier.sync 2, 128;" : : : "memory");
}

__device__ __forceinline__ int split_next(int slot) { return slot == 2 ? 0 : slot + 1; }

// Issue paired broadcasts together. Limit the number of live operands in
// the Q warp (128 registers already contain the raw recurrence state).
struct SplitRows {
  float a[4], b[4];
  __device__ __forceinline__ void fetch(const Row& lhs, const Row& rhs, int r) {
    asm volatile("ld.volatile.shared.v4.f32 {%0,%1,%2,%3}, [%8];\n\t"
                 "ld.volatile.shared.v4.f32 {%4,%5,%6,%7}, [%9];"
                 : "=f"(a[0]), "=f"(a[1]), "=f"(a[2]), "=f"(a[3]),
                   "=f"(b[0]), "=f"(b[1]), "=f"(b[2]), "=f"(b[3])
                 : "r"(static_cast<unsigned>(__cvta_generic_to_shared(lhs.data + r))),
                   "r"(static_cast<unsigned>(__cvta_generic_to_shared(rhs.data + r)))
                 : "memory");
  }
};

// Q[t] consumes coefficient[t] and S[t], concurrently with K[t+1]. Only
// the Q warp commits S[T] so there is no last, unused update in the K warps.
__device__ __forceinline__ void split_q(SplitPipe& pipe, const float* input, float* output,
                                        float* out, int length, int lane) {
  float state[kD];
#pragma unroll
  for (int i = 0; i < kD; ++i) state[i] = input[i * kD];
  split_tick();  // Initial frame, no coefficient available yet.
  int slot = 0;
#pragma unroll 1
  for (int t = 0; t < length; ++t) {
    split_tick();
    const PipeFrame& f = pipe.ring[slot];
    const float c = pipe.coef[t & 1][lane], g = f.gate;
    float sq = 0.f;
#pragma unroll
    for (int r = 0; r < kD; r += 4) {
      SplitRows rows;
      rows.fetch(f.keys, f.queries, r);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s = __fmaf_rn(state[r+i], g, __fmul_rn(rows.a[i], c));
        state[r+i] = s;
        sq = __fmaf_rn(s, rows.b[i], sq);
      }
    }
    *out = __fmul_rn(sq, kScale);
    out += kVStride;
    slot = split_next(slot);
  }
#pragma unroll
  for (int i = 0; i < kD; ++i) output[i * kD] = state[i];
}

// Only a running accumulator crosses the K edge. An extra independently
// rounded partial sum would change the recurrence. Gate products in the
// suffix warp can all be issued before the prefix is ready.
template <int First, bool Tail>
__device__ __forceinline__ void split_k(SplitPipe& pipe, const float* input, int length,
                                        int lane) {
  constexpr int begin = Tail ? First : 0, n = Tail ? kD - First : First;
  float state[n];
#pragma unroll
  for (int i = 0; i < n; ++i) state[i] = input[(begin + i) * kD];
  int slot = 0, prev = 2;
#pragma unroll 1
  for (int t = 0; t < length; ++t) {
    split_tick();
    const PipeFrame& f = pipe.ring[slot];
    const float gate = f.gate;
    float decayed[n], key[n];
    if (t != 0) {
      const PipeFrame& p = pipe.ring[prev];
      const float c = pipe.coef[(t-1) & 1][lane], g = p.gate;
#pragma unroll
      for (int r = 0; r < n; r += 4) {
        SplitRows rows;
        rows.fetch(p.keys, f.keys, begin + r);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float s = __fmaf_rn(state[r+i], g, __fmul_rn(rows.a[i], c));
          state[r+i] = s;
          decayed[r+i] = __fmul_rn(s, gate);
          key[r+i] = rows.b[i];
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < n; ++i) {
        decayed[i] = __fmul_rn(state[i], gate);
        key[i] = f.keys.data[begin+i];
      }
    }
    float sum = 0.f;
    if constexpr (Tail) {
      pipe_edge(1);
      sum = pipe.partial[lane];
    }
#pragma unroll
    for (int i = 0; i < n; ++i) sum = __fmaf_rn(decayed[i], key[i], sum);
    if constexpr (Tail) {
      pipe.coef[t & 1][lane] = __fmul_rn(f.beta, __fsub_rn(f.value[lane], sum));
    } else {
      pipe.partial[lane] = sum;
      pipe_edge(1);
    }
    prev = slot;
    slot = split_next(slot);
  }
  split_tick();
}

template <int First>
__global__ void serial_pipe_split(const __half* __restrict__ q, const __half* __restrict__ k,
                                  const __half* __restrict__ v, const float* __restrict__ gate,
                                  const float* __restrict__ beta, float* __restrict__ storage,
                                  const int32_t* __restrict__ seq_slot,
                                  const int32_t* __restrict__ hist_slot, int seq_len,
                                  int max_history, float* __restrict__ out) {
  static_assert(First > 0 && First < kD && First % 4 == 0);
  __shared__ SplitPipe pipe;
  const int head = blockIdx.x / 4, col0 = 32 * (blockIdx.x % 4);
  const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  const std::size_t token = static_cast<std::size_t>(blockIdx.y) * seq_len;
  const std::size_t vh = token * kHeads + head;
  if (warp == 0) {
    const std::size_t kh = token * kQStride + (head / 2) * kD;
    q += kh;
    k += kh;
    v += vh * kD + col0;
    gate += vh;
    beta += vh;
    int slot = 0;
#pragma unroll 1
    for (int t = 0; t < seq_len; ++t) {
      pipe.ring[slot].load(q, k, v, gate, beta);
      split_tick();
      slot = split_next(slot);
      q += kQStride;
      k += kQStride;
      v += kVStride;
      gate += kHeads;
      beta += kHeads;
    }
    split_tick();
  } else {
    const int hist = hist_slot[blockIdx.y];
    const std::size_t base = static_cast<std::size_t>(seq_slot[blockIdx.y]) * max_history;
    float* column = storage + head * kD * kD + col0 + lane;
    const float* input = column + (base + hist) * kStateSize;
    if (warp == 1) {
      split_k<First, false>(pipe, input, seq_len, lane);
    } else if (warp == 2) {
      split_k<First, true>(pipe, input, seq_len, lane);
    } else {
      const int next = hist + 1 == max_history ? 0 : hist + 1;
      float* output = column + (base + next) * kStateSize;
      split_q(pipe, input, output, out + vh * kD + col0 + lane, seq_len, lane);
    }
  }
}

}  // namespace

namespace {
template <int Columns>
cudaError_t launch_pipe(const __half* q, const __half* k, const __half* v, const float* gate,
                             const float* beta, float* storage, const int32_t* seq_slot,
                             const int32_t* hist_slot, int batch, int seq_len, int max_history,
                             float* out, cudaStream_t stream) {
  static_assert(Columns == 16 || Columns == 32);
  const dim3 grid(kVStride / Columns, batch);
  serial_pipe<Columns><<<grid, Columns, 0, stream>>>(q, k, v, gate, beta, storage, seq_slot, hist_slot,
                                                     seq_len, max_history, out);
  return cudaGetLastError();
}
}  // namespace

cudaError_t gdn_serial_pipe(const __half* q, const __half* k, const __half* v, const float* gate,
                            const float* beta, float* storage, const int32_t* seq_slot,
                            const int32_t* hist_slot, int batch, int seq_len, int max_history,
                            float* out, cudaStream_t stream) {
  if (!q || !k || !v || !gate || !beta || !storage || !seq_slot || !hist_slot || !out ||
      batch <= 0 || batch > 65535 || seq_len <= 0 || max_history <= 0) {
    return cudaErrorInvalidValue;
  }
  if (seq_len == 1) {
    static const int mode = [] {
      const char* setting = std::getenv("MLC_NATIVE_GDN_STEP");
      if (!setting || !*setting) return 0;
      return !setting[1] && setting[0] >= '0' && setting[0] <= '6' ? setting[0] - '0' : -1;
    }();
    if (mode) return gdn_step(q, k, v, gate, beta, storage, seq_slot, hist_slot, batch,
                              max_history, out, stream, mode);
  }
  static const int columns = [] {
    const char* opt = std::getenv("MLC_GDN_PIPE_COLUMNS");
    // 32 = one full warp per block: same per-column arithmetic, 14% faster
    // on V100 than the half-warp mapping and bit-identical to the TIR cubin.
    return opt && std::strcmp(opt, "16") == 0 ? 16 : 32;
  }();
  if (columns == 32) {
    static const int stages = [] {
      const char* opt = std::getenv("MLC_GDN_PIPE_STAGES");
      // 2/4/8: compute warps plus one loader. S2: S compute warps,
      // paired iterations with a two-frame lookahead in the loader.
      if (opt && std::strcmp(opt, "2") == 0) return 2;
      if (opt && std::strcmp(opt, "4") == 0) return 4;
      if (opt && std::strcmp(opt, "8") == 0) return 8;
      if (opt && std::strcmp(opt, "22") == 0) return 22;
      if (opt && std::strcmp(opt, "42") == 0) return 42;
      return 0;
    }();
    if (seq_len > 1 && stages != 0) {
      const dim3 grid(kVStride / 32, batch);
      static const int split = [] {
        const char* opt = std::getenv("MLC_GDN_PIPE_SPLIT");
        if (opt && std::strcmp(opt, "64") == 0) return 64;
        if (opt && std::strcmp(opt, "56") == 0) return 56;
        return 0;
      }();
      if (stages == 2 && split && seq_len==512 && batch==1) {
        ++gdn48_count;
        if (split==64) serial_pipe_split<64><<<grid,128,0,stream>>>(
            q,k,v,gate,beta,storage,seq_slot,hist_slot,seq_len,max_history,out);
        else serial_pipe_split<56><<<grid,128,0,stream>>>(
            q,k,v,gate,beta,storage,seq_slot,hist_slot,seq_len,max_history,out);
      } else if (stages == 2) {
        serial_pipe_staged<2><<<grid, 3 * 32, 0, stream>>>(
            q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, out);
      } else if (stages == 22) {
        serial_pipe_staged<2, true><<<grid, 3 * 32, 0, stream>>>(
            q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, out);
      } else if (stages == 42) {
        serial_pipe_staged<4, true><<<grid, 5 * 32, 0, stream>>>(
            q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, out);
      } else if (stages == 4) {
        serial_pipe_staged<4><<<grid, 5 * 32, 0, stream>>>(
            q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, out);
      } else {
        serial_pipe_staged<8><<<grid, 9 * 32, 0, stream>>>(
            q, k, v, gate, beta, storage, seq_slot, hist_slot, seq_len, max_history, out);
      }
      return cudaGetLastError();
    }
    return launch_pipe<32>(q, k, v, gate, beta, storage, seq_slot, hist_slot, batch, seq_len,
                           max_history, out, stream);
  }
  return launch_pipe<16>(q, k, v, gate, beta, storage, seq_slot, hist_slot, batch, seq_len,
                         max_history, out, stream);
}

namespace gdn56 {
constexpr int kDim = 128, kKeyHeads = 8, kValueHeads = 16;
constexpr int kQkvHeads = 2 * kKeyHeads + kValueHeads;
constexpr int kQkv = kQkvHeads * kDim, kAlpha = kQkv + kValueHeads * kDim;

// One block per Q/K/V/Z head, then one block for A/B. Keep the rounding
// boundaries of the static SM70 graph, including the half-precision sigmoid.
__global__ void Front(const __half* __restrict__ in, const __half* __restrict__ weights,
                      __half* storage, const int32_t* seq, const int32_t* hist,
                      const float* log_a, const float* dt, __half* q, __half* k, __half* v,
                      __half* z, float* gate, float* beta, int history) {
  const int row = blockIdx.y;
  in += row * 6176; seq += row; hist += row;
  q += row * 1024; k += row * 1024; v += row * 2048; z += row * 2048;
  gate += row * 16; beta += row * 16;
  const int h = blockIdx.x, i = threadIdx.x, lane = i & 31;
  if (h >= kQkvHeads) {
    if (h < kQkvHeads + kValueHeads) {
      const int j = (h - kQkvHeads) * kDim + i;
      z[j] = in[kQkv + j];
    } else if (i < kValueHeads) {
      const float a = __fadd_rn(__half2float(in[kAlpha + i]), dt[i]);
      const float sp = a > 20.f ? a : __logf(__fadd_rn(1.f, __expf(a)));
      gate[i] = __expf(__fmul_rn(-__expf(log_a[i]), sp));
      const __half one = __float2half_rn(1.f);
      beta[i] = __half2float(one / (one + hexp(-in[kAlpha + kValueHeads + i])));
    }
    return;
  }

  // Each thread owns one channel. Stage all three taps before writing the
  // next slot: it aliases the current slot when history == 1.
  const int j = h * kDim + i;
  const std::size_t entry = static_cast<std::size_t>(seq[0]) * history;
  const int index = hist[0], next_index = index + 1 == history ? 0 : index + 1;
  const __half* prev = storage + (entry + index) * (3 * kQkv) + j;
  __half* next = storage + (entry + next_index) * (3 * kQkv) + j;
  const __half a = prev[0], b = prev[kQkv], c = prev[2 * kQkv], d = in[j];
  __half x = __hfma(a, weights[4 * j], __float2half_rn(0.f));
  x = __hfma(b, weights[4 * j + 1], x);
  x = __hfma(c, weights[4 * j + 2], x);
  x = __hfma(d, weights[4 * j + 3], x);
  next[0] = b;
  next[kQkv] = c;
  next[2 * kQkv] = d;
  const __half one = __float2half_rn(1.f);
  const __half y = x * (one / (one + hexp(-x)));
  if (h >= 2 * kKeyHeads) {
    v[j - 2 * kKeyHeads * kDim] = y;
    return;
  }

  // Match gdn_qkv: four warp trees, then (warp0 + warp2) + (warp1 + warp3).
  __shared__ float partial[4];
  const float val = __half2float(y);
  float sum = __fmaf_rn(val, val, 0.f);
#pragma unroll
  for (int step = 16; step; step >>= 1) {
    sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, step));
  }
  if (!lane) partial[i / 32] = sum;
  __syncthreads();
  const float ssq = __fadd_rn(__fadd_rn(partial[0], partial[2]), __fadd_rn(partial[1], partial[3]));
  const float scale = __fsqrt_rn(__fadd_rn(ssq, 1e-6f));
  (h < kKeyHeads ? q : k)[j % (kKeyHeads * kDim)] = __float2half_rn(__fdiv_rn(val, scale));
}

__device__ __forceinline__ half sigmoid_half(half x) {
  const half one=__float2half_rn(1.f);
  return __hdiv(one,__hadd_rn(one,hexp(-x)));
}

__global__ void GatedRms(const float* __restrict__ state_out,const half* __restrict__ scale,
                         const half* __restrict__ z,half* __restrict__ out) {
  __shared__ float sums[4];
  const int i=threadIdx.x, h=blockIdx.x*128+i;
  const half val=__float2half_rn(state_out[h]);
  const half gate=sigmoid_half(z[h]);
  const float x=__half2float(val), w=__half2float(scale[i]);
  float ss=__fmul_rn(x,x);
#pragma unroll
  for(int d=16;d;d>>=1) ss=__fadd_rn(ss,__shfl_down_sync(0xffffffff,ss,d));
  if(!(i&31)) sums[i>>5]=ss;
  __syncthreads();
  const float total=__fadd_rn(__fadd_rn(sums[0],sums[2]),__fadd_rn(sums[1],sums[3]));
  const float inv=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(total*(1.f/128),1e-6f)));
  const half norm=__float2half_rn(__fmul_rn(__fmul_rn(inv,x),w));
  out[h]=__hmul_rn(norm,gate);
}
}  // namespace gdn56

cudaError_t gdn_front56(const __half* input, const __half* weight, __half* storage,
                        const int32_t* seq, const int32_t* hist, const float* log_a, const float* dt,
                        __half* q, __half* k, __half* v, __half* z, float* gate, float* beta,
                        int history, cudaStream_t stream, int batch) {
  if (!input || !weight || !storage || !seq || !hist || !log_a || !dt || !q || !k || !v ||
      !z || !gate || !beta || history <= 0 || batch < 3 || batch > 128) return cudaErrorInvalidValue;
  gdn56::Front<<<dim3(gdn56::kQkvHeads + gdn56::kValueHeads + 1, batch), gdn56::kDim, 0, stream>>>(
      input, weight, storage, seq, hist, log_a, dt, q, k, v, z, gate, beta, history);
  return cudaGetLastError();
}

cudaError_t gdn_tail56(const float* x, const __half* scale, const __half* z, __half* out,
                       int batch, cudaStream_t stream) {
  if (!x || !scale || !z || !out || batch < 3 || batch > 128) return cudaErrorInvalidValue;
  gdn56::GatedRms<<<gdn56::kValueHeads * batch, gdn56::kDim, 0, stream>>>(x, scale, z, out);
  return cudaGetLastError();
}

}  // namespace mlc::llm::gguf_native
