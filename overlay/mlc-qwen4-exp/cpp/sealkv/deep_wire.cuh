// SPDX-License-Identifier: Apache-2.0
// Include in exactly one CUDA translation unit. No graph capture, peer access,
// mapped read/modify/write operations or implicit default stream synchronization.
#pragma once
#include "deep_tp.h"
#include <cuda_runtime.h>

namespace mlc::llm::deep_tp {
namespace {
constexpr unsigned kHalf = kMaxRows / 2;
constexpr unsigned long long kWaitCycles = 1000000000ull;

// Low words are two consecutive IDs. Each mask covers the 32 even or the 32
// odd IDs of one warp. Even a depth of 524288 has no sentinel collision.
struct Page {
  // One 128-byte aligned row per CTA. Prefix the masks with tile metadata.
  uint32_t rows[kHalf][288];
  uint32_t ready[kHalf];
  uint32_t failure, mismatch, done;
};
struct alignas(128) Bank { Page page; };
struct Box { Bank banks[2][2]; };
static_assert(sizeof(Box) <= kBytes && sizeof(Bank) % 128 == 0);

__device__ __forceinline__ void Publish(unsigned* tag, unsigned epoch) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(tag), "r"(epoch) : "memory");
}
__device__ __forceinline__ unsigned Acquire(const unsigned* tag) {
  unsigned value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(tag) : "memory");
  return value;
}
__device__ __forceinline__ unsigned Load(const unsigned* p) {
  unsigned value;
  asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
  return value;
}
__device__ __forceinline__ bool Wait(const unsigned* tag, unsigned epoch) {
  const auto begin = clock64();
  while (Acquire(tag) != epoch) {
    if (clock64() - begin > kWaitCycles) return false;
  }
  return true;
}
__device__ __forceinline__ int Tail(int last, int i) {
  const int pos = ((last + 1) & ~3) + i;
  return pos <= last ? pos : -1;
}

// Two ordered launches make it impossible for a spinning receiver CTA to
// starve an unscheduled sender CTA on the same rank. Page e can be recycled
// at e+2 only after observing the peer's e+1 (after all peer reads of e).
__global__ void Send(Ticket t, unsigned start, unsigned shape, int32_t* local) {
  const unsigned r = blockIdx.x, i = threadIdx.x;
  auto& page = static_cast<Box*>(t.pages)->banks[t.rank][t.epoch & 1].page;
  auto* pos = local + r * kStride;
  const int last = start + t.rank * gridDim.x + r;
  const unsigned visible = (last + 1) / 4;
  const int a = pos[8*i], b = pos[8*i+4];
  const unsigned x = unsigned(a) >> 2, y = unsigned(b) >> 2;
  bool bad = (a & 3) || (b & 3) || x >= visible || y >= visible;
#pragma unroll
  for (int j = 1; j < 4; ++j) {
    bad |= pos[8*i+j] != int(unsigned(a)+j) || pos[8*i+4+j] != int(unsigned(b)+j);
  }
  if (i < 3) bad |= pos[2048+i] != Tail(last, i);
  __shared__ unsigned header[18];
  const unsigned high_a = __ballot_sync(0xffffffffu, x >> 16);
  const unsigned high_b = __ballot_sync(0xffffffffu, y >> 16);
  // Uniformly reject the row before any writes after failure. A nonuniform
  // failure during this epoch may publish a subset of tags, never a later one.
  const bool reject = __syncthreads_or(bad || (!i && atomicAdd(t.fault, 0u)));
  if (reject) {
    if (!i) atomicCAS(t.fault, 0u, t.epoch);
    for (unsigned j = i; j < kStride; j += blockDim.x) pos[j] = -1;
    return;
  }
  page.rows[r][i] = (x & 65535u) | (y << 16);
  if ((i & 31) == 0) {
    header[2+2*(i/32)] = high_a;
    header[3+2*(i/32)] = high_b;
  }
  if (!i) { header[0]=start; header[1]=shape; }
  __syncthreads();
  if (i < (visible > 65536u ? 18u : 2u)) page.rows[r][256+i]=header[i];
  __syncthreads();
  if (!i) Publish(&page.ready[r], t.epoch);
}

__global__ void Receive(Ticket t, unsigned start, unsigned shape, int32_t* remote) {
  const unsigned r = blockIdx.x, i = threadIdx.x;
  const auto& page = static_cast<Box*>(t.pages)->banks[1-t.rank][t.epoch & 1].page;
  __shared__ bool ok;
  __shared__ unsigned header[18];
  if (!i) ok = !atomicAdd(t.fault, 0u) && Wait(&page.ready[r], t.epoch);
  __syncthreads();
  auto* pos = remote + r * kStride;
  const int last = start + (1-t.rank) * gridDim.x + r;
  const unsigned visible = (last + 1) / 4;
  const unsigned pair = ok ? Load(&page.rows[r][i]) : 0;
  if (i<18) header[i] = ok && (i<2 || visible>65536u) ? Load(&page.rows[r][256+i]) : 0;
  __syncthreads();
  const unsigned hi_a = header[2+2*(i/32)];
  const unsigned hi_b = header[3+2*(i/32)];
  const unsigned x = (pair & 65535u) | (((hi_a >> (i&31)) & 1) << 16);
  const unsigned y = (pair >> 16) | (((hi_b >> (i&31)) & 1) << 16);
  const bool bad = __syncthreads_or(!ok || header[0]!=start || header[1]!=shape ||
                                     x >= visible || y >= visible);
  if (!i && bad) atomicCAS(t.fault, 0u, t.epoch);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    pos[8*i+j] = bad ? -1 : int(4*x+j);
    pos[8*i+4+j] = bad ? -1 : int(4*y+j);
  }
  if (i < 3) pos[2048+i] = bad ? -1 : Tail(last, i);
}

// On both ranks return the largest mismatching 1-based ordinal, or a negative
// epoch on transport failure. A failed run cannot resume or reuse the mapping.
__global__ void Verdict(Ticket t, const int32_t* mismatch, int32_t* result) {
  auto& local = static_cast<Box*>(t.pages)->banks[t.rank][t.epoch & 1].page;
  const auto& peer = static_cast<Box*>(t.pages)->banks[1-t.rank][t.epoch & 1].page;
  const unsigned fault = *t.fault, index = mismatch ? *mismatch : 0;
  local.failure = fault;
  local.mismatch = index;
  Publish(&local.done, t.epoch);
  const bool failed = !Wait(&peer.done, t.epoch) || Load(&peer.failure) || fault;
  const unsigned other = failed ? 0 : Load(&peer.mismatch);
  *result = failed ? -int(fault ? fault : t.epoch) : int(other > index ? other : index);
  if (*result) atomicCAS(t.fault, 0u, t.epoch);
}

bool Valid(Ticket t) {
  return t.pages && !(uintptr_t(t.pages) & 127) && t.fault && unsigned(t.rank) < 2 &&
         t.epoch && t.epoch <= 0x7fffffffu;
}
}  // namespace

cudaError_t Exchange(Ticket t, int start, int rows, int layer, int slot, bool witness,
                     int32_t* positions, cudaStream_t stream) {
  if (!Valid(t) || !positions || rows < 64 || rows > kMaxRows || (rows & 7) ||
      start < 33280 || start > 524288 - rows || unsigned(slot) > 1 || unsigned(layer) >= 64)
    return cudaErrorInvalidValue;
  const unsigned shape = rows | (layer << 8) | (slot << 14) | (int(witness) << 15);
  const int half = rows / 2;
  Send<<<half,256,0,stream>>>(t, start, shape, positions + t.rank * half * kStride);
  auto status = cudaGetLastError();
  if (status != cudaSuccess) return status;
  Receive<<<half,256,0,stream>>>(t, start, shape, positions + (1-t.rank) * half * kStride);
  return cudaGetLastError();
}

cudaError_t Agree(Ticket t, const int32_t* mismatch, int32_t* result, cudaStream_t stream) {
  if (!Valid(t) || !result) return cudaErrorInvalidValue;
  Verdict<<<1,1,0,stream>>>(t, mismatch, result);
  return cudaGetLastError();
}
}  // namespace mlc::llm::deep_tp
