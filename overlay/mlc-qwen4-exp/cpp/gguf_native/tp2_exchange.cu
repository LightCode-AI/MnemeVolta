// SPDX-License-Identifier: Apache-2.0
#include "tp2_exchange.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace mlc::llm::gguf_native {
namespace {
using Packet = unsigned long long;
constexpr int kPairs = 1024;
struct alignas(128) Mailbox { Packet data[2][2][kPairs]; };
static_assert(2*sizeof(Mailbox) == kExchangeBytes);

__device__ __forceinline__ unsigned Sum(unsigned local, unsigned peer, int rank) {
  const __half2 a = __halves2half2(__ushort_as_half(local), __ushort_as_half(local >> 16));
  const __half2 b = __halves2half2(__ushort_as_half(peer), __ushort_as_half(peer >> 16));
  const auto y = rank ? __hadd2(b, a) : __hadd2(a, b);
  return __half_as_ushort(y.x) | (unsigned(__half_as_ushort(y.y)) << 16);
}

// Both schedules use one block and one ordered stream per rank. Before reusing
// page e at e+2 the peer must already have sent e+1, i.e. consumed e. Requires
// a host that does not split aligned 64-bit PCIe transfers: the FP16 pair and
// its generation must travel together. No peer pointers or mapped atomics.
__global__ __launch_bounds__(1024) void Exchange(volatile Mailbox* io, int rank,
                                                const unsigned* in, unsigned* out,
                                                unsigned* state) {
  __shared__ unsigned epoch;
  if (threadIdx.x == 0) epoch = state[1] ? 0 : ++state[0];
  __syncthreads();
  const unsigned e = epoch, i = threadIdx.x;
  if (!e) {
    if (!i) state[1] = 1;
    out[i] = 0x7e007e00u;
    return;
  }
  const unsigned local = in[i];
  io->data[rank][e & 1][i] = (Packet(e) << 32) | local;
  __syncthreads();
  const auto start = clock64();
  Packet message;
  unsigned spins = 0;
  do {
    message = io->data[1 - rank][e & 1][i];
    if ((++spins & 255u) == 0 && clock64() - start > 1000000000ull) {
      atomicExch(state + 1, e);
      out[i] = 0x7e007e00u;
      return;
    }
  } while (unsigned(message >> 32) != e);
  out[i] = Sum(local, unsigned(message), rank);
}

// Read the previous epoch concurrently with the input instead of broadcasting
// through shared memory. No thread modifies either state word until all warps
// have read them and published (or uniformly skipped) their packets.
__global__ __launch_bounds__(1024) void Overlap(volatile Mailbox* io, int rank,
                                               const unsigned* in, unsigned* out,
                                               unsigned* state) {
  const unsigned i = threadIdx.x;
  const unsigned prev = state[0], fault = state[1];
  const unsigned e = fault ? 0 : prev + 1;
  const unsigned local = in[i];
  if (e) io->data[rank][e & 1][i] = (Packet(e) << 32) | local;
  __syncthreads();
  if (!i && !fault) {
    state[0] = e;
    if (!e) state[1] = 1;  // Wrap: never accept generation zero.
  }
  if (!e) {
    out[i] = 0x7e007e00u;
    return;
  }

  // A valid tag certifies only its own pair, not the rest of the page.
  const auto start = clock64();
  const volatile Packet* src = io->data[1 - rank][e & 1] + i;
  Packet message = *src;
  unsigned spins = 0;
  while (unsigned(message >> 32) != e) {
    if ((++spins & 255u) == 0 && clock64() - start > 1000000000ull) {
      atomicExch(state + 1, e);
      out[i] = 0x7e007e00u;
      return;
    }
    message = *src;
  }
  out[i] = Sum(local, unsigned(message), rank);
}
__global__ __launch_bounds__(1024) void Pair(volatile Mailbox* io, int rank,
                                               const unsigned* in, unsigned* out,
                                               unsigned* state) {
  io += blockIdx.x;
  in += blockIdx.x*kPairs;
  out += blockIdx.x*kPairs;
  state += blockIdx.x*2;
  const unsigned i = threadIdx.x;
  const unsigned prev = state[0], fault = state[1];
  const unsigned e = fault ? 0 : prev + 1;
  const unsigned local = in[i];
  if (e) io->data[rank][e & 1][i] = (Packet(e) << 32) | local;
  __syncthreads();
  if (!i && !fault) {
    state[0] = e;
    if (!e) state[1] = 1;  // Wrap: never accept generation zero.
  }
  if (!e) {
    out[i] = 0x7e007e00u;
    return;
  }

  // A valid tag certifies only its own pair, not the rest of the page.
  const auto start = clock64();
  const volatile Packet* src = io->data[1 - rank][e & 1] + i;
  Packet message = *src;
  unsigned spins = 0;
  while (unsigned(message >> 32) != e) {
    if ((++spins & 255u) == 0 && clock64() - start > 1000000000ull) {
      atomicExch(state + 1, e);
      out[i] = 0x7e007e00u;
      return;
    }
    message = *src;
  }
  out[i] = Sum(local, unsigned(message), rank);
}
// Fixed 512 x 2048 FP16 layer sum. Each CTA independently streams a set
// of stripes in both directions. A system-scope release follows the producer
// barrier and an acquire precedes the reader barrier. No peer access or
// assumption of atomic 128-bit data packets. Tags are per stripe, not per CTA.
struct BulkBox {
  uint4 data[2][2][131072];
  uint32_t ready[2][2][256];
};
static_assert(sizeof(BulkBox) == kBulkBytes);

__device__ __forceinline__ void Publish(uint32_t* ptr, unsigned epoch) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(epoch) : "memory");
}

__device__ __forceinline__ unsigned Acquire(const uint32_t* ptr) {
  unsigned value;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(ptr) : "memory");
  return value;
}

template<int Packs>
__global__ __launch_bounds__(512) void Bulk(BulkBox* io, int rank, const uint4* input, uint4* out,
                     unsigned epoch, unsigned* fault) {
  constexpr unsigned threads = 256, width = threads * Packs;
  constexpr unsigned stripes = 131072 / width;
  static_assert(stripes <= 256 && width * stripes == 131072);
  const unsigned page = epoch & 1, i = threadIdx.x & 255;
  __shared__ int ok;
  // Never publish a later epoch once a reader has timed out. Without
  // a successful rendezvous the opposite page may still be in use.
  __shared__ unsigned failed;
  if (threadIdx.x == 0) failed = atomicAdd(fault, 0u);
  __syncthreads();
  if (failed) {
    constexpr unsigned nan = 0x7e007e00u;
    for (unsigned p = blockIdx.x * blockDim.x + threadIdx.x; p < 131072; p += gridDim.x * blockDim.x)
      out[p] = make_uint4(nan, nan, nan, nan);
    return;
  }
  if (threadIdx.x < threads) {
    for (unsigned s = blockIdx.x; s < stripes; s += gridDim.x) {
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        const unsigned p = s * width + j * threads + i;
        io->data[rank][page][p] = input[p];
      }
      asm volatile("barrier.sync 1, 256;" ::: "memory");
      if (!i) Publish(&io->ready[rank][page][s], epoch);
    }
  } else {
    const auto start = clock64();
    for (unsigned s = blockIdx.x; s < stripes; s += gridDim.x) {
      uint4 local[Packs];
#pragma unroll
      for (int j = 0; j < Packs; ++j) local[j] = input[s * width + j * threads + i];
      if (!i) {
        ok = atomicAdd(fault, 0u) == 0;
        while (ok && Acquire(&io->ready[1-rank][page][s]) != epoch) {
          if (clock64() - start > 1000000000ull || atomicAdd(fault, 0u)) {
            atomicCAS(fault, 0u, epoch);
            ok = 0;
            break;
          }
        }
      }
      asm volatile("barrier.sync 2, 256;" ::: "memory");
      const bool valid = ok != 0;
      asm volatile("barrier.sync 2, 256;" ::: "memory");
#pragma unroll
      for (int j = 0; j < Packs; ++j) {
        const unsigned p = s * width + j * threads + i;
        const uint4 a = local[j];
        uint4 b;
        if (valid) {
          // A peer repopulates this page every other epoch. Bypass the
          // non-coherent read-only data cache on the receiving GPU.
          asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                       : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
                       : "l"(&io->data[1-rank][page][p]) : "memory");
          out[p] = make_uint4(Sum(a.x,b.x,rank), Sum(a.y,b.y,rank),
                              Sum(a.z,b.z,rank), Sum(a.w,b.w,rank));
        } else {
          constexpr unsigned nan = 0x7e007e00u;
          out[p] = make_uint4(nan,nan,nan,nan);
        }
      }
    }
  }
}
}  // namespace

cudaError_t tp2_bulk(void* pages, int rank, const void* input, void* output,
                     uint32_t epoch, uint32_t* fault, int mode, cudaStream_t stream) {
  if (!pages || !input || !output || !fault || !epoch || unsigned(rank) >= 2 ||
      ((uintptr_t(pages) | uintptr_t(input) | uintptr_t(output)) & 15) ||
      mode != 3) return cudaErrorInvalidValue;
  const auto a = uintptr_t(input), b = uintptr_t(output);
  if ((a < b ? b - a : a - b) < 512 * 2048 * sizeof(__half)) return cudaErrorInvalidValue;
  // The grids fit concurrently on each V100; there is no dependency on
  // an unscheduled CTA. Page reuse is ordered by the two stream histories.
  Bulk<8><<<8,512,0,stream>>>(static_cast<BulkBox*>(pages), rank,
      static_cast<const uint4*>(input), static_cast<uint4*>(output), epoch, fault);
  return cudaGetLastError();
}

cudaError_t pair_exchange(void* mailbox,int rank,const void* input,void* output,uint32_t* state,cudaStream_t stream) {
  if(!mailbox || !state || !input || !output || rank<0 || rank>1 || ((uintptr_t(input)|uintptr_t(output))&3))
    return cudaErrorInvalidValue;
  Pair<<<2,kPairs,0,stream>>>(static_cast<Mailbox*>(mailbox),rank,static_cast<const unsigned*>(input),
                             static_cast<unsigned*>(output),state);
  return cudaGetLastError();
}

cudaError_t tp2_exchange(void* mailbox, int rank, const void* input, void* output,
                         uint32_t* state, cudaStream_t stream) {
  if (!mailbox || rank < 0 || rank > 1 || !input || !output || !state ||
      (reinterpret_cast<uintptr_t>(input) & 3) || (reinterpret_cast<uintptr_t>(output) & 3)) {
    return cudaErrorInvalidValue;
  }
  auto* io = static_cast<Mailbox*>(mailbox);
  auto* in = static_cast<const unsigned*>(input);
  auto* out = static_cast<unsigned*>(output);
  // Select at enqueue or graph capture, not replay. Unknown values use the original schedule.
  const char* mode = std::getenv("MLC_TP2_EXCHANGE_SCHEDULE");
  if (mode && std::strcmp(mode, "overlap") == 0) {
    Overlap<<<1, kPairs, 0, stream>>>(io, rank, in, out, state);
  } else {
    Exchange<<<1, kPairs, 0, stream>>>(io, rank, in, out, state);
  }
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
