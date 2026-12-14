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
}  // namespace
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
