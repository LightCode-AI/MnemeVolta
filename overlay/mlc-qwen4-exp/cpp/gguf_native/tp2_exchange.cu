// SPDX-License-Identifier: Apache-2.0
#include "tp2_exchange.h"
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mlc::llm::gguf_native {
namespace {
using Packet = unsigned long long;
constexpr int kPairs = 1024;
struct alignas(128) Mailbox { Packet data[2][2][kPairs]; };
static_assert(sizeof(Mailbox) == kExchangeBytes);

// One block per rank, a single ordered stream, two pages. Before overwriting
// page e at e+2 the peer must already have sent e+1, i.e. consumed e. On
// this host each naturally aligned 64-bit PCIe transfer carries both FP16
// operands and its generation. No peer pointers, mapped atomics or spinlock.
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
  const unsigned peer = unsigned(message);
  const __half2 a = __halves2half2(__ushort_as_half(local), __ushort_as_half(local >> 16));
  const __half2 b = __halves2half2(__ushort_as_half(peer), __ushort_as_half(peer >> 16));
  const auto y = rank ? __hadd2(b, a) : __hadd2(a, b);
  out[i] = __half_as_ushort(y.x) | (unsigned(__half_as_ushort(y.y)) << 16);
}
}  // namespace

cudaError_t tp2_exchange(void* mailbox, int rank, const void* input, void* output,
                         uint32_t* state, cudaStream_t stream) {
  if (!mailbox || rank < 0 || rank > 1 || !input || !output || !state ||
      (reinterpret_cast<uintptr_t>(input) & 3) || (reinterpret_cast<uintptr_t>(output) & 3)) {
    return cudaErrorInvalidValue;
  }
  Exchange<<<1, kPairs, 0, stream>>>(static_cast<Mailbox*>(mailbox), rank,
      static_cast<const unsigned*>(input), static_cast<unsigned*>(output), state);
  return cudaGetLastError();
}
}  // namespace mlc::llm::gguf_native
