// SPDX-License-Identifier: Apache-2.0
// NVRTC. One ordered stream per rank, no peer addressing or host atomics.
#if Q38_COMPACT
#include <cuda_fp16.h>
#define EXCHANGE_NAME q38_exchange_compact
#else
#define EXCHANGE_NAME q38_exchange
#endif
using Packet = unsigned long long;

// As in gguf_native/tp2_exchange.cu, the platform must preserve naturally
// aligned 8-byte PCIe accesses. Each FP32 or FP16 pair travels WITH its generation;
// a tag never certifies a different word. Page e can be reused at e+2: the
// peer had to consume e before it could send e+1. Each CTA owns its own
// counter and sticky fault, so no cross-CTA barrier or scheduling order is
// required. A missing rank costs one timeout, not one per layer.
extern "C" __global__ void EXCHANGE_NAME(volatile Packet* mail, int rank,
        const float* local, float* x, uint2* state, Packet timeout) {
    if (!timeout) return;  // unpaired JIT warmup only
    const int t = threadIdx.x, i = blockIdx.x * blockDim.x + t;
    const int width = gridDim.x * blockDim.x;
    uint2& counter = state[blockIdx.x];
    const uint2 prev = counter;
    const unsigned e = prev.y ? 0 : prev.x + 1;
#if Q38_COMPACT
    const half2 sent = __float22half2_rn(reinterpret_cast<const float2*>(local)[i]);
    const unsigned payload = __half_as_ushort(sent.x) | (unsigned(__half_as_ushort(sent.y)) << 16);
    float2* const residual = reinterpret_cast<float2*>(x);
    const float2 skip = residual[i];
#else
    const float partial = local[i], skip = x[i];
    const unsigned payload = __float_as_uint(partial);
#endif
    mail += (e & 1) * (2 * width) + i;
    if (e) mail[rank * width] = (Packet(e) << 32) | payload;
    __syncthreads();  // all lanes read the old counter before it changes
    if (!t && !prev.y) {
        counter.x = e;
        if (!e) counter.y = 1;  // wrap: never consume generation zero
    }
    const volatile Packet* src = mail + (1 - rank) * width;
    const Packet start = clock64();
    Packet packet = e ? *src : 0;
#if Q38_COMPACT
    // A faster GPU may be tens of us early. If an entire warp missed,
    // poll ONE packet instead of repeatedly streaming 256 B from host.
    // The probe is only a hint: every lane still checks its own tag below.
    if (__all_sync(0xffffffff, unsigned(packet >> 32) != e)) {
        if (!(t & 31)) {
            do { packet = *src; } while (unsigned(packet >> 32) != e && clock64() - start <= timeout);
        }
        __syncwarp();
    }
#endif
    unsigned spins = 0;
    while (unsigned(packet >> 32) != e) {
        if (!(++spins & 63) && clock64() - start > timeout) {
            atomicExch(&counter.y, e);
            break;
        }
        packet = *src;
    }
    if (!e || unsigned(packet >> 32) != e) {
        const float bad = __uint_as_float(0x7fc00000u);
#if Q38_COMPACT
        residual[i] = make_float2(bad, bad);
#else
        x[i] = bad;
#endif
        return;
    }
#if Q38_COMPACT
    const half2 received = __halves2half2(__ushort_as_half(unsigned(packet)),
                                          __ushort_as_half(unsigned(packet) >> 16));
    // Just as in eager half_link, round BOTH inputs, never the residual.
    const float2 a = __half22float2(rank ? received : sent);
    const float2 b = __half22float2(rank ? sent : received);
    residual[i] = make_float2(__fadd_rn(skip.x, __fadd_rn(a.x, b.x)),
                              __fadd_rn(skip.y, __fadd_rn(a.y, b.y)));
#else
    const float remote = __uint_as_float(unsigned(packet));
    const float sum = rank ? __fadd_rn(remote, partial) : __fadd_rn(partial, remote);
    x[i] = __fadd_rn(skip, sum);
#endif
}

// Two small reductions instead of separate isfinite, max and argmax passes.
// Promote every non-finite logit to +inf so even one bad row fails the step.
struct Best { float score; int token; };

__device__ __forceinline__ Best better(Best a, Best b) {
    return b.score > a.score || (b.score == a.score && b.token < a.token) ? b : a;
}

__device__ __forceinline__ Best warp_best(Best a) {
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        const Best b = {__shfl_down_sync(0xffffffff, a.score, d),
                        __shfl_down_sync(0xffffffff, a.token, d)};
        a = better(a, b);
    }
    return a;
}

__device__ __forceinline__ Best block_best(Best a) {
    __shared__ Best warps[8];
    const int t = threadIdx.x;
    a = warp_best(a);
    if (!(t & 31)) warps[t / 32] = a;
    __syncthreads();
    if (t < 32) a = warp_best(warps[t & 7]);
    return a;
}

extern "C" __global__ void q38_best(const float* logits, int n, int offset, Best* partial) {
    Best a = {-__uint_as_float(0x7f800000u), 0};
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float f = logits[i];
        a = better(a, {isfinite(f) ? f : __uint_as_float(0x7f800000u), offset + i});
    }
    a = block_best(a);
    if (!threadIdx.x) partial[blockIdx.x] = a;
}

extern "C" __global__ void q38_finish(const Best* partial, const uint2* state,
                                      int tiles, unsigned* result) {
    const int t = threadIdx.x;
    if (t < tiles && state[t].y) atomicExch(result + 2, state[t].y);
    const Best winner = block_best(partial[t]);
    if (!t) {
        result[0] = __float_as_uint(winner.score);
        result[1] = winner.token;
    }
}
