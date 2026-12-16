// SPDX-License-Identifier: Apache-2.0
// B3/B6 TP2 verifier only. As in graph.cu, mapped host memory must preserve
// naturally aligned 8-byte PCIe transactions. Each word carries its own tag.
#include <cuda_fp16.h>
using Packet = unsigned long long;

__device__ __forceinline__ unsigned hpair(float2 value) {
    const half2 pair = __float22half2_rn(value);
    return __half_as_ushort(pair.x) | (unsigned(__half_as_ushort(pair.y)) << 16);
}

__device__ __forceinline__ float2 from_pair(unsigned u) {
    return __half22float2(__halves2half2(__ushort_as_half(u), __ushort_as_half(u >> 16)));
}

__device__ __forceinline__ float2 combine(float2 skip, unsigned a, unsigned b) {
    const float2 x = from_pair(a), y = from_pair(b);
    return make_float2(__fadd_rn(skip.x, __fadd_rn(x.x, y.x)),
                       __fadd_rn(skip.y, __fadd_rn(x.y, y.y)));
}

extern "C" __global__ void verify_triple(volatile Packet* mail, int rank, const float2* local,
                                         float2* residual, uint2* state, Packet timeout) {
    if (!timeout) return;  // unpaired warmup
    const int t = threadIdx.x, i = blockIdx.x * blockDim.x + t, w = gridDim.x * blockDim.x;
    uint2& counter = state[blockIdx.x];
    const uint2 prev = counter;
    const unsigned e = prev.y ? 0 : prev.x + 1;
    const unsigned a = hpair(local[i]), b = hpair(local[w+i]), c = hpair(local[2*w+i]);
    const float2 x = residual[i], y = residual[w+i], z = residual[2*w+i];

    // Ordered kernels: sending e+1 requires consuming e, so while waiting
    // for e this page can only hold e-2, e or the initial zeros. Remap low
    // tag zero to 1 on the even page (where an odd tag is otherwise unused).
    // Never reset mail or counters independently, even across target resets.
    const unsigned low = e & 65535u, key = (e && !low) ? 1u : low;
    const Packet tag = Packet(key) << 48;
    mail += (e & 1) * (4*w) + i;
    volatile Packet* const dst = mail + rank * (2*w);
    const volatile Packet* const src = mail + (1-rank) * (2*w);
    if (e) {
        // Split the middle half2 across two contiguous three-half planes.
        dst[0] = tag | Packet(a) | (Packet(b & 65535u) << 32);
        dst[w] = tag | Packet(c) | (Packet(b >> 16) << 32);
    }
    __syncthreads();  // every lane has read the previous counter
    if (!t && !prev.y) {
        counter.x = e;
        if (!e) counter.y = 1;  // full uint32 overflow: fail closed
    }

    const Packet start = clock64();
    Packet u = e ? src[0] : 0, v = e ? src[w] : 0;
    unsigned spins = 0;
    while ((u >> 48) != key || (v >> 48) != key) {
        if (!(++spins & 31) && clock64() - start > timeout) {
            atomicExch(&counter.y, e);
            break;
        }
        if ((u >> 48) != key) u = src[0];
        if ((v >> 48) != key) v = src[w];
    }
    if (!e || (u >> 48) != key || (v >> 48) != key) {
        const float bad = __uint_as_float(0x7fc00000u);
        residual[i] = residual[w+i] = residual[2*w+i] = make_float2(bad, bad);
        return;
    }
    const unsigned p = unsigned(u), r = unsigned(v);
    const unsigned q = unsigned((u >> 32) & 65535u) | (unsigned(v >> 32) << 16);
    residual[i] = combine(x, rank ? p : a, rank ? a : p);
    residual[w+i] = combine(y, rank ? q : b, rank ? b : q);
    residual[2*w+i] = combine(z, rank ? r : c, rank ? c : r);
}
