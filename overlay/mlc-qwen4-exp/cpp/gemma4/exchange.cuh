// SPDX-License-Identifier: Apache-2.0
// Adapted from MnemeVolta's gguf_native/tp2_exchange.cu. Variable FP32
// inputs, FP16 wire and FP32 output. No CUDA peer access required.
#pragma once
#include "gemma4.cuh"
namespace mneme::gemma4 {
constexpr int Groups = 2 * H * Chunk / 8;
constexpr int Stripe = 2048;
struct Mail {
    uint4 payload[2][2][Groups];
    unsigned generation[2][2][(Groups + Stripe - 1) / Stripe];
};
DEV void publish(unsigned *dest, unsigned u) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(dest), "r"(u) : "memory");
}
DEV unsigned observe(const unsigned *src) {
    unsigned u;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(u) : "l"(src) : "memory");
    return u;
}
DEV uint4 read_host(const uint4 *p) {
    uint4 x;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(x.x), "=r"(x.y), "=r"(x.z), "=r"(x.w)
                 : "l"(p)
                 : "memory");
    return x;
}
DEV unsigned pack_pair(float2 f) {
    half2 h = __floats2half2_rn(f.x, f.y);
    return __half_as_ushort(h.x) | (unsigned(__half_as_ushort(h.y)) << 16);
}
DEV float2 unpack_pair(unsigned h) {
    return make_float2(h2f(__ushort_as_half(h)), h2f(__ushort_as_half(h >> 16)));
}
DEV float2 sum_pair(unsigned a, unsigned b) {
    float2 x = unpack_pair(a), y = unpack_pair(b);
    return make_float2(x.x + y.x, x.y + y.y);
}
__global__ void stage_sum(Mail *io, int rank, unsigned epoch, int *error, const float2 *in, float2 *out,
                          int groups) {
    int t = threadIdx.x % 256, pg = epoch & 1;
    __shared__ int valid;
    int stripes = (groups + Stripe - 1) / Stripe;
    if (threadIdx.x < 256) {
        for (int s = blockIdx.x; s < stripes; s += gridDim.x) {
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int i = s * Stripe + j * 256 + t;
                if (i < groups) {
                    const float2 *q = in + 4 * i;
                    io->payload[rank][pg][i] =
                        make_uint4(pack_pair(q[0]), pack_pair(q[1]), pack_pair(q[2]), pack_pair(q[3]));
                }
            }
            asm volatile("barrier.sync 1, 256;" ::: "memory");
            if (!t) publish(io->generation[rank][pg] + s, epoch);
        }
    } else {
        for (int s = blockIdx.x; s < stripes; s += gridDim.x) {
            if (!t) {
                valid = 1;
                auto start = clock64();
                while (observe(io->generation[1 - rank][pg] + s) != epoch) {
                    if (atomicAdd(error, 0) || clock64() - start > 1000000000ull) {
                        valid = 0;
                        atomicExch(error, 3);
                        break;
                    }
                }
            }
            asm volatile("barrier.sync 2, 256;" ::: "memory");
            bool good = valid != 0;
            asm volatile("barrier.sync 2, 256;" ::: "memory");
            if (!good) return;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                int i = s * Stripe + j * 256 + t;
                if (i < groups) {
                    uint4 msg = read_host(&io->payload[1 - rank][pg][i]);
                    const float2 *q = in + 4 * i;
                    float2 *o = out + 4 * i;
                    o[0] = sum_pair(msg.x, pack_pair(q[0]));
                    o[1] = sum_pair(msg.y, pack_pair(q[1]));
                    o[2] = sum_pair(msg.z, pack_pair(q[2]));
                    o[3] = sum_pair(msg.w, pack_pair(q[3]));
                }
            }
        }
    }
}
} // namespace mneme::gemma4
