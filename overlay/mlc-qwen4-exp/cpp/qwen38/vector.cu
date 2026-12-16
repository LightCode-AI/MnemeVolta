// SPDX-License-Identifier: Apache-2.0
// GGML layouts and IQ4 table from quant.cu (llama.cpp / ggml).
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <cuda_fp16.h>

using Byte = unsigned char;
constexpr unsigned FULL = 0xffffffffu;
constexpr unsigned NIBBLES = 0x0f0f0f0fu;

__device__ __forceinline__ float fp16(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// Q6_K is 210 bytes: even a correctly aligned matrix alternates between
// 4-byte and 2-byte alignment. Never issue an unaligned word load.
__device__ __forceinline__ unsigned word2(const Byte* p) {
    const auto a = reinterpret_cast<const unsigned short*>(p);
    return a[0] | (unsigned(a[1]) << 16);
}

__device__ __forceinline__ float iq_code(int i) {
    const unsigned a = i < 8 ? 0xbfad9881u : 0x26190d01u;
    const unsigned b = i < 8 ? 0xf6eaddcfu : 0x71594535u;
    return static_cast<signed char>(__byte_perm(a, b, i & 7));
}

// Each lane handles four adjacent bytes: four low and four high columns.
// This is one coalesced 128-byte payload load per warp and GGML block.
// Accumulate partial dot products before applying the scale; in particular
// the asymmetric Q4_K/Q5_K correction is -minimum * sum(x), not per weight.
struct F32 {
    float4 v;

    __device__ __forceinline__ float sum() const {
        return (v.x + v.y) + (v.z + v.w);
    }

    template<int Q>
    __device__ __forceinline__ static float4 decode(unsigned q, float code) {
        float a, b, c, d;
        if constexpr (Q == 23) {
            a = __shfl_sync(FULL, code, q & 15);
            b = __shfl_sync(FULL, code, (q >> 8) & 15);
            c = __shfl_sync(FULL, code, (q >> 16) & 15);
            d = __shfl_sync(FULL, code, q >> 24);
        } else {
            constexpr int zero = Q == 14 ? 32 : 0;
            a = int(q & 255) - zero;
            b = int((q >> 8) & 255) - zero;
            c = int((q >> 16) & 255) - zero;
            d = int(q >> 24) - zero;
        }
        return make_float4(a, b, c, d);
    }

    __device__ __forceinline__ float dot4(float4 w) const {
        // NVRTC can contract a different product when this expression is
        // inlined for one vs four rows. Pin both FMAs and the final addition.
        return __fadd_rn(__fmaf_rn(w.x, v.x, __fmul_rn(w.y, v.y)),
                         __fmaf_rn(w.z, v.z, __fmul_rn(w.w, v.w)));
    }

    template<int Q>
    __device__ __forceinline__ float dot(unsigned q, float code) const {
        return dot4(decode<Q>(q, code));
    }
};

// Optional Q8_1-style activations: 32 signed bytes per scale, with FP32
// scales instead of half. Compute each partial sum directly from the bytes.
// Store the K/4 words followed by K/32 scales, both contiguous and aligned.
extern "C" __global__ void quantize_x(const float* __restrict__ x,
                                     int* __restrict__ dst, int groups) {
    const int g = blockIdx.x * blockDim.y + threadIdx.y;
    if (g >= groups) return;
    const int lane = threadIdx.x;
    const float value = x[32 * g + lane];
    float a = fabsf(value);
    #pragma unroll
    for (int i = 16; i; i >>= 1)
        a = fmaxf(a, __shfl_xor_sync(FULL, a, i));
    const float d = a * (1.0f / 127.0f);
    const int q = d > 0.0f ? __float2int_rn(value / d) : 0;
    reinterpret_cast<signed char*>(dst)[32 * g + lane] = static_cast<signed char>(q);
    if (!lane) dst[8 * groups + g] = __float_as_int(d);
}

struct Q8 {
    int v;
    float d;

    __device__ __forceinline__ int dot4(int a) const {
        int r;
        asm("dp4a.s32.s32 %0, %1, %2, 0;" : "=r"(r) : "r"(a), "r"(v));
        return r;
    }

    __device__ __forceinline__ float sum() const {
        return d * dot4(0x01010101);
    }

    template<int Q>
    __device__ __forceinline__ float dot(unsigned q, float code) const {
        if constexpr (Q == 23) {
            // Two 8-byte table lookups, then select with the nibble sign bit.
            // __byte_perm ignores bit 3 in each selector. Raw PRMT in the
            // last instruction replicates bit 7 of each source byte instead.
            const unsigned selectors = (q & 7) | ((q >> 4) & 0x70) |
                                       ((q >> 8) & 0x700) | ((q >> 12) & 0x7000);
            const unsigned lo = __byte_perm(0xbfad9881u, 0xf6eaddcfu, selectors);
            const unsigned hi = __byte_perm(0x26190d01u, 0x71594535u, selectors);
            unsigned mask;
            asm("prmt.b32 %0, %1, %1, 0xba98;" : "=r"(mask) : "r"(q << 4));
            q = (lo & ~mask) | (hi & mask);
        } else if constexpr (Q == 14) {
            // Each byte is in [0,63]; prevent cross-byte borrows before
            // translating by -32 and extending bit 5 to signed int8.
            q = ((q | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        return d * dot4(static_cast<int>(q));
    }
};

template<bool Integer>
__device__ __forceinline__ auto activation(const void* x, int i, int blocks) {
    if constexpr (Integer) {
        const int* p = static_cast<const int*>(x);
        return Q8{p[i / 4], __int_as_float(p[64 * blocks + i / 32])};
    } else {
        return F32{static_cast<const float4*>(x)[i / 4]};
    }
}

// One warp per row, independent accumulation chains for the two planes.
// Q4/5: lane octets own consecutive pairs of 32-column scale groups.
// Q6: octets cover groups (0,2), (1,3), (4,6), (5,7), scales per 16.
// IQ4_XS: lane quartets each own a 32-column group, nibbles 16 apart.
// V100 TP2 sweep: unroll K by 4/8/1/8 for Q4_K/Q5_K/Q6_K/IQ4_XS.
// The Q6_K header loads need more registers. Do not change the DP4A path.
template<int Q, int Bytes, bool Integer, int Unroll = Integer ? 2 : (Q == 14 ? 1 : Q == 12 ? 4 : 8)>
__global__ void vector_gemv(const void* __restrict__ x, const Byte* __restrict__ packed,
                            float* __restrict__ out, int n, int blocks) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    const int lane = threadIdx.x, octet = lane >> 3;
    constexpr int gap = Q == 23 ? 16 : Q == 14 ? 64 : 32;
    const int g = Q == 23 ? lane / 4 : Q == 14 ? (octet & 1) + 4 * (octet / 2) : 2 * octet;
    const int j = 4 * (lane & (Q == 23 ? 3 : 7));
    const float code = Q == 23 && !Integer ? iq_code(lane & 15) : 0.0f;
    const Byte* w = packed + static_cast<size_t>(row) * blocks * Bytes;
    float s0 = 0.0f, s1 = 0.0f;
    #pragma unroll Unroll
    for (int b = 0; b < blocks; ++b, w += Bytes) {
        const int i = 256 * b + 32 * g + j;
        const auto x0 = activation<Integer>(x, i, blocks);
        const auto x1 = activation<Integer>(x, i + gap, blocks);
        unsigned q0, q1;
        float d0, d1;
        if constexpr (Q == 12 || Q == 13) {
            const uint4 h = *reinterpret_cast<const uint4*>(w);
            const int shift = 16 * (octet & 1);
            const unsigned sc = h.y >> shift, mn = h.z >> shift, sm = h.w >> shift;
            const unsigned scales = octet < 2 ? sc & 0x3f3f :
                                    ((sc >> 2) & 0x3030) | (sm & 0x0f0f);
            const unsigned mins = octet < 2 ? mn & 0x3f3f :
                                  ((mn >> 2) & 0x3030) | ((sm >> 4) & 0x0f0f);
            const float d = fp16(h.x), dm = fp16(h.x >> 16);
            d0 = d * int(scales & 255);
            d1 = d * int(scales >> 8);
            s0 = fmaf(-dm * int(mins & 255), x0.sum(), s0);
            s1 = fmaf(-dm * int(mins >> 8), x1.sum(), s1);
            const unsigned p = reinterpret_cast<const unsigned*>(w + (Q == 12 ? 16 : 48))[lane];
            q0 = p & NIBBLES;
            q1 = (p >> 4) & NIBBLES;
            if constexpr (Q == 13) {
                const unsigned hi = reinterpret_cast<const unsigned*>(w + 16)[lane & 7] >> g;
                q0 |= (hi & 0x01010101u) << 4;
                q1 |= (hi & 0x02020202u) << 3;
            }
        } else if constexpr (Q == 14) {
            const unsigned p = word2(w + 4 * lane);
            const unsigned hi = word2(w + 128 + 32 * (g / 4) + j) >> (2 * (g & 1));
            q0 = (p & NIBBLES) | ((hi & 0x03030303u) << 4);
            q1 = ((p >> 4) & NIBBLES) | (hi & 0x30303030u);
            const auto sc = reinterpret_cast<const signed char*>(w + 192) + 2 * g + j / 16;
            const float d = __half2float(*reinterpret_cast<const half*>(w + 208));
            d0 = d * sc[0];
            d1 = d * sc[4];
        } else {
            static_assert(Q == 23);
            const uint2 h = *reinterpret_cast<const uint2*>(w);
            const unsigned p = reinterpret_cast<const unsigned*>(w + 8)[lane];
            q0 = p & NIBBLES;
            q1 = (p >> 4) & NIBBLES;
            const int lo = (h.y >> (4 * g)) & 15;
            const int hi = (h.x >> (16 + 2 * g)) & 3;
            d0 = d1 = fp16(h.x) * ((lo | (hi << 4)) - 32);
        }
        s0 = fmaf(d0, x0.template dot<Q>(q0, code), s0);
        s1 = fmaf(d1, x1.template dot<Q>(q1, code), s1);
    }
    float sum = s0 + s1;
    #pragma unroll
    for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(FULL, sum, i);
    if (!lane) out[row] = sum;
}
