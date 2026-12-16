// SPDX-License-Identifier: Apache-2.0
// GGML layouts and IQ4 codebook: quant.cu and ../gguf_native/moe_wmma_v2.cu,
// based on llama.cpp (ggml/src/ggml-quants.c, ggml/src/ggml-common.h).
//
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

// Round once, after the FP32 dequantization. Each store covers four adjacent
// K values in the original GGML order, not four consecutive quant nibbles.
struct alignas(8) Half4 {
    half2 lo, hi;
};

__device__ __forceinline__ Half4 pack4(float a, float b, float c, float d) {
    return {__floats2half2_rn(a, b), __floats2half2_rn(c, d)};
}

extern "C" __global__ void cast_pp(const float4* __restrict__ x, Half4* __restrict__ out,
                                   size_t count) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float4 v = x[i];
        out[i] = pack4(v.x, v.y, v.z, v.w);
    }
}

__device__ __forceinline__ unsigned read16(const Byte* p) {
    return *reinterpret_cast<const unsigned short*>(p);
}

__device__ __forceinline__ float fp16(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

__device__ __forceinline__ int signed8(unsigned bits) {
    return static_cast<signed char>(bits);
}

__device__ __forceinline__ float iq4_code(unsigned q) {
    const unsigned a = q < 8 ? 0xbfad9881u : 0x26190d01u;
    const unsigned b = q < 8 ? 0xf6eaddcfu : 0x71594535u;
    return signed8(__byte_perm(a, b, q & 7));
}

// The launcher checks the base alignment; each block stride preserves it.
// A warp processes one K block (four short blocks for Q8_0 and IQ4_NL).
template<int Q, int Bytes>
__global__ void unpack_pp(const Byte* __restrict__ packed, half* __restrict__ out, size_t count) {
    constexpr int Lanes = (Q == 8 || Q == 20) ? 8 : 32;
    constexpr int Values = Lanes == 8 ? 32 : 256;
    const size_t b = static_cast<size_t>(blockIdx.x) * (blockDim.x / Lanes) + threadIdx.x / Lanes;
    if (b >= count) return;
    const int lane = threadIdx.x % Lanes;
    const Byte* p = packed + b * Bytes;
    half* dst = out + b * Values;

    if constexpr (Q == 12 || Q == 13) {  // Q4_K / Q5_K
        // Eight lanes share a pair of group headers and read 32 payload bytes.
        const int pair = lane / 8, col = (lane & 7) * 4;
        const uint4 h = *reinterpret_cast<const uint4*>(p);
        const unsigned lo = reinterpret_cast<const unsigned*>(p + (Q == 12 ? 16 : 48))[lane];
        const unsigned hi = Q == 13 ? *reinterpret_cast<const unsigned*>(p + 16 + col)
                                      >> (2 * pair) : 0;
        const int shift = (pair & 1) * 16;
        const unsigned s = h.y >> shift, m = h.z >> shift, t = h.w >> shift;
        const unsigned sc = pair < 2 ? s & 0x3f3f : ((s >> 2) & 0x3030) | (t & 0x0f0f);
        const unsigned mn = pair < 2 ? m & 0x3f3f : ((m >> 2) & 0x3030) | ((t >> 4) & 0x0f0f);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float d = fp16(h.x) * int((sc >> (8 * j)) & 63);
            const float dm = fp16(h.x >> 16) * int((mn >> (8 * j)) & 63);
            const unsigned qs = ((lo >> (4 * j)) & 0x0f0f0f0fu) | (((hi >> j) & 0x01010101u) << 4);
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = d * int((qs >> (8 * i)) & 31) - dm;
            *reinterpret_cast<Half4*>(dst + pair * 64 + j * 32 + col) = pack4(v[0], v[1], v[2], v[3]);
        }
    } else if constexpr (Q == 23) {  // IQ4_XS
        const int g = lane / 4, col = (lane & 3) * 4;
        const uint2 h = *reinterpret_cast<const uint2*>(p);
        const unsigned qs = reinterpret_cast<const unsigned*>(p + 8)[lane];
        const unsigned lo = (h.y >> (4 * g)) & 15, hi = (h.x >> (16 + 2 * g)) & 3;
        const float d = fp16(h.x) * (int(lo | (hi << 4)) - 32);
        // This specialization never exits a partial warp. Load the codebook
        // once into registers, then shuffle instead of branching per weight.
        const float code = iq4_code(lane & 15);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = (qs >> (8 * i + 4 * j)) & 15;
                v[i] = d * __shfl_sync(0xffffffffu, code, q);
            }
            *reinterpret_cast<Half4*>(dst + g * 32 + j * 16 + col) = pack4(v[0], v[1], v[2], v[3]);
        }
    } else if constexpr (Q == 14) {  // Q6_K, 210-byte stride: only 2-byte aligned
        const int part = lane / 16, col = (lane & 15) * 2;
        const float d = fp16(read16(p + 208));
        const unsigned hi = read16(p + 128 + part * 32 + col);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned lo = read16(p + part * 64 + (j & 1) * 32 + col);
            const float s = d * signed8(p[192 + part * 8 + 2 * j + col / 16]);
            const unsigned qs = ((lo >> ((j / 2) * 4)) & 0x0f0f) | (((hi >> (2 * j)) & 0x0303) << 4);
            *reinterpret_cast<half2*>(dst + part * 128 + j * 32 + col) =
                __floats2half2_rn(s * (int(qs & 63) - 32), s * (int(qs >> 8) - 32));
        }
    } else if constexpr (Q == 8) {  // Q8_0
        const float d = fp16(read16(p));
        const unsigned a = read16(p + 2 + lane * 4), b1 = read16(p + 4 + lane * 4);
        reinterpret_cast<Half4*>(dst)[lane] =
            pack4(d * signed8(a), d * signed8(a >> 8), d * signed8(b1), d * signed8(b1 >> 8));
    } else {
        static_assert(Q == 20);  // IQ4_NL
        const float d = fp16(read16(p));
        const unsigned qs = read16(p + 2 + lane * 2);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const unsigned q = qs >> (4 * j);
            *reinterpret_cast<half2*>(dst + j * 16 + lane * 2) =
                __floats2half2_rn(d * iq4_code(q & 15), d * iq4_code((q >> 8) & 15));
        }
    }
}
