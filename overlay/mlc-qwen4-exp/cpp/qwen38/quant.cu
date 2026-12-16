// SPDX-License-Identifier: Apache-2.0
// GGML layouts and IQ4 codebook: llama.cpp (ggml/src/ggml-quants.c,
// ggml/src/ggml-common.h), also used in ../gguf_native/gguf_kernels.cu.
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

// No host ABI or alignment assumptions: a uint8 row can start at any byte.
__device__ __forceinline__ float half_at(const Byte* p) {
    return __half2float(__ushort_as_half(p[0] | (p[1] << 8)));
}

__device__ __forceinline__ int iq4(int index) {
    // {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}
    const unsigned a = index < 8 ? 0xbfad9881u : 0x26190d01u;
    const unsigned b = index < 8 ? 0xf6eaddcfu : 0x71594535u;
    return static_cast<signed char>(__byte_perm(a, b, index & 7));
}

// Q is the GGML type id. Each lane decodes one value in a group of 32.
template<int Q>
__device__ __forceinline__ float weight(const Byte* p, int group, int lane) {
    if constexpr (Q == 8) {  // Q8_0
        return half_at(p) * static_cast<signed char>(p[2 + lane]);
    } else if constexpr (Q == 12 || Q == 13) {  // Q4_K, Q5_K
        const int i = group & 3;
        const int s = p[4 + i], m = p[8 + i], sm = p[12 + i];
        const int scale = group < 4 ? s & 63 : ((s >> 6) << 4) | (sm & 15);
        const int minimum = group < 4 ? m & 63 : ((m >> 6) << 4) | (sm >> 4);
        const int pair = p[(Q == 12 ? 16 : 48) + (group / 2) * 32 + lane];
        int q = (pair >> ((group & 1) * 4)) & 15;
        if constexpr (Q == 13) q |= ((p[16 + lane] >> group) & 1) << 4;
        return half_at(p) * scale * q - half_at(p + 2) * minimum;
    } else if constexpr (Q == 14) {  // Q6_K: two sets of 128, signed scales per 16
        const int low = p[(group / 4) * 64 + (group & 1) * 32 + lane];
        const int high = p[128 + (group / 4) * 32 + lane];
        const int q = ((low >> ((group & 2) * 2)) & 15) |
                      (((high >> ((group & 3) * 2)) & 3) << 4);
        const int scale = static_cast<signed char>(p[192 + group * 2 + lane / 16]);
        return half_at(p + 208) * scale * (q - 32);
    } else {  // IQ4_NL, IQ4_XS: nibbles are 16 columns apart
        static_assert(Q == 20 || Q == 23);
        float d = half_at(p);
        if constexpr (Q == 23) {
            const int low = (p[4 + group / 2] >> (4 * (group & 1))) & 15;
            const int high = (p[2 + group / 4] >> (2 * (group & 3))) & 3;
            d *= (low | (high << 4)) - 32;
        }
        const int pair = p[(Q == 20 ? 2 : 8) + group * 16 + (lane & 15)];
        return d * iq4((pair >> (4 * (lane / 16))) & 15);
    }
}

__device__ __forceinline__ void finish_row(float sum, float* out, int row) {
    #pragma unroll
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (threadIdx.x == 0) out[row] = sum;
}

// Predecoded weights need not have a whole GGML block of columns.
extern "C" __global__ void gemv_fp16(const float* __restrict__ x, const half* __restrict__ w,
                                     float* __restrict__ out, int n, int k) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    w += static_cast<size_t>(row) * k;
    float sum = 0.0f;
    for (int i = threadIdx.x; i < k; i += 32)
        sum = fmaf(x[i], __half2float(w[i]), sum);
    finish_row(sum, out, row);
}

// One warp per output row. Keep FP32 weights in registers, never in a scratch
// matrix: in particular the vocabulary projection needs only its output buffer.
template<int Q, int Groups, int Bytes>
__global__ void gemv(const float* __restrict__ x, const Byte* __restrict__ packed,
                     float* __restrict__ out, int n, int blocks_per_row) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    const int lane = threadIdx.x;
    const Byte* p = packed + static_cast<size_t>(row) * blocks_per_row * Bytes;
    float sum = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b, p += Bytes) {
        #pragma unroll
        for (int g = 0; g < Groups; ++g) {
            sum = fmaf(x[(b * Groups + g) * 32 + lane], weight<Q>(p, g, lane), sum);
        }
    }
    finish_row(sum, out, row);
}

// Process the 8 group headers in parallel instead of decoding all of them
// independently in every lane. Broadcast the resulting FP32 factors. Only
// the order of metadata work changes: each lane still accumulates exactly
// the same columns, in increasing order, as gemv above. The launcher checks
// header alignment and that there are no partial Rows tiles in either kernel.
template<int Q, int Bytes, int Rows>
__global__ void gemv_fast(const float* __restrict__ x, const Byte* __restrict__ packed,
                          float* __restrict__ out, int n, int blocks_per_row) {
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * Rows;
    if (row >= n) return;
    const int lane = threadIdx.x;
    const size_t stride = static_cast<size_t>(blocks_per_row) * Bytes;
    const Byte* p = packed + row * stride;
    constexpr unsigned mask = 0xffffffffu;
    float sum[Rows] = {};
    #pragma unroll 1
    for (int b = 0; b < blocks_per_row; ++b, p += Bytes, x += 256) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const Byte* w = p + r * stride;
            float scale, minimum;
            if constexpr (Q == 14) {
                const int s = static_cast<signed char>(w[192 + (lane & 15)]);
                scale = __half2float(*reinterpret_cast<const half*>(w + 208)) * s;
            } else {
                static_assert(Q == 12 || Q == 13);
                const uint4 h = *reinterpret_cast<const uint4*>(w);
                const int shift = (lane & 3) * 8;
                const int s = (h.y >> shift) & 255, m = (h.z >> shift) & 255;
                const int sm = (h.w >> shift) & 255;
                scale = __half2float(__ushort_as_half(h.x)) *
                        ((lane & 4) ? ((s >> 6) << 4) | (sm & 15) : s & 63);
                minimum = __half2float(__ushort_as_half(h.x >> 16)) *
                          ((lane & 4) ? ((m >> 6) << 4) | (sm >> 4) : m & 63);
            }
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                float value;
                if constexpr (Q == 14) {
                    const int low = w[(g / 4) * 64 + (g & 1) * 32 + lane];
                    const int high = w[128 + (g / 4) * 32 + lane];
                    const int q = ((low >> ((g & 2) * 2)) & 15) |
                                  (((high >> ((g & 3) * 2)) & 3) << 4);
                    value = __shfl_sync(mask, scale, 2 * g + lane / 16) * (q - 32);
                } else {
                    const int pair = w[(Q == 12 ? 16 : 48) + (g / 2) * 32 + lane];
                    int q = (pair >> ((g & 1) * 4)) & 15;
                    if constexpr (Q == 13) q |= ((w[16 + lane] >> g) & 1) << 4;
                    value = __shfl_sync(mask, scale, g) * q - __shfl_sync(mask, minimum, g);
                }
                sum[r] = fmaf(x[g * 32 + lane], value, sum[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) finish_row(sum[r], out, row + r);
}

// IQ4_XS stores columns 16 apart in the same byte. Each half warp reads a
// separate row and keeps the two original lane chains independent until the
// offset-16 step of the reduction. Both half warps replicate the 16 codes.
template<int RowsPerWarp>
__global__ void gemv_iq(const float* __restrict__ x, const Byte* __restrict__ packed,
                        float* __restrict__ out, int n, int blocks_per_row) {
    static_assert(RowsPerWarp % 2 == 0);
    constexpr int Rows = RowsPerWarp / 2;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * RowsPerWarp;
    if (row >= n) return;
    const int lane = threadIdx.x & 15;
    const size_t stride = static_cast<size_t>(blocks_per_row) * 136;
    const Byte* p = packed + (row + threadIdx.x / 16) * stride;
    constexpr unsigned mask = 0xffffffffu;
    const float code = iq4(lane);
    float a[Rows] = {}, b[Rows] = {};
    #pragma unroll 1
    for (int i = 0; i < blocks_per_row; ++i, p += 136, x += 256) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const Byte* w = p + 2 * r * stride;
            const uint2 h = *reinterpret_cast<const uint2*>(w);
            const int j = lane & 7;
            const int lo = (h.y >> (4 * j)) & 15;
            const int hi = (h.x >> (16 + 2 * j)) & 3;
            const float d = __half2float(__ushort_as_half(h.x)) * ((lo | (hi << 4)) - 32);
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                const int pair = w[8 + 16 * g + lane];
                const float s = __shfl_sync(mask, d, g, 16);
                a[r] = fmaf(x[g * 32 + lane], s * __shfl_sync(mask, code, pair & 15), a[r]);
                b[r] = fmaf(x[g * 32 + lane + 16], s * __shfl_sync(mask, code, pair >> 4), b[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = a[r] + b[r];
        #pragma unroll
        for (int d = 8; d; d >>= 1) sum += __shfl_down_sync(mask, sum, d, 16);
        if (lane == 0) out[row + r * 2 + threadIdx.x / 16] = sum;
    }
}

// One warp per GGML block; the matrix can be a contiguous slice of full rows.
template<int Q, int Groups, int Bytes>
__global__ void unpack(const Byte* __restrict__ packed, half* __restrict__ out, size_t count) {
    const size_t b = static_cast<size_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (b >= count) return;
    const int lane = threadIdx.x;
    #pragma unroll
    for (int g = 0; g < Groups; ++g) {
        out[(b * Groups + g) * 32 + lane] = __float2half_rn(weight<Q>(packed + b * Bytes, g, lane));
    }
}
