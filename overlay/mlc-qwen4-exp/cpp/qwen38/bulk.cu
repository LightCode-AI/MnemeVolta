// SPDX-License-Identifier: Apache-2.0
// NVRTC, SM70. Each grid is [6, query tokens in tile, KV heads]. Reorder
// only the queries, never replicate K/V over their six dependent heads.
#include <cuda_fp16.h>

__device__ __forceinline__ int packed_row() {
    return (blockIdx.z * gridDim.y + blockIdx.y) * 6 + blockIdx.x;
}

__device__ __forceinline__ int token_row() {
    return (blockIdx.y * gridDim.z + blockIdx.z) * 6 + blockIdx.x;
}

extern "C" __global__ void bulk_pack(const float *q, half *packed) {
    const int src = token_row() * 256 + threadIdx.x;
    const int dst = packed_row() * 256 + threadIdx.x;
    packed[dst] = __float2half_rn(q[src]);
    packed[dst + 128] = __float2half_rn(q[src + 128]);
}

template<bool Max, int Threads>
__device__ __forceinline__ float reduce(float x, float *warps) {
    #pragma unroll
    for (int d = 16; d; d /= 2) {
        const float y = __shfl_down_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    if (!(threadIdx.x & 31)) warps[threadIdx.x / 32] = x;
    __syncthreads();
    constexpr int N = Threads / 32;
    x = warps[threadIdx.x % N];
    #pragma unroll
    for (int d = N / 2; d; d /= 2) {
        const float y = __shfl_xor_sync(0xffffffff, x, d);
        x = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Hold the entire score row in registers. Statistics are (running maximum,
// running denominator, prior numerator rescale, reciprocal denominator).
// A late tile may be completely masked for some earlier queries: the prior
// maximum still applies and those rows contribute exactly zero new weight.
template<int Threads, int Vectors>
__global__ void bulk_softmax(const float *scores, half2 *weights, float4 *stats,
                             int pitch, int width, int pos, int first) {
    __shared__ float peaks[Threads / 32], sums[Threads / 32];
    constexpr float neg = -3.402823466e38f;
    const int row = packed_row();
    const int valid = min(width, pos + int(blockIdx.y) + 1);
    const float *src = scores + row * pitch;
    half2 *dst = weights + row * (pitch / 2);
    const float4 old = first ? make_float4(neg, 0.f, 0.f, 0.f) : stats[row];
    float peak = old.x;
    float4 x[Vectors];
    #pragma unroll
    for (int i = 0; i < Vectors; ++i) {
        const int j = 4 * (threadIdx.x + i * Threads);
        // Do not read score padding (unwritten by GEMM) on a ragged tail.
        if (j + 3 < valid) {
            x[i] = *reinterpret_cast<const float4 *>(src + j);
        } else {
            x[i] = make_float4(j < valid ? src[j] : neg,
                               j + 1 < valid ? src[j + 1] : neg,
                               j + 2 < valid ? src[j + 2] : neg, neg);
        }
        peak = fmaxf(peak, fmaxf(fmaxf(x[i].x, x[i].y), fmaxf(x[i].z, x[i].w)));
    }
    peak = reduce<true, Threads>(peak, peaks);
    float mass = 0.f;
    #pragma unroll
    for (int i = 0; i < Vectors; ++i) {
        const int j = 4 * (threadIdx.x + i * Threads);
        if (j < width) {
            const float a = __expf(x[i].x - peak);
            const float b = __expf(x[i].y - peak);
            const float c = __expf(x[i].z - peak);
            const float d = __expf(x[i].w - peak);
            mass += (a + b) + (c + d);
            // Power-of-two scaling keeps small weights representable in
            // FP16. Undo via the second GEMM's FP32 alpha, not in the mass.
            constexpr float s = 16384.f;
            dst[j / 2] = __floats2half2_rn(a*s, b*s);
            dst[j / 2 + 1] = __floats2half2_rn(c*s, d*s);
        }
    }
    mass = reduce<false, Threads>(mass, sums);
    if (!threadIdx.x) {
        const float scale = first ? 0.f : __expf(old.x - peak);
        mass += scale * old.y;
        stats[row] = make_float4(peak, mass, scale, 1.f / mass);
    }
}

// The output doubles as the unnormalized FP32 numerator between KV tiles.
// Q/gate is [token, head, 2, 256], not a pair of [token, all heads] arrays.
extern "C" __global__ void bulk_merge(const float *partial, const float4 *stats,
                                      const float *qg, float *out, int first, int last) {
    const int src = packed_row(), dst = token_row();
    const float4 stat = stats[src];
    #pragma unroll
    for (int d = threadIdx.x; d < 256; d += 128) {
        const int idx = dst * 256 + d;
        float y = partial[src * 256 + d];
        if (!first) y += stat.z * out[idx];
        if (last) {
            const float gate = qg[dst * 512 + 256 + d];
            y *= stat.w / (1.f + __expf(-gate));
        }
        out[idx] = y;
    }
}
