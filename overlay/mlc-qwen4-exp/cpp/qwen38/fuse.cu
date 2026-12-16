// SPDX-License-Identifier: Apache-2.0
// Qwen3.8 TP2 specializations. No changes to on-disk GGML blocks.
#include <cuda_fp16.h>

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

__device__ __forceinline__ float cta_sum(float x) {
    __shared__ float scratch[8];
    const int t = threadIdx.x;
    x = warp_sum(x);
    if (!(t & 31)) scratch[t >> 5] = x;
    __syncthreads();
    if (t < 32) {
        x = warp_sum(t < 8 ? scratch[t] : 0.f);
        if (!t) scratch[0] = x;
    }
    __syncthreads();
    return scratch[0];
}

extern "C" __global__ void rms5120(const float* x, const float* w, float* y) {
    const int t = threadIdx.x;
    x += blockIdx.x * 5120;
    y += blockIdx.x * 5120;
    float4 row[5];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        float4 a = reinterpret_cast<const float4*>(x)[j * 256 + t];
        row[j] = a;
        sum += (a.x*a.x + a.y*a.y) + (a.z*a.z + a.w*a.w);
    }
    const float scale = rsqrtf(cta_sum(sum) / 5120.f + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        int i = j * 256 + t;
        float4 a = row[j], b = reinterpret_cast<const float4*>(w)[i];
        reinterpret_cast<float4*>(y)[i] = make_float4(a.x*(b.x*scale), a.y*(b.y*scale),
                                                     a.z*(b.z*scale), a.w*(b.w*scale));
    }
}

extern "C" __global__ void swiglu(float* gate, const float* up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = up[i] * (g / (1.f + expf(-g)));
    }
}

// A single warp per row would leave almost every SM idle for these two
// [24,5120] projections. Each thread block reduces one complete row.
extern "C" __global__ void rates_q8(const float* x, const unsigned char* a,
                                     const unsigned char* b, float* alpha, float* beta) {
    const int row = blockIdx.x % 24, t = threadIdx.x;
    const unsigned char* w = (blockIdx.x < 24 ? a : b) + row * 160 * 34;
    float sum = 0.f;
    #pragma unroll 4
    for (int i = t; i < 5120; i += 256) {
        const unsigned char* p = w + (i >> 5) * 34;
        const float d = __half2float(*reinterpret_cast<const half*>(p));
        sum = fmaf(x[i], d * static_cast<signed char>(p[2 + (i & 31)]), sum);
    }
    sum = cta_sum(sum);
    if (!t) (blockIdx.x < 24 ? alpha : beta)[row] = sum;
}
