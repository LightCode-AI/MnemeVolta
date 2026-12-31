// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
#include "exchange.cuh"
#include "decode.cuh"
#include "norm.cuh"
namespace mneme::gemma4 {
constexpr int Wires = 2 * H * MaxBatch;
__global__ void advance(unsigned *epoch, int *error) {
    if (*epoch >= 0xffffff00u) *error = 1;
    *epoch += 64;
}
// Two alternating phases prevent a writer overtaking the last reader. Each
// 64-bit aligned mapped packet contains its own generation and two FP16 addends.
__global__ void exchange(volatile Packet *wire, int rank, unsigned *epoch, int step, float *x, int *fault) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned seq = *epoch + step;
    unsigned a = pack_pair(reinterpret_cast<float2 *>(x)[i]);
    auto p = wire + 2 * (seq & 1) * Wires + i;
    p[rank * Wires] = (Packet(seq) << 32) | a;
    auto q = p + (1 - rank) * Wires;
    Packet b = *q;
    auto start = clock64();
    int spin = 0;
    while (unsigned(b >> 32) != seq) {
        if ((++spin & 63) == 0 &&
            (*reinterpret_cast<volatile int *>(fault) || clock64() - start > 500000000ull)) {
            atomicExch(fault, 1);
            return;
        }
        b = *q;
    }
    reinterpret_cast<float2 *>(x)[i] = sum_pair(unsigned(b), a);
}
template <int Width> __global__ void activate(const float *in, half *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = i + (i / Width) * Width;
    out[i] = f2h(gelu(in[j]) * in[j + Width]);
}
inline void dense(Rank &r, const half *x, const half *w, float *y, int rows, int n, int k) {
    const float one = 1, zero = 0;
    if (rows == 1)
        project<1>(r, x, w, y, n, k);
    else if (rows == 2)
        project<2>(r, x, w, y, n, k);
    else if (rows == 4)
        project<4>(r, x, w, y, n, k);
    else if (rows == 8)
        project<8>(r, x, w, y, n, k);
    else if (rows < 8) {
        int done = 0;
        if (rows >= 4) {
            project<4>(r, x, w, y, n, k);
            done = 4;
        }
        if (rows - done >= 2) {
            project<2>(r, x + k * done, w, y + n * done, n, k);
            done += 2;
        }
        if (rows > done) project<1>(r, x + k * done, w, y + n * done, n, k);
    } else
        MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, w, CUDA_R_16F, k, x, CUDA_R_16F,
                              k, &zero, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
__global__ void router_mv(const float *x, const float *w, float *y) {
    int lane = threadIdx.x % 32, id = blockIdx.x * 4 + threadIdx.x / 32, b = blockIdx.y;
    float s = 0;
#pragma unroll 2
    for (int i = lane; i < H / 4; i += 32) {
        float4 a = reinterpret_cast<const float4 *>(x)[b * (H / 4) + i];
        float4 t = reinterpret_cast<const float4 *>(w)[id * (H / 4) + i];
        s += a.x * t.x + a.y * t.y + a.z * t.z + a.w * t.w;
    }
    s = warp_sum(s);
    if (!lane) y[b * E + id] = s;
}
__global__ void top8(const float *logits, const float *down_scale, int *route, float *prob) {
    int b = blockIdx.x, lane = threadIdx.x;
    float a[4], p[8];
    int ids[8];
#pragma unroll
    for (int i = 0; i < 4; i++)
        a[i] = logits[b * E + i * 32 + lane];
    float sum = 0, base = 0;
#pragma unroll
    for (int j = 0; j < R; j++) {
        float best = a[0];
        int best_i = 0;
#pragma unroll
        for (int i = 1; i < 4; i++) {
            if (a[i] > best) {
                best = a[i];
                best_i = i;
            }
        }
        float mx = warp_max(best);
        int key = best == mx ? best_i * 32 + lane : 128;
        for (int z = 16; z; z >>= 1)
            key = min(key, __shfl_xor_sync(All, key, z));
        key = min(127, key);
        ids[j] = key;
#pragma unroll
        for (int i = 0; i < 4; i++)
            if (key == 32 * i + lane) a[i] = -CUDART_INF_F;
        if (!j) base = mx;
        p[j] = __expf(mx - base);
        sum += p[j];
    }
#pragma unroll
    for (int j = 0; j < R; j++)
        if (lane == j) {
            route[b * R + j] = ids[j];
            prob[b * R + j] = (p[j] / sum) * down_scale[ids[j]];
        }
}
__global__ void merge_routes(const float *values, const float *prob, float *out, int len) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= len * H) return;
    int row = idx / H, col = idx % H;
    float sum = 0;
#pragma unroll
    for (int e = 0; e < R; e++)
        sum += values[(row * R + e) * H + col] * prob[row * R + e];
    out[idx] = sum;
}
template <bool Final> __global__ void best(const float *logits, float2 *choices, int rank, int *fault) {
    __shared__ float vals[8];
    __shared__ int idx[8];
    int t = threadIdx.x, b = blockIdx.y;
    float mx = -CUDART_INF_F;
    int key = V;
    for (int i = blockIdx.x * 256 + t; i < (Final ? 128 : V / 2); i += gridDim.x * 256) {
        float f;
        int k;
        if constexpr (Final) {
            float2 a = choices[b * 128 + i];
            f = a.x;
            k = __float_as_int(a.y);
        } else {
            f = logits[b * (V / 2) + i];
            k = rank * (V / 2) + i;
            if (!isfinite(f)) atomicExch(fault, 2);
        }
        if (f > mx || (f == mx && k < key)) {
            mx = f;
            key = k;
        }
    }
    for (int s = 0; s < 2; s++) {
        for (int i = 16; i; i >>= 1) {
            float f = __shfl_xor_sync(All, mx, i);
            int j = __shfl_xor_sync(All, key, i);
            if (f > mx || (f == mx && j < key)) {
                mx = f;
                key = j;
            }
        }
        if (!s) {
            if (t % 32 == 0) {
                vals[t / 32] = mx;
                idx[t / 32] = key;
            }
            __syncthreads();
            if (t >= 32) return;
            mx = t < 8 ? vals[t] : -CUDART_INF_F;
            key = t < 8 ? idx[t] : V;
        }
    }
    if (!t) choices[b * 128 + blockIdx.x] = make_float2(mx, __int_as_float(key));
}
} // namespace mneme::gemma4
