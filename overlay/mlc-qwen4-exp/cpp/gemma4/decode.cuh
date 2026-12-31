// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
#include <math_constants.h>
namespace mneme::gemma4 {
template <int D, int S>
__global__ void attn_slice(const half *__restrict__ q, KV kv, const Params *p, float *partial, float2 *segments,
                           int pieces) {
    constexpr int NK = D == 512 ? 1 : 4;
    constexpr int B = 256, Group = D / 8, Warps = B / 32;
    int row = blockIdx.y, h = row % Heads, slot = p->slot[row / Heads], pos = p->pos[row / Heads];
    int lo = (D == 512 ? 0 : max(0, pos + 1 - Window)) + blockIdx.x * S;
    int block = row * pieces + blockIdx.x, t = threadIdx.x;
    if (lo > pos) {
        if (!t) segments[block] = make_float2(-CUDART_INF_F, 0.f);
        return;
    }
    size_t base = (size_t(slot) * NK + h / (Heads / NK)) * kv.stride * D;
    __shared__ float score[S], sm[Warps], corr[S];
    const int count = min(pos + 1 - lo, S);
    auto kptr = reinterpret_cast<const uint4 *>(kv.k + base);
    const int lane = t % 32, warp = t / 32;
    uint4 x[D / 256];
#pragma unroll
    for (int u = 0; u < D / 256; u++)
        x[u] = reinterpret_cast<const uint4 *>(q + row * D)[lane + u * 32];
#pragma unroll 4
    for (int i = warp; i < S; i += Warps) {
        int k = D == 512 ? lo + i : (lo + i) & (Ring - 1);
        float a = 0;
        if (i < count) {
            uint4 keys[D / 256];
#pragma unroll
            for (int u = 0; u < D / 256; u++)
                keys[u] = kptr[k * Group + lane + u * 32];
            float y[4] = {};
#pragma unroll
            for (int u = 0; u < D / 256; u++)
#pragma unroll
                for (int j = 0; j < 8; j++)
                    y[j % 4] = fmaf(h2f(reinterpret_cast<half *>(&x[u])[j]),
                                    h2f(reinterpret_cast<half *>(&keys[u])[j]), y[j % 4]);
            a = warp_sum((y[0] + y[1]) + (y[2] + y[3]));
        }
        if (!lane) score[i] = i < count ? a : -CUDART_INF_F;
    }
    __syncthreads();
    float a = t < S ? score[t] : -CUDART_INF_F;
    float mx = warp_max(a);
    if (!lane) sm[warp] = mx;
    __syncthreads();
    mx = warp_max(lane < Warps ? sm[lane] : -CUDART_INF_F);
    __syncthreads();
    a = __expf(a - mx);
    if (t < S) corr[t] = a;
    float z = reduce<B>(a, sm);
    if (t == 0) segments[block] = make_float2(mx, z);
    // Each group accumulates disjoint token stripes, then merges within the CTA.
    constexpr int Ways = 2048 / D;
    auto vp = reinterpret_cast<const uint4 *>(kv.v + base);
    float accum[8] = {};
#pragma unroll 4
    for (int i = t / Group; i < S; i += Ways) {
        if (i < count) {
            int k = D == 512 ? lo + i : (lo + i) & (Ring - 1);
            uint4 v = vp[k * Group + t % Group];
#pragma unroll
            for (int j = 0; j < 8; j++)
                accum[j] = fmaf(corr[i], h2f(reinterpret_cast<half *>(&v)[j]), accum[j]);
        }
    }
    __shared__ float parts[Ways][D];
#pragma unroll
    for (int j = 0; j < 8; j += 4)
        *reinterpret_cast<float4 *>(&parts[t / Group][8 * (t % Group) + j]) =
            make_float4(accum[j], accum[j + 1], accum[j + 2], accum[j + 3]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < D; j += B) {
        float sum = 0;
#pragma unroll
        for (int u = 0; u < Ways; u++)
            sum += parts[u][t + j];
        partial[block * D + t + j] = sum;
    }
}
// Compute 4 independent pairwise FP32 accumulation chains with a fully static K.
template <int K, int B, int T = 128>
__global__ void project_token(const half *__restrict__ x, const half *__restrict__ mat, float *__restrict__ out,
                              int n) {
    constexpr int Batches = K / 256, Left = K % 256;
    int t = threadIdx.x, lane = t % 32, row = blockIdx.x * (T / 32) + t / 32;
    if (row >= n) return;
    float acc[B][4] = {};
    const uint4 *w = reinterpret_cast<const uint4 *>(mat + row * K);
#pragma unroll 4
    for (int s = 0; s < Batches + (Left != 0); s++) {
        int i = s * 32 + lane;
        if (Left && i >= K / 8) break;
        uint4 q = w[i];
#pragma unroll
        for (int j = 0; j < B; j++) {
            uint4 a = reinterpret_cast<const uint4 *>(x + j * K)[i];
#pragma unroll
            for (int k = 0; k < 8; k++)
                acc[j][k % 4] = fmaf(h2f(reinterpret_cast<half *>(&q)[k]), h2f(reinterpret_cast<half *>(&a)[k]),
                                     acc[j][k % 4]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; j++) {
        float v = warp_sum((acc[j][0] + acc[j][1]) + (acc[j][2] + acc[j][3]));
        if (!lane) out[j * n + row] = v;
    }
}
template <int B> inline void project(Rank &r, const half *x, const half *w, float *y, int n, int k) {
    switch (k) {
    case H:
        project_token<H, B><<<divup(n, 4), 128, 0, r.stream>>>(x, w, y, n);
        break;
    case 2048:
        project_token<2048, B><<<divup(n, 4), 128, 0, r.stream>>>(x, w, y, n);
        break;
    case 4096:
        project_token<4096, B><<<divup(n, 4), 128, 0, r.stream>>>(x, w, y, n);
        break;
    case F:
        project_token<F, B><<<divup(n, 4), 128, 0, r.stream>>>(x, w, y, n);
        break;
    default:
        throw std::runtime_error("unexpected decode shape");
    }
}
} // namespace mneme::gemma4
