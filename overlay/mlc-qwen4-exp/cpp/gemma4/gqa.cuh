// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
#include <math_constants.h>
namespace mneme::gemma4 {
// Eight rank-local global queries share one KV head. For SM70 the
// 8x32x16 WMMA shape computes all eight dot products with one load of K.
constexpr int PackedStride = 512 + 16;
constexpr int PackedShared = 64 * PackedStride * sizeof(half);

// A binary16 number in [1024, 2048) has unit spacing. Put the nibbles
// directly in the mantissas, then subtract the bias in parallel. This
// preserves the same rounded values as FP32 dequantization and FP16 storage.
DEV half2 unpack_pair4(unsigned byte, half scale) {
    unsigned bits = 0x64006400u | (byte & 15u) | ((byte & 0xf0u) << 12);
    half2 x = __halves2half2(__ushort_as_half(bits), __ushort_as_half(bits >> 16));
    return __hmul2(__hsub2(x, __float2half2_rn(1032.f)), __half2half2(scale));
}
DEV unsigned unpack_bits(unsigned q, half scale) {
    half2 u = unpack_pair4(q, scale);
    return __half_as_ushort(u.x) | (unsigned(__half_as_ushort(u.y)) << 16);
}
// Read four bytes per thread and write eight consecutive components.
// Padding separates the banks used by adjacent WMMA rows on Volta.
template <int T> DEV void unpack_plane(const QBlock *src, half *out, int t) {
    int j = t % 64;
#pragma unroll 4
    for (int i = t / 64; i < T; i += 4) {
        unsigned w = reinterpret_cast<const unsigned *>(src[i].q)[j];
        half d = src[i].d[j / 4];
        reinterpret_cast<uint4 *>(out + i * PackedStride)[j] = make_uint4(
            unpack_bits(w, d), unpack_bits(w >> 8, d), unpack_bits(w >> 16, d), unpack_bits(w >> 24, d));
    }
}
template <int T, bool Packed = false>
__global__ __launch_bounds__(256) void gqa_global(const half *query, KV kv, const Params *p, float *partial,
                                                  float2 *segments, int pieces) {
    namespace fm = nvcuda::wmma;
    constexpr int D = 512, Groups = 256 / T;
    constexpr int Pitch = Packed ? PackedStride : D;
    static_assert(T == 128 || T == 64 || T == 32);
    int t = threadIdx.x, lane = t % 32, warp = t / 32, b = blockIdx.y;
    int lo = blockIdx.x * T, pos = p->pos[b], slot = p->slot[b];
    if (lo > pos) {
        if (t < 8) segments[(b * 8 + t) * pieces + blockIdx.x] = make_float2(-CUDART_INF_F, 0.f);
        return;
    }
    size_t offset = (size_t(slot) * kv.stride + lo) * D;
    extern __shared__ __align__(32) half tile[];
    auto kp = kv.k;
    auto vp = kv.v;
    if constexpr (Packed) {
        auto s = kv.compressed + size_t(slot) * 2 * kv.stride + lo;
        unpack_plane<T>(s, tile, t);
        __syncthreads();
        kp = vp = tile;
        offset = 0;
    }
    __shared__ __align__(32) float logits[Groups][8][T];
    __shared__ __align__(32) half prob[8][T];
    fm::fragment<fm::accumulator, 8, 32, 16, float> s;
    fm::fill_fragment(s, 0.f);
    int part = warp % Groups, key = warp / Groups * 32;
#pragma unroll 4
    for (int j = part * 16; j < D; j += 16 * Groups) {
        fm::fragment<fm::matrix_a, 8, 32, 16, half, fm::row_major> a;
        fm::fragment<fm::matrix_b, 8, 32, 16, half, fm::col_major> k;
        fm::load_matrix_sync(a, query + b * 8 * D + j, D);
        fm::load_matrix_sync(k, kp + offset + key * Pitch + j, Pitch);
        fm::mma_sync(s, a, k, s);
    }
    fm::store_matrix_sync(&logits[part][0][key], s, T, fm::mem_row_major);
    __syncthreads();
    if constexpr (Packed) {
        auto s = kv.compressed + (size_t(slot) * 2 + 1) * kv.stride + lo;
        unpack_plane<T>(s, tile, t);
    }
    float z[T / 32], mx = -CUDART_INF_F;
#pragma unroll
    for (int i = 0; i < T / 32; i++) {
        int j = lane + 32 * i;
        float x = 0.f;
#pragma unroll
        for (int u = 0; u < Groups; u++)
            x += logits[u][warp][j];
        z[i] = j + lo <= pos ? x : -CUDART_INF_F;
        mx = fmaxf(mx, z[i]);
    }
    mx = warp_max(mx);
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < T / 32; i++) {
        float f = __expf(z[i] - mx);
        prob[warp][lane + 32 * i] = f2h(f);
        total += f;
    }
    total = warp_sum(total);
    if (lane == 0) segments[(b * 8 + warp) * pieces + blockIdx.x] = make_float2(mx, total);
    __syncthreads();
    fm::fragment<fm::accumulator, 8, 32, 16, float> out[2];
    fm::fill_fragment(out[0], 0.f);
    fm::fill_fragment(out[1], 0.f);
#pragma unroll
    for (int i = 0; i < T; i += 16) {
        fm::fragment<fm::matrix_a, 8, 32, 16, half, fm::row_major> a;
        fm::load_matrix_sync(a, &prob[0][i], T);
#pragma unroll
        for (int j = 0; j < 2; j++) {
            fm::fragment<fm::matrix_b, 8, 32, 16, half, fm::row_major> v;
            fm::load_matrix_sync(v, vp + offset + i * Pitch + warp * 64 + j * 32, Pitch);
            fm::mma_sync(out[j], a, v, out[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < 2; j++)
        fm::store_matrix_sync(partial + (b * 8 * pieces + blockIdx.x) * D + warp * 64 + j * 32, out[j],
                              pieces * D, fm::mem_row_major);
}
} // namespace mneme::gemma4
