// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
namespace mneme::gemma4 {
constexpr int TM = 32, TN = 64, TK = 64;
namespace wm = nvcuda::wmma;
__global__ void route_plan(const int *route, int *order, int *tiles, int rows) {
    __shared__ int counts[E], offsets[E], prefix[E + 1];
    int t = threadIdx.x;
    if (t < E) counts[t] = 0;
    __syncthreads();
    for (int j = t; j < rows * R; j += blockDim.x)
        atomicAdd(counts + route[j], 1);
    __syncthreads();
    if (t == 0) {
        int count = 0, n = 0;
        for (int i = 0; i < E; i++) {
            offsets[i] = count;
            prefix[i] = n;
            count += counts[i];
            n += (counts[i] + TM - 1) / TM;
        }
        prefix[E] = n;
        tiles[0] = n;
    }
    __syncthreads();
    if (t < E) {
        for (int j = prefix[t]; j < prefix[t + 1]; j++) {
            int base = (j - prefix[t]) * TM;
            tiles[1 + 3 * j] = t;
            tiles[2 + 3 * j] = offsets[t] + base;
            tiles[3 + 3 * j] = min(TM, counts[t] - base);
        }
    }
    __syncthreads();
    for (int j = t; j < rows * R; j += blockDim.x)
        order[atomicAdd(offsets + route[j], 1)] = j;
}
template <bool Compact> DEV float2 coefficients(Expert w, int group) {
    if constexpr (!Compact) return w.affine[group];
    auto base = w.bases[group / 8];
    auto scale = w.factors[group];
    return make_float2(h2f(base.x) * scale.x, h2f(base.y) * scale.y);
}
template <bool Down, int K, int Out, bool Compact = false>
__global__ __launch_bounds__(128) void project_groups(const half *__restrict__ a, Expert w,
                                                      const int *__restrict__ order,
                                                      const int *__restrict__ tiles, float *out) {
    if (blockIdx.y >= tiles[0]) return;
    int e = tiles[1 + blockIdx.y * 3], start = tiles[2 + blockIdx.y * 3], count = tiles[3 + blockIdx.y * 3];
    constexpr int pitch = TK + 8;
    __shared__ __align__(32) half mem[TM + TN][pitch];
    int t = threadIdx.x, warp = t / 32, wn = warp % 2, wmid = warp / 2;
    int first_col = blockIdx.x * TN;
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc[2];
#pragma unroll
    for (int j = 0; j < 2; j++)
        wm::fill_fragment(acc[j], 0.f);
    int rx = t / 8;
    int ar[2];
#pragma unroll
    for (int j = 0; j < 2; j++) {
        int oi = j * 16 + rx;
        ar[j] = oi < count ? order[start + oi] : 0;
    }
#pragma unroll 1
    for (int col = 0; col < K; col += TK) {
#pragma unroll
        for (int j = 0; j < 2; j++) {
            int row = Down ? ar[j] : ar[j] / R;
            int c = col + 8 * (t % 8);
            uint4 v = {};
            if (c < K) v = *reinterpret_cast<const uint4 *>(a + row * K + c);
            *reinterpret_cast<uint4 *>(&mem[rx + 16 * j][8 * (t % 8)]) = v;
        }
// Eight adjacent values per thread, with scales shared across four lanes.
#pragma unroll
        for (int u = 0; u < 4; u++) {
            int row = u * 16 + rx;
            int c = col + 8 * (t % 8);
            int idx = ((e * Out + first_col + row) * K + c) / 8;
            uint4 packed = {};
            half *dst = reinterpret_cast<half *>(&packed);
            if (c < K) {
                if constexpr (Down) {
                    long long values = reinterpret_cast<const long long *>(w.down)[idx];
                    float d = h2f(w.d[idx / 4]);
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dst[i] = f2h(d * int(reinterpret_cast<signed char *>(&values)[i]));
                } else {
                    unsigned code = reinterpret_cast<const unsigned *>(w.gu)[idx];
                    float2 ab = coefficients<Compact>(w, idx / 4);
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        dst[i] = f2h(float((code >> (4 * i)) & 15) * ab.x - ab.y);
                }
            }
            *reinterpret_cast<uint4 *>(&mem[TM + row][8 * (t % 8)]) = packed;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < TK; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> af;
            wm::load_matrix_sync(af, &mem[16 * wmid][k], pitch);
#pragma unroll
            for (int j = 0; j < 2; j++) {
                wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> bf;
                wm::load_matrix_sync(bf, &mem[TM + 32 * wn + 16 * j][k], pitch);
                wm::mma_sync(acc[j], af, bf, acc[j]);
            }
        }
        __syncthreads();
    }
    float *f = reinterpret_cast<float *>(&mem[0][0]);
#pragma unroll
    for (int j = 0; j < 2; j++)
        wm::store_matrix_sync(f + 16 * wmid * TN + 32 * wn + 16 * j, acc[j], TN, wm::mem_row_major);
    __syncthreads();
    for (int j = t; j < count * TN; j += 128) {
        int row = order[start + j / TN];
        out[row * Out + first_col + j % TN] = f[j];
    }
}
template <bool Compact> __global__ void gate_token(const half *a, Expert w, const int *route, float *out) {
    int id = blockIdx.y, t = threadIdx.x, lane = t % 32, r = blockIdx.x * 4 + t / 32;
    int start = (route[id] * 2 * X + r) * (H / 8);
    float sum = 0;
#pragma unroll 1
    for (int j = lane; j < H / 8; j += 32) {
        unsigned q = reinterpret_cast<const unsigned *>(w.gu)[start + j];
        float2 ab = coefficients<Compact>(w, (start + j) / 4);
        uint4 v = reinterpret_cast<const uint4 *>(a)[(id / R) * (H / 8) + j];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float f = float((q >> (4 * i)) & 15) * ab.x - ab.y;
            sum = fmaf(h2f(reinterpret_cast<half *>(&v)[i]), f, sum);
        }
    }
    sum = warp_sum(sum);
    if (!lane) out[id * 2 * X + r] = sum;
}
__global__ void down_token(const half *a, Expert w, const int *route, float *out) {
    int id = blockIdx.y, t = threadIdx.x, lane = t % 16, row = blockIdx.x * 8 + t / 16;
    int start = (route[id] * H + row) * (X / 8);
    float sum = 0;
#pragma unroll
    for (int j = lane; j < X / 8; j += 16) {
        long long values = reinterpret_cast<const long long *>(w.down)[start + j];
        float d = h2f(w.d[(start + j) / 4]);
        uint4 v = reinterpret_cast<const uint4 *>(a)[id * (X / 8) + j];
        float partial = 0;
#pragma unroll
        for (int k = 0; k < 8; k++)
            partial += h2f(reinterpret_cast<half *>(&v)[k]) * int(reinterpret_cast<signed char *>(&values)[k]);
        sum += partial * d;
    }
    for (int i = 8; i > 0; i >>= 1)
        sum += __shfl_xor_sync(All, sum, i, 16);
    if (!lane) out[id * H + row] = sum;
}
__global__ void sum_replica(float2 *dst, const float2 *other) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = sum_pair(pack_pair(dst[i]), pack_pair(other[i]));
}
inline void mlp(Rank &r, Layer &l, int rows, bool pp = false) {
    auto &w = r.w;
    auto stream = r.stream;
    in_vec<<<rows, Vec, 0, stream>>>(w.res, w.state, l.a_post, l.f_norm, l.pre2, l.router_scale, w.input, w.px,
                                     w.normed);
    dense(r, w.input, l.s_gu, w.proj, rows, 2 * F, H);
    activate<F><<<rows * F / 32, 32, 0, stream>>>(w.proj, w.gate);
    dense(r, w.gate, l.s_down, w.pair, rows, H, F);
    if (pp && l.replica_gu) {
        dense(r, w.input, l.replica_gu, w.proj, rows, 2 * F, H);
        activate<F><<<rows * F / 32, 32, 0, stream>>>(w.proj, w.gate);
        dense(r, w.gate, l.replica_down, w.res, rows, H, F);
        sum_replica<<<rows * H / 256, 128, 0, stream>>>(reinterpret_cast<float2 *>(w.pair),
                                                        reinterpret_cast<float2 *>(w.res));
    }
    if (rows <= 8)
        router_mv<<<dim3(E / 4, rows), 128, 0, stream>>>(w.normed, l.router, w.rlogits);
    else {
        const float one = 1, zero = 0;
        MV_CHECK(cublasSgemm(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, E, rows, H, &one, l.router, H, w.normed, H, &zero,
                             w.rlogits, E));
    }
    if (rows <= 8)
        stable_route<<<rows, E, 0, stream>>>(w.rlogits, l.down_scale, w.route, w.route_weight, w.fault);
    else
        top8<<<rows, 32, 0, stream>>>(w.rlogits, l.down_scale, w.route, w.route_weight);
    int tiles = E + divup(rows * R, TM);
    if (rows > 8) {
        route_plan<<<1, 512, 0, stream>>>(w.route, w.order, w.tiles, rows);
        if (l.expert.bases)
            project_groups<false, H, 2 * X, true>
                <<<dim3(2 * X / TN, tiles), 128, 0, stream>>>(w.px, l.expert, w.order, w.tiles, w.expert_out);
        else
            project_groups<false, H, 2 * X>
                <<<dim3(2 * X / TN, tiles), 128, 0, stream>>>(w.px, l.expert, w.order, w.tiles, w.expert_out);
    } else {
        if (l.expert.bases)
            gate_token<true>
                <<<dim3(2 * X / 4, rows * R), 128, 0, stream>>>(w.px, l.expert, w.route, w.expert_out);
        else
            gate_token<false>
                <<<dim3(2 * X / 4, rows * R), 128, 0, stream>>>(w.px, l.expert, w.route, w.expert_out);
    }
    activate<X><<<rows * R * X / 128, 128, 0, stream>>>(w.expert_out, w.gate);
    if (rows > 8)
        project_groups<true, X, H>
            <<<dim3(H / TN, tiles), 128, 0, stream>>>(w.gate, l.expert, w.order, w.tiles, w.expert_out);
    else
        down_token<<<dim3(H / 8, rows * R), 128, 0, stream>>>(w.gate, l.expert, w.route, w.expert_out);
    merge_routes<<<rows * H / 256, 256, 0, stream>>>(w.expert_out, w.route_weight, w.pair + rows * H, rows);
}
} // namespace mneme::gemma4
