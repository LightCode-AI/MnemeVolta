// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
#include "gqa.cuh"
#include <math_constants.h>
namespace mneme::gemma4 {
constexpr int Split = 128;
template <int D> DEV void rotary(float &x, float &y, int lane, int pos, int yarn) {
    constexpr bool Global = D == 512;
    if (!Global || lane < 64) {
        float theta = __powf(Global ? 1.0e6f : 10000.f, -2.f * lane / D);
        if (Global && yarn == 2) {
            // Opt-in experiment. Active channels stop before the normal YaRN ramp.
            theta *= 1.f - .75f * fminf(1.f, fmaxf(0.f, (lane - 40.f) / 23.f));
        }
        float si, co;
        sincosf(pos * theta, &si, &co);
        float u = x * co - y * si;
        y = x * si + y * co;
        x = u;
    }
    if (Global && yarn) {
        x *= 1.1386294361f;
        y *= 1.1386294361f;
    }
}
template <int D, bool Decode>
__global__ void place(const float *proj, half *q, KV kv, const float *qs, const float *ks, const Params *p,
                      int rows, int yarn) {
    constexpr bool Global = D == 512;
    constexpr int NK = Global ? 1 : 4, Stride = (Heads + NK * (Global ? 1 : 2)) * D;
    int row = blockIdx.y, h = blockIdx.x, lane = threadIdx.x;
    int bid = Decode ? row : 0, pos = p->pos[bid] + (Decode ? 0 : row), slot = p->slot[bid];
    bool value = h >= Heads + NK;
    int src = h - (value && Global ? NK : 0);
    const float *a = proj + row * Stride + src * D;
    float x = a[lane], y = a[lane + D / 2];
    __shared__ float sm[8];
    float inv = rsqrtf(reduce<D / 2>(x * x + y * y, sm) / D + Eps);
    x *= inv;
    y *= inv;
    if (!value) {
        const float *sc = h < Heads ? qs : ks;
        x *= sc[lane];
        y *= sc[lane + D / 2];
        rotary<D>(x, y, lane, pos, yarn);
    }
    half *o;
    if (h < Heads) {
        int group = h / (Heads / NK), rep = h % (Heads / NK);
        o = q + (Decode ? row * Heads + h : (rep * NK + group) * rows + row) * D;
    } else if (kv.compressed) {
        o = (value ? kv.v : kv.k) + row * D;
    } else {
        int idx = (h - Heads) % NK;
        o = (value ? kv.v : kv.k) + ((size_t(slot) * NK + idx) * kv.stride + (pos % kv.stride)) * D;
    }
    o[lane] = f2h(x);
    o[lane + D / 2] = f2h(y);
}
__global__ void softmax_pp(const float *score, half *prob, int len, int rows, int start, int image) {
    __shared__ float sm[8];
    int t = threadIdx.x, row = blockIdx.x;
    int pos = start + (row % rows);
    int end = (image > 0 && pos >= image && pos < image + 256) ? image + 255 : pos;
    int ext = start + rows;
    int off = row * len;
    float mx = -CUDART_INF_F;
    // The ring has just eight values per thread. Keep masked logits
    // and exponentials here rather than round-tripping FP32 scratch.
    float f[Ring / 256];
#pragma unroll
    for (int i = 0; i < Ring / 256; ++i) {
        int j = i * 256 + t;
        int k = ext - 1 - ((ext - 1 - j) & (Ring - 1));
        f[i] = j < len && k >= 0 && k <= end && k > pos - Window ? score[off + j] : -CUDART_INF_F;
        mx = fmaxf(mx, f[i]);
    }
    mx = warp_max(mx);
    if (t % 32 == 0) sm[t / 32] = mx;
    __syncthreads();
    mx = warp_max((t % 32) < 8 ? sm[t % 32] : -CUDART_INF_F);
    __syncthreads();
    float sum = 0;
#pragma unroll
    for (int i = 0; i < Ring / 256; ++i) {
        f[i] = __expf(f[i] - mx);
        sum += f[i];
    }
    sum = reduce<256>(sum, sm);
#pragma unroll
    for (int i = 0; i < Ring / 256; ++i) {
        int j = i * 256 + t;
        if (j < len) prob[off + j] = f2h(f[i] / sum);
    }
}
template <int D> __global__ void reorder_pp(const half *in, half *out, int rows) {
    constexpr int NK = D == 512 ? 1 : 4;
    int head = blockIdx.y, row = blockIdx.x;
    int h = (head % (Heads / NK)) * NK + head / (Heads / NK);
    reinterpret_cast<uint4 *>(out)[(row * Heads + head) * (D / 8) + threadIdx.x] =
        reinterpret_cast<const uint4 *>(in)[(h * rows + row) * (D / 8) + threadIdx.x];
}
template <int D> inline void attn_pp(Rank &r, Layer &l, int rows, int start, int slot) {
    static_assert(D == 256, "global attention uses long_pp");
    constexpr int NK = 4;
    auto &w = r.w;
    auto kv = l.kv;
    int len = std::min(kv.stride, divup(start + rows, 16) * 16);
    require(size_t(len) * rows * Heads * sizeof(float) <= w.attn_bytes, "attention scratch exhausted");
    const float one = 1, zero = 0;
    size_t base = size_t(slot) * NK * kv.stride * D;
    long long step = kv.stride * D;
    constexpr int batch = NK;
    place<D, false><<<dim3(Heads + 2 * NK, rows), D / 2, 0, r.stream>>>(w.proj, w.q, kv, l.q_norm, l.k_norm, w.p,
                                                                        rows, r.rope);
    for (int h = 0; h < Heads; h += batch)
        MV_CHECK(cublasGemmStridedBatchedEx(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, len, rows, D, &one, kv.k + base,
                                            CUDA_R_16F, D, step, w.q + h * rows * D, CUDA_R_16F, D, rows * D,
                                            &zero, w.scores + h * rows * len, CUDA_R_32F, len, rows * len, batch,
                                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    softmax_pp<<<rows * Heads, 256, 0, r.stream>>>(w.scores, w.weights, len, rows, start, r.image_at[slot]);
    for (int h = 0; h < Heads; h += batch)
        MV_CHECK(cublasGemmStridedBatchedEx(r.blas, CUBLAS_OP_N, CUBLAS_OP_N, D, rows, len, &one, kv.v + base,
                                            CUDA_R_16F, D, step, w.weights + h * rows * len, CUDA_R_16F, len,
                                            rows * len, &zero, w.tmp + h * rows * D, CUDA_R_16F, D, rows * D,
                                            batch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    reorder_pp<D><<<dim3(rows, Heads), D / 8, 0, r.stream>>>(w.tmp, w.attn, rows);
}
template <int D>
__global__ void merge_decode(const float *partial, const float2 *segments, half *out, int pieces) {
    int row = blockIdx.x, t = threadIdx.x;
    float mx = -CUDART_INF_F;
    for (int i = 0; i < pieces; i++)
        mx = fmaxf(mx, segments[row * pieces + i].x);
    float s = 0, sum = 0;
    for (int i = 0; i < pieces; i++) {
        float2 a = segments[row * pieces + i];
        if (!a.y) continue;
        float f = __expf(a.x - mx);
        s += f * a.y;
        sum += f * partial[(row * pieces + i) * D + t];
    }
    out[row * D + t] = f2h(sum / s);
}
// At 1M positions one CTA per head would serially visit 16,384 partial
// results. Merge contiguous groups first, retaining unnormalized FP32
// numerators, maxima and sums. Empty suffixes can contain stale scratch.
constexpr int MergeWidth = 256;
__global__ void group_segments(const float *partial, const float2 *segments, float *mid, float2 *stats,
                               int pieces) {
    int row = blockIdx.y, group = blockIdx.x, t = threadIdx.x;
    int lo = group * MergeWidth, count = min(MergeWidth, pieces - lo);
    int r = row * gridDim.x + group;
    if (segments[row * pieces + lo].y == 0.f) {
        if (!t) stats[r] = make_float2(-CUDART_INF_F, 0);
        return;
    }
    __shared__ float2 tile[MergeWidth];
    __shared__ float sm[16];
    float2 a = t < count ? segments[row * pieces + lo + t] : make_float2(-CUDART_INF_F, 0.f);
    if (t < MergeWidth) tile[t] = a;
    float m = warp_max(a.x);
    if (t % 32 == 0) sm[t / 32] = m;
    __syncthreads();
    float mx = warp_max(t % 32 < 16 ? sm[t % 32] : -CUDART_INF_F);
    float sum = 0, s = 0;
#pragma unroll 8
    for (int i = 0; i < MergeWidth; ++i) {
        float2 value = tile[i];
        if (value.y != 0.f) {
            float f = __expf(value.x - mx);
            s += f * value.y;
            sum += f * partial[(row * pieces + lo + i) * 512 + t];
        }
    }
    if (!t) stats[r] = make_float2(mx, s);
    mid[r * 512 + t] = sum;
}
inline void merge_global(Rank &r, int rows, int pieces) {
    auto &w = r.w;
    if (pieces <= MergeWidth) {
        merge_decode<512><<<rows * Heads, 512, 0, r.stream>>>(w.partial, w.segments, w.attn, pieces);
        return;
    }
    // Reuse the prefill workspace. Each decode group covers 16K positions.
    int groups = divup(pieces, MergeWidth);
    require(groups * rows <= Chunk, "global reduction workspace exceeded");
    group_segments<<<dim3(groups, rows * Heads), 512, 0, r.stream>>>(w.partial, w.segments, w.numer, w.online,
                                                                     pieces);
    merge_decode<512><<<rows * Heads, 512, 0, r.stream>>>(w.numer, w.online, w.attn, groups);
}
template <int D> inline void attn_token(Rank &r, Layer &l, int rows, int pieces) {
    auto &w = r.w;
    place<D, true><<<dim3(Heads + 2 * l.nk, rows), D / 2, 0, r.stream>>>(w.proj, w.q, l.kv, l.q_norm, l.k_norm,
                                                                         w.p, rows, r.rope);
    if constexpr (D == 512) {
        pieces *= 2;
        gqa_global<64><<<dim3(pieces, rows), 256, 0, r.stream>>>(w.q, l.kv, w.p, w.partial, w.segments, pieces);
        merge_global(r, rows, pieces);
    } else {
        attn_slice<D, Split>
            <<<dim3(pieces, rows * Heads), 256, 0, r.stream>>>(w.q, l.kv, w.p, w.partial, w.segments, pieces);
        merge_decode<D><<<rows * Heads, D, 0, r.stream>>>(w.partial, w.segments, w.attn, pieces);
    }
}
} // namespace mneme::gemma4
