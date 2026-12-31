// SPDX-License-Identifier: Apache-2.0
// Bounded-memory global attention. Fixed 32-component signed Hadamard blocks.
// The global query and key have identical transforms; the result uses the inverse.
#pragma once
#include "attention.cuh"
namespace mneme::gemma4 {
constexpr int Tile = 8192;
DEV float basis(float x, int i, bool inv) {
    const float sign = ((0x9c23d7a5u >> (i & 31)) & 1) ? -1.f : 1.f;
    if (!inv) x *= sign;
#pragma unroll
    for (int bit = 1; bit <= 16; bit <<= 1) {
        float v = __shfl_xor_sync(All, x, bit);
        x = (i & bit) ? v - x : v + x;
    }
    return x * .1767766952966369f * (inv ? sign : 1.f);
}
__global__ void compress_kv(KV kv, half *q, const Params *p, int rows, bool decode) {
    int row = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    int bid = decode ? row : 0;
    int pos = p->pos[bid] + (decode ? 0 : row), slot = p->slot[bid];
    int offset = (decode ? row * Heads + h : h * rows + row) * 512;
    if (h < Heads) {
        q[offset + t] = f2h(basis(h2f(q[offset + t]), t, false));
        return;
    }
    int value = h - Heads;
    float x = basis(h2f((value ? kv.v : kv.k)[row * 512 + t]), t, false);
    QBlock *dst = kv.compressed + (size_t(slot) * 2 + value) * kv.stride + pos;
    float a = warp_max(fabsf(x)), scale = a / 7.f;
    if (t % 32 == 0) dst->d[t / 32] = f2h(scale);
    int code = a == 0 ? 0 : max(-7, min(7, __float2int_rn(x * (7.f / a))));
    int next = __shfl_xor_sync(All, code, 1);
    if (!(t & 1)) dst->q[t / 2] = (code + 8) | ((next + 8) << 4);
}
__global__ void expand_kv(const QBlock *base, half *out, int stride, int len) {
    int i = blockIdx.x, j = blockIdx.y, t = threadIdx.x;
    const QBlock *src = base + i + j * stride;
    reinterpret_cast<half2 *>(out)[(i + j * len) * 256 + t] = unpack_pair4(src->q[t], src->d[t / 16]);
}
// Each block computes one row's local max and sum. Preserve global max,
// normalization and numerator separately to avoid accumulating FP16 tails.
// Specialize complete, strictly historical tiles. Fully unroll both loops
// so the 32 logits stay in registers on SM70 instead of a thread-local array.
template <bool Past>
__global__ void local_prob(half *weights, float2 *online, int n, int offset, int start, int rows) {
    __shared__ float sm[8];
    int r = blockIdx.x, t = threadIdx.x;
    float f[Tile / 256], mx = -CUDART_INF_F;
    int limit = Past ? Tile : start + r % rows - offset;
    if (limit < 0) {
        if (!t) online[r] = make_float2(-CUDART_INF_F, 0);
        return;
    }
#pragma unroll
    for (int i = 0; i < Tile / 256; i++) {
        int col = t + 256 * i;
        f[i] = Past || (col < n && col <= limit) ? h2f(weights[r * n + col]) : -CUDART_INF_F;
        mx = fmaxf(mx, f[i]);
    }
    mx = warp_max(mx);
    if (t % 32 == 0) sm[t / 32] = mx;
    __syncthreads();
    mx = warp_max(t % 32 < 8 ? sm[t % 32] : -CUDART_INF_F);
    __syncthreads();
    float s = 0;
#pragma unroll
    for (int i = 0; i < Tile / 256; i++) {
        int col = t + 256 * i;
        if (Past || col < n) {
            float a = __expf(f[i] - mx);
            s += a;
            weights[r * n + col] = f2h(a);
        }
    }
    s = reduce<256>(s, sm);
    if (!t) online[r] = make_float2(mx, s);
}
__global__ void update_online(float *cur, float *acc, float2 *local, float2 *global, half *out, int rows,
                              bool first, bool last, bool rotate) {
    int r = blockIdx.x, t = threadIdx.x, idx = r * 512 + t;
    float2 s = local[r], a = first ? make_float2(-CUDART_INF_F, 0) : global[r];
    float m = fmaxf(s.x, a.x);
    float g = __expf(a.x - m), l = __expf(s.x - m);
    float y = first ? 0.f : acc[idx] * g;
    if (s.y != 0) y += l * cur[idx];
    float total = a.y * g + s.y * l;
    if (!last) {
        acc[idx] = y;
        __syncthreads();
        if (!t) global[r] = make_float2(m, total);
    } else {
        float val = y / total;
        out[((r % rows) * Heads + r / rows) * 512 + t] = f2h(rotate ? basis(val, t, true) : val);
    }
}
inline void long_pp(Rank &r, Layer &l, int rows, int start, int slot) {
    auto &w = r.w;
    auto kv = l.kv;
    auto stream = r.stream;
    int top = start + rows, m = rows * Heads;
    place<512, false>
        <<<dim3(Heads + 2, rows), 256, 0, stream>>>(w.proj, w.q, kv, l.q_norm, l.k_norm, w.p, rows, r.rope);
    if (kv.compressed) compress_kv<<<dim3(rows, Heads + 2), 512, 0, stream>>>(kv, w.q, w.p, rows, false);
    const float one = 1.f, zero = 0.f;
    for (int off = 0; off < top; off += Tile) {
        int len = std::min(Tile, divup(top - off, 16) * 16);
        half *k, *v;
        if (kv.compressed) {
            expand_kv<<<dim3(len, 2), 256, 0, stream>>>(kv.compressed + size_t(slot) * 2 * kv.stride + off,
                                                        w.tile, kv.stride, len);
            k = w.tile;
            v = w.tile + len * 512;
        } else {
            k = kv.k + (size_t(slot) * kv.stride + off) * 512;
            v = kv.v + (size_t(slot) * kv.stride + off) * 512;
        }
        MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, len, m, 512, &one, k, CUDA_R_16F, 512, w.q,
                              CUDA_R_16F, 512, &zero, w.weights, CUDA_R_16F, len, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (off + Tile <= start)
            local_prob<true><<<m, 256, 0, stream>>>(w.weights, w.online, Tile, off, start, rows);
        else
            local_prob<false><<<m, 256, 0, stream>>>(w.weights, w.online, len, off, start, rows);
        MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_N, CUBLAS_OP_N, 512, m, len, &one, v, CUDA_R_16F, 512, w.weights,
                              CUDA_R_16F, len, &zero, w.result, CUDA_R_32F, 512, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        update_online<<<m, 512, 0, stream>>>(w.result, w.numer, w.online, w.online + Chunk * Heads, w.attn, rows,
                                             off == 0, off + len >= top, kv.compressed != nullptr);
    }
}
__global__ void inverse_output(half *output) {
    int i = blockIdx.x * 512 + threadIdx.x;
    output[i] = f2h(basis(h2f(output[i]), threadIdx.x, true));
}
inline void long_decode(Rank &r, Layer &l, int rows, int parts) {
    auto &w = r.w;
    auto stream = r.stream;
    place<512, true>
        <<<dim3(Heads + 2, rows), 256, 0, stream>>>(w.proj, w.q, l.kv, l.q_norm, l.k_norm, w.p, rows, r.rope);
    compress_kv<<<dim3(rows, Heads + 2), 512, 0, stream>>>(l.kv, w.q, w.p, rows, true);
    gqa_global<64, true>
        <<<dim3(2 * parts, rows), 256, PackedShared, stream>>>(w.q, l.kv, w.p, w.partial, w.segments, 2 * parts);
    merge_global(r, rows, 2 * parts);
    inverse_output<<<rows * Heads, 512, 0, stream>>>(w.attn);
}
} // namespace mneme::gemma4
