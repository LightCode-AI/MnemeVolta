// SPDX-License-Identifier: Apache-2.0
// Keep Q6_K signed codes and the exact product of block and channel scales.
// A scale and sixteen codes form the innermost dot, no new weight quantizer.
#pragma once
#include "gemma4.cuh"
namespace mneme::gemma4 {
struct Code16 {
    int8_t *q;
    float *d;
};
__global__ void prepare_head(const unsigned char *src, Code16 head) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= V * H) return;
    auto b = src + 210 * (j / 256);
    int i = j % 256, l = i % 32, s = i / 128, g = i / 32 % 4;
    int lo = (b[64 * s + (g & 1) * 32 + l] >> ((g / 2) * 4)) & 15;
    int hi = (b[128 + 32 * s + l] >> (2 * g)) & 3;
    head.q[j] = int8_t((hi * 16 + lo) - 32);
    if (j % 16 == 0)
        head.d[j / 16] = h2f(*reinterpret_cast<const half *>(b + 208)) * int(int8_t(b[192 + i / 16]));
}
DEV float read_quant(const unsigned char *, int, int);
__global__ void input_head(Code16 head, const Params *p, const int *ids, float *state, bool decode,
                           const unsigned char *embedding) {
    int j = blockIdx.x, t = threadIdx.x;
    int token = decode ? p->token[j] : ids[j];
    for (int i = t; i < H; i += blockDim.x) {
        int k = token * H + i;
        float weight = embedding ? read_quant(embedding, 14, k) : head.d[k / 16] * int(head.q[k]);
        state[j * H + i] = h2f(f2h(weight)) * sqrtf(float(H));
    }
}
struct Split16 {
    int4 hi[H / 16], lo[H / 16];
    float scale[H / 16];
};
__global__ void split_input(const half *x, Split16 *a) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, b = blockIdx.y;
    if (i >= H / 16) return;
    float v[16], m = 0;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = h2f(x[b * H + i * 16 + j]);
        m = fmaxf(m, fabsf(v[j]));
    }
    float inv = m > 0 ? 32639.f / m : 0;
    int4 hi, lo;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        int z = __float2int_rn(v[j] * inv);
        int high = (z + 128) >> 8;
        reinterpret_cast<int8_t *>(&hi)[j] = int8_t(high);
        reinterpret_cast<int8_t *>(&lo)[j] = int8_t(z - high * 256);
    }
    a[b].hi[i] = hi;
    a[b].lo[i] = lo;
    a[b].scale[i] = m / 32639.f;
}
DEV int dp16(int4 q, int4 x) {
    return __dp4a(q.x, x.x, __dp4a(q.y, x.y, __dp4a(q.z, x.z, __dp4a(q.w, x.w, 0))));
}
template <int B> __global__ void head_dot(const Split16 *__restrict__ a, Code16 w, int rank, float *out) {
    int lane = threadIdx.x % 32, row = blockIdx.x * 4 + threadIdx.x / 32;
    int base = (row + rank * (V / 2)) * (H / 16);
    float sum[B] = {};
#pragma unroll
    for (int i = lane; i < H / 16; i += 32) {
        int4 q = reinterpret_cast<const int4 *>(w.q)[base + i];
        float d = w.d[base + i];
#pragma unroll
        for (int j = 0; j < B; j++) {
            int h = dp16(q, a[j].hi[i]);
            int l = dp16(q, a[j].lo[i]);
            sum[j] = fmaf(float(h * 256 + l), d * a[j].scale[i], sum[j]);
        }
    }
#pragma unroll
    for (int j = 0; j < B; j++) {
        float f = warp_sum(sum[j]);
        if (!lane) out[j * (V / 2) + row] = f;
    }
}
inline void head_forward(Rank &r, int n) {
    auto &w = r.w;
    Split16 *tmp = reinterpret_cast<Split16 *>(w.expert_out);
    split_input<<<dim3(2, n), 128, 0, r.stream>>>(w.input, tmp);
    Code16 codes{r.head_q, r.head_d};
    int slice = r.host_embedding ? 0 : r.rank;
    if (n == 1)
        head_dot<1><<<V / 8, 128, 0, r.stream>>>(tmp, codes, slice, w.logits);
    else if (n == 2)
        head_dot<2><<<V / 8, 128, 0, r.stream>>>(tmp, codes, slice, w.logits);
    else if (n == 4)
        head_dot<4><<<V / 8, 128, 0, r.stream>>>(tmp, codes, slice, w.logits);
    else if (n == 8)
        head_dot<8><<<V / 8, 128, 0, r.stream>>>(tmp, codes, slice, w.logits);
    else
        for (int j = 0; j < n; j++)
            head_dot<1><<<V / 8, 128, 0, r.stream>>>(tmp + j, codes, slice, w.logits + j * V / 2);
}
} // namespace mneme::gemma4
