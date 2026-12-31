// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
namespace mneme::gemma4 {
constexpr int Vec = H / 4;
DEV float4 load4(const float *p, int i) {
    return reinterpret_cast<const float4 *>(p)[i];
}
DEV void save4(float *p, int i, float4 v) {
    reinterpret_cast<float4 *>(p)[i] = v;
}
DEV void saveh4(half *p, int i, float4 v) {
    half2 *q = reinterpret_cast<half2 *>(p) + 2 * i;
    q[0] = __floats2half2_rn(v.x, v.y);
    q[1] = __floats2half2_rn(v.z, v.w);
}
DEV float4 mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
DEV float4 times4(float4 a, float b) {
    return make_float4(a.x * b, a.y * b, a.z * b, a.w * b);
}
DEV float4 add4(float4 a, float4 b) {
    return make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
}
DEV float4 unit4(float4 x, float *sm) {
    float sum = (x.x * x.x + x.y * x.y) + (x.z * x.z + x.w * x.w);
    return times4(x, rsqrtf(reduce<Vec>(sum, sm) / H + Eps));
}
__global__ void rms_vec(const float *a, const float *w, half *y) {
    __shared__ float sm[Vec / 32];
    int t = threadIdx.x, idx = blockIdx.x * Vec + t;
    float4 v = load4(a, idx), s = load4(w, t);
    saveh4(y, idx, mul4(unit4(v, sm), s));
}
__global__ void in_vec(const float *attn, float *state, const float *post, const float *norm1, const float *norm2,
                       const float *scale, half *one, half *two, float *router) {
    __shared__ float sm[Vec / 32];
    int t = threadIdx.x, i = blockIdx.x * Vec + t;
    float4 v = load4(attn, i), x = load4(state, i), p = load4(post, t);
    float4 a = load4(norm1, t), b = load4(norm2, t), c = load4(scale, t);
    x = add4(x, mul4(unit4(v, sm), p));
    save4(state, i, x);
    float4 y = unit4(x, sm);
    saveh4(one, i, mul4(y, a));
    saveh4(two, i, mul4(y, b));
    save4(router, i, times4(mul4(y, c), rsqrtf(float(H))));
}
__global__ void out_vec(const float *pair, float *state, const float *post1, const float *post2,
                        const float *norm, const float *coef, int rows) {
    __shared__ float sm[Vec / 32];
    int t = threadIdx.x, i = blockIdx.x * Vec + t;
    float4 u = load4(pair, i), v = load4(pair, i + rows * Vec), x = load4(state, i);
    float4 a = load4(post1, t), b = load4(post2, t), w = load4(norm, t);
    float z = *coef;
    u = mul4(unit4(u, sm), a);
    v = mul4(unit4(v, sm), b);
    save4(state, i, times4(add4(x, mul4(unit4(add4(u, v), sm), w)), z));
}
__global__ void stable_route(const float *logits, const float *scales, int *route, float *prob, int *fault) {
    __shared__ float s[E], v[R];
    __shared__ int keys[R];
    const int t = threadIdx.x, b = blockIdx.x;
    float x = logits[b * E + t];
    if (!isfinite(x)) {
        atomicExch(fault, 4);
        x = 0;
    }
    s[t] = x;
    __syncthreads();
    int place = 0;
#pragma unroll 32
    for (int j = 0; j < E; j++)
        place += int(s[j] > x || (s[j] == x && j < t));
    if (place < R) {
        keys[place] = t;
        v[place] = x;
    }
    __syncthreads();
    if (t < 32) {
        float a = t < R ? __expf(v[t] - v[0]) : 0;
        float sum = warp_sum(a);
        if (t < R) {
            route[b * R + t] = keys[t];
            prob[b * R + t] = a / sum * scales[keys[t]];
        }
    }
}
} // namespace mneme::gemma4
