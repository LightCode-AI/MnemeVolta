// SPDX-License-Identifier: Apache-2.0
// NVRTC, SM60/70. Match attn.cu's scan<1> with splits=1 and resume=1.
#include <cuda_fp16.h>

static_assert(Q38_SHARDS == 1 || Q38_SHARDS == 2);
constexpr int NQ = 24 / Q38_SHARDS, NKV = NQ / 6;

__device__ __forceinline__ float sum_lanes(float x) {
    #pragma unroll
    for (int i = 16; i; i /= 2) x += __shfl_xor_sync(0xffffffff, x, i, 32);
    return x;
}

extern "C" __global__ void seal_suffix_scan(
        const float2 *q, const half2 *raw_k, const half2 *raw_v,
        const half2 *dec_k, const half2 *dec_v, float2 *partial, float2 *stats,
        int pos, int first) {
    const int qi = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int kv_head = (qi % NQ) / 6;
    const int p = pos + qi / NQ;
    const int end = p + 1 - first;
    // _boundary(p) in q38_seal.py. This path starts no earlier than p=257.
    const int cutoff = max(128, (p - 240) / 16 * 16) - first;
    float2 query[4], acc[4];
    const float2 init = stats[qi];
    float peak = init.x, mass = init.y;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        query[i] = q[qi*128 + lane + 32*i];
        acc[i] = partial[qi*128 + lane + 32*i];
    }
    // Both views start at first == common. Every query sees the same ascending
    // key order as its original band, including its own key and no later key.
    for (int t = 0; t < end; ++t) {
        const half2 *kc = t < cutoff ? dec_k : raw_k;
        const half2 *vc = t < cutoff ? dec_v : raw_v;
        const int base = (t*NKV + kv_head)*128 + lane;
        float score = 0.f;
        float2 value[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 key = __half22float2(kc[base + 32*i]);
            value[i] = __half22float2(vc[base + 32*i]);
            score += query[i].x*key.x + query[i].y*key.y;
        }
        const float s = sum_lanes(score) / 16.f;
        const float r = expf(-fabsf(peak - s));
        const float old = s > peak ? r : 1.f;
        const float weight = s > peak ? 1.f : r;
        peak = fmaxf(peak, s);
        mass = mass*old + weight;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[i].x = old*acc[i].x + weight*value[i].x;
            acc[i].y = old*acc[i].y + weight*value[i].y;
        }
    }
    if (!lane) stats[qi] = make_float2(peak, mass);
    #pragma unroll
    for (int i = 0; i < 4; ++i) partial[qi*128 + lane + 32*i] = acc[i];
}
