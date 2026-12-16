// SPDX-License-Identifier: Apache-2.0
// NVRTC, SM60/70. Model and tensor conventions: llama.cpp c0bdc415
// src/models/qwen35.cpp and conversion/qwen.py (_LinearAttentionVReorderBase).
#include <cuda_fp16.h>

constexpr float EPS = 1.e-6f;
static_assert(Q38_SHARDS == 1 || Q38_SHARDS == 2);
constexpr int GK = 16 / Q38_SHARDS, GV = 3 * GK;
constexpr int GC = (2 * GK + GV) * 128;
constexpr int NQ = 24 / Q38_SHARDS, NKV = NQ / 6;

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

template<int Width = 32>
__device__ __forceinline__ float sum_lanes(float x) {
    #pragma unroll
    for (int i = Width / 2; i; i /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, i, Width);
    }
    return x;
}

// All kernels using this reduction have four full warps.
__device__ __forceinline__ float sum_block(float x) {
    __shared__ float sums[4];
    x = sum_lanes(x);
    if ((threadIdx.x & 31) == 0) sums[threadIdx.x / 32] = x;
    __syncthreads();
    float result = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    __syncthreads();  // The next token may reuse sums.
    return result;
}

// One block per head rolls the raw, pre-SiLU history forward once. Independent
// tail blocks prepare decay and update rates for the entire chunk in parallel.
extern "C" __global__ void gdn_prepare(
        const float *qkv, const float *conv, float *history,
        const float *alpha, const float *beta, const float *a, const float *dt,
        float *x, float2 *rates, int m) {
    constexpr int C = GC;
    const int h = blockIdx.x;
    if (h >= C / 128) {
        const int i = (h - C / 128) * 128 + threadIdx.x;
        if (i < m * GV) {
            const float b = alpha[i] + dt[i % GV];
            const float softplus = fmaxf(b, 0.f) + log1pf(expf(-fabsf(b)));
            // GGUF ssm_a already equals -exp(A_log).
            rates[i] = make_float2(expf(a[i % GV] * softplus), sigmoid(beta[i]));
        }
        return;
    }

    const int c = 128 * h + threadIdx.x;
    const float *w = conv + 4 * c;
    float x0 = history[c], x1 = history[c + C], x2 = history[c + 2*C];
    for (int t = 0; t < m; ++t) {
        const float x3 = qkv[t*C + c];
        float y = x0*w[0] + x1*w[1] + x2*w[2] + x3*w[3];
        y *= sigmoid(y);
        if (h < 2 * GK) y *= rsqrtf(sum_block(y*y) + EPS);  // Q and K, not V
        x[t*C + c] = y;
        x0 = x1; x1 = x2; x2 = x3;
    }
    history[c] = x0; history[c + C] = x1; history[c + 2*C] = x2;
}

// Each half-warp keeps a full row of the transposed delta state in registers
// across the chunk. Local V is tiled as [3,GK,128], NOT [GK,3,128].
extern "C" __global__ void gdn_scan(
        const float *x, const float2 *rates, float *state, float *out, int m) {
    const int row = blockIdx.x * 8 + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const int h = row / 128;
    const int qh = h % GK;
    float s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = state[row*128 + lane + 16*i];

    for (int t = 0; t < m; ++t) {
        const float *q = x + t*GC + qh*128 + lane;
        const float2 rate = rates[t*GV + h];
        const float v = x[t*GC + 2*GK*128 + row];
        float mem = 0.f;
        float k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            k[i] = q[GK*128 + 16*i];
            mem += s[i]*k[i];
        }
        const float update = rate.y * (v - rate.x * sum_lanes<16>(mem));
        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = rate.x*s[i] + update*k[i];
            y += s[i]*q[16*i];
        }
        y = sum_lanes<16>(y);
        if (!lane) out[t*GV*128 + row] = y * rsqrtf(128.f);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) state[row*128 + lane + 16*i] = s[i];
}

extern "C" __global__ void gdn_finish(float *out, const float *z, const float *norm) {
    const int i = blockIdx.x * 128 + threadIdx.x;
    const float x = out[i];
    float scale = rsqrtf(sum_block(x*x) / 128.f + EPS);
    out[i] = x * scale * norm[threadIdx.x] * (z[i] * sigmoid(z[i]));
}

// qg is [M,NQ,2,256]. For text the MRoPE axes share a position: NeoX
// pairs (i, i+32) for i < 32, all remaining channels pass through unchanged.
extern "C" __global__ void gqa_prepare(
        const float *qg, const float *k, const float *v, const float *qn, const float *kn,
        float *q, half *kc, half *vc, int pos, const int *positions, int cache_pos) {
    const int h = blockIdx.x, t = blockIdx.y;
    const bool query = h < NQ;
    const int qi = t*NQ + h;
    const int ki = t*NKV + h - NQ;
    const int d = (threadIdx.x / 32) * 64 + threadIdx.x % 32;
    const float *src = query ? qg + qi*512 : k + ki*256;
    const float *norm = query ? qn : kn;
    float a = src[d], b = src[d+32];
    const float scale = rsqrtf(sum_block(a*a + b*b) / 256.f + EPS);
    a *= scale * norm[d];
    b *= scale * norm[d+32];
    if (d < 32) {
        // Interleaved [11,11,10]: (time, height, width) x 10, time, height.
        const int coord = positions ? positions[t*3 + d%3] : pos+t;
        const float angle = coord * powf(1.e7f, -float(d) / 32.f);
        float sn, cs;
        sincosf(angle, &sn, &cs);
        const float tmp = cs*a - sn*b;
        b = sn*a + cs*b;
        a = tmp;
    }
    if (query) {
        q[qi*256 + d] = a;
        q[qi*256 + d+32] = b;
    } else {
        const int i = (cache_pos*NKV + ki)*256 + d;
        kc[i] = __float2half_rn(a);
        kc[i+32] = __float2half_rn(b);
        vc[i] = __float2half_rn(v[ki*256 + d]);
        vc[i+32] = __float2half_rn(v[ki*256 + d+32]);
    }
}

// Reuse each loaded KV across adjacent queries in a GQA group during prefill.
// Short chunks instead spend the warps on independent prefix partitions. Keep
// per-head online softmax in the same order in either case.
template<int Batch>
__device__ __forceinline__ void scan(
        const float2 *q, const half2 *kc, const half2 *vc,
        float2 *partial, float2 *stats, int pos, int splits, int size, int resume) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int qi = (warp / splits) * Batch;
    const int split = warp % splits;
    const int part = qi * splits + split;
    const int kv_head = (qi % NQ) / 6;
    float2 query[Batch][4], acc[Batch][4];
    float peak[Batch], mass[Batch];
    #pragma unroll
    for (int j = 0; j < Batch; ++j) {
        const int p = part + j*splits;
        const float2 init = resume ? stats[p] : make_float2(-3.402823466e38f, 0.f);
        peak[j] = init.x;
        mass[j] = init.y;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            query[j][i] = q[(qi+j)*128 + lane + 32*i];
            acc[j][i] = resume ? partial[p*128 + lane + 32*i] : make_float2(0.f, 0.f);
        }
    }
    const int end = min(size, pos + qi / NQ + 1);
    for (int t = split; t < end; t += splits) {
        const int base = (t*NKV + kv_head)*128 + lane;
        float score[Batch] = {};
        float2 value[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 key = __half22float2(kc[base + 32*i]);
            value[i] = __half22float2(vc[base + 32*i]);
            #pragma unroll
            for (int j = 0; j < Batch; ++j) {
                score[j] += query[j][i].x*key.x + query[j][i].y*key.y;
            }
        }
        #pragma unroll
        for (int j = 0; j < Batch; ++j) {
            const float s = sum_lanes(score[j]) / 16.f;
            const float r = expf(-fabsf(peak[j] - s));
            const float old = s > peak[j] ? r : 1.f;
            const float weight = s > peak[j] ? 1.f : r;
            peak[j] = fmaxf(peak[j], s);
            mass[j] = mass[j]*old + weight;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                acc[j][i].x = old*acc[j][i].x + weight*value[i].x;
                acc[j][i].y = old*acc[j][i].y + weight*value[i].y;
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < Batch; ++j) {
        const int p = part + j*splits;
        if (!lane) stats[p] = make_float2(peak[j], mass[j]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) partial[p*128 + lane + 32*i] = acc[j][i];
    }
}

extern "C" __global__ void gqa_scan(
        const float2 *q, const half2 *kc, const half2 *vc,
        float2 *partial, float2 *stats, int pos, int splits, int size, int resume) {
    scan<1>(q, kc, vc, partial, stats, pos, splits, size, resume);
}

extern "C" __global__ void gqa_prefill(
        const float2 *q, const half2 *kc, const half2 *vc,
        float2 *partial, float2 *stats, int pos, int splits, int size, int resume) {
    // TP2 has half the available warps; trade one reused head for occupancy.
    scan<Q38_SHARDS == 1 ? 3 : 2>(q, kc, vc, partial, stats, pos, splits, size, resume);
}

// Rebase each unnormalized partial to the global maximum, normalize, gate.
extern "C" __global__ void gqa_finish(
        const float2 *partial, const float2 *stats, const float *qg, float *out, int splits) {
    __shared__ float weights[128];
    const int qi = blockIdx.x, d = threadIdx.x, base = qi*splits;
    float2 stat = d < splits ? stats[base + d] : make_float2(-3.402823466e38f, 0.f);
    float peak = stat.x;
    #pragma unroll
    for (int i = 16; i; i /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, i));
    if (d % 32 == 0) weights[d / 32] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(weights[0], weights[1]), fmaxf(weights[2], weights[3]));
    const float scale = expf(stat.x - peak);
    const float total = sum_block(scale * stat.y);
    weights[d] = scale / total;
    __syncthreads();
    float2 y = make_float2(0.f, 0.f);
    for (int i = 0; i < splits; ++i) {
        const float2 p = partial[(base + i)*128 + d];
        y.x += weights[i]*p.x;
        y.y += weights[i]*p.y;
    }
    const int gate = qi*512 + 256 + 2*d;
    out[qi*256 + 2*d] = y.x * sigmoid(qg[gate]);
    out[qi*256 + 2*d+1] = y.y * sigmoid(qg[gate+1]);
}
