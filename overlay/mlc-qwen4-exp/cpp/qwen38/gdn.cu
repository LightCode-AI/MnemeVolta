// SPDX-License-Identifier: Apache-2.0
// NVRTC, SM60/70. Preserve the FP32 reduction trees and [V,K] state of attn.cu.
static_assert(Q38_SHARDS == 1 || Q38_SHARDS == 2);
static_assert(TILE >= 3);
constexpr int GK = 16 / Q38_SHARDS, GV = 3 * GK, GC = 5 * GK * 128;
constexpr float EPS = 1.e-6f;

__device__ __forceinline__ float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}

template<int Width>
__device__ __forceinline__ float sum_lanes(float x) {
    #pragma unroll
    for (int i = Width / 2; i; i /= 2) {
        x += __shfl_xor_sync(0xffffffff, x, i, Width);
    }
    return x;
}

// One CTA per (time tile, head), not one per head for the entire sequence.
// The first tile alone reads history AND replaces it with the last three raw
// rows. Every other CTA gets its left halo from qkv, including the short tail.
extern "C" __global__ void gdn_prepare_long(
        const float *qkv, const float *conv, float *history,
        const float *alpha, const float *beta, const float *a, const float *dt,
        float *x, float2 *rates, int m) {
    constexpr int heads = GC / 128;
    const int tiles = (m + TILE - 1) / TILE;
    const int block = blockIdx.x, d = threadIdx.x;
    if (block >= tiles * heads) {
        const int i = (block - tiles * heads) * 128 + d;
        if (i < m * GV) {
            const float b = alpha[i] + dt[i % GV];
            const float softplus = fmaxf(b, 0.f) + log1pf(expf(-fabsf(b)));
            rates[i] = make_float2(expf(a[i % GV] * softplus), sigmoid(beta[i]));
        }
        return;
    }

    const int first = block / heads * TILE, h = block % heads;
    const int c = h * 128 + d;
    const float *w = conv + 4 * c;
    float raw[TILE + 3];
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        raw[i] = first ? qkv[(first - 3 + i)*GC + c] : history[i*GC + c];
        if (!first) history[i*GC + c] = qkv[(m - 3 + i)*GC + c];
    }
    #pragma unroll
    for (int i = 0; i < TILE; ++i) {
        raw[i+3] = first + i < m ? qkv[(first + i)*GC + c] : 0.f;
    }

    __shared__ float sums[TILE][4];
    float y[TILE];
    #pragma unroll
    for (int i = 0; i < TILE; ++i) {
        float v = raw[i]*w[0] + raw[i+1]*w[1] + raw[i+2]*w[2] + raw[i+3]*w[3];
        y[i] = v * sigmoid(v);
        if (h < 2 * GK) {
            const float sum = sum_lanes<32>(y[i]*y[i]);
            if (!(d & 31)) sums[i][d/32] = sum;
        }
    }
    // Four independent Q/K normalizations share a single barrier. Pack each
    // 64 channels as [16 lanes,4] so the scan can load lane+16*i in float4s.
    const bool qk = h < 2 * GK;
    if (qk) __syncthreads();
    const int packed = (d / 64)*64 + (d % 16)*4 + (d / 16)%4;
    const int dst = h * 128 + (qk ? packed : d);
    #pragma unroll
    for (int i = 0; i < TILE; ++i) {
        if (first + i < m) {
            if (qk) {
                const float sum = (sums[i][0] + sums[i][1]) + (sums[i][2] + sums[i][3]);
                y[i] *= rsqrtf(sum + EPS);
            }
            x[(first + i)*GC + dst] = y[i];
        }
    }
}

struct Slice {
    float v[8];
};

__device__ __forceinline__ Slice load_slice(const float4 *p) {
    const float4 lo = p[0], hi = p[16];
    return {{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w}};
}

// A half warp carries one row throughout. Project the SAME post-update state
// onto Q[t] and K[t+1] in parallel, rather than serializing the two dot chains.
// No rank-one approximation, reordered dot, or extra rounding of the decay.
extern "C" __global__ void gdn_scan_long(
        const float *__restrict__ x, const float2 *__restrict__ rates,
        float *__restrict__ state, float *__restrict__ out, int m) {
    const int qh = blockIdx.x % GK, group = blockIdx.x / GK;
    const int h = (group / 16)*GK + qh;  // tiled GGUF V heads, not adjacent triples
    const int row = h*128 + (group % 16)*8 + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const float4 *q = reinterpret_cast<const float4 *>(x + qh*128) + lane;
    const float4 *k = q + GK*32;
    const float *v = x + 2*GK*128 + row;
    Slice key = load_slice(k);
    float2 rate = rates[h];
    float value = v[0];
    float s[8], mem = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        s[i] = state[row*128 + lane + 16*i];
        mem += s[i]*key.v[i];
    }
    mem = sum_lanes<16>(mem);

    #pragma unroll 1
    for (int t = 0; t < m; ++t) {
        // Clamp the unused final lookahead; never require input padding.
        const int next = min(t + 1, m - 1);
        const Slice query = load_slice(q + t*(GC/4));
        const Slice next_key = load_slice(k + next*(GC/4));
        const float2 next_rate = rates[next*GV + h];
        const float next_value = v[next*GC];
        const float update = rate.y * (value - rate.x * mem);
        float y = 0.f;
        mem = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = rate.x*s[i] + update*key.v[i];
            y += s[i]*query.v[i];
            mem += s[i]*next_key.v[i];
        }
        y = sum_lanes<16>(y);
        mem = sum_lanes<16>(mem);
        if (!lane) out[t*GV*128 + row] = y * rsqrtf(128.f);
        key = next_key;
        rate = next_rate;
        value = next_value;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) state[row*128 + lane + 16*i] = s[i];
}

// One warp per (token,V head). Preserve the four 32-way partial sums, but
// combine them in registers instead of communicating between four warps.
extern "C" __global__ void gdn_finish_long(float *out, const float *z, const float *norm) {
    const int base = (blockIdx.x * 4 + threadIdx.x / 32)*128;
    const int lane = threadIdx.x % 32;
    float y[4], sums[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        y[i] = out[base + lane + 32*i];
        sums[i] = sum_lanes<32>(y[i]*y[i]);
    }
    const float sum = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    const float scale = rsqrtf(sum / 128.f + EPS);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = lane + 32*i;
        const float gate = z[base + d];
        out[base + d] = y[i] * scale * norm[d] * (gate * sigmoid(gate));
    }
}
