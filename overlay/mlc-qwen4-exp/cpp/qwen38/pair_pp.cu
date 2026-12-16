// SPDX-License-Identifier: Apache-2.0
// NVRTC: appended to gdn.cu for its prepare kernel, packed Q/K layout and
// reduction helpers. Only the inputs of the *next* GEMM are rounded to half.
#include <cuda_fp16.h>

static_assert(Q38_SHARDS == 2);

struct alignas(8) Pair4 {
    half2 lo, hi;
};

__device__ __forceinline__ float warp_sum(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

// One slot per invocation. As in exchange.cu, the *local* partial must be
// rounded to FP16 too. Reduce in rank order and retain the FP32 residual.
// The normalization uses exactly the 256-thread reduction of fuse.cu.
extern "C" __global__ void pair_norm(float4 *x, const Pair4 *rank0, const Pair4 *rank1,
                                      const float4 *w, Pair4 *dst, int residual) {
    const int t = threadIdx.x;
    const int base = blockIdx.x * 1280 + t;
    float4 row[5];
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const int i = base + 256*j;
        float4 a = x[i];
        if (residual) {
            const Pair4 u = rank0[i], v = rank1[i];
            const float2 r = __half22float2(u.lo), s = __half22float2(u.hi);
            const float2 p = __half22float2(v.lo), q = __half22float2(v.hi);
            a.x = __fadd_rn(a.x, __fadd_rn(r.x, p.x));
            a.y = __fadd_rn(a.y, __fadd_rn(r.y, p.y));
            a.z = __fadd_rn(a.z, __fadd_rn(s.x, q.x));
            a.w = __fadd_rn(a.w, __fadd_rn(s.y, q.y));
            x[i] = a;
        }
        row[j] = a;
        sum += (a.x*a.x + a.y*a.y) + (a.z*a.z + a.w*a.w);
    }
    __shared__ float scratch[8];
    sum = warp_sum(sum);
    if (!(t & 31)) scratch[t >> 5] = sum;
    __syncthreads();
    if (t < 32) {
        sum = warp_sum(t < 8 ? scratch[t] : 0.f);
        if (!t) scratch[0] = sum;
    }
    __syncthreads();
    const float scale = rsqrtf(scratch[0] / 5120.f + 1.e-6f);
    #pragma unroll
    for (int j = 0; j < 5; ++j) {
        const float4 a = row[j], b = w[t + 256*j];
        dst[base + 256*j] = {__floats2half2_rn(a.x*(b.x*scale), a.y*(b.y*scale)),
                             __floats2half2_rn(a.z*(b.z*scale), a.w*(b.w*scale))};
    }
}

// Shapes are multiples of whole 256-thread blocks of pairs.
extern "C" __global__ void pair_swiglu(const float2 *gate, const float2 *up, half2 *dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float2 g = gate[i], u = up[i];
    dst[i] = __floats2half2_rn(u.x * (g.x / (1.f + expf(-g.x))),
                               u.y * (g.y / (1.f + expf(-g.y))));
}

// Interleaved [1024, gate | up] rows from the combined TP2 FFN GEMM.
extern "C" __global__ void pair_joined_swiglu(const float2* src, half2* dst) {
    constexpr int width = 8704 / 2;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int offset = i + (i / width) * width;
    const float2 g = src[offset], u = src[offset + width];
    dst[i] = __floats2half2_rn(u.x * (g.x / (1.f + expf(-g.x))),
                               u.y * (g.y / (1.f + expf(-g.y))));
}

// gdn_scan_long with twice as many independent CTAs. Never let lookahead at
// the end of one stream read the first key, rate or value of the other stream.
extern "C" __global__ void pair_scan(const float *__restrict__ x,
                                      const float2 *__restrict__ rates,
                                      float *left, float *right, float *out, int m) {
    const int slot = blockIdx.y;
    float *state = slot ? right : left;
    x += slot*m*GC;
    rates += slot*m*GV;
    out += slot*m*GV*128;
    const int qh = blockIdx.x % GK, group = blockIdx.x / GK;
    const int h = (group / 16)*GK + qh;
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

// Keep the FP32 gate and the four warp reductions of gdn_finish_long, but
// write the operand of ssm_out directly. No intermediate concatenation.
extern "C" __global__ void pair_finish(const float *out, const float *z,
                                        const float *norm, half *dst) {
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
        dst[base + d] = __float2half_rn(y[i] * scale * norm[d] * (gate * sigmoid(gate)));
    }
}
