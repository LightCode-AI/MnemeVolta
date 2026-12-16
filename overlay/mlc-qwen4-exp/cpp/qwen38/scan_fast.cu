// SPDX-License-Identifier: Apache-2.0
// NVRTC, SM70. One CTA per (split, KV head); each of its six warps owns
// exactly one of the original scan<1> reductions from attn.cu.
#include <cuda_fp16.h>

static_assert(Q38_SHARDS == 1 || Q38_SHARDS == 2);
constexpr int NKV = 4 / Q38_SHARDS;

// Producer: two warps per token (one for K, one for V), three tokens per
// tile. Keep the next four packed words per lane in flight while computing
// on the current tile. Convert to FP32 just once for all six consumers.
struct Payload {
    half2 words[4];

    __device__ __forceinline__ Payload(const half2 *src, int base) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) words[i] = src[base + 32*i];
    }

    __device__ __forceinline__ void publish(float2 *dst) const {
        #pragma unroll
        for (int i = 0; i < 4; ++i) dst[32*i] = __half22float2(words[i]);
    }
};

// Consumer: preserve lane assignment, FP32 expressions (including the two
// products inside each pair), XOR tree, expf and online rescaling order.
__device__ __forceinline__ void update(const float2 *kv, const float2 *query,
                                       float2 *acc, float &peak, float &mass) {
    float score = 0.f;
    float2 value[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 key = kv[32*i];
        value[i] = kv[128 + 32*i];
        score += query[i].x*key.x + query[i].y*key.y;
    }
    #pragma unroll
    for (int i = 16; i; i /= 2) score += __shfl_xor_sync(0xffffffff, score, i, 32);
    const float s = score / 16.f;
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

extern "C" __global__ void __launch_bounds__(192, 4) scan_fast(
        const float2 *__restrict__ q, const half2 *__restrict__ kc, const half2 *__restrict__ vc,
        float2 *__restrict__ partial, float2 *__restrict__ stats, const int *step, int capacity) {
    // grid.y = 1 for single-step decode, 3 or 4 for a verification block.
    // An overlap with a rejected suffix must only read rows through this row.
    // Place the queries for a split next to each other in the launch
    // order. Their independent warps then request the same prefix lines in
    // L2 rather than sweeping a long KV array several times, one row at a time.
    const int batch = gridDim.y, linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int index = batch == 1 ? linear : batch == 3 ? linear / 3 : linear / 4;
    const int row = linear - index * batch;
    if (step[0] < 0 || step[0] > capacity - batch) return;
    if (batch > 1 && (step[1] < 0 || step[1] > 0x7fffffff - (batch - 1) ||
                      step[2] != step[1] || step[3] != step[1])) return;
    const int pos = step[0] + row;
    q += row * NKV * 6 * 128;
    partial += row * NKV * 6 * 128 * 128;
    stats += row * NKV * 6 * 128;
    const int splits = min((pos + 8) / 8, 128);
    const int split = index / NKV, kv = index % NKV;
    if (split >= splits) return;

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int head = 6*kv + warp;
    float2 query[4], acc[4];
    float peak = -3.402823466e38f, mass = 0.f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        query[i] = q[head*128 + lane + 32*i];
        acc[i] = make_float2(0.f, 0.f);
    }

    // Two alternating 6 KiB tiles laid out as K0,V0,K1,V1,K2,V2. A single
    // CTA barrier both publishes a tile and retires readers of the other.
    // Clamp unused producers on a ragged tail; never touch unwritten KV.
    __shared__ float2 tile[2][6*128];
    const half2 *src = warp & 1 ? vc : kc;
    const int dst = warp*128 + lane;
    int t = split, stage = 0;
    const int offset = (warp / 2)*splits;
    Payload(src, (min(t + offset, pos)*NKV + kv)*128 + lane).publish(tile[0] + dst);
    __syncthreads();

    #pragma unroll 1
    for (; t + 3*splits <= pos; t += 3*splits) {
        const int next = min(t + 3*splits + offset, pos);
        const Payload data(src, (next*NKV + kv)*128 + lane);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            update(tile[stage] + j*256 + lane, query, acc, peak, mass);
        }
        stage ^= 1;
        data.publish(tile[stage] + dst);
        __syncthreads();
    }
    // The last tile contains one to three actual tokens of this split.
    #pragma unroll 1
    for (int j = 0; t <= pos; ++j, t += splits) {
        update(tile[stage] + j*256 + lane, query, acc, peak, mass);
    }

    const int part = head*splits + split;
    if (!lane) stats[part] = make_float2(peak, mass);
    #pragma unroll
    for (int i = 0; i < 4; ++i) partial[part*128 + lane + 32*i] = acc[i];
}
