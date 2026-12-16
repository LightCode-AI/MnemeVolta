// SPDX-License-Identifier: Apache-2.0
// Eager-only adapters. The packed tiles go through seal.cu's existing encoder.
#include <vector_types.h>

namespace {

// Match the live SealGQA ring in seal.cu: 128 sink + 384 rolling rows.
__device__ __forceinline__ int ring_slot(int pos) {
    return pos < 128 ? pos : 128 + (pos - 128) % 384;
}

constexpr int kBatchRows = 512;
constexpr int kRingRows = 512;

}  // namespace

// Grid: (number of tokens to seal, K/V); one warp per local KV head.
// Source: [side, time, head, 256 half]. Destination: [side, block, head, 16, 256 half].
extern "C" __global__ void pack_batch_tiles(const float4* raw, const float4* prepared,
                                           float4* tiles, int pos, int first) {
    const int t = blockIdx.x;
    const int absolute = first + t;
    const int side = blockIdx.y, stride = blockDim.x;
    const int h = threadIdx.x / 32, d = threadIdx.x % 32, heads = stride / 32;
    const int dst = ((t / 16) * heads + h) * 16 + t % 16;
    const float4* source = absolute < pos ? raw + (side * kRingRows + ring_slot(absolute)) * stride
                                         : prepared + (side * kBatchRows + absolute - pos) * stride;
    tiles[(side * gridDim.x * heads + dst) * 32 + d] = source[threadIdx.x];
}

// Exactly one chronological 128-row append, but the source side stride is 512.
extern "C" __global__ void append_batch_band(const float4* prepared, float4* raw,
                                             int pos, int offset) {
    const int t = blockIdx.x, side = blockIdx.y, stride = blockDim.x;
    raw[(side * kRingRows + ring_slot(pos + t)) * stride + threadIdx.x] =
        prepared[(side * kBatchRows + offset + t) * stride + threadIdx.x];
}
