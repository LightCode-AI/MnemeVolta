// SPDX-License-Identifier: Apache-2.0
// NVRTC adapters for cpp/sealkv/volta_seal_codec.cu. No CUDA host runtime,
// C++ standard library or C ABI launchers are required by this translation unit.
#include <cuda_fp16.h>
#include <math_constants.h>
using int8_t = signed char;
using uint8_t = unsigned char;
using uint32_t = unsigned int;

// @VSC_DEVICE_CODE@

static_assert(kTokens == 16 && kDim == 256 && VSC_MEAN_HALF_WORDS == 66,
              "Seal4 layout changed");

// The first 128 positions never wrap. At the start of a chunk the oldest
// still-needed raw row is at most 255 positions back. Append <=128 new rows
// before sealing: even the first block becoming sealed still fits in 384.
__device__ int raw_slot(int pos) {
    return pos < 128 ? pos : 128 + (pos - 128) % 384;
}

// Raw storage is [time, head, channel]. Copy once, including wrap-around.
extern "C" __global__ void append_raw(const float4* src, float4* raw, int pos) {
    const int t = blockIdx.x, stride = blockDim.x;
    raw[(blockIdx.y*512 + raw_slot(pos+t))*stride + threadIdx.x] =
        src[(blockIdx.y*gridDim.x + t)*stride + threadIdx.x];
}

// Supply EncodeBlocksSplit4 with contiguous runs of independent 16x256
// tiles. Its slot index here is (absolute block * heads + KV head).
extern "C" __global__ void pack_tiles(const float4* raw, float4* tiles, int pos, int heads) {
    const int t = blockIdx.x, h = threadIdx.x / 32, d = threadIdx.x % 32;
    const int dst = ((t/16)*heads + h)*16 + t%16;
    tiles[(blockIdx.y*gridDim.x*heads + dst)*32 + d] =
        raw[(blockIdx.y*512 + raw_slot(pos+t))*blockDim.x + threadIdx.x];
}

extern "C" __global__ void seal_blocks(uint8_t* codes, half* scales, half* means,
        const half* table, const int8_t* signs, int slots, const half* k, const half* v,
        int first_slot) {
    vsc_side_buf keys{codes, scales, means, 4};
    vsc_side_buf values{codes + slots*2048, scales + slots*32, means + slots*66, 4};
    vsc_pool pool{slots, keys, values, table, signs};
    EncodeBlocksSplit4(pool, k, v, first_slot);
}

// One warp per KV vector, writing directly to token-major gqa_scan windows.
extern "C" __global__ void gather(uint8_t* codes, half* scales, half* means,
        const half* table, const int8_t* signs, int slots, const half* raw,
        half* k, half* v, int first, int boundary) {
    const int t = blockIdx.x + first, h = threadIdx.x / 32, heads = blockDim.x / 32;
    const int side = blockIdx.y * slots;
    half* dst = (blockIdx.y ? v : k) + (blockIdx.x*heads + h)*256;
    if (t >= 128 && t < boundary) {
        vsc_side_buf buf{codes + side*2048, scales + side*32, means + side*66, 4};
        const int index = (t/16*heads + h)*16 + t%16;
        DecodeVector<4>(buf, slots, table, signs, index, dst);
    } else {
        const half* src = raw + ((blockIdx.y*512 + raw_slot(t))*heads + h)*256;
        ((float4*)dst)[threadIdx.x % 32] = ((const float4*)src)[threadIdx.x % 32];
    }
}
