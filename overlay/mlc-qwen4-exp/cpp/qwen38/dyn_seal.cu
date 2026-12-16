// SPDX-License-Identifier: Apache-2.0
// NVRTC: q38_dyn_seal.py prepends the Seal4 codec and device-callable GQA.

namespace {

__device__ bool seal_valid(int pos, int capacity) {
    return static_cast<unsigned>(pos) < static_cast<unsigned>(capacity);
}

__device__ int seal_boundary(int pos) {
    // For pos < 240 the round-toward-zero of C++ division is immaterial:
    // both the eager floor-divided boundary and this value clamp to 128.
    return max(128, ((pos - 240) / 16) * 16);
}

__device__ bool seal_crossing(int pos, int capacity) {
    return seal_valid(pos, capacity) && pos >= 384 && (pos & 15) == 0;
}

__device__ int seal_splits(int pos) {
    return min((pos + 8) / 8, 128);
}

__device__ int2 seal_window(int pos, int boundary, int window) {
    constexpr int width = Q38_SEAL_WINDOW;
    // Exact specialization of SealGQA.forward(m=1): consume common prefix
    // windows until the unprocessed sequence fits in a window, or reaches
    // the Seal4 boundary. The last prefix window may stop short of width.
    const int tail = min((pos / width) * width, boundary);
    return window < 0 ? make_int2(tail, pos + 1)
                      : make_int2(window * width, min((window + 1) * width, tail));
}

}  // namespace

extern "C" __global__ void dyn_seal_prepare(
        const float *qg, const float *k, const float *v, const float *qn, const float *kn,
        float *q, half *raw, const int *step, int capacity) {
    const int pos = step[0];
    if (!seal_valid(pos, capacity)) return;
    // Singleton prepare can write straight to this row of the live FP16 ring.
    gqa_prepare(qg, k, v, qn, kn, q, raw, raw + 512*NKV*256, pos, step + 1, raw_slot(pos));
}

extern "C" __global__ void dyn_seal_pack(
        const float4 *raw, float4 *tiles, const int *step, int capacity) {
    const int pos = step[0];
    if (!seal_crossing(pos, capacity)) return;
    pack_tiles(raw, tiles, seal_boundary(pos) - 16, NKV);
}

extern "C" __global__ void dyn_seal_encode(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *kt, const half *vt, const int *step, int capacity) {
    const int pos = step[0];
    if (!seal_crossing(pos, capacity)) return;
    seal_blocks(codes, scales, means, table, signs, slots, kt, vt,
                (seal_boundary(pos) / 16 - 1) * NKV);
}

__device__ __forceinline__ void seal_gather_range(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *raw, half *k, half *v, int pos, int window) {
    const int boundary = seal_boundary(pos);
    const auto range = seal_window(pos, boundary, window);
    const int h = threadIdx.x / 32, side = blockIdx.y;
    const vsc_side_buf buf{codes + side*slots*2048, scales + side*slots*32,
                           means + side*slots*66, 4};
    for (int t = range.x + blockIdx.x; t < range.y; t += gridDim.x) {
        half *dst = (side ? v : k) + ((t - range.x)*NKV + h)*256;
        if (t >= 128 && t < boundary) {
            const int index = (t/16*NKV + h)*16 + t%16;
            DecodeVector<4>(buf, slots, table, signs, index, dst);
        } else {
            const half *src = raw + ((side*512 + raw_slot(t))*NKV + h)*256;
            reinterpret_cast<float4*>(dst)[threadIdx.x % 32] =
                reinterpret_cast<const float4*>(src)[threadIdx.x % 32];
        }
    }
}

extern "C" __global__ void dyn_seal_gather(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *raw, half *k, half *v, const int *step, int capacity, int window) {
    if (seal_valid(step[0], capacity))
        seal_gather_range(codes, scales, means, table, signs, slots, raw, k, v, step[0], window);
}

// Every non-tail window starts at a fixed multiple of 8192 and contains
// only sink/encoded rows. Its end is nondecreasing over the three queries.
// A tail can instead jump at an 8K seam or change representation at a seal
// crossing. In that case gather it separately, just before its own scan.
extern "C" __global__ void dyn_seal_gather_three(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *raw, half *k, half *v, const int *steps, int capacity,
        int window, int row) {
    const int p = steps[0];
    if (p < 0 || p > capacity - 3) return;
    int pos = p + 2;
    if (window < 0) {
        const int b = seal_boundary(p), last = seal_boundary(pos);
        if (b != last || seal_window(p, b, -1).x != seal_window(pos, last, -1).x)
            pos = p + row;
        else if (row != 0) return;
    }
    seal_gather_range(codes, scales, means, table, signs, slots, raw, k, v, pos, window);
}

extern "C" __global__ void dyn_seal_scan(
        const float2 *q, const half2 *k, const half2 *v, float2 *partial, float2 *stats,
        const int *step, int capacity, int window) {
    const int pos = step[0];
    if (!seal_valid(pos, capacity)) return;
    const int splits = seal_splits(pos);
    if (blockIdx.x >= NQ * splits / 4) return;
    const auto range = seal_window(pos, seal_boundary(pos), window);
    const int size = range.y - range.x;
    if (size <= 0) return;
    gqa_scan(q, k, v, partial, stats, size - 1, splits, size, range.x != 0);
}

extern "C" __global__ void dyn_seal_finish(
        const float2 *partial, const float2 *stats, const float *qg, float *out,
        const int *step, int capacity) {
    const int pos = step[0];
    if (!seal_valid(pos, capacity)) {
        const int i = blockIdx.x * 256 + threadIdx.x * 2;
        out[i] = out[i + 1] = __int_as_float(0x7fc00000);
        return;
    }
    gqa_finish(partial, stats, qg, out, seal_splits(pos));
}
