// SPDX-License-Identifier: Apache-2.0
// Appended to dyn_seal.cu in its opt-in NVRTC module.

extern "C" __global__ void dyn_seal_gather_three_hot(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *raw, half *k, half *v, const int *steps, int capacity,
        int window, int row, half *hot, uint8_t *seen, int hot_count) {
    const int p = steps[0];
    if (capacity < 3 || p < 0 || p > capacity - 3 || row < 0 || row > 2 ||
        !hot || !seen || hot_count <= 0) return;

    // Same shared prefix and per-row tail selection as dyn_seal_gather_three.
    int pos = p + 2;
    if (window < 0) {
        const int b = seal_boundary(p), last = seal_boundary(pos);
        if (b != last || seal_window(p, b, -1).x != seal_window(pos, last, -1).x)
            pos = p + row;
        else if (row != 0) return;
    }

    // A crossing in [p, p+2] may expose a newly sealed block to some rows,
    // but a rejected crossing must not leave any cached entries for it.
    const int stable = min(p, seal_boundary(p - 1));
    const int boundary = seal_boundary(pos);
    const auto range = seal_window(pos, boundary, window);
    const int lane = threadIdx.x % 32, h = threadIdx.x / 32, side = blockIdx.y;
    const vsc_side_buf buf{codes + side*slots*2048, scales + side*slots*32,
                           means + side*slots*66, 4};
    for (int t = range.x + blockIdx.x; t < range.y; t += gridDim.x) {
        half *dst = (side ? v : k) + ((t - range.x)*NKV + h)*256;
        if (t >= 128 && t < boundary) {
            const bool cacheable = t < stable && t - 128 < hot_count;
            int key = 0;
            if (cacheable) {
                key = (side * hot_count + t - 128)*NKV + h;
                const int hit = lane == 0 ? seen[key] : 0;
                if (__shfl_sync(0xffffffffu, hit, 0)) {
                    reinterpret_cast<float4*>(dst)[lane] =
                        reinterpret_cast<const float4*>(hot + key*256)[lane];
                    continue;
                }
            }

            const int index = (t/16*NKV + h)*16 + t%16;
            DecodeVector<4>(buf, slots, table, signs, index, dst);
            if (cacheable) {
                // DecodeVector writes these exact half words in this lane.
                half *entry = hot + key*256;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int d = j*32 + lane;
                    entry[d] = dst[d];
                }
                // Each entry has one owning warp and can only be read by a
                // later same-stream launch, after all of its stores complete.
                if (lane == 0) seen[key] = 1;
            }
        } else {
            const half *src = raw + ((side*512 + raw_slot(t))*NKV + h)*256;
            reinterpret_cast<float4*>(dst)[lane] = reinterpret_cast<const float4*>(src)[lane];
        }
    }
}
