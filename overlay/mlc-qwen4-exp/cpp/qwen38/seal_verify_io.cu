// SPDX-License-Identifier: Apache-2.0
// Appended to dyn_seal.cu in its NVRTC module. Verification is text-only.

namespace {

__device__ __forceinline__ bool seal_verify_three_valid(int pos, int capacity) {
    // Validate the full append before any arithmetic or live-cache write.
    return capacity >= 3 && pos >= 0 && pos <= capacity - 3;
}

__device__ __forceinline__ int seal_verify_three_crossing(int pos, int capacity) {
    if (!seal_verify_three_valid(pos, capacity)) return -1;
    // Find the first multiple of 16 at or above pos, but reject the offset
    // before adding it: only the three validated positions may be visited.
    const int offset = (16 - (pos & 15)) & 15;
    if (offset > 2) return -1;
    const int crossing = pos + offset;
    return seal_crossing(crossing, capacity) ? crossing : -1;
}

constexpr int SEAL_VERIFY_ROW_PARTS = NQ * 128;

}  // namespace

extern "C" __global__ void dyn_seal_prepare_three(
        const float *qg, const float *k, const float *v, const float *qn, const float *kn,
        float *q, half *raw, const int *steps, int capacity) {
    const int pos = steps[0], row = blockIdx.y;
    if (!seal_verify_three_valid(pos, capacity)) return;
    // gqa_prepare adds the row to both the text position and cache position.
    // Offset the latter so each row lands in its own wrapped ring slot.
    gqa_prepare(qg, k, v, qn, kn, q, raw, raw + 512*NKV*256,
                pos, nullptr, raw_slot(pos + row) - row);
}

extern "C" __global__ void dyn_seal_pack_three(
        const float4 *raw, float4 *tiles, const int *steps, int capacity) {
    const int crossing = seal_verify_three_crossing(steps[0], capacity);
    if (crossing < 0) return;
    pack_tiles(raw, tiles, seal_boundary(crossing) - 16, NKV);
}

extern "C" __global__ void dyn_seal_encode_three(
        uint8_t *codes, half *scales, half *means, const half *table, const int8_t *signs,
        int slots, const half *kt, const half *vt, const int *steps, int capacity) {
    const int crossing = seal_verify_three_crossing(steps[0], capacity);
    if (crossing < 0) return;
    seal_blocks(codes, scales, means, table, signs, slots, kt, vt,
                (seal_boundary(crossing) / 16 - 1) * NKV);
}

extern "C" __global__ void dyn_seal_finish_three(
        const float2 *partial, const float2 *stats, const float *qg, float *out,
        const int *steps, int capacity) {
    const int pos = steps[0], row = blockIdx.y;
    out += row*NQ*256;
    if (!seal_verify_three_valid(pos, capacity)) {
        const int i = blockIdx.x * 256 + threadIdx.x * 2;
        out[i] = out[i + 1] = __int_as_float(0x7fc00000);
        return;
    }
    gqa_finish(partial + row*SEAL_VERIFY_ROW_PARTS*128, stats + row*SEAL_VERIFY_ROW_PARTS,
               qg + row*NQ*512, out, seal_splits(pos + row));
}
