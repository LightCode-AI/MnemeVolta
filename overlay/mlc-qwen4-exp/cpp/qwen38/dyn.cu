// SPDX-License-Identifier: Apache-2.0
// NVRTC: q38_dyn.py prepends the device-callable bodies from attn.cu.
// step = {physical cache index, RoPE time, height, width}, immutable during
// each replay. Check the index before any address arithmetic, even pos + 1.

__device__ __forceinline__ bool valid_step(int pos, int capacity) {
    return static_cast<unsigned>(pos) < static_cast<unsigned>(capacity);
}

__device__ __forceinline__ int active_splits(int pos) {
    // GQA.forward for m=1: min(pos+1, ceil((pos+1)/8), 128).
    return min((pos + 8) / 8, 128);
}

extern "C" __global__ void dyn_prepare(
        const float *qg, const float *k, const float *v, const float *qn, const float *kn,
        float *q, half *kc, half *vc, const int *step, int capacity) {
    const int pos = step[0];
    if (!valid_step(pos, capacity)) return;
    gqa_prepare(qg, k, v, qn, kn, q, kc, vc, pos, step + 1, pos);
}

extern "C" __global__ void dyn_scan(
        const float2 *q, const half2 *kc, const half2 *vc,
        float2 *partial, float2 *stats, const int *step, int capacity) {
    const int pos = step[0];
    if (!valid_step(pos, capacity)) return;
    // Keep the graph grid fixed but run exactly the eager grid's prefix.
    // Each block handles four warps; neither TP layout has a partial block.
    static_assert(NQ % 4 == 0);
    const int splits = active_splits(pos);
    if (int(blockIdx.x) >= NQ / 4 * splits) return;
    gqa_scan(q, kc, vc, partial, stats, pos, splits, capacity, 0);
}

extern "C" __global__ void dyn_finish(
        const float2 *partial, const float2 *stats, const float *qg, float *out,
        const int *step, int capacity) {
    const int pos = step[0];
    if (!valid_step(pos, capacity)) {
        const int i = blockIdx.x * 256 + threadIdx.x * 2;
        out[i] = out[i + 1] = __int_as_float(0x7fc00000);
        return;
    }
    // No read of unused (possibly stale/NaN) splits, even after a reset.
    gqa_finish(partial, stats, qg, out, active_splits(pos));
}
