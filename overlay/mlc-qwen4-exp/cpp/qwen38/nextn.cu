// SPDX-License-Identifier: Apache-2.0
// q38_nextn.py prepends attn.cu with gqa_prepare callable as a device
// function. Skip its query CTAs entirely: replay needs only K normalization,
// text RoPE and the FP16 K/V stores, with the same rounding as draft decode.
extern "C" __global__ void nextn_append(const float *k, const float *v, const float *kn,
                                        half *kc, half *vc, int pos) {
    static_assert(NQ == 24 && NKV == 4);
    if (blockIdx.x < NQ) return;
    gqa_prepare(nullptr, k, v, nullptr, kn, nullptr, kc, vc, pos, nullptr, pos);
}

// The first draft step wrote the exact anchor KV. Only publish count-1
// recomputed successors and carry the last *verified* target state forward.
extern "C" __global__ void nextn_repair(const float *k, const float *v, const float *kn,
                                        half *kc, half *vc, const int2 *publication,
                                        const float *main, float *pending, int capacity) {
    static_assert(NQ == 24 && NKV == 4);
    const int2 step = publication[0];
    const int pos = step.x, count = step.y;
    if (count < 1 || count > 3 || pos < 1 || pos > capacity - 3) return;  // also warmup
    if (blockIdx.x < NQ) {
        // Use the otherwise idle query CTAs for one 5120-float row.
        const int i = blockIdx.x * 128 + threadIdx.x;
        if (!blockIdx.y && i < 1280)
            reinterpret_cast<float4*>(pending)[i] =
                reinterpret_cast<const float4*>(main + (count - 1) * 5120)[i];
    } else if (int(blockIdx.y) < count - 1) {
        gqa_prepare(nullptr, k, v, nullptr, kn, nullptr, kc, vc, pos + 1, nullptr, pos + 1);
    }
}
