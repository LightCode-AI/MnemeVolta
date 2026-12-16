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
