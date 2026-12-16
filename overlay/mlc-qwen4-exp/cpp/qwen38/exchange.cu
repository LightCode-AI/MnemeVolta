// SPDX-License-Identifier: Apache-2.0
// NVRTC. A stripe is a whole number of 5120-wide rows. Only the two
// persistent FP16 buffers and the pinned mailbox need half2 alignment.
#include <cuda_fp16.h>

extern "C" __global__ void pack_stripe(const float *src, half2 *local,
                                       half2 *mapped, int start, int pairs) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= pairs) return;
    const int i = start + t;
    const half2 h = __floats2half2_rn(src[2*i], src[2*i + 1]);
    local[i] = h;
    // Coalesced posted writes, not mapped reads. Completion of this kernel
    // precedes the stripe-ready event used by the peer's H2D copy engine.
    if (mapped) mapped[i] = h;
}

extern "C" __global__ void add_residual(float *x, const half2 *rank0,
                                       const half2 *rank1, int pairs) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    const float2 a = __half22float2(rank0[i]);
    const float2 b = __half22float2(rank1[i]);
    // The local partial must go through exactly the same rounding as the
    // remote one. Do not add in FP16 or reassociate the two FP32 additions.
    x[2*i]     = __fadd_rn(x[2*i],     __fadd_rn(a.x, b.x));
    x[2*i + 1] = __fadd_rn(x[2*i + 1], __fadd_rn(a.y, b.y));
}
