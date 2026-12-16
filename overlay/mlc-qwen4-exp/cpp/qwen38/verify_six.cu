// SPDX-License-Identifier: Apache-2.0
// Appended to vector.cu, quant.cu and verify_dot.cu. Reuse their GGML
// definitions, IQ codebook, FP32 dot4 and singleton reduction tree.

// Each octet fetches the header for one output channel. The payload is
// coalesced across all 32 lanes. Keep next-block reads inside the same row.
struct IQSixBlock {
    uint2 header;
    unsigned codes[4];

    __device__ __forceinline__ void load(const Byte* w, int stride, int lane) {
        header = *reinterpret_cast<const uint2*>(w + (lane / 8) * stride);
        #pragma unroll
        for (int c = 0; c < 4; ++c)
            codes[c] = reinterpret_cast<const unsigned*>(w + c * stride + 8)[lane];
    }
};

template<int Blocks>
__global__ void verify_iq_six(const float4* __restrict__ x, const Byte* __restrict__ packed,
                              float* __restrict__ out, int n) {
    constexpr int stride = 136 * Blocks;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * 4;
    if (row >= n) return;
    const int lane = threadIdx.x, group = lane & 7;
    const int i = 8 * (lane / 4) + lane % 4;
    const float code = iq_code(lane & 15);
    const Byte* w = packed + size_t(row) * stride;
    float sum[2][4][6] = {};
    IQSixBlock next;
    next.load(w, stride, lane);
    #pragma unroll 1
    for (int b = 0; b < Blocks; ++b, w += 136) {
        const IQSixBlock raw = next;
        if (b + 1 < Blocks) next.load(w + 136, stride, lane);
        const uint2 h = raw.header;
        const unsigned lo = (h.y >> (4 * group)) & 15;
        const unsigned hi = (h.x >> (12 + 2 * group)) & 48;
        const float scale = fp16(h.x) * (int(lo | hi) - 32);
        float d[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) d[c] = __shfl_sync(FULL, scale, 8*c + lane/4);
        #pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            float4 weights[4];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const unsigned v = raw.codes[c] >> (4 * plane);
                weights[c] = F32::decode<23>(v & NIBBLES, code);
            }
            #pragma unroll
            for (int t = 0; t < 6; ++t) {
                const F32 a{x[(t * Blocks + b) * 64 + i + 4 * plane]};
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                    sum[plane][c][t] = __fmaf_rn(d[c], a.dot4(weights[c]), sum[plane][c][t]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        #pragma unroll
        for (int t = 0; t < 6; ++t)
            finish_row(__fadd_rn(sum[0][c][t], sum[1][c][t]), out + t*n, row+c);
    }
}

// Q4_K, K=5120. Each warp packs a token pair at a single K block.
// Per block: 3*32 float4 sums followed (after ALL sums) by 12*32 float4s.
extern "C" __global__ void verify_pack_six(const float4* __restrict__ x,
                                            float4* __restrict__ dst) {
    constexpr int blocks = 20;
    const int b = blockIdx.x, pair = blockIdx.y, lane = threadIdx.x;
    const int col = (lane / 8) * 16 + lane % 8;
    float sums[4];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int t = 2 * pair + j;
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const F32 a{x[(t * blocks + b) * 64 + col + 8*p]};
            sums[2*j+p] = a.sum();
            dst[blocks * 96 + (b * 12 + p * 6 + t) * 32 + lane] = a.v;
        }
    }
    dst[(b * 3 + pair) * 32 + lane] = make_float4(sums[0], sums[1], sums[2], sums[3]);
}

// All four unsigned bytes are <=31. Their FP32 conversions are exact;
// in the PRMT version the high bytes encode 2^23, with a unit ULP.
template<bool Permute>
__device__ __forceinline__ float4 six_codes(unsigned v) {
    if constexpr (!Permute) return F32::decode<12>(v, 0.f);
    constexpr unsigned bias = 0x4b000000u;
    return make_float4(__uint_as_float(__byte_perm(v, bias, 0x7650)) - 8388608.f,
                       __uint_as_float(__byte_perm(v, bias, 0x7651)) - 8388608.f,
                       __uint_as_float(__byte_perm(v, bias, 0x7652)) - 8388608.f,
                       __uint_as_float(__byte_perm(v, bias, 0x7653)) - 8388608.f);
}

// Two channels per warp. K runs in its original order, including both
// asymmetric corrections. U=2 shares a header instruction over 2x2 blocks.
template<int Q, int U, int Fixed, bool Staged, bool Permute>
__global__ void verify_qk_six(const float4* __restrict__ x, const Byte* __restrict__ packed,
                              float* __restrict__ out, int n, int blocks,
                              const float4* __restrict__ aux) {
    static_assert((Q == 12 || Q == 13) && (U == 1 || U == 2));
    static_assert(!Staged || (Fixed == 20 && Q == 12));
    constexpr int bytes = Q == 12 ? 144 : 176;
    const int nb = Fixed ? Fixed : blocks;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * 2;
    if (row >= n) return;
    const int lane = threadIdx.x, oct = lane / 8, g = 2 * oct;
    const int stride = nb * bytes;
    const Byte* w = packed + size_t(row) * stride;
    float sum[2][2][6] = {};
    #pragma unroll 1
    for (int b = 0; b < nb; b += U, w += U * bytes) {
        const uint4 h = *reinterpret_cast<const uint4*>(w + (oct & 1) * stride + (oct / 2 % U) * bytes);
        const int shift = (lane & 3) * 8;
        const unsigned sc = h.y >> shift, mn = h.z >> shift, sm = h.w >> shift;
        const float scale = fp16(h.x) * int(lane & 4 ? ((sc >> 2) & 48) | (sm & 15) : sc & 63);
        const float bias = -fp16(h.x >> 16) * int(lane & 4 ? ((mn >> 2) & 48) | ((sm >> 4) & 15) : mn & 63);
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            VerifyBlock weights[2];
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const Byte* v = w + c * stride + u * bytes;
                const int source = (2*u + c)*8 + g;
                auto& a = weights[c];
                a.d0 = __shfl_sync(FULL, scale, source);
                a.d1 = __shfl_sync(FULL, scale, source + 1);
                a.m0 = __shfl_sync(FULL, bias, source);
                a.m1 = __shfl_sync(FULL, bias, source + 1);
                const unsigned data = reinterpret_cast<const unsigned*>(v + (Q == 12 ? 16 : 48))[lane];
                unsigned lo = data & NIBBLES, hi = (data >> 4) & NIBBLES;
                if constexpr (Q == 13) {
                    const unsigned bits = reinterpret_cast<const unsigned*>(v + 16)[lane & 7] >> g;
                    lo |= (bits << 4) & 0x10101010u;
                    hi |= (bits << 3) & 0x10101010u;
                }
                a.low = six_codes<Permute>(lo);
                a.high = six_codes<Permute>(hi);
            }
            #pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                #pragma unroll
                for (int t = 0; t < 6; ++t) {
                    F32 a;
                    float sx;
                    if constexpr (Staged) {
                        a.v = aux[nb*96 + ((b+u)*12 + plane*6 + t)*32 + lane];
                        const float4 z = aux[((b+u)*3 + t/2)*32 + lane];
                        sx = t & 1 ? (plane ? z.w : z.z) : (plane ? z.y : z.x);
                    } else {
                        a.v = x[(t*nb + b+u)*64 + (g + plane)*8 + (lane & 7)];
                        sx = a.sum();
                    }
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const auto& v = weights[c];
                        const float dot = a.dot4(plane ? v.high : v.low);
                        float& acc = sum[plane][c][t];
                        acc = __fmaf_rn(plane ? v.m1 : v.m0, sx, acc);
                        acc = __fmaf_rn(plane ? v.d1 : v.d0, dot, acc);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int t = 0; t < 6; ++t)
            finish_row(__fadd_rn(sum[0][c][t], sum[1][c][t]), out + t*n, row+c);
    }
}
