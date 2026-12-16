// SPDX-License-Identifier: Apache-2.0
// Compiled after vector.cu and quant.cu (GGML layouts, MIT notice there).
// Keep vector_gemv's lane assignment and two independent FP32 chains per
// token and output channel. Decoding to FP16 or folding the minimum into
// each weight would change the result.
struct VerifyBlock {
    float4 low, high;
    float d0, d1, m0, m1;

    template<int Q>
    __device__ __forceinline__ void load(const Byte* w, int lane, int g, int j, float code) {
        const int octet = lane >> 3;
        unsigned q0, q1;
        if constexpr (Q == 12 || Q == 13) {
            const uint4 h = *reinterpret_cast<const uint4*>(w);
            const int shift = 16 * (octet & 1);
            const unsigned sc = h.y >> shift, mn = h.z >> shift, sm = h.w >> shift;
            const unsigned scales = octet < 2 ? sc & 0x3f3f :
                                    ((sc >> 2) & 0x3030) | (sm & 0x0f0f);
            const unsigned mins = octet < 2 ? mn & 0x3f3f :
                                  ((mn >> 2) & 0x3030) | ((sm >> 4) & 0x0f0f);
            const float d = fp16(h.x), dm = fp16(h.x >> 16);
            d0 = d * int(scales & 255);
            d1 = d * int(scales >> 8);
            m0 = -dm * int(mins & 255);
            m1 = -dm * int(mins >> 8);
            const unsigned p = reinterpret_cast<const unsigned*>(w + (Q == 12 ? 16 : 48))[lane];
            q0 = p & NIBBLES;
            q1 = (p >> 4) & NIBBLES;
            if constexpr (Q == 13) {
                const unsigned hi = reinterpret_cast<const unsigned*>(w + 16)[lane & 7] >> g;
                q0 |= (hi & 0x01010101u) << 4;
                q1 |= (hi & 0x02020202u) << 3;
            }
        } else if constexpr (Q == 14) {
            const unsigned p = word2(w + 4 * lane);
            const unsigned hi = word2(w + 128 + 32 * (g / 4) + j) >> (2 * (g & 1));
            q0 = (p & NIBBLES) | ((hi & 0x03030303u) << 4);
            q1 = ((p >> 4) & NIBBLES) | (hi & 0x30303030u);
            const auto sc = reinterpret_cast<const signed char*>(w + 192) + 2 * g + j / 16;
            const float d = __half2float(*reinterpret_cast<const half*>(w + 208));
            d0 = d * sc[0];
            d1 = d * sc[4];
        } else {
            static_assert(Q == 23);
            const uint2 h = *reinterpret_cast<const uint2*>(w);
            const unsigned p = reinterpret_cast<const unsigned*>(w + 8)[lane];
            q0 = p & NIBBLES;
            q1 = (p >> 4) & NIBBLES;
            const int lo = (h.y >> (4 * g)) & 15;
            const int hi = (h.x >> (16 + 2 * g)) & 3;
            d0 = d1 = fp16(h.x) * ((lo | (hi << 4)) - 32);
        }
        low = F32::decode<Q>(q0, code);
        high = F32::decode<Q>(q1, code);
    }
};

// One warp covers all tokens. Two or four output channels can share
// activation loads and sums. The launcher requires n % Channels == 0;
// any final unused warps return before the first shuffle.
template<int Q, int Bytes, int Unroll = 1, int Rows = 4, int Channels = 1>
__global__ void verify_vector(const float* __restrict__ x, const Byte* __restrict__ packed,
                              float* __restrict__ out, int n, int blocks) {
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * Channels;
    if (row >= n) return;
    const int lane = threadIdx.x, octet = lane >> 3;
    constexpr int gap = Q == 23 ? 16 : Q == 14 ? 64 : 32;
    const int g = Q == 23 ? lane / 4 : Q == 14 ? (octet & 1) + 4 * (octet / 2) : 2 * octet;
    const int j = 4 * (lane & (Q == 23 ? 3 : 7));
    const float code = Q == 23 ? iq_code(lane & 15) : 0.0f;
    const size_t stride = static_cast<size_t>(blocks) * Bytes;
    const Byte* w = packed + row * stride;
    const int k = 256 * blocks;
    float s0[Channels][Rows] = {}, s1[Channels][Rows] = {};
    #pragma unroll Unroll
    for (int b = 0; b < blocks; ++b, w += Bytes) {
        const int i = 256 * b + 32 * g + j;
        VerifyBlock tile[Channels];
        #pragma unroll
        for (int c = 0; c < Channels; ++c)
            tile[c].template load<Q>(w + c * stride, lane, g, j, code);
        #pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const F32 x0 = activation<false>(x + t * k, i, blocks);
            const F32 x1 = activation<false>(x + t * k, i + gap, blocks);
            #pragma unroll
            for (int c = 0; c < Channels; ++c) {
                const VerifyBlock& a = tile[c];
                if constexpr (Q == 12 || Q == 13) {
                    s0[c][t] = fmaf(a.m0, x0.sum(), s0[c][t]);
                    s1[c][t] = fmaf(a.m1, x1.sum(), s1[c][t]);
                }
                s0[c][t] = fmaf(a.d0, x0.dot4(a.low), s0[c][t]);
                s1[c][t] = fmaf(a.d1, x1.dot4(a.high), s1[c][t]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < Channels; ++c) {
        #pragma unroll
        for (int t = 0; t < Rows; ++t)
            finish_row(s0[c][t] + s1[c][t], out + t * n, row + c);
    }
}

// FP16, Q8_0 and IQ4_NL use quant.cu's lane-strided scalar GEMV order.
// FP16 has one value per block, including for K not divisible by 32.
template<int Q, int Bytes, int Rows = 4>
__global__ void verify_scalar(const float* __restrict__ x, const Byte* __restrict__ packed,
                              float* __restrict__ out, int n, int blocks) {
    static_assert(Q == 1 || Q == 8 || Q == 20);
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    if (row >= n) return;
    const int lane = threadIdx.x;
    const Byte* w = packed + static_cast<size_t>(row) * blocks * Bytes;
    const int k = Q == 1 ? blocks : 32 * blocks;
    float sum[Rows] = {};
    #pragma unroll 4
    for (int i = lane; i < k; i += 32) {
        float value;
        if constexpr (Q == 1) value = __half2float(reinterpret_cast<const half*>(w)[i]);
        else value = weight<Q>(w + (i / 32) * Bytes, 0, lane);
        #pragma unroll
        for (int t = 0; t < Rows; ++t) sum[t] = fmaf(x[t * k + i], value, sum[t]);
    }
    #pragma unroll
    for (int t = 0; t < Rows; ++t) finish_row(sum[t], out + t * n, row);
}
