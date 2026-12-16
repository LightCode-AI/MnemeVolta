// SPDX-License-Identifier: Apache-2.0
// Appended to vector.cu by q38_pack_fast.py. Reuse F32, fp16, iq_code and
// the GGML definitions there, including the precise FP32 dot expression.
// Neither layout changes a quantizer index or rounds a decoded factor.

// S: keep the original payload; cache only the per-group FP32 factors.
// P: also transpose pairs of consecutive blocks to [lane][block in pair]
// so a warp fetches both payloads with one aligned uint2 load per lane.
// Q5's fifth bit remains a separate 32-byte plane per block. The factors
// follow the payload, in the order (scale0, -min0, scale1, -min1) for
// Q4/5, and one shared scale per lane quartet for IQ4_XS.
template<int Q, bool Pair>
struct Layout {
    static constexpr int source = Q == 23 ? 136 : Q == 12 ? 144 : 176;
    static constexpr int payload = source - 128;
    static constexpr int factors = Q == 23 ? 32 : 64;
    static constexpr int stride = factors + (Pair ? (Q == 13 ? 160 : 128) : 0);
};

template<int Q, bool Pair>
__global__ void pack_factors(const Byte* __restrict__ src, Byte* __restrict__ dst, int count) {
    using L = Layout<Q, Pair>;
    const int b = blockIdx.x * blockDim.y + threadIdx.y;
    if (b >= count) return;
    const int lane = threadIdx.x;
    src += size_t(b) * L::source;
    dst += size_t(Pair ? b & ~1 : b) * L::stride;
    if constexpr (Pair) {
        reinterpret_cast<unsigned*>(dst)[2 * lane + (b & 1)] =
            reinterpret_cast<const unsigned*>(src + L::payload)[lane];
        if constexpr (Q == 13) {
            if (lane < 8) reinterpret_cast<unsigned*>(dst + 256)[2 * lane + (b & 1)] =
                reinterpret_cast<const unsigned*>(src + 16)[lane];
        }
        dst += 2 * (L::stride - L::factors);
    }
    if constexpr (Q == 23) {
        if (lane < 8) {
            const uint2 h = *reinterpret_cast<const uint2*>(src);
            const int lo = (h.y >> (4 * lane)) & 15;
            const int hi = (h.x >> (16 + 2 * lane)) & 3;
            reinterpret_cast<float*>(dst)[Pair ? 2 * lane + (b & 1) : lane] =
                fp16(h.x) * ((lo | (hi << 4)) - 32);
        }
    } else if (lane < 4) {
        const unsigned h = *reinterpret_cast<const unsigned*>(src);
        const float d = fp16(h), dm = fp16(h >> 16);
        float2* scale = reinterpret_cast<float2*>(dst) + (Pair ? 8 * (b & 1) : 0);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int g = 2 * lane + j, i = g & 3;
            const int s = src[4+i], m = src[8+i], sm = src[12+i];
            const int sc = g < 4 ? s & 63 : ((s >> 6) << 4) | (sm & 15);
            const int mn = g < 4 ? m & 63 : ((m >> 6) << 4) | (sm >> 4);
            scale[g] = make_float2(d * sc, -dm * mn);
        }
    }
}

template<int Q>
__device__ __forceinline__ void accumulate(unsigned p, unsigned high, float4 dm, float code,
                                           F32 x0, F32 x1, float& a, float& b) {
    unsigned q0 = p & NIBBLES, q1 = (p >> 4) & NIBBLES;
    if constexpr (Q == 13) {
        high >>= 2 * (threadIdx.x >> 3);
        q0 |= (high & 0x01010101u) << 4;
        q1 |= (high & 0x02020202u) << 3;
    }
    if constexpr (Q != 23) {
        a = fmaf(dm.y, x0.sum(), a);
        b = fmaf(dm.w, x1.sum(), b);
    }
    a = fmaf(dm.x, x0.dot<Q>(q0, code), a);
    b = fmaf(dm.z, x1.dot<Q>(q1, code), b);
}

// Process one or two rows per warp. In particular, do not split K across
// multiple warps: each lane's two FMA chains must visit blocks in order.
template<int Q, bool Pair, int Rows>
__global__ void packed_gemv(const float4* __restrict__ x, const Byte* __restrict__ src,
                            const Byte* __restrict__ cache, float* __restrict__ out,
                            int n, int blocks) {
    using L = Layout<Q, Pair>;
    constexpr int step = Pair ? 2 : 1;
    const int row = (blockIdx.x * blockDim.y + threadIdx.y) * Rows;
    if (row >= n) return;  // caller checks divisibility by Rows
    const int lane = threadIdx.x;
    const int g = lane >> (Q == 23 ? 2 : 3);
    constexpr int gap = Q == 23 ? 4 : 8;
    x += 2 * gap * g + (lane & (gap - 1));
    const float code = Q == 23 ? iq_code(lane & 15) : 0.0f;
    cache += size_t(row) * blocks * L::stride;
    if constexpr (!Pair) src += size_t(row) * blocks * L::source;
    float a[Rows] = {}, b[Rows] = {};
    #pragma unroll 1
    for (int i = 0; i < blocks; i += step, x += step * 64, cache += step * L::stride) {
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const Byte* meta = cache + size_t(r) * blocks * L::stride;
            uint2 p, h = {};
            if constexpr (Pair) {
                p = reinterpret_cast<const uint2*>(meta)[lane];
                if constexpr (Q == 13) h = reinterpret_cast<const uint2*>(meta + 256)[lane & 7];
                meta += 2 * (L::stride - L::factors);
            } else {
                const Byte* w = src + (size_t(r) * blocks + i) * L::source;
                p.x = reinterpret_cast<const unsigned*>(w + L::payload)[lane];
                if constexpr (Q == 13) h.x = reinterpret_cast<const unsigned*>(w + 16)[lane & 7];
            }
            float2 scale;
            if constexpr (Q == 23) {
                if constexpr (Pair) scale = reinterpret_cast<const float2*>(meta)[g];
                else scale.x = reinterpret_cast<const float*>(meta)[g];
            }
            #pragma unroll
            for (int j = 0; j < step; ++j) {
                float4 dm;
                if constexpr (Q == 23) {
                    const float d = j == 0 ? scale.x : scale.y;
                    dm = make_float4(d, 0, d, 0);
                } else {
                    dm = reinterpret_cast<const float4*>(meta)[4 * j + g];
                }
                accumulate<Q>(j == 0 ? p.x : p.y, j == 0 ? h.x : h.y, dm, code,
                              F32{x[j * 64]}, F32{x[j * 64 + gap]}, a[r], b[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < Rows; ++r) {
        float sum = a[r] + b[r];
        #pragma unroll
        for (int i = 16; i; i >>= 1) sum += __shfl_down_sync(FULL, sum, i);
        if (!lane) out[row + r] = sum;
    }
}
