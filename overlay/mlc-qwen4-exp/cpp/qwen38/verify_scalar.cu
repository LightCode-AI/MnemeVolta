// SPDX-License-Identifier: Apache-2.0
// Append after vector.cu, quant.cu and verify_dot.cu. No matrix repacking.
// Launch (32,W), (ceil(N/(W*C)), 6/T). Require N%C == 0, K%(32*U) == 0
// and two-byte aligned weights. Fallback: the original verify_scalar.
// C = channels/warp, U = groups per iteration, T = tokens per warp.
template<int Q, int C, int U, int T, bool Fold>
__global__ void scalar6(const float* __restrict__ x, const Byte* __restrict__ packed,
                        float* __restrict__ out, int n, int blocks) {
    static_assert(Q == 20 || Q == 8 || Q == 1);
    static_assert(6 % T == 0 && (!Fold || (Q == 20 && C % 2 == 0)));
    constexpr int groups = Fold ? 2 : 1;
    constexpr int channels = C / groups;
    constexpr int bytes = Q == 1 ? 64 : Q == 8 ? 34 : 18;
    const int first = (blockIdx.x * blockDim.y + threadIdx.y) * C;
    if (first >= n) return; // warp uniform
    const int lane = threadIdx.x;
    const int col = Fold ? lane & 15 : lane;
    const int row = first + (Fold ? lane / 16 : 0);
    const int k = Q == 1 ? blocks : blocks * 32;
    const size_t stride = size_t(k / 32) * bytes;
    const Byte* w = packed + row * stride;
    x += blockIdx.y * T * k + col;
    out += blockIdx.y * T * n;
    // IQ4: keep two copies of the 16-entry codebook in the warp. One
    // indexed SHFL instead of a byte permutation and int->float per weight.
    const float code = Q == 20 ? iq_code(lane & 15) : 0.0f;
    float acc[channels][groups][T] = {};
    #pragma unroll 1
    for (int i = 0; i < k; i += 32 * U, w += bytes * U) {
        #pragma unroll
        for (int u = 0; u < U; ++u) {
            float v[channels][groups];
            #pragma unroll
            for (int c = 0; c < channels; ++c) {
                const Byte* p = w + (groups * c) * stride + u * bytes;
                if constexpr (Q == 1) {
                    v[c][0] = __half2float(reinterpret_cast<const half*>(p)[col]);
                } else {
                    const float d = __half2float(*reinterpret_cast<const half*>(p));
                    if constexpr (Q == 8) {
                        v[c][0] = d * static_cast<signed char>(p[2 + col]);
                    } else {
                        const int pair = p[2 + (lane & 15)];
                        if constexpr (Fold) {
                            // Each half-warp owns a separate output. Lanes
                            // j and j+16 of the reference stay independent.
                            v[c][0] = d * __shfl_sync(FULL, code, pair & 15, 16);
                            v[c][1] = d * __shfl_sync(FULL, code, pair >> 4, 16);
                        } else {
                            const int idx = (pair >> (4 * (lane >> 4))) & 15;
                            v[c][0] = d * __shfl_sync(FULL, code, idx);
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                #pragma unroll
                for (int g = 0; g < groups; ++g) {
                    const float a = x[t * k + i + 32 * u + 16 * g];
                    #pragma unroll
                    for (int c = 0; c < channels; ++c)
                        acc[c][g][t] = __fmaf_rn(a, v[c][g], acc[c][g][t]);
                }
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < channels; ++c) {
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            if constexpr (!Fold) {
                finish_row(acc[c][0][t], out + t * n, row + c);
            } else {
                // Same tree as finish_row: local 16, then 8,4,2,1.
                float sum = __fadd_rn(acc[c][0][t], acc[c][1][t]);
                #pragma unroll
                for (int j = 8; j; j >>= 1)
                    sum = __fadd_rn(sum, __shfl_down_sync(FULL, sum, j, 16));
                if (!col) out[t * n + row + 2 * c] = sum;
            }
        }
    }
}
