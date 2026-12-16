// SPDX-License-Identifier: Apache-2.0
// Appended to scan_fast.cu. One CTA owns the six query heads of a KV head
// and one original split. Compute scores in parallel over tokens, but advance
// the numerator and denominator in the same order as the singleton scan.
template<int Warps, int Tile, int Unroll>
__global__ void scan_tile(const float2* __restrict__ q, const half2* __restrict__ kc,
                          const half2* __restrict__ vc, float2* __restrict__ partial,
                          float2* __restrict__ stats, const int* step, int capacity) {
    static_assert(Warps == 4 || Warps == 8);
    static_assert(Tile % 32 == 0 && Tile <= 128);
    constexpr int threads = 32 * Warps, cols = 256 / threads;
    const int batch = gridDim.y, linear = blockIdx.y * gridDim.x + blockIdx.x;
    const int index = batch == 1 ? linear : batch == 3 ? linear / 3 : linear / 4;
    const int row = linear - index * batch;
    if (step[0] < 0 || step[0] > capacity - batch) return;
    if (batch > 1 && (step[1] < 0 || step[1] > 0x7fffffff - (batch - 1) ||
                      step[1] != step[2] || step[1] != step[3])) return;
    const int pos = step[0] + row, splits = min((pos + 8) / 8, 128);
    const int split = index / NKV, kv = index % NKV;
    if (split >= splits) return;
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int heads = row * NKV * 6 + kv * 6;
    const int first = row * NKV * 6 * 128 + kv * 6 * splits + split;
    const int n = 1 + (pos - split) / splits;
    __shared__ float scores[6][Tile + 1];
    __shared__ float2 factors[6][Tile + 1];
    __shared__ float peaks[6];
    float2 query[6][4];
    #pragma unroll
    for (int h = 0; h < 6; ++h) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) query[h][d] = q[(heads + h)*128 + lane + d*32];
    }
    float acc[6][cols] = {}, mass = 0.f;
    constexpr float neg = -3.402823466e38f;
    for (int start = 0; start < n; start += Tile) {
        const int count = min(Tile, n - start);
        const int base = (split + start*splits)*NKV + kv;
        #pragma unroll 1
        for (int j = warp; j < count; j += Warps) {
            const int ix = (base + j*splits*NKV)*128 + lane;
            float dot[6] = {};
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                const float2 key = __half22float2(kc[ix + d*32]);
                #pragma unroll
                for (int h = 0; h < 6; ++h)
                    dot[h] += query[h][d].x*key.x + query[h][d].y*key.y;
            }
            #pragma unroll
            for (int delta = 16; delta; delta /= 2) {
                #pragma unroll
                for (int h = 0; h < 6; ++h)
                    dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], delta);
            }
            #pragma unroll
            for (int h = 0; h < 6; ++h) if (lane == h) scores[h][j] = dot[h] / 16.f;
        }
        __syncthreads();
        for (int h = warp; h < 6; h += Warps) {
            float carry = start ? peaks[h] : neg;
            #pragma unroll
            for (int j = 0; j < Tile; j += 32) {
                const int t = j + lane;
                const float s = t < count ? scores[h][t] : neg;
                float peak = fmaxf(carry, s);
                #pragma unroll
                for (int d = 1; d < 32; d *= 2) {
                    const float x = __shfl_up_sync(0xffffffffu, peak, d);
                    if (lane >= d) peak = fmaxf(peak, x);
                }
                const float prev_lane = __shfl_up_sync(0xffffffffu, peak, 1);
                const float prev = lane ? prev_lane : carry;
                carry = __shfl_sync(0xffffffffu, peak, 31);
                const float r = expf(-fabsf(prev - s));
                if (t < count) factors[h][t] = s > prev ? make_float2(r, 1.f) : make_float2(1.f, r);
            }
            if (!lane) peaks[h] = carry;
        }
        __syncthreads();
        #pragma unroll Unroll
        for (int j = 0; j < count; ++j) {
            const int offset = (base + j*splits*NKV)*128;
            float val[cols];
            if constexpr (cols == 2) {
                const float2 v = __half22float2(vc[offset + tid]);
                val[0] = v.x; val[1] = v.y;
            } else {
                val[0] = __half2float(reinterpret_cast<const half*>(vc + offset)[tid]);
            }
            if (tid < 6) {
                const float2 a = factors[tid][j];
                mass = mass*a.x + a.y;
            }
            #pragma unroll
            for (int h = 0; h < 6; ++h) {
                const float2 a = factors[h][j];
                #pragma unroll
                for (int c = 0; c < cols; ++c)
                    acc[h][c] = a.x*acc[h][c] + a.y*val[c];
            }
        }
        // The next iteration writes scores, never factors or peaks, before
        // the first CTA barrier. All consumers have retired at that barrier.
    }
    #pragma unroll
    for (int h = 0; h < 6; ++h) {
        float2* dest = partial + (first + h*splits)*128;
        if constexpr (cols == 2) dest[tid] = make_float2(acc[h][0], acc[h][1]);
        else reinterpret_cast<float*>(dest)[tid] = acc[h][0];
    }
    if (tid < 6) stats[first + tid*splits] = make_float2(peaks[tid], mass);
}
