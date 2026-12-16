// SPDX-License-Identifier: Apache-2.0
// NVRTC: q38_verify_kv.py prepends attn.cu (device GQA bodies) and dyn.cu.
// Validate the *whole* append before doing position arithmetic. The warmup
// sentinel and a short tail must not even partially overwrite the live KV.
__device__ __forceinline__ bool verify_window(const int *step, int capacity) {
    const int rows = gridDim.y;
    return step[0] >= 0 && step[0] <= capacity - rows &&
           step[1] >= 0 && step[1] <= 0x7fffffff - (rows - 1) &&
           step[1] == step[2] && step[1] == step[3];
}

extern "C" __global__ void verify_gqa_prepare(
        const float *qg, const float *k, const float *v, const float *qn, const float *kn,
        float *q, half *kc, half *vc, const int *step, int capacity) {
    if (!verify_window(step, capacity)) return;
    // gqa_prepare already uses blockIdx.y for the row and the +t text offset.
    gqa_prepare(qg, k, v, qn, kn, q, kc, vc, step[1], nullptr, step[0]);
}

// Rebase to one query row so the scan sees exactly the causal prefix and
// active partition count of that row's DynamicGQA. Adjacent rows can straddle
// a split transition. Use a fixed outer pitch, not a padded inner reduction.
constexpr int ROW_PARTS = NQ * 128;
extern "C" __global__ void verify_gqa_scan(
        const float2 *q, const half2 *kc, const half2 *vc,
        float2 *partial, float2 *stats, const int *step, int capacity) {
    if (!verify_window(step, capacity)) return;
    const int row = blockIdx.y, pos = step[0] + row;
    const int splits = active_splits(pos);
    if (int(blockIdx.x) >= NQ / 4 * splits) return;
    gqa_scan(q + row*NQ*128, kc, vc, partial + row*ROW_PARTS*128, stats + row*ROW_PARTS,
             pos, splits, capacity, 0);
}

extern "C" __global__ void verify_gqa_finish(
        const float2 *partial, const float2 *stats, const float *qg, float *out,
        const int *step, int capacity) {
    const int row = blockIdx.y;
    out += row*NQ*256;
    if (!verify_window(step, capacity)) {
        const int i = blockIdx.x * 256 + threadIdx.x * 2;
        out[i] = out[i+1] = __int_as_float(0x7fc00000);
        return;
    }
    gqa_finish(partial + row*ROW_PARTS*128, stats + row*ROW_PARTS, qg + row*NQ*512,
               out, active_splits(step[0] + row));
}

// The live arrays are separate, read-only inputs. Store each post-step pair
// together, before the next convolution shift / delta update. grid.y selects
// the sequence, never a continuation of the other sequence. Keep the loop,
// FP32 expressions, head order and reduction trees from attn.cu.
constexpr int STATE_SIZE = GV * 128 * 128;
constexpr int STEP_SIZE = STATE_SIZE + 3 * GC;

extern "C" __global__ void verify_gdn_prepare(
        const float *qkv, const float *conv, const float *history0, const float *history1,
        const float *alpha, const float *beta, const float *a, const float *dt,
        float *x, float2 *rates, int m, float *snapshots) {
    const int start = blockIdx.y * m;
    const int h = blockIdx.x;
    if (h >= GC / 128) {
        const int i = (h - GC / 128) * 128 + threadIdx.x;
        if (i < m * GV) {
            const int j = start * GV + i;
            const float b = alpha[j] + dt[i % GV];
            const float softplus = fmaxf(b, 0.f) + log1pf(expf(-fabsf(b)));
            rates[j] = make_float2(expf(a[i % GV] * softplus), sigmoid(beta[j]));
        }
        return;
    }
    const float *history = blockIdx.y ? history1 : history0;
    const int c = 128 * h + threadIdx.x;
    const float *w = conv + 4 * c;
    float x0 = history[c], x1 = history[c + GC], x2 = history[c + 2*GC];
    for (int t = start; t < start + m; ++t) {
        const float x3 = qkv[t*GC + c];
        float y = x0*w[0] + x1*w[1] + x2*w[2] + x3*w[3];
        y *= sigmoid(y);
        if (h < 2 * GK) y *= rsqrtf(sum_block(y*y) + EPS);
        x[t*GC + c] = y;
        x0 = x1; x1 = x2; x2 = x3;
        float *dst = snapshots + t*STEP_SIZE + STATE_SIZE;
        dst[c] = x0; dst[c + GC] = x1; dst[c + 2*GC] = x2;
    }
}

extern "C" __global__ void verify_gdn_scan(
        const float *x, const float2 *rates, const float *state0, const float *state1,
        float *out, int m, float *snapshots) {
    const int start = blockIdx.y * m;
    const float *state = blockIdx.y ? state1 : state0;
    const int row = blockIdx.x * 8 + threadIdx.x / 16;
    const int lane = threadIdx.x % 16;
    const int h = row / 128;
    const int qh = h % GK;
    float s[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s[i] = state[row*128 + lane + 16*i];
    for (int t = start; t < start + m; ++t) {
        const float *q = x + t*GC + qh*128 + lane;
        const float2 rate = rates[t*GV + h];
        const float v = x[t*GC + 2*GK*128 + row];
        float mem = 0.f;
        float k[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            k[i] = q[GK*128 + 16*i];
            mem += s[i]*k[i];
        }
        const float update = rate.y * (v - rate.x * sum_lanes<16>(mem));
        float y = 0.f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s[i] = rate.x*s[i] + update*k[i];
            y += s[i]*q[16*i];
        }
        y = sum_lanes<16>(y);
        if (!lane) out[t*GV*128 + row] = y * rsqrtf(128.f);
        float *dst = snapshots + t*STEP_SIZE;
        #pragma unroll
        for (int i = 0; i < 8; ++i) dst[row*128 + lane + 16*i] = s[i];
    }
}

// One post-replay launch copies to all existing state/history allocations.
// A block copies exactly 1024 floats and never straddles a destination.
static_assert(STATE_SIZE % 1024 == 0 && STEP_SIZE % 1024 == 0);
extern "C" __global__ void verify_gdn_commit(
        const uint4 *snapshots, const unsigned long long *dest, int rows, int step0, int step1) {
    // Both tables are layer-major, then slot-major. Only the selected
    // post-step state/history pair from each slot becomes visible.
    const int layer = blockIdx.y * gridDim.z + blockIdx.z;
    const int step = blockIdx.z ? step1 : step0;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const bool history = i >= STATE_SIZE / 4;
    uint4 *dst = reinterpret_cast<uint4 *>(dest[2*layer + history]);
    dst[history ? i - STATE_SIZE / 4 : i] = snapshots[(layer*rows + step)*(STEP_SIZE / 4) + i];
}
