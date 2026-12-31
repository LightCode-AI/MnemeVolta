// SPDX-License-Identifier: Apache-2.0
// Gemma 4 vision tower, fixed 768x768 input. Keep the source BF16 projection
// on disk and stage one matrix at a time; SM70 uses FP16 inputs / FP32 sums.
#pragma once
#include "gemma4.cuh"
#include "core.cuh"
namespace mneme::gemma4::vision {
constexpr int Side = 768, Grid = 48, Rows = Grid * Grid, Out = 256, D = 1152, K = 72, M = 4304;
__global__ void pixels(const unsigned char *p, half *patch) {
    int j = blockIdx.x, t = threadIdx.x;
    int x = (j % Grid) * 16 + t % 16, y = (j / Grid) * 16 + t / 16;
#pragma unroll
    for (int c = 0; c < 3; c++)
        patch[j * 768 + c * 256 + t] = f2h(float(p[3 * (y * Side + x) + c]) * (2.f / 255.f) - 1.f);
}
__global__ void position(float *x, const float *pos) {
    int i = blockIdx.x * 256 + threadIdx.x, j = i / D, c = i % D;
    x[i] += pos[(j % Grid) * D + c] + pos[(Grid + j / Grid) * D + c];
}
__global__ void weights(const unsigned short *b, half *a, int n, bool bf) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n) a[i] = f2h(bf ? __uint_as_float(unsigned(b[i]) << 16) : reinterpret_cast<const float *>(b)[i]);
}
__global__ void rms(const float *x, const float *w, half *out, float *residual) {
    __shared__ float sm[4];
    int row = blockIdx.x, t = threadIdx.x;
    float v[9], s = 0;
#pragma unroll
    for (int i = 0; i < 9; i++) {
        v[i] = x[row * D + i * 128 + t];
        s += v[i] * v[i];
    }
    float inv = rsqrtf(reduce<128>(s, sm) / D + Eps);
#pragma unroll
    for (int i = 0; i < 9; i++) {
        int c = i * 128 + t, j = row * D + c;
        float y = v[i] * inv * w[c];
        if (residual)
            residual[j] += y;
        else
            out[j] = f2h(y);
    }
}
__global__ void rotate(const float *x, const float *scale, half *out) {
    __shared__ float sm[2];
    int r = blockIdx.x, h = blockIdx.y, t = threadIdx.x;
    int c = (t / 18) * 36 + t % 18;
    int j = r * D + h * K + c;
    float a = t < 36 ? x[j] : 0, b = t < 36 ? x[j + 18] : 0;
    float inv = rsqrtf(reduce<64>(a * a + b * b, sm) / K + Eps);
    if (t >= 36) return;
    a *= inv;
    b *= inv;
    if (scale) {
        float si, co;
        int pos = t < 18 ? r % Grid : r / Grid;
        sincosf(pos * __powf(100.f, -float(t % 18) / 18.f), &si, &co);
        a *= scale[c];
        b *= scale[c + 18];
        float u = a * co - b * si;
        b = a * si + b * co;
        a = u;
    }
    int k = (h * Rows + r) * K + c;
    out[k] = f2h(a);
    out[k + 18] = f2h(b);
}
__global__ void prob(const float *in, half *out) {
    __shared__ float tmp[8];
    int b = blockIdx.x, t = threadIdx.x;
    float values[9], m = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        float v = in[b * Rows + 256 * j + t];
        m = fmaxf(m, v);
        values[j] = v;
    }
    m = warp_max(m);
    if (!(t % 32)) tmp[t / 32] = m;
    __syncthreads();
    m = warp_max(t % 32 < 8 ? tmp[t % 32] : -CUDART_INF_F);
    __syncthreads();
    float a = 0;
#pragma unroll
    for (int j = 0; j < 9; j++) {
        values[j] = __expf(values[j] - m);
        a += values[j];
    }
    a = reduce<256>(a, tmp);
#pragma unroll
    for (int j = 0; j < 9; j++)
        out[b * Rows + 256 * j + t] = f2h(values[j] / a);
}
__global__ void rearrange(const half *in, half *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    int r = i / D, c = i % D;
    out[i] = in[(c / K * Rows + r) * K + c % K];
}
__global__ void gated(const float *gate, const float *up, half *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = f2h(gelu(gate[i]) * up[i]);
}
__global__ void pool(const float *in, const float *bias, const float *scale, half *out) {
    __shared__ float sm[4];
    int r = blockIdx.x, t = threadIdx.x;
    int pos = (r / 16) * 3 * Grid + (r % 16) * 3;
    float v[9], s = 0;
    for (int j = 0; j < 9; j++) {
        int i = j * 128 + t;
        float u = 0;
        for (int dy = 0; dy < 3; dy++)
            for (int dx = 0; dx < 3; dx++)
                u += in[(pos + dy * Grid + dx) * D + i];
        v[j] = (u * (sqrtf(float(D)) / 9.f) - bias[i]) * scale[i];
        s += v[j] * v[j];
    }
    float inv = rsqrtf(reduce<128>(s, sm) / D + Eps);
    for (int j = 0; j < 9; j++)
        out[r * D + j * 128 + t] = f2h(v[j] * inv);
}
struct Tower {
    Rank &r;
    Source source;
    float *state, *res, *tmp, *params, *work;
    half *mat, *input, *qkv, *attention, *activation;
    unsigned char *stage;
    Tower(Rank &r, const char *model, const char *index) : r(r), source(model, index, 2) {
        r.select();
        Record patch = source.records.at("v.patch_embd.weight");
        require(patch.k == 16 && patch.n == 16 && patch.e == 3 && patch.extra == D && patch.kind == 0 &&
                    patch.size == D * 768 * sizeof(float),
                "unsupported patch matrix");
        state = r.alloc<float>(Rows * D);
        res = r.alloc<float>(Rows * M);
        tmp = r.alloc<float>(Rows * M);
        params = r.alloc<float>(Grid * D * 2);
        mat = r.alloc<half>(D * M);
        input = r.alloc<half>(Rows * D);
        qkv = r.alloc<half>(3 * Rows * D);
        attention = r.alloc<half>(Rows * D);
        activation = r.alloc<half>(Rows * M);
        stage = r.alloc<unsigned char>(D * M * 2);
        work = r.w.scores;
        require(r.w.attn_bytes >= Rows * Rows * sizeof(float), "vision scratch");
        auto p = source.get("v.position_embd.weight", D, 10240, 2);
        require(p.kind == 0, "expected float positions");
        for (int i = 0; i < 2; i++)
            copy(params + i * Grid * D, source.p + p.off + size_t(i) * 10240 * D * 4, Grid * D * 4);
        r.sync();
    }
    void copy(void *to, const void *from, size_t n) {
        MV_CHECK(cudaMemcpyAsync(to, from, n, cudaMemcpyHostToDevice, r.stream));
    }
    const float *scale(const string &name, int n = D, int offset = 0) {
        Record t = source.get(name, n);
        require(t.kind == 0 && n + offset <= D * 2, "unsupported norm shape");
        auto dst = r.w.normed + offset;
        copy(dst, source.p + t.off, n * 4);
        return dst;
    }
    void mm(const string &name, const half *in, float *out, int n, int k, int rows = Rows) {
        bool patch = name == "v.patch_embd.weight";
        auto t = patch ? source.records.at(name) : source.get(name, k, n);
        require((patch || t.kind == 30) && t.size <= size_t(D * M * 2) && n * k <= D * M, "bad vision matrix");
        copy(stage, source.p + t.off, t.size);
        weights<<<divup(k * n, 256), 256, 0, r.stream>>>(reinterpret_cast<unsigned short *>(stage), mat, n * k,
                                                         !patch);
        float one = 1, zero = 0;
        MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &one, mat, CUDA_R_16F, k, in,
                              CUDA_R_16F, k, &zero, out, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }
    void encode(const unsigned char *rgb, float *output) {
        r.select();
        auto stream = r.stream;
        copy(stage, rgb, Side * Side * 3);
        pixels<<<Rows, 256, 0, stream>>>(stage, input);
        mm("v.patch_embd.weight", input, state, D, 768);
        position<<<Rows * D / 256, 256, 0, stream>>>(state, params);
        float one = 1, zero = 0;
        for (int i = 0; i < 27; i++) {
            string b = "v.blk." + to_string(i) + ".";
            auto ln = scale(b + "ln1.weight");
            rms<<<Rows, 128, 0, stream>>>(state, ln, input, nullptr);
            for (int j = 0; j < 3; j++) {
                string a = b + "attn_" + (j == 0 ? "q" : j == 1 ? "k" : "v");
                mm(a + ".weight", input, res, D, D);
                auto w = j == 2 ? nullptr : scale(a + "_norm.weight", K);
                rotate<<<dim3(Rows, 16), 64, 0, stream>>>(res, w, qkv + j * D * Rows);
            }
            for (int h = 0; h < 16; h++) {
                half *q = qkv + h * Rows * K, *key = q + Rows * D, *v = key + Rows * D;
                MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_T, CUBLAS_OP_N, Rows, Rows, K, &one, key, CUDA_R_16F, K,
                                      q, CUDA_R_16F, K, &zero, work, CUDA_R_32F, Rows, CUBLAS_COMPUTE_32F,
                                      CUBLAS_GEMM_DEFAULT_TENSOR_OP));
                prob<<<Rows, 256, 0, stream>>>(work, r.w.weights);
                MV_CHECK(cublasGemmEx(r.blas, CUBLAS_OP_N, CUBLAS_OP_N, K, Rows, Rows, &one, v, CUDA_R_16F, K,
                                      r.w.weights, CUDA_R_16F, Rows, &zero, attention + h * Rows * K, CUDA_R_16F,
                                      K, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            }
            rearrange<<<Rows * D / 256, 256, 0, stream>>>(attention, input);
            mm(b + "attn_out.weight", input, res, D, D);
            auto post = scale(b + "attn_post_norm.weight");
            rms<<<Rows, 128, 0, stream>>>(res, post, nullptr, state);
            auto ln2 = scale(b + "ln2.weight");
            rms<<<Rows, 128, 0, stream>>>(state, ln2, input, nullptr);
            mm(b + "ffn_gate.weight", input, res, M, D);
            mm(b + "ffn_up.weight", input, tmp, M, D);
            gated<<<Rows * M / 256, 256, 0, stream>>>(res, tmp, activation);
            mm(b + "ffn_down.weight", activation, res, D, M);
            auto final_norm = scale(b + "ffn_post_norm.weight");
            rms<<<Rows, 128, 0, stream>>>(res, final_norm, nullptr, state);
        }
        auto bias = scale("v.std_bias");
        auto gain = scale("v.std_scale", D, D);
        pool<<<Out, 128, 0, stream>>>(state, bias, gain, input);
        mm("mm.input_projection.weight", input, res, H, D, Out);
        MV_CHECK(cudaGetLastError());
        MV_CHECK(cudaMemcpyAsync(output, res, Out * H * sizeof(float), cudaMemcpyDeviceToHost, stream));
        r.sync();
    }
};
} // namespace mneme::gemma4::vision
