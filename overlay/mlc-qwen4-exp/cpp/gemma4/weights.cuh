// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "gemma4.cuh"
#include "head.cuh"
namespace mneme::gemma4 {
using U8 = unsigned char;
DEV float read16(const U8 *p) {
    return h2f(*reinterpret_cast<const half *>(p));
}
DEV uchar2 q4_coefficients(const U8 *p, int j) {
    const U8 *s = p + 4;
    int d = j < 4 ? s[j] & 63 : (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4);
    int m = j < 4 ? s[j + 4] & 63 : (s[j + 4] >> 4) | ((s[j] >> 6) << 4);
    return make_uchar2(d, m);
}
DEV float2 q4_affine(const U8 *p, int j) {
    auto c = q4_coefficients(p, j);
    return make_float2(read16(p) * c.x, read16(p + 2) * c.y);
}
DEV int q5(const U8 *p, int i) {
    int lo = (p[6 + i % 16] >> (4 * (i / 16))) & 15;
    return (lo | (((p[2 + i / 8] >> (i % 8)) & 1) << 4)) - 16;
}
DEV float read_quant(const U8 *p, int t, int i) {
    if (t == 2) {
        p += 18 * (i / 32);
        i %= 32;
        return read16(p) * (int((p[2 + i % 16] >> (i / 16 * 4)) & 15) - 8);
    }
    if (t == 12) {
        p += 144 * (i / 256);
        i %= 256;
        float2 ab = q4_affine(p, i / 32);
        return ab.x * ((p[16 + 32 * (i / 64) + i % 32] >> (4 * ((i / 32) & 1))) & 15) - ab.y;
    }
    if (t == 14) {
        p += 210 * (i / 256);
        i %= 256;
        int s = i / 128, j = (i / 32) % 4, l = i % 32;
        int lo = (p[s * 64 + (j & 1) * 32 + l] >> ((j / 2) * 4)) & 15;
        int hi = (p[128 + s * 32 + l] >> (2 * j)) & 3;
        return read16(p + 208) * int(int8_t(p[192 + i / 16])) * ((hi * 16 + lo) - 32);
    }
    if (t == 8) {
        p += 34 * (i / 32);
        return read16(p) * int(int8_t(p[2 + i % 32]));
    }
    p += 22 * (i / 32);
    return read16(p) * q5(p, i % 32);
}
__global__ void fill_dense(const U8 *p, half *w, int type, int cols, int rows, int src_cols, int first_col,
                           int first_row) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cols * rows)
        w[i] = f2h(read_quant(p, type, (i / cols + first_row) * src_cols + first_col + i % cols));
}
__global__ void pack_gate(const U8 *p, Expert out, int rank) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * X * E * H / 2) return;
    int group = i / 16, c = i % 16;
    int row = group / (H / 32);
    int in = (row / X) * 2 * X + rank * X + row % X;
    int off = group % (H / 32);
    const U8 *a = p + (in * (H / 256) + off / 8) * 144;
    if (!c) {
        if (out.affine)
            out.affine[group] = q4_affine(a, off % 8);
        else {
            if (!(off % 8)) out.bases[group / 8] = *reinterpret_cast<const half2 *>(a);
            out.factors[group] = q4_coefficients(a, off % 8);
        }
    }
    const U8 *b = a + 16 + (off % 8 / 2) * 32;
    int shift = (off % 2) * 4;
    out.gu[i] = ((b[2 * c] >> shift) & 15) | (((b[2 * c + 1] >> shift) & 15) << 4);
}
__global__ void pack_down(const U8 *p, Expert out, int rank, int kind) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E * H * X) return;
    int g = i / 32, src = (g / (X / 32)) * (2 * X / 32) + rank * (X / 32) + g % (X / 32);
    p += src * (kind == 8 ? 34 : 22);
    if (!(i % 32)) out.d[g] = *reinterpret_cast<const half *>(p);
    out.down[i] = kind == 8 ? int(int8_t(p[2 + i % 32])) : q5(p, i % 32);
}

// Each device loads a pair of input projection row shards and the corresponding
// output columns. The per-expert down scales remain FP32, including in Q5_0 layers.
inline void load(Rank &r, Source &src) {
    r.select();
    U8 *staging = nullptr;
    constexpr size_t MaxStage = 608ull << 20;
    MV_CHECK(cudaMalloc(&staging, MaxStage));
    auto stage = [&](Record t) {
        require(t.size <= MaxStage, "staging overflow");
        MV_CHECK(cudaMemcpyAsync(staging, src.p + t.off, t.size, cudaMemcpyHostToDevice, r.stream));
    };
    auto scalar = [&](string name, int k, int n = 1) {
        Record t = src.get(name, k, n);
        require(t.kind == 0, "expected FP32 " + name);
        float *a = r.alloc<float>(size_t(k) * n);
        MV_CHECK(cudaMemcpyAsync(a, src.p + t.off, t.size, cudaMemcpyHostToDevice, r.stream));
        return a;
    };
    auto dense = [&](string name, half *dst, int cols, int rows, bool out = false, bool replica = false) {
        int k = out ? cols * 2 : cols;
        Record t = src.get(name, k, out ? rows : rows * 2);
        require(t.kind != 0, "quantized weights required");
        stage(t);
        int shard = replica ? 1 - r.rank : r.rank;
        fill_dense<<<divup(cols * rows, 256), 256, 0, r.stream>>>(staging, dst, t.kind, cols, rows, k,
                                                                  out ? shard * cols : 0, out ? 0 : shard * rows);
    };
    try {
        r.out_norm = scalar("output_norm.weight", H);
        auto emb = src.get("token_embd.weight", H, V);
        require(emb.kind == 14, "expected Q6_K tied embedding");
        int vocab_rows = r.host_embedding ? V / 2 : V;
        r.head_q = r.alloc<int8_t>(size_t(vocab_rows) * H);
        r.head_d = r.alloc<float>(size_t(vocab_rows) * H / 16);
        if (r.host_embedding) {
            emb.size /= 2;
            emb.off += r.rank * emb.size;
        }
        stage(emb);
        prepare_head<<<divup(vocab_rows * H, 256), 256, 0, r.stream>>>(staging, {r.head_q, r.head_d});
        for (int i = 0; i < N; i++) {
            Layer &l = r.layer[i];
            string b = "blk." + to_string(i) + ".";
            l.global = i % 6 == 5;
            l.dim = l.global ? 512 : 256;
            l.nk = l.global ? 1 : 4;
            l.qwidth = Heads * l.dim;
            l.kwidth = l.nk * l.dim;
            l.qkvwidth = l.qwidth + l.kwidth * (l.global ? 1 : 2);
            l.qkv = r.alloc<half>(size_t(H) * l.qkvwidth);
            dense(b + "attn_q.weight", l.qkv, H, l.qwidth);
            dense(b + "attn_k.weight", l.qkv + H * l.qwidth, H, l.kwidth);
            if (!l.global) dense(b + "attn_v.weight", l.qkv + H * (l.qwidth + l.kwidth), H, l.kwidth);
            l.o = r.alloc<half>(size_t(l.qwidth) * H);
            dense(b + "attn_output.weight", l.o, l.qwidth, H, true);
            l.s_gu = r.alloc<half>(size_t(H) * 2 * F);
            dense(b + "ffn_gate.weight", l.s_gu, H, F);
            dense(b + "ffn_up.weight", l.s_gu + H * F, H, F);
            l.s_down = r.alloc<half>(size_t(H) * F);
            dense(b + "ffn_down.weight", l.s_down, F, H, true);
            // Recompute the other half of the shared FFN during prefill.
            // This leaves one 2816-wide reduction instead of two on PCIe.
            if (r.slots <= 2 || int64_t(r.slots) * r.capacity <= 524288) {
                l.replica_gu = r.alloc<half>(size_t(H) * 2 * F);
                l.replica_down = r.alloc<half>(size_t(H) * F);
                dense(b + "ffn_gate.weight", l.replica_gu, H, F, false, true);
                dense(b + "ffn_up.weight", l.replica_gu + H * F, H, F, false, true);
                dense(b + "ffn_down.weight", l.replica_down, F, H, true, true);
            }
            l.a_norm = scalar(b + "attn_norm.weight", H);
            l.a_post = scalar(b + "post_attention_norm.weight", H);
            l.q_norm = scalar(b + "attn_q_norm.weight", l.dim);
            l.k_norm = scalar(b + "attn_k_norm.weight", l.dim);
            l.f_norm = scalar(b + "ffn_norm.weight", H);
            l.pre2 = scalar(b + "pre_ffw_norm_2.weight", H);
            l.post1 = scalar(b + "post_ffw_norm_1.weight", H);
            l.post2 = scalar(b + "post_ffw_norm_2.weight", H);
            l.f_post = scalar(b + "post_ffw_norm.weight", H);
            l.out_scale = scalar(b + "layer_output_scale.weight", 1);
            l.router = scalar(b + "ffn_gate_inp.weight", H, E);
            l.router_scale = scalar(b + "ffn_gate_inp.scale", H);
            l.down_scale = scalar(b + "ffn_down_exps.scale", E);
            Expert &ex = l.expert;
            ex.gu = r.alloc<U8>(E * H * X);
            // For long histories preserve the native FP16 bases and 6-bit
            // factors separately. The final product is identical in FP32.
            if (int64_t(r.slots) * r.capacity > 131072 || (r.slots > 2 && r.capacity > 10240)) {
                ex.bases = r.alloc<half2>(2 * E * H * X / 256);
                ex.factors = r.alloc<uchar2>(2 * E * H * X / 32);
            } else {
                ex.affine = r.alloc<float2>(2 * E * H * X / 32);
            }
            ex.down = r.alloc<signed char>(E * H * X);
            ex.d = r.alloc<half>(E * H * X / 32);
            auto gt = src.get(b + "ffn_gate_up_exps.weight", H, 4 * X, E);
            auto dt = src.get(b + "ffn_down_exps.weight", 2 * X, H, E);
            require(gt.kind == 12 && (dt.kind == 8 || dt.kind == 6), "unsupported MoE blocks");
            stage(gt);
            pack_gate<<<divup(E * H * X, 256), 256, 0, r.stream>>>(staging, ex, r.rank);
            stage(dt);
            pack_down<<<divup(E * H * X, 256), 256, 0, r.stream>>>(staging, ex, r.rank, dt.kind);
            MV_CHECK(cudaGetLastError());
        }
        r.sync();
    } catch (...) {
        cudaFree(staging);
        throw;
    }
    MV_CHECK(cudaFree(staging));
}
} // namespace mneme::gemma4
