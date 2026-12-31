// SPDX-License-Identifier: Apache-2.0
// Gemma 4 assistant. Cross attention reads the last committed local and
// global KV layers (28 and 29); proposing never appends or overwrites KV.
#pragma once
#include "weights.cuh"
#include "long.cuh"
#include "core.cuh"
namespace mneme::gemma4 {
constexpr int DH = 1024;
inline void load_draft(Rank &r, Source &src) {
    r.select();
    Draft &d = r.draft;
    require(!d.hidden, "assistant already loaded");
    auto scalar = [&](string name, int k) {
        auto t = src.get(name, k);
        require(t.kind == 0, "draft scalar");
        auto out = r.alloc<float>(k);
        MV_CHECK(cudaMemcpyAsync(out, src.p + t.off, t.size, cudaMemcpyHostToDevice, r.stream));
        return out;
    };
    auto dense4 = [&](string name, int k, int n, int split, half *dst = nullptr) {
        Record t = src.get(name, split == 1 ? k * 2 : k, split == 2 ? n * 2 : n);
        require(t.kind == 2, "draft matrix");
        if (!dst) dst = r.alloc<half>(size_t(k) * n);
        U8 *q = reinterpret_cast<U8 *>(r.w.scores);
        size_t skip = split == 2 ? r.rank * t.size / 2 : 0;
        size_t bytes = split == 2 ? t.size / 2 : t.size;
        constexpr size_t buffer = 32ull << 20;
        int rows = int(std::min<size_t>(n, buffer / (bytes / n)));
        require(rows > 0 && r.w.attn_bytes >= buffer, "draft workspace");
        for (int j = 0; j < n; j += rows) {
            int count = std::min(n - j, rows);
            MV_CHECK(cudaMemcpyAsync(q, src.p + t.off + skip + j * (bytes / n), count * (bytes / n),
                                     cudaMemcpyHostToDevice, r.stream));
            fill_dense<<<divup(k * count, 256), 256, 0, r.stream>>>(q, dst + j * k, 2, k, count, int(t.k),
                                                                    split == 1 ? r.rank * k : 0, 0);
        }
        return dst;
    };
    d.hidden = r.alloc<half>(r.slots * H);
    d.chain = r.alloc<half>(MaxBatch * H);
    d.pre = dense4("nextn.pre_projection.weight", 2 * H, DH, 0);
    d.post = dense4("nextn.post_projection.weight", DH, H, 0);
    d.out = dense4("token_embd.weight", DH, V / 2, 2);
    d.norm = scalar("output_norm.weight", DH);
    for (int i = 0; i < 4; i++) {
        string b = "blk." + to_string(i) + ".";
        int k = i == 3 ? 512 : 256;
        auto &l = d.layer[i];
        l.query = dense4(b + "attn_q.weight", DH, Heads * k, 2);
        l.output = dense4(b + "attn_output.weight", Heads * k, DH, 1);
        l.gate_up = r.alloc<half>(DH * 8192);
        dense4(b + "ffn_gate.weight", DH, 4096, 2, l.gate_up);
        dense4(b + "ffn_up.weight", DH, 4096, 2, l.gate_up + DH * 4096);
        l.down = dense4(b + "ffn_down.weight", 4096, DH, 1);
        l.a = scalar(b + "attn_norm.weight", DH);
        l.q = scalar(b + "attn_q_norm.weight", k);
        l.post = scalar(b + "post_attention_norm.weight", DH);
        l.ff = scalar(b + "ffn_norm.weight", DH);
        l.end = scalar(b + "post_ffw_norm.weight", DH);
        l.scale = scalar(b + "layer_output_scale.weight", 1);
    }
    r.sync();
}
__global__ void concat_hidden(const Params *p, Code16 emb, const half *prev, half *out, bool first,
                              const unsigned char *host) {
    int b = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        int j = p->token[b] * H + i;
        float v = host ? read_quant(host, 14, j) : emb.d[j / 16] * int(emb.q[j]);
        out[b * 2 * H + i] = f2h(v * sqrtf(float(H)));
        out[b * 2 * H + H + i] = prev[(first ? p->slot[b] : b) * H + i];
    }
}
__global__ void draft_norm(float *state, const float *res, const float *scale, const float *coef,
                           const float *norm, half *out) {
    __shared__ float sm[8];
    int t = threadIdx.x, i = blockIdx.x * 256 + t;
    float4 u = load4(state, i);
    if (res) {
        float4 v = load4(res, i);
        float4 a = load4(scale, t);
        float z = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        v = times4(v, rsqrtf(reduce<256>(z, sm) / DH + Eps));
        u = add4(u, mul4(v, a));
        if (coef) u = times4(u, *coef);
        save4(state, i, u);
    }
    float x = u.x * u.x + u.y * u.y + u.z * u.z + u.w * u.w;
    saveh4(out, i, mul4(times4(u, rsqrtf(reduce<256>(x, sm) / DH + Eps)), load4(norm, t)));
}
template <int D>
__global__ void draft_q(const float *a, const float *scale, const Params *p, half *q, int rope, bool packed) {
    __shared__ float sm[8];
    int b = blockIdx.x, t = threadIdx.x, i = b * D + t;
    float x = a[i], y = a[i + D / 2];
    float inv = rsqrtf(reduce<D / 2>(x * x + y * y, sm) / D + Eps);
    x = x * inv * scale[t];
    y = y * inv * scale[t + D / 2];
    rotary<D>(x, y, t, p->pos[b / Heads] + 1, rope);
    if (D == 512 && packed) {
        x = basis(h2f(f2h(x)), t, false);
        y = basis(h2f(f2h(y)), t, false);
    }
    q[i] = f2h(x);
    q[i + D / 2] = f2h(y);
}
__global__ void carry_hidden(const float *x, half *y) {
    int i = blockIdx.x * 256 + threadIdx.x;
    y[i] = f2h(x[i]);
}
template <int B, int K> inline void dmm(Rank &r, const half *x, const half *w, float *out, int n) {
    project_token<K, B><<<divup(n, 4), 128, 0, r.stream>>>(x, w, out, n);
}
template <int B> void propose(Rank &r, int parts, bool first) {
    auto &d = r.draft;
    auto &w = r.w;
    auto s = r.stream;
    advance<<<1, 1, 0, s>>>(w.clock, w.fault);
    concat_hidden<<<B, 256, 0, s>>>(w.p, {r.head_q, r.head_d}, first ? d.hidden : d.chain, w.px, first,
                                    r.host_embedding);
    dmm<B, 2 * H>(r, w.px, d.pre, w.state, DH);
    draft_norm<<<B, 256, 0, s>>>(w.state, nullptr, nullptr, nullptr, d.layer[0].a, w.input);
    for (int i = 0; i < 4; i++) {
        auto &a = d.layer[i];
        KV kv = r.layer[i == 3 ? 29 : 28].kv;
        dmm<B, DH>(r, w.input, a.query, w.proj, i == 3 ? 4096 : 2048);
        if (i == 3) {
            draft_q<512><<<Heads * B, 256, 0, s>>>(w.proj, a.q, w.p, w.q, r.rope, kv.compressed != nullptr);
            if (kv.compressed)
                gqa_global<64, true><<<dim3(2 * parts, B), 256, PackedShared, s>>>(w.q, kv, w.p, w.partial,
                                                                                   w.segments, 2 * parts);
            else
                gqa_global<64><<<dim3(2 * parts, B), 256, 0, s>>>(w.q, kv, w.p, w.partial, w.segments, 2 * parts);
            merge_global(r, B, 2 * parts);
            if (kv.compressed) inverse_output<<<Heads * B, 512, 0, s>>>(w.attn);
            dmm<B, 4096>(r, w.attn, a.output, w.res, DH);
        } else {
            draft_q<256><<<Heads * B, 128, 0, s>>>(w.proj, a.q, w.p, w.q, 0, false);
            attn_slice<256, Split><<<dim3(Window / Split, B * Heads), 256, 0, s>>>(w.q, kv, w.p, w.partial,
                                                                                   w.segments, Window / Split);
            merge_decode<256><<<Heads * B, 256, 0, s>>>(w.partial, w.segments, w.attn, Window / Split);
            dmm<B, 2048>(r, w.attn, a.output, w.res, DH);
        }
        exchange<<<B * DH / 256, 128, 0, s>>>(w.wire, r.rank, w.clock, i * 2, w.res, w.fault);
        draft_norm<<<B, 256, 0, s>>>(w.state, w.res, a.post, nullptr, a.ff, w.input);
        dmm<B, DH>(r, w.input, a.gate_up, w.proj, 8192);
        activate<4096><<<B * 4096 / 128, 128, 0, s>>>(w.proj, w.gate);
        dmm<B, 4096>(r, w.gate, a.down, w.res, DH);
        exchange<<<B * DH / 256, 128, 0, s>>>(w.wire, r.rank, w.clock, i * 2 + 1, w.res, w.fault);
        draft_norm<<<B, 256, 0, s>>>(w.state, w.res, a.end, a.scale, i == 3 ? d.norm : d.layer[i + 1].a, w.input);
    }
    dmm<B, DH>(r, w.input, d.post, w.proj, H);
    carry_hidden<<<B * H / 256, 256, 0, s>>>(w.proj, d.chain);
    dmm<B, DH>(r, w.input, d.out, w.logits, V / 2);
    best<false><<<dim3(128, B), 256, 0, s>>>(w.logits, w.choice, r.rank, w.fault);
    best<true><<<dim3(1, B), 256, 0, s>>>(w.logits, w.choice, r.rank, w.fault);
}
} // namespace mneme::gemma4
