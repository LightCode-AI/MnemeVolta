// SPDX-License-Identifier: Apache-2.0
// Standalone SM70 regression. Does not load or download model data.
#include "core.cuh"
#include "long.cuh"

namespace mneme::gemma4 {
namespace test {
constexpr int Capacity = 32768;
constexpr int Width = 2;
constexpr int Dim = 512;
constexpr int Pieces = Capacity / 64;
constexpr int Rows = Width * Heads;

// Check both nibbles of all 256 possible bytes against every nonnegative
// finite binary16 scale, including subnormals. No tensor-core math here.
__global__ void check_pairs(int *errors) {
    int code = threadIdx.x;
    half scale = __ushort_as_half(blockIdx.x);
    half2 p = unpack_pair4(code, scale);
    half2 ref = __floats2half2_rn(((code & 15) - 8) * h2f(scale), ((code >> 4) - 8) * h2f(scale));
    if (__half_as_ushort(p.x) != __half_as_ushort(ref.x) || __half_as_ushort(p.y) != __half_as_ushort(ref.y))
        atomicAdd(errors, 1);
}

DEV unsigned sample(unsigned i) {
    // Deterministic nonconstant data for both slots and all heads.
    unsigned a = 1664525u * i + 1013904223u;
    return (a ^ (a >> 11)) * 22695477u;
}

__global__ void fill(KV kv) {
    int i = blockIdx.x, row = i % Capacity, s = i / Capacity, t = threadIdx.x;
    for (int plane = 0; plane < 2; ++plane) {
        auto *q = kv.compressed + (s * 2 + plane) * Capacity + row;
        unsigned seed = 2 * i + plane;
        int byte = sample(seed * 257 + t) >> 24;
        float scale = float(1 + (sample(seed * 17 + t / 16) >> 25)) / 512.f;
        if (!(t & 15)) q->d[t / 16] = f2h(scale);
        q->q[t] = byte;
        auto *ref = plane ? kv.v : kv.k;
        ref[i * Dim + 2 * t] = f2h(((byte & 15) - 8) * scale);
        ref[i * Dim + 2 * t + 1] = f2h(((byte >> 4) - 8) * scale);
    }
}

__global__ void query(half *q) {
    int i = blockIdx.x * Dim + threadIdx.x;
    q[i] = f2h((int(sample(i) >> 24) - 128) / 1024.f);
}

void run(Rank &r) {
    r.init(0, Width, Capacity, 2);
    auto &w = r.w;
    auto stream = r.stream;
    auto *errors = r.alloc<int>(1);
    MV_CHECK(cudaMemsetAsync(errors, 0, sizeof(int), stream));
    check_pairs<<<0x7c00, 256, 0, stream>>>(errors);
    int n;
    MV_CHECK(cudaMemcpyAsync(&n, errors, sizeof(int), cudaMemcpyDeviceToHost, stream));
    r.sync();
    require(n == 0, "packed expansion differs from FP32 reference");

    KV kv{};
    kv.stride = Capacity;
    kv.compressed = r.alloc<QBlock>(2 * Width * Capacity);
    kv.k = r.alloc<half>(Width * Capacity * Dim);
    kv.v = r.alloc<half>(Width * Capacity * Dim);
    w.q = r.alloc<half>(Rows * Dim);
    w.p = r.alloc<Params>(1);
    w.partial = r.alloc<float>(Rows * Pieces * Dim);
    w.segments = r.alloc<float2>(Rows * Pieces);
    w.numer = r.alloc<float>(Rows * divup(Pieces, MergeWidth) * Dim);
    w.online = r.alloc<float2>(Rows * divup(Pieces, MergeWidth));
    w.attn = r.alloc<half>(Rows * Dim);
    MV_CHECK(
        cudaFuncSetAttribute(gqa_global<64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PackedShared));
    fill<<<Width * Capacity, 256, 0, stream>>>(kv);
    query<<<Rows, Dim, 0, stream>>>(w.q);
    auto read = [&]() {
        vector<half> out(Rows * Dim);
        MV_CHECK(cudaGetLastError());
        MV_CHECK(cudaMemcpyAsync(out.data(), w.attn, out.size() * sizeof(half), cudaMemcpyDeviceToHost, stream));
        r.sync();
        return out;
    };
    Params p{};
    p.slot[0] = 1;
    p.slot[1] = 0;
    double square = 0, norm = 0, largest = 0;
    for (int depth : {1, 63, 64, 65, 8192, 16384, 16385, 17031, Capacity}) {
        p.pos[0] = depth - 1;
        p.pos[1] = depth / 3;
        int pieces = std::min(Pieces, divup(depth, 2048) * 32);
        MV_CHECK(cudaMemcpyAsync(w.p, &p, sizeof(p), cudaMemcpyHostToDevice, stream));
        // Independent FP16 expansion, normal row pitch, direct reduction.
        gqa_global<64><<<dim3(pieces, Width), 256, 0, stream>>>(w.q, kv, w.p, w.partial, w.segments, pieces);
        merge_decode<Dim><<<Rows, Dim, 0, stream>>>(w.partial, w.segments, w.attn, pieces);
        auto ref = read();

        // Poison all scratch, including the inactive groups of the short row.
        MV_CHECK(cudaMemsetAsync(w.partial, 0xff, Rows * Pieces * Dim * sizeof(float), stream));
        MV_CHECK(cudaMemsetAsync(w.numer, 0xff, Rows * divup(Pieces, MergeWidth) * Dim * sizeof(float), stream));
        gqa_global<64, true>
            <<<dim3(pieces, Width), 256, PackedShared, stream>>>(w.q, kv, w.p, w.partial, w.segments, pieces);
        merge_decode<Dim><<<Rows, Dim, 0, stream>>>(w.partial, w.segments, w.attn, pieces);
        auto direct = read();
        require(std::memcmp(ref.data(), direct.data(), ref.size() * sizeof(half)) == 0,
                "packed and expanded attention differ");
        merge_global(r, Width, pieces);
        auto split = read();
        for (size_t i = 0; i < ref.size(); i++) {
            double a = float(ref[i]), b = float(split[i]);
            require(std::isfinite(a) && std::isfinite(b), "nonfinite attention");
            largest = std::max(largest, std::abs(a - b));
            if (pieces <= MergeWidth || i >= Heads * Dim)
                require(a == b, "short row drift");
            else {
                square += (a - b) * (a - b);
                norm += a * a;
            }
        }
    }
    double rel = std::sqrt(square / norm);
    require(largest <= 0.001 && rel < 0.001, "multi-stage attention outside tolerance");
    std::printf("PASS: all scale/code pairs, 9 depth pairs, exact direct GQA, max_abs=%.8g rel_l2=%.8g\n",
                largest, rel);
}
} // namespace test
} // namespace mneme::gemma4

int main() try {
    mneme::gemma4::Rank r;
    mneme::gemma4::test::run(r);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "Gemma attention test failed: %s\n", e.what());
    return 1;
}
