// SPDX-License-Identifier: Apache-2.0
// MnemeVolta's two-rank SM70 implementation for Gemma 4 26B-A4B.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <mma.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace mneme::gemma4 {
using std::string;
using std::to_string;
using std::vector;
using Packet = unsigned long long;
constexpr int H = 2816, N = 30, V = 262144, E = 128, R = 8, F = 1056, X = 352;
constexpr int Heads = 8, Window = 1024, Ring = 2048, MaxBatch = 8, Chunk = 512, Lanes = 32;
constexpr int PackedDraftLimit = 65536;
constexpr int ChannelToken = 100;
constexpr unsigned All = 0xffffffffu;
constexpr float Eps = 1e-6f;
inline void require(bool ok, const string &s) {
    if (!ok) throw std::runtime_error(s);
}
inline void check(cudaError_t e, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error("Gemma4 CUDA " + to_string(line) + " " + cudaGetErrorString(e));
}
inline void check(cublasStatus_t e, int line) {
    if (e != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("Gemma4 cuBLAS " + to_string(line) + " status " + to_string(int(e)));
}
#define MV_CHECK(expr) ::mneme::gemma4::check((expr), __LINE__)
#define DEV __device__ __forceinline__
inline int divup(int n, int d) {
    return (n + d - 1) / d;
}
DEV float warp_sum(float v) {
    for (int i = 16; i; i >>= 1)
        v += __shfl_xor_sync(All, v, i);
    return v;
}
DEV float warp_max(float v) {
    for (int i = 16; i; i >>= 1)
        v = fmaxf(v, __shfl_xor_sync(All, v, i));
    return v;
}
template <int B> DEV float reduce(float x, float *s) {
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float a = warp_sum(x);
    if (!lane) s[warp] = a;
    __syncthreads();
    float y = warp_sum(lane < B / 32 ? s[lane] : 0.f);
    __syncthreads();
    return y;
}
DEV float gelu(float x) {
    return .5f * x * (1.f + tanhf(.7978845608028654f * x * (1.f + .044715f * x * x)));
}
DEV float h2f(half h) {
    return __half2float(h);
}
DEV half f2h(float f) {
    return __float2half_rn(f);
}
struct Params {
    int token[MaxBatch], pos[MaxBatch], slot[MaxBatch], batch, count;
};
struct alignas(16) QBlock {
    half d[16];
    unsigned char q[256];
};
static_assert(sizeof(QBlock) == 288);
struct KV {
    half *k, *v;
    int stride;
    QBlock *compressed;
};
struct Expert {
    unsigned char *gu;
    float2 *affine;
    half2 *bases;
    uchar2 *factors;
    signed char *down;
    half *d;
};
struct Layer {
    half *qkv, *o, *s_gu, *s_down;
    half *replica_gu, *replica_down;
    float *a_norm, *q_norm, *k_norm, *a_post, *f_norm, *pre2, *post1, *post2, *f_post, *out_scale;
    float *router, *router_scale, *down_scale;
    Expert expert;
    KV kv;
    bool global;
    int dim, nk, qwidth, kwidth, qkvwidth;
};
struct DraftLayer {
    half *query, *output, *gate_up, *down;
    float *a, *q, *post, *ff, *end, *scale;
};
struct Draft {
    half *pre = nullptr, *post = nullptr, *out = nullptr, *hidden = nullptr, *chain = nullptr;
    float *norm = nullptr;
    DraftLayer layer[4]{};
};
struct Scratch {
    float *state, *normed, *proj, *res, *scores, *logits, *partial, *rlogits, *route_weight, *expert_out;
    float *pair, *other;
    unsigned *clock;
    half *bulk;
    Packet *wire;
    float2 *choice;
    half *tile;
    float2 *online;
    float *result, *numer;
    half *input, *q, *attn, *tmp, *gate, *px, *weights;
    int *ids, *route, *order, *tiles, *fault;
    Params *p;
    float2 *segments;
    size_t attn_bytes;
};
struct Rank {
    int rank = 0;
    int slots = 0, capacity = 0, rope = 0;
    vector<void *> owned;
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    Layer layer[N]{};
    Draft draft{};
    float *image = nullptr;
    int image_at[MaxBatch] = {};
    int8_t *head_q = nullptr;
    const unsigned char *host_embedding = nullptr;
    float *head_d = nullptr;
    float *out_norm = nullptr;
    Scratch w{};
    template <class T> T *alloc(size_t n) {
        T *p = nullptr;
        MV_CHECK(cudaMalloc(&p, n * sizeof(T)));
        owned.push_back(p);
        return p;
    }
    void select() const { MV_CHECK(cudaSetDevice(rank)); }
    void sync() const { MV_CHECK(cudaStreamSynchronize(stream)); }
    void init(int r, int nslots, int cap, int yarn) {
        rank = r;
        select();
        slots = nslots;
        capacity = cap;
        rope = yarn;
        cudaDeviceProp d{};
        MV_CHECK(cudaGetDeviceProperties(&d, r));
        require(d.major >= 7, "SM70 or newer required");
        MV_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        MV_CHECK(cublasCreate(&blas));
        MV_CHECK(cublasSetStream(blas, stream));
        MV_CHECK(cublasSetMathMode(blas, CUBLAS_TENSOR_OP_MATH));
    }
    Rank() = default;
    Rank(const Rank &) = delete;
    ~Rank() {
        cudaSetDevice(rank);
        if (stream) cudaStreamSynchronize(stream);
        if (blas) cublasDestroy(blas);
        if (stream) cudaStreamDestroy(stream);
        for (void *p : owned)
            cudaFree(p);
    }
};
struct Record {
    int kind;
    size_t off, size, k, n, e, extra;
};
struct Source {
    int fd = -1;
    size_t size = 0;
    unsigned char *p = nullptr;
    std::map<string, Record> records;
    Source(const char *file, const char *index, int role = 0) {
        std::ifstream f(index);
        string magic, hash;
        int version, count;
        uint64_t stamp;
        require(bool(f >> magic >> version >> size >> stamp >> hash >> count) && magic == "MVG4" && version == 1,
                "bad index");
        bool main = role == 0 && count == 658 && size == 16796015520ull &&
                    hash == "3c13133469e431312fffb8b1d9c85ae42199e6bb5746ea1da84e8ddf2097d73c";
        bool mtp = role == 1 && count == 49 && size == 251937728ull &&
                   hash == "62bd3af7f66c9308de9a5454233852f8c7324c93767e8dfb824ed45b9179864a";
        bool vision = role == 2 && count == 356 && size == 1194827776ull &&
                      hash == "b5346e5bfd906f5e16878c2d0b8243e948ca7410fa28ea35be9b0c54a0ac10b7";
        require(main || mtp || vision, "wrong model index");
        for (int i = 0; i < count; i++) {
            string name;
            Record t{};
            require(bool(f >> name >> t.kind >> t.off >> t.size >> t.k >> t.n >> t.e >> t.extra) &&
                        (t.extra == 1 || (vision && name == "v.patch_embd.weight" && t.extra == 1152)) &&
                        t.off < size && t.size <= size - t.off && t.off % 32 == 0 &&
                        records.emplace(name, t).second,
                    "invalid tensor record");
        }
        fd = open(file, O_RDONLY | O_CLOEXEC);
        struct stat st{};
        if (fd < 0 || fstat(fd, &st) || size_t(st.st_size) != size ||
            uint64_t(st.st_mtim.tv_sec) * 1000000000ull + st.st_mtim.tv_nsec != stamp) {
            if (fd >= 0) close(fd);
            throw std::runtime_error("GGUF changed, run the weight check again");
        }
        p = (unsigned char *)mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            close(fd);
            throw std::runtime_error("cannot map model");
        }
        madvise(p, size, MADV_SEQUENTIAL);
    }
    ~Source() {
        if (p) munmap(p, size);
        if (fd >= 0) close(fd);
    }
    Record get(string name, int k, int n = 1, int e = 1) {
        Record t = records.at(name);
        require(t.k == size_t(k) && t.n == size_t(n) && t.e == size_t(e) && t.extra == 1, "bad geometry " + name);
        int step = 0, bytes = 0;
        switch (t.kind) {
        case 0:
            step = 1;
            bytes = 4;
            break;
        case 2:
            step = 32;
            bytes = 18;
            break;
        case 30:
            step = 1;
            bytes = 2;
            break;
        case 6:
            step = 32;
            bytes = 22;
            break;
        case 8:
            step = 32;
            bytes = 34;
            break;
        case 12:
            step = 256;
            bytes = 144;
            break;
        case 14:
            step = 256;
            bytes = 210;
            break;
        default:
            throw std::runtime_error("bad type " + name);
        }
        require(k % step == 0 && size_t(k / step) * n * e * bytes == t.size, "bad span " + name);
        return t;
    }
};
} // namespace mneme::gemma4
