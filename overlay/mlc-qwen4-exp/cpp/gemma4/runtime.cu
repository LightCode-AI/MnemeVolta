// SPDX-License-Identifier: Apache-2.0
#include "gemma4.cuh"
#include <math_constants.h>
#include "weights.cuh"
#include "core.cuh"
#include "attention.cuh"
#include "long.cuh"
#include "experts.cuh"
#include "mtp.cuh"
#include "vision.cuh"

namespace mneme::gemma4 {
struct DeviceResult {
    float2 best[MaxBatch];
    int error;
};
struct Host {
    Params p;
    int ids[Chunk];
    DeviceResult result[2];
};
template <class T> struct Pinned {
    T *p = nullptr;
    void init(size_t count) {
        MV_CHECK(cudaHostAlloc(&p, count * sizeof(T), cudaHostAllocMapped | cudaHostAllocPortable));
        memset(p, 0, count * sizeof(T));
    }
    T *device() const {
        T *d = nullptr;
        MV_CHECK(cudaHostGetDevicePointer(&d, p, 0));
        return d;
    }
    ~Pinned() {
        if (p) cudaFreeHost(p);
    }
};
void reserve(Rank &r, Packet *wire, half *bulk) {
    auto &w = r.w;
    r.select();
    MV_CHECK(
        cudaFuncSetAttribute(gqa_global<64, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, PackedShared));
    constexpr int M = Chunk;
    w.wire = wire;
    w.bulk = bulk;
    w.clock = r.alloc<unsigned>(1);
    w.fault = r.alloc<int>(1);
    MV_CHECK(cudaMemset(w.clock, 0, sizeof(unsigned)));
    MV_CHECK(cudaMemset(w.fault, 0, sizeof(int)));
    w.p = r.alloc<Params>(1);
    w.ids = r.alloc<int>(M);
    w.state = r.alloc<float>(M * H);
    w.normed = r.alloc<float>(M * H);
    w.input = r.alloc<half>(M * H);
    w.q = r.alloc<half>(M * Heads * 512);
    w.proj = r.alloc<float>(size_t(M) * 5120);
    w.res = r.alloc<float>(M * H);
    w.pair = r.alloc<float>(M * H * 2);
    w.other = r.alloc<float>(M * H * 2);
    w.attn_bytes = size_t(Heads) * M * Ring * sizeof(float);
    w.scores = r.alloc<float>(w.attn_bytes / sizeof(float));
    w.weights = r.alloc<half>(Heads * M * Tile);
    w.tile = r.alloc<half>(Tile * 512 * 2);
    w.online = r.alloc<float2>(2 * Chunk * Heads);
    w.result = r.alloc<float>(Chunk * Heads * 512);
    w.numer = r.alloc<float>(Chunk * Heads * 512);
    w.attn = r.alloc<half>(M * Heads * 512);
    w.tmp = r.alloc<half>(M * Heads * 512);
    w.px = r.alloc<half>(M * H);
    w.gate = r.alloc<half>(M * R * X);
    w.expert_out = r.alloc<float>(size_t(M) * R * H);
    w.route = r.alloc<int>(M * R);
    w.route_weight = r.alloc<float>(M * R);
    w.order = r.alloc<int>(M * R);
    w.tiles = r.alloc<int>(1 + 3 * (E + divup(M * R, TM)));
    w.rlogits = r.alloc<float>(M * E);
    w.logits = r.alloc<float>((V / 2) * MaxBatch);
    w.choice = r.alloc<float2>(MaxBatch * 128);
    int rows = int64_t(r.capacity) * r.slots <= 131072 && !r.rope ? MaxBatch : r.slots;
    int count = divup(r.capacity, 64) * Heads * rows;
    if (r.slots <= 2)
        count = std::max(count, divup(std::min(r.capacity, PackedDraftLimit), 64) * Heads * MaxBatch);
    w.partial = r.alloc<float>(size_t(count) * 512);
    w.segments = r.alloc<float2>(count);
    for (auto &l : r.layer) {
        KV &c = l.kv;
        c.stride = l.global ? r.capacity : Ring;
        bool compressed = l.global && (int64_t(r.slots) * r.capacity > 131072 || r.rope != 0);
        if (compressed) {
            size_t entries = size_t(r.slots) * c.stride * 2;
            c.compressed = r.alloc<QBlock>(entries);
            MV_CHECK(cudaMemsetAsync(c.compressed, 0, entries * sizeof(QBlock), r.stream));
        }
        size_t n = compressed ? Chunk * 512 : size_t(r.slots) * c.stride * l.kwidth;
        c.k = r.alloc<half>(n * 2);
        c.v = c.k + n;
        MV_CHECK(cudaMemsetAsync(c.k, 0, n * 2 * sizeof(half), r.stream));
    }
    r.sync();
}
inline void pre_attn(Rank &r, Layer &l, int rows, bool decode, int pos, int slot, int parts) {
    auto &w = r.w;
    rms_vec<<<rows, Vec, 0, r.stream>>>(w.state, l.a_norm, w.input);
    dense(r, w.input, l.qkv, w.proj, rows, l.qkvwidth, H);
    if (decode) {
        if (l.global && l.kv.compressed)
            long_decode(r, l, rows, parts);
        else if (l.global)
            attn_token<512>(r, l, rows, parts);
        else
            attn_token<256>(r, l, rows, Window / Split);
    } else {
        if (l.global)
            long_pp(r, l, rows, pos, slot);
        else
            attn_pp<256>(r, l, rows, pos, slot);
    }
    dense(r, w.attn, l.o, w.res, rows, H, l.qwidth);
}
inline void finish(Rank &r, Layer &l, int rows) {
    auto &w = r.w;
    out_vec<<<rows, Vec, 0, r.stream>>>(w.pair, w.state, l.post1, l.post2, l.f_post, l.out_scale, rows);
}
inline void project_last(Rank &r, int rows, int offset) {
    auto &w = r.w;
    rms_vec<<<rows, Vec, 0, r.stream>>>(w.state + offset * H, r.out_norm, w.input);
    head_forward(r, rows);
    best<false><<<dim3(128, rows), 256, 0, r.stream>>>(w.logits, w.choice, r.rank, w.fault);
    best<true><<<dim3(1, rows), 256, 0, r.stream>>>(w.logits, w.choice, r.rank, w.fault);
}
void decode_body(Rank &r, int width, int parts) {
    auto &w = r.w;
    advance<<<1, 1, 0, r.stream>>>(w.clock, w.fault);
    input_head<<<width, 256, 0, r.stream>>>({r.head_q, r.head_d}, w.p, w.ids, w.state, true, r.host_embedding);
    for (int i = 0; i < N; i++) {
        Layer &l = r.layer[i];
        pre_attn(r, l, width, true, 0, 0, parts);
        exchange<<<width * H / 256, 128, 0, r.stream>>>(w.wire, r.rank, w.clock, 2 * i, w.res, w.fault);
        mlp(r, l, width);
        exchange<<<width * 2 * H / 256, 128, 0, r.stream>>>(w.wire, r.rank, w.clock, 2 * i + 1, w.pair, w.fault);
        finish(r, l, width);
    }
    project_last(r, width, 0);
}
struct Engine {
    Pinned<Host> host;
    Pinned<Packet> wire;
    Pinned<float> bulk;
    Pinned<unsigned char> embedding;
    unsigned epoch = 0;
    Rank rank[2];
    std::unique_ptr<vision::Tower> tower;
    int lengths[MaxBatch] = {};
    bool poisoned = false;
    std::map<int, cudaGraphExec_t> graphs[2];
    vector<int> recency[2];
    Engine(const char *path, const char *index, int slots, int capacity, int rope) {
        int devices = 0;
        MV_CHECK(cudaGetDeviceCount(&devices));
        require(devices == 2 && slots >= 1 && slots <= MaxBatch && capacity >= 2048 &&
                    capacity <= (rope ? 1048576 : 262144) && capacity % 256 == 0 && rope >= 0 && rope <= 2 &&
                    int64_t(slots) * capacity <= 1048576,
                "invalid GPU or cache configuration");
        Source src(path, index);
        if (int64_t(slots) * capacity > 524288) {
            // The tied output matrix is rank-sharded. Keep one exact copy of
            // the much less frequently accessed input rows in mapped host RAM.
            auto table = src.get("token_embd.weight", H, V);
            require(table.kind == 14, "expected Q6_K");
            embedding.init(table.size);
            std::memcpy(embedding.p, src.p + table.off, table.size);
        }
        host.init(1);
        wire.init(4 * Wires);
        bulk.init(2 * 2 * 2 * H * Chunk);
        for (int i = 0; i < 2; i++) {
            Rank &r = rank[i];
            r.init(i, slots, capacity, rope);
            if (embedding.p) r.host_embedding = embedding.device();
            load(r, src);
            reserve(r, wire.device(), reinterpret_cast<half *>(bulk.device()));
        }
    }
    ~Engine() {
        for (auto &r : rank) {
            cudaSetDevice(r.rank);
            if (r.stream) cudaStreamSynchronize(r.stream);
            for (auto &entry : graphs[r.rank])
                cudaGraphExecDestroy(entry.second);
        }
    }
    void make_graph(Rank &r, int width, int parts, int phase) {
        int key = parts * 64 + phase * 16 + width;
        auto &map = graphs[r.rank];
        auto &lru = recency[r.rank];
        if (map.count(key)) {
            lru.erase(std::find(lru.begin(), lru.end(), key));
            lru.push_back(key);
            return;
        }
        r.select();
        cudaGraph_t g = nullptr;
        // The previous step synchronized both ranks. Bound graph memory for
        // long-lived sessions spanning many widths and 2048-position buckets.
        if (lru.size() >= 10) {
            MV_CHECK(cudaGraphExecDestroy(map.at(lru.front())));
            map.erase(lru.front());
            lru.erase(lru.begin());
        }
        MV_CHECK(cudaStreamBeginCapture(r.stream, cudaStreamCaptureModeThreadLocal));
        try {
            if (phase == 0)
                decode_body(r, width, parts);
            else if (width == 1)
                propose<1>(r, parts, phase == 1);
            else if (width == 2)
                propose<2>(r, parts, phase == 1);
            else
                throw std::runtime_error("draft width must be 1 or 2");
        } catch (...) {
            cudaStreamEndCapture(r.stream, &g);
            if (g) cudaGraphDestroy(g);
            throw;
        }
        MV_CHECK(cudaStreamEndCapture(r.stream, &g));
        cudaGraphExec_t exec = nullptr;
        auto rc = cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        cudaGraphDestroy(g);
        MV_CHECK(rc);
        map.emplace(key, exec);
        lru.push_back(key);
    }
    // A publish and a receive group share one work block, always on separate buffers.
    void reduce_bulk(bool second, int n) {
        bool duplicate = second && rank[0].layer[0].replica_gu != nullptr;
        int count = n * H * (second && !duplicate ? 2 : 1);
        require(++epoch != 0, "exchange generation exhausted");
        for (auto &r : rank) {
            r.select();
            auto &w = r.w;
            float *data = second ? w.pair + (duplicate ? n * H : 0) : w.res;
            auto *input = reinterpret_cast<const float2 *>(data);
            auto *output = reinterpret_cast<float2 *>(w.other);
            stage_sum<<<8, 512, 0, r.stream>>>(reinterpret_cast<Mail *>(w.bulk), r.rank, epoch, w.fault, input,
                                               output, count / 8);
            MV_CHECK(cudaMemcpyAsync(data, w.other, count * sizeof(float), cudaMemcpyDeviceToDevice, r.stream));
        }
    }
    void step(int width, const int *slots, const int *tokens, int count, int *out, bool prefill, int columns = 1,
              int phase = 0, int *accepted = nullptr) {
        require(!poisoned, "invalid session after failed computation");
        require(width > 0 && width <= MaxBatch && width / columns <= rank[0].slots && count > 0 &&
                    count <= Chunk && (prefill ? width == 1 : count == 1),
                "invalid launch shape");
        Params &p = host.p->p;
        p.batch = width;
        p.count = count;
        int used = 0, longest = 0;
        for (int i = 0; i < width; i++) {
            int s = slots[i / columns];
            require(s >= 0 && s < rank[0].slots, "invalid slot");
            if (i % columns == 0) {
                require(!(used & (1 << s)), "duplicate slot");
                used |= 1 << s;
            }
            require(lengths[s] + count + i % columns <= rank[0].capacity, "context exhausted");
            if (phase) require(lengths[s] > 0 && rank[0].draft.hidden, "no draft history");
            p.pos[i] = lengths[s] + i % columns - (phase != 0);
            p.slot[i] = s;
            p.token[i] = tokens[i];
            longest = std::max(longest, p.pos[i] + count);
        }
        for (int i = 0; i < width * count; i++)
            require(tokens[i] >= 0 && tokens[i] < V, "invalid token");
        if (prefill) memcpy(host.p->ids, tokens, count * sizeof(int));
        poisoned = true;
        int parts = std::min(divup(rank[0].capacity, Split), divup(longest, 2048) * 16);
        if (!prefill)
            for (auto &r : rank)
                make_graph(r, width, parts, phase);
        for (auto &r : rank) {
            r.select();
            auto &w = r.w;
            MV_CHECK(cudaMemcpyAsync(w.p, &p, sizeof(p), cudaMemcpyHostToDevice, r.stream));
            if (prefill) {
                MV_CHECK(
                    cudaMemcpyAsync(w.ids, host.p->ids, count * sizeof(int), cudaMemcpyHostToDevice, r.stream));
                input_head<<<count, 256, 0, r.stream>>>({r.head_q, r.head_d}, w.p, w.ids, w.state, false,
                                                        r.host_embedding);
                const int first = r.image_at[slots[0]];
                if (first > 0 && first >= p.pos[0] && first < p.pos[0] + count) {
                    require(first + vision::Out <= p.pos[0] + count, "image split across prefill blocks");
                    MV_CHECK(cudaMemcpyAsync(
                        w.state + (first - p.pos[0]) * H, r.image + size_t(slots[0]) * vision::Out * H,
                        vision::Out * H * sizeof(float), cudaMemcpyDeviceToDevice, r.stream));
                }
            } else
                MV_CHECK(cudaGraphLaunch(graphs[r.rank].at(parts * 64 + phase * 16 + width), r.stream));
        }
        if (prefill) {
            for (int i = 0; i < N; i++) {
                for (auto &r : rank) {
                    r.select();
                    pre_attn(r, r.layer[i], count, false, p.pos[0], slots[0], 0);
                }
                reduce_bulk(false, count);
                for (auto &r : rank) {
                    r.select();
                    mlp(r, r.layer[i], count, true);
                }
                reduce_bulk(true, count);
                for (auto &r : rank) {
                    r.select();
                    finish(r, r.layer[i], count);
                }
            }
            for (auto &r : rank) {
                r.select();
                project_last(r, 1, count - 1);
            }
        }
        for (auto &r : rank) {
            r.select();
            auto &dest = host.p->result[r.rank];
            MV_CHECK(cudaGetLastError());
            MV_CHECK(cudaMemcpy2DAsync(dest.best, sizeof(float2), r.w.choice, 128 * sizeof(float2),
                                       sizeof(float2), width, cudaMemcpyDeviceToHost, r.stream));
            MV_CHECK(cudaMemcpyAsync(&dest.error, r.w.fault, sizeof(int), cudaMemcpyDeviceToHost, r.stream));
        }
        for (auto &r : rank) {
            r.select();
            r.sync();
            require(!host.p->result[r.rank].error, "TP2 exchange timeout or nonfinite logit");
        }
        for (int j = 0; j < width; ++j) {
            float2 a = host.p->result[0].best[j], b = host.p->result[1].best[j];
            float2 pick = a.x >= b.x ? a : b;
            int k;
            memcpy(&k, &pick.y, 4);
            require(std::isfinite(pick.x) && k >= 0 && k < V, "bad prediction");
            out[j] = k;
        }
        if (!phase) {
            for (int i = 0; i < width / columns; i++) {
                int slot = slots[i], base = i * columns, keep = 1;
                // The next token after a channel marker may be forced by
                // the request's reasoning budget. Never commit past it.
                while (keep < columns && out[base + keep - 1] != ChannelToken &&
                       out[base + keep - 1] == tokens[base + keep])
                    keep++;
                if (accepted) accepted[i] = keep;
                lengths[slot] += prefill ? count : keep;
                // An unmatched draft row stays outside the cursor. Ring capacity
                // exceeds the window plus the largest provisional append.
                if (rank[0].draft.hidden)
                    for (auto &r : rank) {
                        r.select();
                        MV_CHECK(cudaMemcpyAsync(r.draft.hidden + slot * H, r.w.input + (base + keep - 1) * H,
                                                 H * sizeof(half), cudaMemcpyDeviceToDevice, r.stream));
                    }
            }
        }
        poisoned = false;
    }
    void load_vision(const char *model, const char *index) {
        require(!tower, "vision module already loaded");
        tower = std::make_unique<vision::Tower>(rank[0], model, index);
        for (auto &r : rank) {
            r.select();
            r.image = r.alloc<float>(size_t(r.slots) * vision::Out * H);
        }
    }
    void image(int slot, int start, const unsigned char *rgb) {
        require(tower && slot >= 0 && slot < rank[0].slots && lengths[slot] == 0 && start > 0 &&
                    start <= rank[0].capacity - vision::Out && rgb,
                "invalid Gemma image");
        vector<float> pixels(vision::Out * H);
        tower->encode(rgb, pixels.data());
        for (float x : pixels)
            require(std::isfinite(x), "invalid visual features");
        for (auto &r : rank) {
            r.select();
            MV_CHECK(cudaMemcpyAsync(r.image + size_t(slot) * vision::Out * H, pixels.data(),
                                     pixels.size() * sizeof(float), cudaMemcpyHostToDevice, r.stream));
            r.sync();
            r.image_at[slot] = start;
        }
    }
    void assistant(const char *model, const char *index) {
        require(rank[0].slots <= 2 && !rank[0].draft.hidden, "assistant needs one or two slots");
        for (int n : lengths)
            require(n == 0, "load assistant before prefill");
        Source src(model, index, 1);
        poisoned = true;
        for (auto &r : rank)
            load_draft(r, src);
        poisoned = false;
    }
    void speculative(int width, int *slots, int *ids, int columns, int *out, int *committed) {
        require((width == 1 || width == 2) && (columns == 2 || columns == 4), "invalid speculation shape");
        int x[MaxBatch] = {}, cur[2] = {}, next[2] = {};
        const int limit =
            rank[0].layer[29].kv.compressed ? std::min(rank[0].capacity, PackedDraftLimit) : rank[0].capacity;
        for (int i = 0; i < width; i++) {
            require(slots[i] >= 0 && slots[i] < rank[0].slots && lengths[slots[i]] + columns <= limit,
                    "insufficient room for verification");
            x[i * columns] = cur[i] = ids[i];
        }
        for (int j = 1; j < columns; j++) {
            step(width, slots, cur, 1, next, false, 1, j == 1 ? 1 : 2);
            for (int i = 0; i < width; i++)
                x[i * columns + j] = cur[i] = next[i];
        }
        step(width * columns, slots, x, 1, out, false, columns, 0, committed);
    }
};
static thread_local string failure;
} // namespace mneme::gemma4
using namespace mneme::gemma4;
extern "C" const char *mv_g4_error() {
    return failure.c_str();
}
extern "C" Engine *mv_g4_new(const char *path, const char *index, int slots, int context, int rope) try {
    return new Engine(path, index, slots, context, rope);
} catch (const std::exception &e) {
    failure = e.what();
    return nullptr;
}
extern "C" int mv_g4_run(Engine *e, int w, int *s, int *x, int n, int *y, int pp) try {
    e->step(w, s, x, n, y, pp);
    return 0;
} catch (const std::exception &ex) {
    failure = ex.what();
    return -1;
}
extern "C" int mv_g4_reset(Engine *e, int slot) {
    if (!e || slot < 0 || slot >= e->rank[0].slots || e->poisoned) return -1;
    e->lengths[slot] = 0;
    for (auto &r : e->rank)
        r.image_at[slot] = 0;
    return 0;
}
extern "C" int mv_g4_length(Engine *e, int slot) {
    return e && slot >= 0 && slot < e->rank[0].slots ? e->lengths[slot] : -1;
}
extern "C" void mv_g4_delete(Engine *e) {
    delete e;
}
extern "C" int mv_g4_vision(Engine *e, const char *model, const char *index) try {
    e->load_vision(model, index);
    return 0;
} catch (const std::exception &ex) {
    failure = ex.what();
    return -1;
}
extern "C" int mv_g4_image(Engine *e, int slot, int pos, const unsigned char *rgb, size_t n) try {
    require(n == vision::Side * vision::Side * 3, "wrong raster size");
    e->image(slot, pos, rgb);
    return 0;
} catch (const std::exception &ex) {
    failure = ex.what();
    return -1;
}
extern "C" int mv_g4_mtp(Engine *e, const char *model, const char *index) try {
    e->assistant(model, index);
    return 0;
} catch (const std::exception &ex) {
    failure = ex.what();
    return -1;
}
extern "C" int mv_g4_spec(Engine *e, int w, int *s, int *x, int cols, int *y, int *counts) try {
    e->speculative(w, s, x, cols, y, counts);
    return 0;
} catch (const std::exception &ex) {
    failure = ex.what();
    return -1;
}
