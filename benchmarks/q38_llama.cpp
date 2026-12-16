// SPDX-License-Identifier: Apache-2.0
// Native single-slot arm of q38_compare.py. Reads already-tokenized text on stdin.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#define STRINGIFY_REV_IMPL(x) #x
#define STRINGIFY_REV(x) STRINGIFY_REV_IMPL(x)
constexpr char revision[] = STRINGIFY_REV(Q38_LLAMA_REV);
static_assert(std::string_view(revision) == "c0bdc415ba4e845d6d26dc952148a2be50bd4201",
              "pass -DQ38_LLAMA_REV=$(git -C \"$ll\" rev-parse HEAD) using the pinned checkout");
constexpr int capacity = 8192, active = 248077;
using Clock = std::chrono::steady_clock;
using Tokens = std::vector<llama_token>;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

// As in Target.greedy, return one host token for the last row of every chunk.
static llama_token forward(llama_context *ctx, llama_batch_ext *batch, int pos,
                           const llama_token *ids, int count) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int row = llama_batch_ext_add_token(batch, 0, ids[i]);
        const llama_pos p = pos + i;
        require(row >= 0 && llama_batch_ext_set_pos(batch, row, &p) &&
                llama_batch_ext_set_output_logits(batch, row, i == count - 1), "bad batch");
    }
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0, "decode failed");
    llama_synchronize(ctx);
    const float *logits = llama_get_logits_ith(ctx, -1);
    require(logits, "no logits");
    int best = 0;
    for (int i = 0; i < active; ++i) {
        require(std::isfinite(logits[i]), "non-finite active logit");
        if (logits[i] > logits[best]) best = i;
    }
    return best;
}

static void measure(llama_context *ctx, llama_batch_ext *batch, const Tokens &ids,
                    int steps, int chunk, int trial) {
    const int depth = int(ids.size());
    Tokens chain(steps + 1);
    auto *memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    llama_synchronize(ctx);
    const auto start = Clock::now();
    for (int pos = 0; pos < depth; pos += chunk) {
        chain[0] = forward(ctx, batch, pos, ids.data() + pos, std::min(chunk, depth - pos));
    }
    const double pp = std::chrono::duration<double>(Clock::now() - start).count();
    require(llama_memory_seq_pos_max(memory, 0) == depth - 1, "wrong prefill length");
    const auto first = Clock::now();
    for (int i = 0; i < steps; ++i) {
        chain[i + 1] = forward(ctx, batch, depth + i, &chain[i], 1);
    }
    const double tg = std::chrono::duration<double>(Clock::now() - first).count();
    require(llama_memory_seq_pos_max(memory, 0) == depth + steps - 1, "wrong decode length");
    std::printf("{\"event\":\"result\",\"trial\":%d,\"end_per_slot\":%d,"
                "\"prefill_s\":%.17g,\"decode_s\":%.17g,\"prefill_tps\":%.17g,\"decode_tps\":%.17g,"
                "\"chain\":[%d", trial, depth + steps, pp, tg, depth / pp, steps / tg, chain[0]);
    for (int i = 1; i <= steps; ++i) std::printf(",%d", chain[i]);
    std::puts("]}");
}

int main(int argc, char **argv) try {
    require(argc == 6, "model.gguf depth steps chunk repeats < prompt.ids");
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    const int depth = std::stoi(argv[2]), steps = std::stoi(argv[3]);
    const int chunk = std::stoi(argv[4]), repeats = std::stoi(argv[5]);
    require(depth > 0 && steps > 0 && depth <= capacity - steps && chunk > 0 &&
            chunk <= capacity && repeats >= 1 && repeats <= 100, "invalid workload");
    Tokens ids(depth);
    for (auto &id : ids) require(bool(std::cin >> id) && id >= 0 && id < active, "bad token");
    std::string extra;
    require(!(std::cin >> extra) && std::cin.eof(), "unexpected input after prompt");

    llama_backend_init();
    ggml_backend_load_all();
    std::fprintf(stderr, "llama_version: %s\n", llama_version());
    int gpus = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto *dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
        const char *name = ggml_backend_dev_description(dev);
        require(name && std::string_view(name).find("V100") != std::string_view::npos, "expected V100");
        std::fprintf(stderr, "GPU %d: %s\n", gpus++, name);
    }
    require(gpus == 2 && llama_supports_gpu_offload() && llama_max_devices() >= 2,
            "expected exactly two visible GPUs and GPU offload");
    std::vector<float> split(llama_max_devices(), 0.0f);
    split[0] = split[1] = 1.0f;
    auto mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.load_mtp = false;
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.tensor_split = split.data();
    auto *model = llama_model_load_from_file(argv[1], mp);
    require(model && llama_vocab_n_tokens(llama_model_get_vocab(model)) >= active, "bad model");
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_seq_max = 1;
    cp.n_batch = cp.n_ubatch = chunk;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 1;
    cp.n_threads = cp.n_threads_batch = 8;
    cp.offload_kqv = true;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx = llama_init_from_model(model, cp);
    require(ctx && llama_get_memory(ctx) && llama_n_ctx(ctx) == capacity &&
            llama_n_ctx_seq(ctx) == capacity && llama_n_seq_max(ctx) == 1 &&
            llama_n_batch(ctx) == unsigned(chunk) && llama_n_ubatch(ctx) == unsigned(chunk),
            "context allocation or profile mismatch");
    auto *batch = llama_batch_ext_init(ctx);
    require(batch, "batch allocation failed");
    std::printf("{\"event\":\"ready\",\"llama_rev\":\"%s\",\"context\":%u,\"slots\":%u,"
                "\"kv\":\"fp16\",\"chunk\":%u,\"depth\":%d,\"steps\":%d,\"repeats\":%d}\n",
                revision, llama_n_ctx_seq(ctx), llama_n_seq_max(ctx), llama_n_ubatch(ctx), depth, steps, repeats);
    for (int trial = 0; trial <= repeats; ++trial) measure(ctx, batch, ids, steps, chunk, trial);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "q38_llama: %s\n", e.what());
    return 2;
}
