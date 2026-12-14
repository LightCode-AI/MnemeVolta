// SPDX-License-Identifier: Apache-2.0
// Native API benchmark for the pinned llama.cpp revision. No server, fit or prompt reuse.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;
constexpr int capacity = 262144, chunk = 512, active = 248077;
using Prompt = std::vector<llama_token>;

static void require(bool ok, const char *why) {
    if (!ok) throw std::runtime_error(why);
}

static Prompt read_ids(const std::string &file, int depth) {
    std::ifstream in(file);
    Prompt ids(depth);
    for (auto &id : ids) require(bool(in >> id) && id >= 0 && id < active, "invalid token input");
    return ids;
}

static int greedy(llama_context *ctx, int row) {
    auto *scores = llama_get_logits_ith(ctx, row);
    require(scores != nullptr, "no logits");
    int best = 0;
    for (int j=0; j<active; ++j) {
        require(std::isfinite(scores[j]), "nonfinite active logit");
        if (scores[j] > scores[best]) best = j;
    }
    return best;
}

static void add(llama_batch_ext *b, int slot, int pos, int id, bool output) {
    int i = llama_batch_ext_add_token(b, slot, id);
    require(i >= 0 && llama_batch_ext_set_pos(b,i,&pos) &&
            llama_batch_ext_set_output_logits(b,i,output), "batch construction failed");
}

static void forward(llama_context *ctx, llama_batch_ext *b) {
    require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) == 0, "decode failed");
    llama_synchronize(ctx);
}

static void run(llama_context *ctx, llama_batch_ext *b, const std::array<Prompt,2> &ids,
                int depth, int steps, int trial, bool batched) {
    auto *memory = llama_get_memory(ctx);
    llama_memory_clear(memory, true);
    llama_synchronize(ctx);
    int next[2] = {};
    const auto start = Clock::now();
    for (int pos=0; pos<depth; pos+=chunk) {
        const int count = std::min(chunk,depth-pos);
        for (int slot=0; slot<2; ++slot) {
            llama_batch_ext_clear(b);
            for (int i=0; i<count; ++i) add(b,slot,pos+i,ids[slot][pos+i],i==count-1);
            forward(ctx,b);
            next[slot] = greedy(ctx,-1);
        }
    }
    const auto first = Clock::now();
    for (int slot=0; slot<2; ++slot) require(llama_memory_seq_pos_max(memory,slot)==depth-1,"prefill length");
    const double pp = std::chrono::duration<double>(first-start).count();
    std::printf("{\"event\":\"prefill\",\"depth\":%d,\"trial\":%d,\"seconds\":%.9f}\n",depth,trial,pp);
    const auto begin = Clock::now();
    for (int step=0; step<steps; ++step) {
        if (batched) {
            llama_batch_ext_clear(b);
            for (int slot=0; slot<2; ++slot) add(b,slot,depth+step,next[slot],true);
            forward(ctx,b);
            next[0] = greedy(ctx,0);
            next[1] = greedy(ctx,1);
        } else {
            for (int slot=0; slot<2; ++slot) {
                llama_batch_ext_clear(b);
                add(b,slot,depth+step,next[slot],true);
                forward(ctx,b);
                next[slot] = greedy(ctx,-1);
            }
        }
    }
    const double tg = std::chrono::duration<double>(Clock::now()-begin).count();
    for (int slot=0; slot<2; ++slot) require(llama_memory_seq_pos_max(memory,slot)==depth+steps-1,"decode length");
    std::printf("{\"event\":\"result\",\"trial\":%d,\"depth\":%d,\"steps\":%d,\"slots\":2,"
                "\"prefill_s\":%.9f,\"decode_s\":%.9f,\"prefill_tps\":%.6f,\"decode_tps\":%.6f,"
                "\"end_per_slot\":%d}\n",trial,depth,steps,pp,tg,2*depth/pp,2*steps/tg,depth+steps);
}

int main(int argc, char **argv) try {
    require(argc==12,"main.gguf ple.gguf ids-dir q4_0|q8_0 layer|tensor ngl ubatch repeats 8192|32768|both batch|rr gpu|host");
    std::setvbuf(stdout,nullptr,_IOLBF,0);
    const std::string dir=argv[3], kv=argv[4], split=argv[5], cases=argv[9], sched=argv[10], cache=argv[11];
    const int ngl=std::stoi(argv[6]), ub=std::stoi(argv[7]), reps=std::stoi(argv[8]);
    require((kv=="q4_0" || kv=="q8_0") && (split=="layer" || split=="tensor") && ngl>0 &&
            ub>=16 && ub<=chunk && reps>=0 && reps<=10 && (sched=="batch" || sched=="rr") &&
            (cache=="gpu" || cache=="host") && (cases=="both" || cases=="8192" || cases=="32768"),"invalid profile");
    llama_backend_init();
    ggml_backend_load_all();
    auto *cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    require(cpu && llama_supports_gpu_offload(),"CPU or GPU backend missing");
    int gpus=0;
    for (size_t i=0;i<ggml_backend_dev_count();++i)
        gpus += ggml_backend_dev_type(ggml_backend_dev_get(i))==GGML_BACKEND_DEVICE_TYPE_GPU;
    require(gpus==2,"expected exactly two visible GPUs");
    const llama_model_tensor_buft_override overrides[]={{"per_layer_token_embd",ggml_backend_dev_buffer_type(cpu)}, {nullptr,nullptr}};
    std::vector<float> ratios(llama_max_devices(),0.0f);
    ratios[0]=ratios[1]=1.0f;
    auto mp=llama_model_default_params();
    mp.load_mode=LLAMA_LOAD_MODE_MMAP;
    mp.tensor_buft_overrides=overrides;
    mp.n_gpu_layers=ngl;
    mp.split_mode=split=="tensor"?LLAMA_SPLIT_MODE_TENSOR:LLAMA_SPLIT_MODE_LAYER;
    mp.tensor_split=ratios.data();
    mp.load_mtp=false;
    const char *paths[]={argv[1],argv[2]};
    auto *model=llama_model_load_from_splits(paths,2,mp);
    require(model && llama_vocab_n_tokens(llama_model_get_vocab(model))>=active,"model load failed");
    auto cp=llama_context_default_params();
    cp.n_ctx=2*capacity; cp.n_seq_max=2; cp.kv_unified=false;
    cp.n_batch=chunk; cp.n_ubatch=ub; cp.n_outputs_max=2; cp.n_outputs_max_per_seq=1;
    cp.n_threads=cp.n_threads_batch=8;
    cp.offload_kqv=cache=="gpu";
    cp.type_k=cp.type_v=kv=="q4_0"?GGML_TYPE_Q4_0:GGML_TYPE_Q8_0;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto *ctx=llama_init_from_model(model,cp);
    require(ctx,"context allocation failed");
    require(llama_n_ctx(ctx)==2*capacity && llama_n_ctx_seq(ctx)==capacity &&
            llama_n_seq_max(ctx)==2 && llama_n_batch(ctx)==chunk && llama_n_ubatch(ctx)==unsigned(ub),"context/slot/batch mismatch");
    std::printf("{\"event\":\"ready\",\"total\":%u,\"per_slot\":%u,\"slots\":%u,\"kv\":\"%s\",\"split\":\"%s\",\"ngl\":%d,"
                "\"ubatch\":%d,\"schedule\":\"%s\",\"cache\":\"%s\"}\n",llama_n_ctx(ctx),llama_n_ctx_seq(ctx),
                llama_n_seq_max(ctx),kv.c_str(),split.c_str(),ngl,ub,sched.c_str(),cache.c_str());
    auto *b=llama_batch_ext_init(ctx);
    require(b,"batch initialization failed");
    for (int depth : {8192,32768}) {
        if (cases!="both" && cases!=std::to_string(depth)) continue;
        std::string prefix=dir+"/"+std::to_string(depth)+"-";
        std::array<Prompt,2> ids{read_ids(prefix+"0.ids",depth),read_ids(prefix+"1.ids",depth)};
        require(ids[0]!=ids[1],"expected distinct prompts");
        if (depth==8192 || cases!="both") run(ctx,b,ids,512,8,0,sched=="batch");
        for (int j=1;j<=reps;++j) run(ctx,b,ids,depth,128,j,sched=="batch");
    }
    llama_batch_ext_free(b);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch(const std::exception &e) {
    std::fprintf(stderr,"benchmark: %s\n",e.what());
    return 2;
}
