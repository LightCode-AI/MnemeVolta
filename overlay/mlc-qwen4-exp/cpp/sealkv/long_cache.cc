// SPDX-License-Identifier: Apache-2.0
#ifdef MLC_QWEN4_VOLTA_QSA

#include <tvm/ffi/function.h>
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/disco/builtin.h>
#include <tvm/runtime/disco/disco_worker.h>
#include <tvm/runtime/logging.h>
#include <tvm/runtime/tensor.h>

#include <algorithm>
#include <array>
#include <bitset>
#include <limits>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

#include "volta_attention.h"
#include "decode8.h"
#include "prefill_scratch.h"
#include "deep_tp.h"
#include "bounded.h"
#include "volta_seal_codec.h"
#include "cptc_table.h"
#include "../gguf_native/greedy_reduce.h"
#include <cuda_profiler_api.h>

namespace mlc::llm {
namespace {
using tvm::ffi::Object;
using tvm::ffi::ObjectRef;
using tvm::ffi::String;
using tvm::runtime::DeviceAPI;
using tvm::runtime::Tensor;
using namespace volta_kv;

constexpr DLDataType kFloat16{kDLFloat, 16, 1};
constexpr DLDataType kFloat32{kDLFloat, 32, 1};
constexpr DLDataType kInt32{kDLInt, 32, 1};
constexpr DLDataType kUInt8{kDLUInt, 8, 1};
constexpr DLDataType kInt8{kDLInt, 8, 1};
constexpr int kQSAQueryTile = 8;
constexpr int kGQAQueryTile = 16;
constexpr int kMaxBatch56 = 128;
constexpr int kMaxBulkAppend = 8192;
constexpr int kImageHidden = 2048;
constexpr int64_t kImageBytes = kImagePatches * kImageHidden * sizeof(__half);
constexpr int kTp2QsaWinners = 512;
constexpr int kTp2QsaMinGroups = 8192;

template <typename T>
T* ptr(const Tensor& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t->data) + t->byte_offset);
}

void CheckCUDA(cudaError_t result) {
  TVM_FFI_ICHECK_EQ(result, cudaSuccess) << cudaGetErrorString(result);
}

// Pinned TVM NCCL falls back to its own stream when runtime.get_cuda_stream
// is null. Explicitly bridge that case rather than relying on default-stream
// synchronization or changing the stream used by model kernels.
struct QsaCollectiveStream {
  ~QsaCollectiveStream() { Reset(); }

  void Reset() {
    if (!stream_) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device_id_) != cudaSuccess) return;
    cudaStreamDestroy(stream_);
    if (ready_) cudaEventDestroy(ready_);
    if (done_) cudaEventDestroy(done_);
    if (previous != device_id_) cudaSetDevice(previous);
    stream_ = nullptr;
    ready_ = done_ = nullptr;
  }

  template <class Collective>
  void Run(DLDevice device, cudaStream_t compute, Collective&& collective) {
    static const auto get_stream = tvm::ffi::Function::GetGlobalRequired("runtime.get_cuda_stream");
    TVM_FFI_ICHECK_EQ(get_stream().cast<void*>(), static_cast<void*>(compute));
    if (compute) {
      collective();
      return;
    }
    if (!stream_) {
      device_id_ = device.device_id;
      CheckCUDA(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking));
      CheckCUDA(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
      CheckCUDA(cudaEventCreateWithFlags(&done_, cudaEventDisableTiming));
    }
    CheckCUDA(cudaEventRecord(ready_, compute));
    CheckCUDA(cudaStreamWaitEvent(stream_, ready_, 0));
    auto* api = DeviceAPI::Get(device);
    api->SetStream(device, stream_);
    try {
      TVM_FFI_ICHECK_EQ(get_stream().cast<void*>(), static_cast<void*>(stream_));
      collective();
    } catch (...) {
      api->SetStream(device, compute);
      throw;
    }
    api->SetStream(device, compute);
    CheckCUDA(cudaEventRecord(done_, stream_));
    CheckCUDA(cudaStreamWaitEvent(compute, done_, 0));
  }

 private:
  int device_id_ = -1;
  cudaStream_t stream_ = nullptr;
  cudaEvent_t ready_ = nullptr, done_ = nullptr;
};

bool SameType(DLDataType x, DLDataType y) {
  return x.code == y.code && x.bits == y.bits && x.lanes == y.lanes;
}

// Private to this worker-serial cache. All joins precede the next use of
// the VM outputs or temporary storage on the original compute stream.
class DualAttentionStreams {
 public:
  DualAttentionStreams() = default;
  DualAttentionStreams(const DualAttentionStreams&) = delete;
  DualAttentionStreams& operator=(const DualAttentionStreams&) = delete;
  ~DualAttentionStreams() { Reset(); }

  void Reset() noexcept {
    if (device_ < 0) return;
    int previous = -1;
    if (cudaGetDevice(&previous) != cudaSuccess || cudaSetDevice(device_) != cudaSuccess) return;
    for (int b = 0; b != 2; ++b) {
      if (lane_[b]) cudaStreamDestroy(lane_[b]);
      if (done_[b]) cudaEventDestroy(done_[b]);
      lane_[b] = nullptr;
      done_[b] = nullptr;
    }
    if (ready_) cudaEventDestroy(ready_);
    ready_ = nullptr;
    if (previous != device_) cudaSetDevice(previous);
    device_ = -1;
  }

  template <class Enqueue>
  void Run(int device, cudaStream_t compute, Enqueue&& enqueue) {
    if (device_ < 0) {
      device_ = device;
      try {
        CheckCUDA(cudaEventCreateWithFlags(&ready_, cudaEventDisableTiming));
        for (int b = 0; b != 2; ++b) {
          CheckCUDA(cudaStreamCreateWithFlags(&lane_[b], cudaStreamNonBlocking));
          CheckCUDA(cudaEventCreateWithFlags(&done_[b], cudaEventDisableTiming));
        }
      } catch (...) {
        Reset();
        throw;
      }
    }
    TVM_FFI_ICHECK(device_ == device);
    // Waiting on a recorded event snapshots that record, so the same three
    // handles can be reused by the next layer without a host-side barrier.
    CheckCUDA(cudaEventRecord(ready_, compute));
    try {
      for (auto stream : lane_) CheckCUDA(cudaStreamWaitEvent(stream, ready_, 0));
      enqueue(lane_);
      CheckCUDA(cudaGetLastError());
      for (int b = 0; b != 2; ++b) CheckCUDA(cudaEventRecord(done_[b], lane_[b]));
      for (auto event : done_) CheckCUDA(cudaStreamWaitEvent(compute, event, 0));
    } catch (...) {
      // Abort()/reset or unwinding the VM may recycle tensors immediately.
      // Drain BOTH lanes even if one launch, event, or wait failed.
      const auto a = cudaStreamSynchronize(lane_[0]);
      const auto b = cudaStreamSynchronize(lane_[1]);
      CheckCUDA(a);
      CheckCUDA(b);
      throw;
    }
  }

 private:
  int device_ = -1;
  cudaStream_t lane_[2]{};
  cudaEvent_t ready_ = nullptr, done_[2]{};
};


struct MappedCodes {
  void* host = nullptr;
  void* device = nullptr;
  size_t bytes = 0;

  ~MappedCodes() { if (host) cudaFreeHost(host); }
  void Init(size_t size) {
    TVM_FFI_ICHECK(size && !host);
    CheckCUDA(cudaHostAlloc(&host, size, cudaHostAllocMapped));
    CheckCUDA(cudaHostGetDevicePointer(&device, host, 0));
    TVM_FFI_ICHECK(device != nullptr);
    bytes = size;
  }
};

struct Layer {
  std::shared_ptr<MappedCodes> mapped;
  Tensor ksink, vsink, ktail, vtail, index_raw, pool;
  Tensor packed_k, packed_v, scale_k, scale_v, mean_k, mean_v;
  Tensor mirror_k, mirror_v;
  int sealed_until = kSink;
};

struct Slot {
  int length = 0;
  int rewind_floor = 0;
  Tensor image;
  int first_patch = -1;
  int written = 0;
  bool image_aborted = false;
  std::vector<Layer> layers;

  bool OverlapsImage(int rows) const {
    return first_patch >= 0 && length < first_patch + kImagePatches && length + rows > first_patch;
  }
};

// One private copy per TP rank. No GPU pointers, temporary workspaces or
// controller references survive in an entry. All mutations are worker-serial.
struct HostPrefix {
  int length;
  size_t bytes;
  std::unique_ptr<uint8_t[]> data;
};

// Call only after checking device, type, shape and contiguity. Shape sizes
// below are bounded by B<=128; ptr() includes each tensor view's byte offset.
bool Separate56(const Tensor& a, const Tensor& b) {
  const auto x = reinterpret_cast<uintptr_t>(ptr<void>(a));
  const auto y = reinterpret_cast<uintptr_t>(ptr<void>(b));
  const auto size = [](const Tensor& t) {
    return static_cast<uintptr_t>(t.Shape().Product()) * (t->dtype.bits / 8);
  };
  return x < y ? y - x >= size(a) : x - y >= size(b);
}

class LongCacheObj : public Object {
 public:
  LongCacheObj(DLDevice device, int layers, int slots, int context, int max_append,
               float theta, int rotary_dim, int budget, float eps, String format)
      : device_(device), layers_(layers), context_(context), max_append_(max_append),
        theta_(theta), rotary_dim_(rotary_dim), groups_(budget / kIndexGroup), eps_(eps) {
    TVM_FFI_ICHECK(device.device_type == kDLCUDA);
    TVM_FFI_ICHECK(layers > 0 && layers <= 64 && slots > 0 && slots <= kMaxBatch56);
    if (slots > 2) {
      TVM_FFI_ICHECK(format == "seal4" && layers == 10 && max_append == 512 &&
                     context >= 640 && context <= 131200);
      // The historical setting counts code-only mapped layers per logical slot.
      if (const char* text = std::getenv("MV_RR8_MAPPED_LAYERS")) {
        char* stop = nullptr;
        const long n = std::strtol(text, &stop, 10);
        TVM_FFI_ICHECK(stop != text && *stop == 0 && n >= 0 && n <= layers);
        mapped_layers_ = static_cast<int>(n);
      }
    }
    TVM_FFI_ICHECK(context >= 16 && context <= 524288);
    TVM_FFI_ICHECK(max_append >= 8 && max_append <= kMaxBulkAppend && max_append <= context);
    TVM_FFI_ICHECK(budget > 0 && budget <= 2048 && budget % kIndexGroup == 0);
    TVM_FFI_ICHECK(rotary_dim >= 0 && rotary_dim <= kIndexDim && rotary_dim % 2 == 0);
    TVM_FFI_ICHECK(std::isfinite(theta) && theta > 1.0f && std::isfinite(eps) && eps > 0.0f);
    if (format == "seal4") { bits_k_ = 4; bits_v_ = 4; }
    else if (format == "seal42") { bits_k_ = 4; bits_v_ = 2; }
    else if (format == "seal2") { bits_k_ = 2; bits_v_ = 2; }
    else TVM_FFI_ICHECK(format == "float16") << "unknown target KV format: " << format;
    const char* mirror = std::getenv("MLC_SEAL_DECODE_MIRROR");
    // Keep the long-context deployment compressed; the small-context mirror
    // is only an exact memoization of decoder output, not an unquantized cache.
    mirror_ = bits_k_ && context_ > kSink && context_ <= 16384 &&
              mirror && std::strcmp(mirror, "1") == 0;
    TVM_FFI_ICHECK(slots <= 2 || !mirror_) << "multi-slot arena does not include a KV mirror";
    const char* direct = std::getenv("MLC_SEAL_DIRECT_ATTENTION");
    direct_mirror_ = mirror_ && direct && std::strcmp(direct, "1") == 0;
    tile_append_ = bits_k_ ? std::min(max_append_, kSealCold - kBlock) : max_append_;
    // The direct reader does not materialize [query, position, D] arrays.
    // Reuse that memory budget to batch QSA/GQA over the current seal tile.
    // Preserve per-query causal bounds and seal visibility in both kernels.
    const char* batch = std::getenv("MLC_VOLTA_BATCH_ATTENTION");
    if (direct_mirror_ && batch && std::strcmp(batch, "1") == 0) {
      qsa_tile_ = tile_append_;
      // Every query row is independent, so the split FP32 workspace only has
      // to cover one launch. Batching a whole 8192-row tile would reserve
      // 1.16 GiB per rank for that workspace; cap the GQA batch at the row
      // count measured fastest by volta_attention_batch_test instead.
      int gqa_rows = 224;
      if (const char* cap = std::getenv("MLC_VOLTA_GQA_ROWS")) {
        gqa_rows = std::max(1, std::min(tile_append_, std::atoi(cap)));
      }
      gqa_tile_ = std::min(tile_append_, gqa_rows);
    }
    tail_capacity_ = bits_k_ ? (tile_append_ + 256 + 16 + 15) / 16 * 16 : context;
    stride_ = budget + kIndexGroup - 1;
    pool_groups_ = (context + kIndexGroup - 1) / kIndexGroup;
    const char* compact_qsa = std::getenv("MLC_QSA_PREFILL_COMPACT");
    compact_qsa_ = budget == 2048 && compact_qsa && std::strcmp(compact_qsa, "1") == 0;
    const char* tp2_qsa = std::getenv("MLC_QSA_PREFILL_TP2");
    if (tp2_qsa && std::strcmp(tp2_qsa, "0") != 0) {
      TVM_FFI_ICHECK(slots <= 2) << "prefill sharding wire supports only slot IDs 0 and 1";
      const auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
      deep_ = !std::strcmp(tp2_qsa, "mapped") || !std::strcmp(tp2_qsa, "mapped-witness");
      tp2_qsa_witness_ = !std::strcmp(tp2_qsa, "witness") || !std::strcmp(tp2_qsa, "mapped-witness");
      TVM_FFI_ICHECK(deep_ || tp2_qsa_witness_ || std::strcmp(tp2_qsa, "1") == 0)
          << "MLC_QSA_PREFILL_TP2 must be 0, 1, witness, mapped or mapped-witness";
      if (deep_) {
        auto option = [](const char* key, int fallback, long low, long high) {
          const char* value = std::getenv(key);
          if (!value) return fallback;
          char* end = nullptr;
          long parsed = std::strtol(value, &end, 10);
          TVM_FFI_ICHECK(end != value && !*end && parsed >= low && parsed <= high && !(parsed & 3))
              << "invalid " << key;
          return int(parsed);
        };
        deep_start_ = option("MLC_QSA_TP2_MIN_PREFIX", 131072, 33280, 524288);
        deep_batch_ = option("MLC_QSA_TP2_BATCH", 32, 0, 112);
        TVM_FFI_ICHECK(deep_batch_ != 4);
        const char* counts = std::getenv("MLC_QSA_SELECTION_COUNTS");
        const char* p2p = std::getenv("NCCL_P2P_DISABLE");
        TVM_FFI_ICHECK(p2p && !std::strcmp(p2p, "1") && (!counts || std::strcmp(counts, "1")))
            << "mapped QSA requires NCCL_P2P_DISABLE=1 and selection counts off";
      }
      TVM_FFI_ICHECK(worker && compact_qsa_ && bits_k_ == 4 && bits_v_ == 4 && !mirror_ &&
                     worker->num_workers == 2 && worker->num_groups == 1 && worker->ccl == "nccl" &&
                     worker->worker_id >= 0 && worker->worker_id < 2)
          << "TP2 QSA requires compact Seal4 on both NCCL ranks";
      tp2_qsa_rank_ = worker->worker_id;
    }
    // Long-cache compute scratch is shared by slots and reused across layers;
    // it is bounded by the prefill chunk, not the logical context length.
    DeviceAPI::Get(device_)->SetDevice(device_);
    if (const char* mode = std::getenv("MLC_VOLTA_DECODE49")) {
      if (!std::strcmp(mode,"1")) text49_=1;
      if (!std::strcmp(mode,"2")) text49_=2;
    }
    const char* rope = std::getenv("MLC_VOLTA_ROPE_TABLE");
    if (rotary_dim_ > 0 && rope && std::strcmp(rope, "1") == 0) {
      // Bound memory independently of capacity. Cross-boundary launches use
      // the original FP64 coefficients for the entire tile, never wrap angles.
      const int prefix = std::min(context_, 32768 + 512);
      rope_table_ = Tensor::Empty({prefix, rotary_dim_}, kFloat32, device_);
      CheckCUDA(make_rope_table(ptr<float>(rope_table_), prefix, rotary_dim_, theta_, Stream()));
    }
    const char* rope_slice = std::getenv("MLC_VOLTA_ROPE_SLICE");
    if (rotary_dim_ > 0 && rope_slice && std::strcmp(rope_slice, "1") == 0) {
      rope_slice_ = Tensor::Empty({max_append_ + kIndexGroup - 1, rotary_dim_}, kFloat32, device_);
    }
    const char* pair = std::getenv("MLC_SEAL_PAIR_GATHER");
    pair_gather_ = !mirror_ && bits_k_ == 4 && bits_v_ == 4 && pair && std::strcmp(pair, "1") == 0;
    if (bits_k_) {
      auto table = MakeCPTCTable();
      std::array<__half, 1024> fp16{};
      for (size_t i = 0; i < table.size(); ++i) fp16[i] = __float2half_rn(table[i]);
      auto signs = MakeCPTCSigns();
      seal_table_ = Tensor::Empty({1024}, kFloat16, device_);
      seal_signs_ = Tensor::Empty({256}, kInt8, device_);
      seal_table_.CopyFromBytes(fp16.data(), sizeof(fp16));
      seal_signs_.CopyFromBytes(signs.data(), sizeof(signs));
    }
    q_rot_ = Tensor::Empty({tile_append_, kQueryHeads, kHeadDim}, kFloat16, device_);
    q_index_rot_ = Tensor::Empty({tile_append_, kIndexHeads, kIndexDim}, kFloat16, device_);
    positions_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
    if (tp2_qsa_rank_ >= 0) {
      if (!deep_) {
        const DLDataType u32{kDLUInt, 32, 1};
        tp2_qsa_send_ = Tensor::Empty({tile_append_ / 2, kTp2QsaWinners}, u32, device_);
        tp2_qsa_recv_ = Tensor::Empty({tile_append_, kTp2QsaWinners}, u32, device_);
      }
      if (!deep_ && tp2_qsa_witness_) {
        tp2_qsa_reference_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
        tp2_qsa_local_mismatch_ = Tensor::Empty({1}, kInt32, device_);
        tp2_qsa_global_mismatch_ = Tensor::Empty({1}, kInt32, device_);
      }
    }
    const char* compact = std::getenv("MLC_SEAL_COMPACT_WORKSPACE");
    const bool compact_workspace = bits_k_ && !mirror_ && compact && std::strcmp(compact, "1") == 0;
    const char* tile_gather = std::getenv("MLC_SEAL_TILE_GATHER");
    const bool tile_gather_enabled = !mirror_ && bits_k_ == 4 && bits_v_ == 4 && tile_gather &&
        (std::strcmp(tile_gather, "1") == 0 || std::strcmp(tile_gather, "2") == 0);
    const char* gather_size = std::getenv("MLC_SEAL_TILE_ROWS");
    if (tile_gather_enabled && gather_size) {
      if (std::strcmp(gather_size, "32") == 0) gqa_tile_ = 32;
      if (std::strcmp(gather_size, "64") == 0) gqa_tile_ = 64;
    }
    if (bits_k_ && !mirror_ && !compact_workspace) {
      packed_positions_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
      dense_positions_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
    }
    const int gather_rows = std::min(max_append, gqa_tile_);
    // At deep positions the current layer has no expanded prefix to
    // preserve. Allocate both gather views together so the selector can
    // borrow their storage before gathering K/V, without a new GPU slab.
    if (deep_ && slots == 2 && context_ == 524288 && tile_append_ == 224 &&
        compact_workspace && gather_rows == 32 && stride_ == 2051 && !deep_batch_ &&
        deep_start_ >= 65536 && !direct_mirror_) {
      deep_scratch_ = Tensor::Empty({2, gather_rows, stride_, kHeadDim}, kFloat16, device_);
      deep_bytes_ = deep_scratch_.Shape().Product() * sizeof(__half);
      gathered_k_ = deep_scratch_.CreateView({gather_rows, stride_, kHeadDim}, kFloat16);
      gathered_v_ = deep_scratch_.CreateView({gather_rows, stride_, kHeadDim}, kFloat16,
                                            deep_bytes_ / 2);
      TVM_FFI_ICHECK(!(uintptr_t(ptr<void>(deep_scratch_)) & 255) &&
                     ptr<uint8_t>(gathered_k_) == ptr<uint8_t>(deep_scratch_) &&
                     ptr<uint8_t>(gathered_v_) == ptr<uint8_t>(deep_scratch_) + deep_bytes_ / 2 &&
                     select_prefill_scratch_bytes(112, pool_groups_) <= deep_bytes_);
    } else if (!direct_mirror_) {
      gathered_k_ = Tensor::Empty({gather_rows, stride_, kHeadDim}, kFloat16, device_);
      gathered_v_ = Tensor::Empty({gather_rows, stride_, kHeadDim}, kFloat16, device_);
    }
    select_bytes_ = select_scratch_bytes(std::min(max_append, qsa_tile_), pool_groups_);
    const int64_t work_words = attention_workspace(gather_rows, stride_);
    tp2_work_bytes_ = select_bytes_;
    const char* wide = std::getenv("MLC_QSA_WIDE48");
    if (wide && std::strcmp(wide,"1")==0) {
      TVM_FFI_ICHECK(deep_ && compact_workspace && context_==524288 && tile_append_==224);
      tp2_work_bytes_ = std::max(select_bytes_, select_prefill_scratch_bytes(112,131072));
      TVM_FFI_ICHECK(tp2_work_bytes_ <= size_t{64}*1024*1024);
    }
    const char* reuse = std::getenv("MLC_SEAL_REUSE_GATHER");
    const bool reuse_gather = !mirror_ && bits_k_ == 4 && bits_v_ == 4 &&
                              reuse && std::strcmp(reuse, "1") == 0;
    const auto plan = PlanPrefillScratch(reuse_gather, tile_append_, select_bytes_,
                                         attention_workspace(1, stride_) * sizeof(float));
    reuse_rows_ = plan.rows;
    prefill_bytes_ = plan.bytes;
    const int64_t select_words = (std::max(prefill_bytes_, tp2_work_bytes_) + 3) / 4;
    if (compact_workspace) {
      // Selection writes final positions_ before attention launches on the
      // same stream. After selection, reuse its storage for one GQA tile's
      // partition lists and partials. The lists are not indexed by append row.
      const int64_t list_words = ((int64_t{gather_rows} * stride_ + 63) / 64) * 64;
      select_work_ = Tensor::Empty({std::max(select_words, 2 * list_words + work_words)},
                                   kInt32, device_);
      packed_positions_ = select_work_.CreateView({gather_rows, stride_}, kInt32);
      dense_positions_ = select_work_.CreateView({gather_rows, stride_}, kInt32, list_words * 4);
      work_ = select_work_.CreateView({work_words}, kFloat32, 2 * list_words * 4);
    } else {
      work_ = Tensor::Empty({work_words}, kFloat32, device_);
      select_work_ = Tensor::Empty({select_words}, kInt32, device_);
    }
    // The two gather buffers normally hold one independent list of K/V per
    // query. For a bulk append, unpack the sealed prefix only once for this
    // layer and address it by position. No bytes survive as a persistent KV
    // mirror: both buffers are overwritten by the next layer or singleton.
    if (reuse_rows_) {
      // An independently tuned ranked tile must not move the legacy crossover.
      reuse_positions_ = std::min(gather_rows, kGQAQueryTile) * stride_;
    }
    if (tile_gather_enabled) {
      // One ephemeral map (shared across layers and slots); the deduplicated
      // FP16 rows fit in the existing per-query gather buffers. The list holds
      // a counter plus at most one ordinal per complete selected group.
      tile_rank_ = Tensor::Empty({pool_groups_}, kInt32, device_);
      tile_list_ = Tensor::Empty({1 + gather_rows * groups_}, kInt32, device_);
      // The expanded-prefix path is usually cheaper where all live history
      // fits. Mode 2 moves the boundary for diagnostic A/B only.
      if (std::strcmp(tile_gather, "2") == 0) tile_gather_start_ = 8192;
    }
    const char* mode = std::getenv("MLC_SEAL_BOUNDED");
    if (mode && std::strcmp(mode,"1")==0) {
      TVM_FFI_ICHECK(tile_rank_.defined() && compact_workspace && gqa_tile_==32 &&
                     gather_rows==32 && stride_==kBoundStride && groups_==512 &&
                     select_bytes_>=bounded_bytes() && tile_append_>=64);
      bounded_=true;
    }
    if (deep_) {
      // At mapped depths (>=33280) prefix expansion is impossible: it ends
      // at 128 + 16*2051. The first consumer of gathered_k_ follows the
      // comparison on this stream. The final verdict runs after attention.
      TVM_FFI_ICHECK(!direct_mirror_ && !mirror_ && deep_start_ > kSink + reuse_positions_ &&
                     gathered_k_.defined() && gathered_v_.defined());
      const int64_t size = int64_t{tile_append_} * stride_ * sizeof(int32_t);
      TVM_FFI_ICHECK(size <= gathered_k_.Shape().Product() * sizeof(__half));
      tp2_qsa_global_mismatch_ = gathered_v_.CreateView({1}, kInt32);
      if (tp2_qsa_witness_) {
        tp2_qsa_reference_ = gathered_k_.CreateView({tile_append_,stride_}, kInt32);
        tp2_qsa_local_mismatch_ = gathered_v_.CreateView({1}, kInt32, 256);
      }
    }
    const char* dual = std::getenv("MLC_SEAL_DUAL_ATTN");
    if (dual && !std::strcmp(dual, "1") && slots == 2 && pair_gather_ &&
        groups_ == kTp2QsaWinners && tile_append_ >= 2 && gather_rows >= 2) {
      // Use gather rows 0/1 of BOTH K and V. Beyond those rows, K provides
      // slot 0 scratch and V provides slot 1 scratch. Each lane reuses its own
      // QSA area for partials only after selection on that lane has finished.
      // Preserve the entire original CUB budget even on the long selector.
      const std::size_t offset = std::size_t{2} * stride_ * kHeadDim * sizeof(__half);
      const auto needed = offset + std::max(select_bytes_, attention_workspace(1, stride_) * sizeof(float));
      const auto pos_pitch = (stride_ + 63) / 64 * 64;
      dual_attention_ = gathered_k_.Shape().Product() * sizeof(__half) >= needed &&
                        gathered_v_.Shape().Product() * sizeof(__half) >= needed &&
                        positions_.Shape().Product() >= pos_pitch + stride_ &&
                        !(reinterpret_cast<std::uintptr_t>(ptr<uint8_t>(gathered_k_) + offset) & 255u) &&
                        !(reinterpret_cast<std::uintptr_t>(ptr<uint8_t>(gathered_v_) + offset) & 255u);
    }
    const auto is51=[](const char* name,const char* v) {
      const char* x=std::getenv(name);return x && !std::strcmp(x,v);
    };
    if (is51("MLC_QSA_DECODE48","3") && is51("MLC_QSA_DECODE_LONG","1") &&
        is51("MV_BOOST_ATTN","1") && is51("MLC_VOLTA_SCAN_V2","2") &&
        is51("MLC_VOLTA_GATHER_SCAN","1") && is51("MLC_VOLTA_SCAN_FAST","1")) {
      const char* s=std::getenv("MLC_SEAL_PAIR51");
      if(s && *s>='1' && *s<='4' && !s[1])pair51_=*s-'0';
    }
    indexed54_ = slots == 8 && is51("MLC_SEAL_INDEXED54", "1");
    if (indexed54_) {
      TVM_FFI_ICHECK(pair51_ == 3 && !dual_attention_ && !deep_ && pair_gather_ &&
                     mapped_layers_ == 1 && !bounded_ && context_ == 131200);
    }
    slots_.resize(slots);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("mlc.Qwen4LongCache", LongCacheObj, Object);

  // ForwardBatch is not a paired append, even on an eight-slot cache that
  // also supports lp54's indexed pair control. No padding or partial batches.
  int ActiveWidth() const { return batch56_width_ ? batch56_width_ : (paired_ ? 2 : 1); }
  int64_t Batch56Runs() const { return batch56_runs_; }

  void BeginBatch(DLDevice worker, int batch,
                  const tvm::ffi::Shape& logical) {
    TVM_FFI_ICHECK(worker.device_type == device_.device_type && worker.device_id == device_.device_id);
    TVM_FFI_ICHECK(batch >= 3 && batch <= kMaxBatch56 &&
                   batch <= static_cast<int>(slots_.size()) && logical.size() == batch);
    TVM_FFI_ICHECK(active_slot_ == -1 && !paired_ && !batch56_width_ && !ticket_.epoch &&
                   !provisional_ && !waiting_accept_ && reset_mask_.none());
    TVM_FFI_ICHECK(tile_append_ >= batch + 1 && !mirror_ && tp2_qsa_rank_ < 0);
    std::bitset<kMaxBatch56> seen;
    for (int row = 0; row < batch; ++row) {
      const int64_t logical64 = logical[row];
      TVM_FFI_ICHECK(logical64 >= 0 && logical64 < static_cast<int64_t>(slots_.size()));
      const int id = static_cast<int>(logical64);
      TVM_FFI_ICHECK(!seen.test(id));
      seen.set(id);
      const Slot& slot = slots_[id];
      TVM_FFI_ICHECK(!slot.image_aborted && slot.length > 0 && slot.length < context_ &&
                     static_cast<int>(slot.layers.size()) == layers_);
      active_slots58_[row] = id;
    }
    DeviceAPI::Get(device_)->SetDevice(device_);
    active_slot_ = active_slots58_[0];
    n_rows_ = 1;
    layer_cursor_ = 0;
    batch56_width_ = batch;
  }

  void EndBatch(const ObjectRef& rnn) {
    TVM_FFI_ICHECK(batch56_width_ >= 3 && batch56_width_ <= static_cast<int>(slots_.size()) &&
                   active_slot_ == active_slots58_[0] && n_rows_ == 1 && !paired_ && layer_cursor_ == layers_);
    static const auto end = tvm::ffi::Function::GetGlobalRequired("vm.builtin.kv_state_end_forward");
    end(rnn);
    // No throwing operations from the first KV commit through publication.
    for (int row = 0; row < batch56_width_; ++row)
      Advance(slots_[active_slots58_[row]], 1);
    ClearActive();
    ++batch56_runs_;
  }

  // Only the combined worker entry may open a paired append. Logical slot
  // order is also the row order passed to RNN BeginForward, not a physical
  // RNN storage index. Check BOTH capacities before touching either slot.
  void BeginPair(DLDevice worker, int first) {
    TVM_FFI_ICHECK(worker.device_type == device_.device_type && worker.device_id == device_.device_id);
    TVM_FFI_ICHECK(!ticket_.epoch);
    TVM_FFI_ICHECK(reset_mask_.none() && active_slot_ == -1 && !waiting_accept_);
    TVM_FFI_ICHECK(first >= 0 && !(first & 1) && first < static_cast<int>(slots_.size()) - 1);
    for (int b = 0; b < 2; ++b) {
      const Slot& slot = slots_[first + b];
      TVM_FFI_ICHECK(!slot.image_aborted && slot.length < context_);
    }
    DeviceAPI::Get(device_)->SetDevice(device_);
    for (int b = 0; b < 2; ++b) {
      Slot& slot = slots_[first + b];
      if (slot.layers.empty()) Allocate(slot);
    }
    active_slot_ = first;
    n_rows_ = 1;
    layer_cursor_ = 0;
    provisional_ = false;
    paired_ = true;
  }

  void EndPair(const ObjectRef& rnn) {
    TVM_FFI_ICHECK(paired_ && layer_cursor_ == layers_);
    static const auto end = tvm::ffi::Function::GetGlobalRequired("vm.builtin.kv_state_end_forward");
    end(rnn);
    // After EndForward these two length/floor updates cannot throw.
    for (int b = 0; b < 2; ++b) Advance(slots_[active_slot_ + b], 1);
    ClearActive();
  }

  void Begin(int slot, int rows, bool provisional, bool with_embedding = false) {
    TVM_FFI_ICHECK(!ticket_.epoch);
    TVM_FFI_ICHECK(reset_mask_.none());
    CheckSlot(slot);
    TVM_FFI_ICHECK(active_slot_ == -1 && !waiting_accept_)
        << "finish or explicitly resolve the previous append before starting another";
    Slot& st = slots_[slot];
    TVM_FFI_ICHECK(!st.image_aborted && rows > 0 && rows <= max_append_ && st.length + rows <= context_);
    // The raw begin/VM path receives embeddings outside this cache. It must
    // never commit placeholder embeddings in place of the projected image.
    TVM_FFI_ICHECK(with_embedding || !st.OverlapsImage(rows))
        << "use forward_greedy for an append containing image rows";
    TVM_FFI_ICHECK(!provisional || rows <= 8) << "speculative append exceeds verify width";
    DeviceAPI::Get(device_)->SetDevice(device_);
    if (st.layers.empty()) Allocate(st);
    active_slot_ = slot;
    n_rows_ = rows;
    provisional_ = provisional;
    layer_cursor_ = 0;
  }

  void End() {
    TVM_FFI_ICHECK(!paired_ && !batch56_width_);
    TVM_FFI_ICHECK(active_slot_ >= 0 && layer_cursor_ == layers_ && !waiting_accept_)
        << "all attention layers must finish before ending a block";
    if (provisional_) {
      waiting_accept_ = true;
    } else {
      Advance(n_rows_);
      ClearActive();
    }
  }

  void Accept(int keep) {
    TVM_FFI_ICHECK(waiting_accept_ && active_slot_ >= 0 && keep >= 0 && keep <= n_rows_);
    Advance(keep);
    ClearActive();
  }

  // Validation failure before End must not make any tentative data visible.
  void Abort() {
    TVM_FFI_ICHECK(active_slot_ >= 0);
    // A failed decoder can have written RNN/PLE state in place (history=1).
    // Quarantine every affected multi-row slot. Reset must also
    // remove and re-add the corresponding RNN sequence on the controller.
    const int width = ActiveWidth();
    for (int b = 0; b < width; ++b) {
      if (width > 1) reset_mask_.set(ActiveLogicalSlot58(b));
      Slot& s = slots_[ActiveLogicalSlot58(b)];
      if (s.first_patch >= 0) {
        s.image = Tensor();
        s.first_patch = -1;
        s.written = 0;
        s.image_aborted = true;  // Do not resume or export partially mutated image state.
      }
    }
    ClearActive();
  }

  void Reset(int slot) {
    CheckSlot(slot);
    TVM_FFI_ICHECK(active_slot_ == -1);
    Slot& s = slots_[slot];
    s.length = 0;
    s.rewind_floor = 0;
    s.image = Tensor();
    s.first_patch = -1;
    s.written = 0;
    s.image_aborted = false;
    reset_mask_.reset(slot);
    for (Layer& layer : s.layers) layer.sealed_until = kSink;
  }

  void Image(int slot, int first_patch, const Tensor& image) {
    CheckSlot(slot);
    Slot& s = slots_[slot];
    TVM_FFI_ICHECK(reset_mask_.none() && active_slot_ == -1 && !waiting_accept_ && !s.image_aborted &&
                   s.length == 0 && s.first_patch == -1 && !s.image.defined());
    TVM_FFI_ICHECK(rotary_dim_ == 64 && first_patch >= 0 && first_patch <= context_ - kImagePatches);
    CheckTensor(image);
    TVM_FFI_ICHECK(image->ndim == 2 && image->shape[0] == kImagePatches &&
                   image->shape[1] == kImageHidden);
    auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
    TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1);
    DeviceAPI::Get(device_)->SetDevice(device_);
    // The controller may reuse its input buffer immediately for the other
    // slot. Keep a private copy on BOTH ranks, including the sender.
    Tensor owned = Tensor::Empty({kImagePatches, kImageHidden}, kFloat16, device_);
    tvm::runtime::BroadcastFromWorker0(image, /*in_group=*/true, owned);
    s.image = std::move(owned);
    s.first_patch = first_patch;
  }

  int Written(int slot) const {
    CheckSlot(slot);
    return slots_[slot].written;
  }

  // Replace only embedding rows. Raw IDs still feed PLE and the model graph.
  void OverlayImage(const Tensor& embedding) {
    const int batch = ActiveWidth();
    for (int b = 0; b < batch; ++b) {
      Slot& s = slots_[ActiveLogicalSlot58(b)];
      if (!s.OverlapsImage(n_rows_)) continue;
      CheckTensor(embedding);
      TVM_FFI_ICHECK(embedding->ndim == 2 && embedding->shape[0] == batch * n_rows_ &&
                     embedding->shape[1] == kImageHidden);
      const int lo = std::max(s.length, s.first_patch);
      const int hi = std::min(s.length + n_rows_, s.first_patch + kImagePatches);
      TVM_FFI_ICHECK(lo == s.first_patch + s.written);
      const int dst = b * n_rows_ + lo - s.length;
      CheckCUDA(cudaMemcpyAsync(ptr<__half>(embedding) + dst * kImageHidden,
                                ptr<__half>(s.image) + (lo - s.first_patch) * kImageHidden,
                                (hi - lo) * kImageHidden * sizeof(__half),
                                cudaMemcpyDeviceToDevice, Stream()));
      s.written += hi - lo;  // Worker-serial; Abort invalidates the entire image on failure.
    }
  }

  void Release() {
    TVM_FFI_ICHECK(active_slot_ == -1) << "cannot release a cache with a pending append";
    auto* api = DeviceAPI::Get(device_);
    api->SetDevice(device_);
    api->StreamSync(device_, Stream());
    // Clear storage explicitly. Disco references to this object can outlive
    // the local Python binding to it, e.g. while a VM still holds arguments.
    dual_streams_.Reset();
    slots_.clear();
    prefixes_.clear();
    q_rot_ = q_index_rot_ = positions_ = gathered_k_ = gathered_v_ = work_ = select_work_ = Tensor();
    deep_scratch_ = Tensor();
    deep_bytes_ = 0;
    packed_positions_ = dense_positions_ = Tensor();
    tile_rank_ = tile_list_ = Tensor();
    seal_table_ = seal_signs_ = rope_table_ = rope_slice_ = Tensor();
    tp2_qsa_send_ = tp2_qsa_recv_ = tp2_qsa_reference_ = Tensor();
    tp2_qsa_local_mismatch_ = tp2_qsa_global_mismatch_ = Tensor();
    tp2_qsa_stream_.Reset();
  }

  int Length(int slot) const {
    CheckSlot(slot);
    return slots_[slot].length;
  }

  int Available(int slot) const { return Length(slot) - slots_[slot].rewind_floor; }

  int64_t Indexed54Hits(int first) const {
    TVM_FFI_ICHECK(slots_.size()==8 && first>=0 && first<8 && !(first&1));
    return pair54_hits_[first/2];
  }
  int64_t Pair51Runs() const {return joined51_;}
  int64_t SlotCount() const {return static_cast<int64_t>(slots_.size());}
  int64_t Decode8Count(bool seals) const { return seals ? batch8_seals_ : batch8_layers_; }
  int64_t Prep49Runs() const { return prep49_runs_; }
  int64_t DualRuns() const { return dual_runs_; }
  int64_t Tp2QsaCalls(bool witnessed) const {
    return witnessed ? tp2_qsa_witness_calls_ : tp2_qsa_calls_;
  }

  // size: handle=0; save: positive fresh handle; load: existing handle.
  // This ABI is only used by the committed Qwen4-35B TP2 service (history=1).
  int64_t Prefix(const ObjectRef& rnn, int slot, int length, int64_t handle, bool load) {
    using tvm::ffi::Function;
    using tvm::ffi::Shape;
    CheckSlot(slot);
    Slot& s = slots_[slot];
    // Prefix keys contain text IDs, not the projected image or M-RoPE origin.
    if (s.first_patch >= 0 || s.image_aborted) return -1;
    TVM_FFI_ICHECK(reset_mask_.none() && active_slot_ == -1 && !waiting_accept_ && !s.layers.empty());
    TVM_FFI_ICHECK(length > 0 && length <= context_ && handle >= 0 && layers_ == 10 &&
                   bits_k_ == 4 && bits_v_ == 4 && !mirror_ && slots_.size() >= 2);
    if (slots_.size() > 2) TVM_FFI_ICHECK(handle == slot + 1);
    const int sealed = std::max(kSink, (length - 1 - kSealCold) / kBlock * kBlock);
    const auto found = prefixes_.find(handle);
    if (load) {
      if (s.length || found == prefixes_.end() || found->second.length != length) return -1;
    } else {
      if (s.length != length || found != prefixes_.end()) return -1;
      for (const auto& l : s.layers) if (l.sealed_until != sealed) return -1;
    }

    DeviceAPI::Get(device_)->SetDevice(device_);
    const auto stream = Stream();
    static const auto storage = Function::GetGlobalRequired("vm.builtin.rnn_state_storage");
    static const auto begin = Function::GetGlobalRequired("vm.builtin.kv_state_begin_forward");
    static const auto end = Function::GetGlobalRequired("vm.builtin.kv_state_end_forward");
    static const auto seq_ids = Function::GetGlobalRequired("vm.builtin.rnn_state_seq_slot_ids");
    static const auto history = Function::GetGlobalRequired("vm.builtin.rnn_state_set_use_history_mode");

    // The TVM sequence ID need not equal its physical row. The pinned RNN
    // implementation supports a zero-length Begin/End for reading the mapping;
    // max_history=1 makes the history index invariant. On a load we also restore
    // the sequence length via EndForward without running a model kernel.
    int32_t physical = 0;
    if (handle) {
      history(rnn, false);
      begin(rnn, Shape{slot}, Shape{load ? length : 0});
      Tensor indices = seq_ids(rnn).cast<Tensor>();
      TVM_FFI_ICHECK(SameType(indices->dtype, kInt32) && indices.Shape().Product() == 1);
      CheckCUDA(cudaMemcpyAsync(&physical, ptr<int32_t>(indices), sizeof(physical),
                                cudaMemcpyDeviceToHost, stream));
      CheckCUDA(cudaStreamSynchronize(stream));
      TVM_FFI_ICHECK(physical >= 0 && physical < static_cast<int>(slots_.size()));
      end(rnn);
    }

    struct Range { uint8_t* device; size_t bytes; bool mapped = false; };
    std::vector<Range> spans;
    spans.reserve(300);
    size_t bytes = 0;
    auto rows = [&](const Tensor& t, int first, int count) {
      if (!count) return;
      TVM_FFI_ICHECK(t.defined() && t.IsContiguous() && t->ndim >= 1 &&
                     t->device.device_type == kDLCUDA && t->device.device_id == device_.device_id &&
                     first >= 0 && count > 0 && first + count <= t->shape[0]);
      size_t stride = t->dtype.bits / 8 * t->dtype.lanes;
      for (int i = 1; i < t->ndim; ++i) stride *= t->shape[i];
      spans.push_back({ptr<uint8_t>(t) + stride * first, stride * count});
      bytes += stride * count;
    };
    auto ring = [&](const Tensor& t, int first) {
      if (first >= length) return;
      const int capacity = t->shape[0];
      const int offset = first % capacity;
      const int run = std::min(length - first, capacity - offset);
      TVM_FFI_ICHECK_LE(length - first, capacity);
      rows(t, offset, run);
      rows(t, 0, length - first - run);
    };
    for (const Layer& l : s.layers) {
      // Never copy unused capacity or stale bytes left by a different request.
      for (const Tensor* t : {&l.ksink, &l.vsink}) rows(*t, 0, std::min(length, kSink));
      for (const Tensor* t : {&l.ktail, &l.vtail}) ring(*t, sealed);
      if (l.mapped) {
        const size_t half = l.mapped->bytes/2;
        const size_t size = size_t(sealed-kSink)*128;
        TVM_FFI_ICHECK(size_t(sealed)*128 <= half && l.mapped->host);
        auto* first = static_cast<uint8_t*>(l.mapped->host) + kSink*128;
        if (size) {
          spans.push_back({first, size, true});
          spans.push_back({first+half, size, true});
          bytes += 2*size;
        }
      } else {
        for (const Tensor* t : {&l.packed_k, &l.packed_v})
          rows(*t, kSink / kBlock, (sealed - kSink) / kBlock);
      }
      for (const Tensor* t : {&l.scale_k, &l.scale_v, &l.mean_k, &l.mean_v}) {
        rows(*t, kSink / kBlock, (sealed - kSink) / kBlock);
      }
      rows(l.pool, 0, length / kIndexGroup);
      ring(l.index_raw, length - length % kIndexGroup);
    }
    // All sequence state, not just attention: FP32 recurrent matrices, local
    // convolution, PLE n-gram context and PLE convolution. Shapes are checked
    // before enqueueing copies; get the layout from this worker, not the caller.
    for (int layer = 0; layer < 30; ++layer) {
      for (int kind = 0; kind < 4; ++kind) {
        Tensor t = storage(rnn, layer, kind).cast<Tensor>();
        TVM_FFI_ICHECK(t->ndim >= 3 && t->shape[0] == static_cast<int64_t>(slots_.size()) && t->shape[1] == 1);
        rows(t, physical, 1);
      }
    }
    if (!handle) return static_cast<int64_t>(bytes);
    HostPrefix fresh{length, bytes, nullptr};
    if (!load) {
      fresh.data.reset(new (std::nothrow) uint8_t[bytes]);
      if (!fresh.data) return -1;
    } else if (found->second.bytes != bytes) {
      return -1;
    }
    auto* host = load ? found->second.data.get() : fresh.data.get();
    CheckCUDA(cudaStreamSynchronize(stream));
    for (const auto& span : spans) {
      if (span.mapped) {
        if (load) std::memcpy(span.device, host, span.bytes);
        else std::memcpy(host, span.device, span.bytes);
      } else if (load) {
        CheckCUDA(cudaMemcpyAsync(span.device, host, span.bytes, cudaMemcpyHostToDevice, stream));
      } else {
        CheckCUDA(cudaMemcpyAsync(host, span.device, span.bytes, cudaMemcpyDeviceToHost, stream));
      }
      host += span.bytes;
    }
    // The scheduler can evict the entry immediately after the next rank check.
    CheckCUDA(cudaStreamSynchronize(stream));
    if (load) {
      for (auto& l : s.layers) l.sealed_until = sealed;
      s.length = length;
      s.rewind_floor = length;
      return length;
    }
    try {
      prefixes_.emplace(handle, std::move(fresh));
    } catch (const std::bad_alloc&) {
      return -1;
    }
    return static_cast<int64_t>(bytes);
  }

  int64_t DropPrefix(int64_t handle) {
    TVM_FFI_ICHECK(active_slot_ == -1 && handle > 0);
    return prefixes_.erase(handle);
  }

  int64_t MappedBytes(int slot) const {
    CheckSlot(slot);
    int64_t bytes = 0;
    for (const auto& l : slots_[slot].layers) if (l.mapped) bytes += l.mapped->bytes;
    return bytes;
  }

  int64_t RecurrentBytes(const ObjectRef& rnn) const {
    static const auto storage = tvm::ffi::Function::GetGlobalRequired("vm.builtin.rnn_state_storage");
    int64_t bytes = 0;
    for (int layer = 0; layer < 30; ++layer) {
      for (int kind = 0; kind < 4; ++kind) {
        Tensor t = storage(rnn, layer, kind).cast<Tensor>();
        TVM_FFI_ICHECK(t->ndim >= 3 && t->shape[0] == static_cast<int64_t>(slots_.size()) &&
                       t->shape[1] == 1 && t.IsContiguous() && t->device.device_type == kDLCUDA &&
                       t->device.device_id == device_.device_id);
        bytes += t.Shape().Product() * (t->dtype.bits / 8) * t->dtype.lanes;
      }
    }
    return bytes;
  }

  // Count only backing tensors of this slot, excluding shared compute scratch.
  // A configured but unallocated slot reports zero.
  int64_t ResidentBytes(int slot) const {
    CheckSlot(slot);
    int64_t bytes = slots_[slot].image.defined() ? kImageBytes : 0;
    for (const auto& l : slots_[slot].layers) {
      for (const auto* t : {&l.ksink, &l.vsink, &l.ktail, &l.vtail, &l.index_raw, &l.pool,
                            &l.packed_k, &l.packed_v, &l.scale_k, &l.scale_v, &l.mean_k,
                            &l.mean_v, &l.mirror_k, &l.mirror_v}) {
        if (!t->defined()) continue;
        const auto* arr = t->operator->();
        TVM_FFI_ICHECK(arr->device.device_type == kDLCUDA && arr->device.device_id == device_.device_id);
        int64_t size = arr->dtype.bits / 8 * arr->dtype.lanes;
        for (int d = 0; d < arr->ndim; ++d) size *= arr->shape[d];
        bytes += size;
      }
    }
    return bytes;
  }

  void Rollback(int slot, int count) {
    CheckSlot(slot);
    TVM_FFI_ICHECK(reset_mask_.none() && !slots_[slot].image_aborted && active_slot_ == -1 &&
                   count >= 0 && count <= Available(slot));
    Slot& s = slots_[slot];
    s.length -= count;
    if (s.first_patch >= 0) s.written = std::min(s.written, std::max(0, s.length - s.first_patch));
  }

  void Run(int layer, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& index_q,
           const Tensor& index_k, const Tensor& index_weight, const Tensor& out) {
    TVM_FFI_ICHECK(active_slot_ >= 0 && !waiting_accept_ && layer == layer_cursor_ && layer < layers_);
    const int rows = n_rows_;
    for (const Tensor* t : {&q, &k, &v, &index_q, &index_k, &index_weight, &out}) CheckTensor(*t);
    CheckShape(q, rows, kQueryHeads, kHeadDim);
    CheckShape(k, rows, 1, kHeadDim);
    CheckShape(v, rows, 1, kHeadDim);
    CheckShape(index_q, rows, kIndexHeads, kIndexDim);
    CheckShape(index_k, rows, 1, kIndexDim);
    CheckShape(out, rows, kQueryHeads, kHeadDim);
    TVM_FFI_ICHECK(index_weight->ndim == 1 && index_weight->shape[0] == kIndexDim);
    DeviceAPI::Get(device_)->SetDevice(device_);
    const auto stream = Stream();
    if (batch56_width_) {
      // A row may overwrite its own Q after it has been rotated. Never let
      // one row's result clobber another row's input or the shared weight.
      TVM_FFI_ICHECK(ptr<void>(out) == ptr<void>(q) || Separate56(out, q));
      for (const Tensor* in : {&k, &v, &index_q, &index_k, &index_weight})
        TVM_FFI_ICHECK(Separate56(out, *in));
      // Positions, seal boundaries and current slot lengths are host state.
      // Other VM regions can be captured; this call must run on each step.
      cudaStreamCaptureStatus status;
      CheckCUDA(cudaStreamIsCapturing(stream, &status));
      TVM_FFI_ICHECK(status == cudaStreamCaptureStatusNone);
    }
    // Reject a stream change before enqueueing any work into shared scratch.
    if (deep_ && !paired_ && !provisional_ && rows >= 64 && slots_[active_slot_].first_patch < 0) {
      for (int i = 0; i < rows; i += tile_append_) {
        const int count = std::min(rows - i, tile_append_);
        if (slots_[active_slot_].length + i >= deep_start_ && count >= 64 && !(count & 7)) {
          gguf_native::CheckDeepOwner(device_.device_id, tp2_qsa_rank_, stream);
          break;
        }
      }
    }
    if (!(batch56_width_==8 && RunEight(layer,q,k,v,index_q,index_k,index_weight,out,stream)) &&
        !(paired_ && pair51_ && RunPair51(layer,q,k,v,index_q,index_k,index_weight,out,stream)) &&
        !(paired_ && dual_attention_ &&
          RunDualAttention(layer, q, k, v, index_q, index_k, index_weight, out, stream))) {
      // Reuse attention scratch on this stream. A batch row changes the slot
      // and tensor offset, never the causal position within another sequence.
      for (int b = 0; b < ActiveWidth(); ++b) {
        Slot& slot = slots_[ActiveLogicalSlot58(b)];
        // The append can complete a QSA group already started before it.
        // Cache from that group's first row, and reuse on this stream across layers.
        // A one-row call only writes row zero of q_index_rot_. Rows 1 through B
        // hold independent 4-position phase tables until the next append. Slots
        // may differ in length. Never share temporary tables across appends.
        static_assert(kIndexHeads*kIndexDim*sizeof(__half)==4*64*sizeof(float));
        const bool text_step = text49_ && rows==1 && tile_append_>ActiveWidth() && !provisional_ &&
                               rotary_dim_==64 && slot.first_patch<0 && slot.length>=kSink;
        const bool need_phase = !rope_table_.defined() || slot.length + rows > rope_table_->shape[0];
        const bool use_slice = need_phase && (text_step ||
            (rope_slice_.defined() && !paired_ && rows>=16 && slot.first_patch<0));
        const int rope_origin = use_slice ? slot.length/kIndexGroup*kIndexGroup : 0;
        float* rope = nullptr;
        if (use_slice) {
          rope = text_step ? reinterpret_cast<float*>(ptr<__half>(q_index_rot_) +
                    (1+b)*kIndexHeads*kIndexDim) : ptr<float>(rope_slice_);
          if (!layer) CheckCUDA(make_rope_slice(rope,rope_origin,
                                slot.length+rows-rope_origin,rotary_dim_,theta_,stream));
        }
        if (text_step) ++prep49_runs_;
        int unpacked = kSink;
        // Mode 2 A/Bs ranked gather before the original full-prefix expansion
        // limit; leave the early dense region on its existing fast path.
        const bool ranked = slot.length >= tile_gather_start_;
        const bool reuse = !ranked && reuse_rows_ > 0 && rows >= 64 &&
                           slot.length + rows <= kSink + reuse_positions_;
        for (int i = 0; i < rows; i += tile_append_) {
          // Only a bulk append can seal rows written by an earlier tile.
          const int offset = b * rows + i;
          RunTile(slot.layers[layer], slot.first_patch, slot.length + i, std::min(rows - i, tile_append_),
                  ptr<__half>(q) + offset * kQueryHeads * kHeadDim, ptr<__half>(k) + offset * kHeadDim,
                  ptr<__half>(v) + offset * kHeadDim, ptr<__half>(index_q) + offset * kIndexHeads * kIndexDim,
                  ptr<__half>(index_k) + offset * kIndexDim, ptr<__half>(index_weight),
                  ptr<__half>(out) + offset * kQueryHeads * kHeadDim, stream, reuse ? &unpacked : nullptr,
                  rope, rope_origin);
        }
      }
    }
    CheckCUDA(cudaGetLastError());
    // Timed path: one bilateral checked barrier per participating outer append,
    // on the same stream and before End() can commit any new cache positions.
    if (ticket_.epoch && layer_cursor_ + 1 == layers_) {
      TVM_FFI_ICHECK(!tp2_qsa_witness_ && stream == deep_stream_);
      auto* result = ptr<int32_t>(tp2_qsa_global_mismatch_);
      CheckCUDA(deep_tp::Agree(ticket_, nullptr, result, stream));
      int32_t status = 0;
      CheckCUDA(cudaMemcpyAsync(&status, result, sizeof(status), cudaMemcpyDeviceToHost, stream));
      CheckCUDA(cudaStreamSynchronize(stream));
      TVM_FFI_ICHECK_EQ(status, 0) << "mapped QSA transport failure, epoch=" << -status;
      ticket_ = {};
    }
    ++layer_cursor_;
  }

 private:
// SPDX-License-Identifier: Apache-2.0
  // Use the existing prefill workspace for eight independent decode rows.
  // All eligibility checks precede the first write. A failed launch must abort
  // the batch, never fall through to a second append for the same requests.
  bool RunEight(int layer, const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& iq,
                const Tensor& ik, const Tensor& weight, const Tensor& out, cudaStream_t stream) {
    if (!layer) batch8_layout_ = false;
    else if (!batch8_layout_) return false;
    if (batch56_width_ != 8 || n_rows_ != 1 || provisional_ || !pair_gather_ ||
        stride_ != 2051 || rotary_dim_ != 64 || text49_ != 2 || tile_append_ < 16 ||
        !rope_table_.defined() || select_work_.Shape().Product() < attention_workspace(8, stride_) ||
        gathered_k_.Shape().Product() < 8 * stride_ * kHeadDim ||
        gathered_v_.Shape().Product() < 8 * stride_ * kHeadDim) return false;
    static const bool enabled = [] {
      const auto on = [](const char* name, const char* expected) {
        const auto* s = std::getenv(name);
        return s && !std::strcmp(s, expected);
      };
      return !on("MLC_DECODE8_ATTN","0") && on("MLC_SEAL_SPLIT_ENCODE","1") &&
             on("MLC_SEAL_SPLIT_FAST","1") && on("MLC_VOLTA_SCAN_V2","2") &&
             on("MLC_VOLTA_GATHER_SCAN","1") && on("MLC_VOLTA_SCAN_FAST","1");
    }();
    if (!enabled) return false;
    Batch8 batch{};
    int stride = 0;
    auto* qr=ptr<__half>(q_rot_);
    auto* ir=ptr<__half>(q_index_rot_);
    auto* keys=ptr<__half>(gathered_k_);
    auto* vals=ptr<__half>(gathered_v_);
    auto* pos=ptr<int32_t>(positions_);
    bool sealing=false;
    for (int i=0;i<8;++i) {
      auto& s=slots_[ActiveLogicalSlot58(i)];
      if (s.length<kSink || s.first_patch>=0) return false;
      stride=std::max(stride,std::min(s.length+1,stride_));
      auto& l=s.layers[layer];
      const int boundary=std::max(kSink, (s.length-kSealCold)/kBlock*kBlock);
      if (!layer) {
        for (const auto& stage:s.layers) {
          if (stage.sealed_until!=boundary && (stage.sealed_until+kBlock!=boundary ||
              stage.sealed_until%tail_capacity_+kBlock>tail_capacity_)) return false;
        }
      }
      const int seal=l.sealed_until<boundary ? l.sealed_until : -1;
      sealing|=seal>=0;
      const bool cached=s.length<rope_table_->shape[0];
      const auto* phase=cached ? ptr<float>(rope_table_) :
          reinterpret_cast<float*>(ir+(8+i)*kIndexHeads*kIndexDim);
      batch.row[i]={SealPool(l),ptr<__half>(l.ksink),ptr<__half>(l.vsink),
                    ptr<__half>(l.ktail),ptr<__half>(l.vtail),ptr<__half>(l.index_raw),
                    ptr<__half>(l.pool),phase,s.length,cached ? 0 : (s.length&~3),boundary,seal};
    }
    batch8_layout_=true;
    if (sealing) {
      CheckCUDA(seal8(batch,tail_capacity_,stream));
      for (int i=0;i<8;++i)
        slots_[ActiveLogicalSlot58(i)].layers[layer].sealed_until=batch.row[i].boundary;
    }
    if (!layer) for (int i=0;i<8;++i) {
      auto& r=batch.row[i];
      if (r.origin) CheckCUDA(make_rope_slice(reinterpret_cast<float*>(ir+(8+i)*kIndexHeads*kIndexDim),
                            r.origin,r.length-r.origin+1,64,theta_,stream));
    }
    CheckCUDA(prepare8(batch,ptr<__half>(q),ptr<__half>(k),ptr<__half>(v),ptr<__half>(iq),
          ptr<__half>(ik),ptr<__half>(weight),qr,ir,pos,stride,tail_capacity_,tile_append_+16,eps_,stream));
    prep49_runs_+=8;
    CheckCUDA(select8(batch,ir,pos,stride,ptr<void>(select_work_),select_bytes_,stream));
    CheckCUDA(gather8(batch,pos,stride,tail_capacity_,keys,vals,stream));
    CheckCUDA(scan8(qr,pos,keys,vals,stride,ptr<float>(select_work_),ptr<__half>(out),stream));
    ++batch8_layers_;
    if (sealing) ++batch8_seals_;
    return true;
  }

  bool RunPair51(int layer,const Tensor& q,const Tensor& k,const Tensor& v,
                 const Tensor& iq,const Tensor& ik,const Tensor& weight,const Tensor& out,
                 cudaStream_t stream) {
    const int first = active_slot_;
    const bool rr8 = slots_.size() == 8 && indexed54_ && pair51_ == 3;
    if (!pair51_ || !paired_ || n_rows_!=1 || first<0 || (first&1) || provisional_ ||
        first+1>=static_cast<int>(slots_.size()) || (slots_.size()!=2 && !rr8) ||
        ticket_.epoch || !pair_gather_ || stride_!=2051 ||
        rotary_dim_!=64 || text49_!=2 || tile_append_<4 || gqa_tile_<2 ||
        select_bytes_<512*1024 || dual_attention_) return false;
    for (int b=0;b<2;++b) {
      const auto& s=slots_[first+b];
      if (s.length<65535 || s.length>=163843 || s.first_patch>=0 ||
          (uintptr_t(ptr<__half>(s.layers[layer].pool))&31))return false;
    }
    if ((uintptr_t(ptr<__half>(q_index_rot_))|uintptr_t(ptr<void>(select_work_)))&31)return false;
    TVM_FFI_ICHECK(gathered_k_.Shape().Product()>=2*stride_*kHeadDim &&
                   gathered_v_.Shape().Product()>=2*stride_*kHeadDim &&
                   positions_.Shape().Product()>=2*stride_ &&
                   select_work_.Shape().Product()*4>=select_bytes_);
    // Both rows are prepared before the first output write. Phase tables
    // belong to the same step; rows 0 and 1 hold the two index queries.
    __half* ix=ptr<__half>(q_index_rot_);
    __half* qr=ptr<__half>(q_rot_);
    for (int b=0;b<2;++b) {
      auto& s=slots_[first+b];auto& l=s.layers[layer];const int pos=s.length,origin=pos&~3;
      auto* rope=reinterpret_cast<float*>(ix+(2+b)*kIndexHeads*kIndexDim);
      if(!layer) CheckCUDA(make_rope_slice(rope,origin,pos-origin+1,64,theta_,stream));
      SealOld(l,pos,1,stream);
      CheckCUDA(prepare_text49(ptr<__half>(q)+b*2048,ptr<__half>(k)+b*256,ptr<__half>(v)+b*256,
              ptr<__half>(iq)+b*512,ptr<__half>(ik)+b*128,ptr<__half>(weight),qr+b*2048,ix+b*512,
              ptr<__half>(l.ktail),ptr<__half>(l.vtail),ptr<__half>(l.index_raw),ptr<__half>(l.pool),
              pos,tail_capacity_,tile_append_+16,rope,origin,eps_,stream));
      ++prep49_runs_;
    }
    auto* pos=ptr<int32_t>(positions_);
    CheckCUDA(pair51_select(ix,ptr<__half>(slots_[first+0].layers[layer].pool),ptr<__half>(slots_[first+1].layers[layer].pool),
          slots_[first+0].length,slots_[first+1].length,ptr<void>(select_work_),select_bytes_,pos,pair51_,stream));
    __half *keys=ptr<__half>(gathered_k_),*vals=ptr<__half>(gathered_v_);
    float* ws=ptr<float>(select_work_);
    for (int b=0;b<2;++b) {
      auto& s=slots_[first+b];auto& l=s.layers[layer];auto pool=SealPool(l);
      const int boundary=(s.length-kSealCold)/kBlock*kBlock,off=b*stride_*kHeadDim;
      TVM_FFI_ICHECK(boundary<=l.sealed_until);
      CheckCUDA(vsc_gather_pair4(&pool,stream,pos+b*stride_,stride_,kSink,boundary,
                ptr<__half>(l.ksink),ptr<__half>(l.vsink),ptr<__half>(l.ktail),ptr<__half>(l.vtail),
                tail_capacity_,keys+off,vals+off));
      if(pair51_<=2)attention(qr+b*2048,pos+b*stride_,keys+off,vals+off,1,stride_,ws,
                              ptr<__half>(out)+b*2048,stream);
    }
    if(pair51_>=3)CheckCUDA(pair51_scan(qr,pos,keys,vals,ws,ptr<__half>(out),stream));
    if (rr8) ++pair54_hits_[first/2];
    ++joined51_;
    return true;
  }

  bool RunDualAttention(int layer, const Tensor& q, const Tensor& k, const Tensor& v,
                        const Tensor& index_q, const Tensor& index_k, const Tensor& index_weight,
                        const Tensor& out, cudaStream_t compute) {
    // Keep short/short pairs on the original path. Each slot below may be
    // dense or sparse, at a different seal boundary, or using a different RoPE.
    if (std::max(slots_[0].length, slots_[1].length) + 1 < 32768) return false;
    TVM_FFI_ICHECK(n_rows_ == 1 && active_slot_ == 0 && !provisional_ && !ticket_.epoch);
    cudaStreamCaptureStatus capture;
    CheckCUDA(cudaStreamIsCapturing(compute, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    // Allow same-row in-place output (e.g. reusing q), since its input is
    // consumed on the same lane. Fall back for cross-row or shared aliases.
    constexpr std::size_t out_bytes = kQueryHeads * kHeadDim * sizeof(__half);
    const auto dst = reinterpret_cast<std::uintptr_t>(ptr<__half>(out));
    auto crosses = [&](const Tensor& input, std::size_t width, bool shared = false) {
      const auto src = reinterpret_cast<std::uintptr_t>(ptr<__half>(input));
      const auto bytes = width * sizeof(__half);
      const auto other = shared ? src : src + bytes;
      return (dst < other + bytes && other < dst + out_bytes) ||
             (dst + out_bytes < src + bytes && src < dst + 2 * out_bytes);
    };
    if (crosses(q, kQueryHeads * kHeadDim) || crosses(k, kHeadDim) || crosses(v, kHeadDim) ||
        crosses(index_q, kIndexHeads * kIndexDim) || crosses(index_k, kIndexDim) ||
        crosses(index_weight, kIndexDim, true)) return false;

    struct Row {
      int start, visible, stride;
      __half *qr, *ir, *keys, *values;
      int32_t* positions;
      uint8_t* scratch;
    } row[2];
    const auto pitch = (stride_ + 63) / 64 * 64;
    const auto gather = stride_ * kHeadDim;
    for (int b = 0; b != 2; ++b) {
      const int start = slots_[b].length, visible = (start + 1) / kIndexGroup;
      row[b] = {start, visible, visible > groups_ ? stride_ : start + 1,
                ptr<__half>(q_rot_) + b * kQueryHeads * kHeadDim,
                ptr<__half>(q_index_rot_) + b * kIndexHeads * kIndexDim,
                ptr<__half>(gathered_k_) + b * gather, ptr<__half>(gathered_v_) + b * gather,
                ptr<int32_t>(positions_) + b * pitch,
                ptr<uint8_t>(b ? gathered_v_ : gathered_k_) + 2 * gather * sizeof(__half)};
    }
    ++dual_runs_;
    dual_streams_.Run(device_.device_id, compute, [&](const cudaStream_t* lane) {
      // Interleave submissions by stage. All per-slot kernel shapes, causal
      // indices and ordering match RunTile(..., rows=1, unpacked=nullptr).
      for (int b = 0; b != 2; ++b) {
        auto& slot = slots_[b];
        auto& st = slot.layers[layer];
        const auto& r = row[b];
        SealOld(st, r.start, 1, lane[b]);
        const float* rope = rope_table_.defined() && r.start + 1 <= rope_table_->shape[0]
                                ? ptr<float>(rope_table_) : nullptr;
        prepare_qkv(ptr<__half>(q) + b * kQueryHeads * kHeadDim, ptr<__half>(k) + b * kHeadDim,
                    ptr<__half>(v) + b * kHeadDim, r.qr, ptr<__half>(st.ksink), ptr<__half>(st.vsink),
                    ptr<__half>(st.ktail), ptr<__half>(st.vtail), r.start, 1, tail_capacity_,
                    rotary_dim_, theta_, lane[b], rope, slot.first_patch, 0);
        prepare_index(ptr<__half>(index_q) + b * kIndexHeads * kIndexDim,
                      ptr<__half>(index_k) + b * kIndexDim, ptr<__half>(index_weight), r.ir,
                      ptr<__half>(st.index_raw), ptr<__half>(st.pool), r.start, 1, tile_append_ + 16,
                      rotary_dim_, theta_, eps_, lane[b], rope, slot.first_patch, 0);
      }
      for (int b = 0; b != 2; ++b) {
        const auto& r = row[b];
        if (r.visible > groups_) {
          CheckCUDA(select_positions(r.ir, ptr<__half>(slots_[b].layers[layer].pool), r.start, 1,
                                     r.visible, groups_, r.stride, r.scratch, select_bytes_,
                                     r.positions, lane[b]));
        } else {
          make_positions(r.positions, nullptr, r.start, 1, groups_, r.stride, lane[b]);
        }
      }
      for (int b = 0; b != 2; ++b) {
        auto& st = slots_[b].layers[layer];
        const auto& r = row[b];
        const int boundary = std::max(kSink, (r.start - kSealCold) / kBlock * kBlock);
        TVM_FFI_ICHECK(boundary <= st.sealed_until);
        const auto pool = SealPool(st);
        CheckCUDA(vsc_gather_pair4(&pool, lane[b], r.positions, r.stride, kSink, boundary,
                                   ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                                   ptr<__half>(st.vtail), tail_capacity_, r.keys, r.values));
      }
      for (int b = 0; b != 2; ++b) {
        const auto& r = row[b];
        attention(r.qr, r.positions, r.keys, r.values, 1, r.stride,
                  reinterpret_cast<float*>(r.scratch), ptr<__half>(out) + b * kQueryHeads * kHeadDim,
                  lane[b]);
      }
    });
    return true;
  }

  bool SelectTp2(const Layer& st, int first_patch, int start, int rows, int visible_groups,
                 cudaStream_t stream) {
    // All eligibility below is derived from shared configuration and logical
    // shape only. Never have one rank opt out based on its score values.
    if (tp2_qsa_rank_ < 0 || paired_ || provisional_ || first_patch >= 0 ||
        rows < 64 || rows % 8 != 0 || (start + 1) / kIndexGroup <= groups_ ||
        visible_groups < kTp2QsaMinGroups || (deep_ && start < deep_start_)) {
      return false;
    }
    const int half = rows / 2;
    // Only positions_ stays live across the exchange. RunTile excludes
    // expanded-prefix reuse here, and the witness uses select_work_.
    const bool borrow = deep_scratch_.defined();
    TVM_FFI_ICHECK(!borrow || (deep_ && start >= 65536 && rows <= 224));
    const auto available = borrow ? deep_bytes_ : tp2_work_bytes_;
    auto* workspace = borrow ? ptr<void>(deep_scratch_) : ptr<void>(select_work_);
    // Use the same upper bound on both ranks. Deep pools may admit only a
    // fraction of a half-tile at once; there is still just one collective.
    int lo = 0, hi = half / 4;
    while (lo < hi) {
      const int mid = (lo + hi + 1) / 2;
      if (select_prefill_scratch_bytes(4 * mid, visible_groups) <= available) lo = mid;
      else hi = mid - 1;
    }
    if (borrow || tp2_work_bytes_ > select_bytes_) TVM_FFI_ICHECK(4 * lo == half && deep_batch_==0);
    if (lo < 2) return false;
    const int batch = deep_ ? deep_tp::Batch(half, 4 * lo, deep_batch_) : 4 * lo;
    cudaStreamCaptureStatus capture;
    CheckCUDA(cudaStreamIsCapturing(stream, &capture));
    TVM_FFI_ICHECK(capture == cudaStreamCaptureStatusNone) << "TP2 QSA does not support capture";

    const int first = tp2_qsa_rank_ * half;
    const __half* query = ptr<__half>(q_index_rot_);
    const __half* pool = ptr<__half>(st.pool);
    auto* pos = ptr<int32_t>(positions_);
    // The mapped path writes the local half at its final offset. NCCL retains
    // its original staging at offset zero and reconstructs both halves.
    if (deep_) {
      ticket_ = gguf_native::DeepTicket(device_.device_id, tp2_qsa_rank_, stream);
      deep_stream_ = stream;
    }
    auto* local = pos + (deep_ ? first * stride_ : 0);
    for (int i = 0; i < half; i += batch) {
      const int count = std::min(batch, half - i), offset = first + i;
      CheckCUDA(select_prefill_positions(query + offset * kIndexHeads * kIndexDim, pool,
                                         start + offset, count,
                                         (start + offset + count) / kIndexGroup, stride_,
                                         workspace, available,
                                         local + i * stride_, stream));
    }
    if (deep_) {
      CheckCUDA(deep_tp::Exchange(ticket_, start, rows, layer_cursor_, active_slot_,
                                  tp2_qsa_witness_, pos, stream));
    } else {
      const auto send = tp2_qsa_send_.CreateView({half, kTp2QsaWinners}, tp2_qsa_send_->dtype);
      const auto recv = tp2_qsa_recv_.CreateView({rows, kTp2QsaWinners}, tp2_qsa_recv_->dtype);
      // The pinned NCCL implementation accesses tensor->data without byte_offset.
      TVM_FFI_ICHECK(send->byte_offset == 0 && recv->byte_offset == 0);
      CheckCUDA(qsa_tp2_pack_positions(pos, half, ptr<uint32_t>(send), stream));
      tp2_qsa_stream_.Run(device_, stream, [&] { tvm::runtime::AllGather(send, true, recv); });
      CheckCUDA(qsa_tp2_unpack_positions(ptr<uint32_t>(recv), start, rows, pos, stream));
    }
    ++tp2_qsa_calls_;

    if (tp2_qsa_witness_) {
      // Independent stock scorer and selector on *both* ranks. Compare every
      // ordinal, including all four tokens per winner, tail, and -1 padding.
      auto* reference = ptr<int32_t>(tp2_qsa_reference_);
      for (int i = 0; i < rows; i += qsa_tile_) {
        const int count = std::min(qsa_tile_, rows - i);
        CheckCUDA(select_positions(query + i * kIndexHeads * kIndexDim, pool, start + i,
                                   count, (start + i + count) / kIndexGroup, groups_, stride_,
                                   ptr<void>(select_work_), select_bytes_,
                                   reference + i * stride_, stream));
      }
      auto* local_mismatch = ptr<int32_t>(tp2_qsa_local_mismatch_);
      CheckCUDA(cudaMemsetAsync(local_mismatch, 0, sizeof(int32_t), stream));
      CheckCUDA(qsa_tp2_compare_positions(pos, reference, rows, local_mismatch, stream));
      if (deep_) {
        CheckCUDA(deep_tp::Agree(ticket_, local_mismatch, ptr<int32_t>(tp2_qsa_global_mismatch_), stream));
      } else {
        tp2_qsa_stream_.Run(device_, stream, [&] {
          tvm::runtime::AllReduce(tp2_qsa_local_mismatch_, tvm::runtime::ReduceKind::kMax, true,
                                  tp2_qsa_global_mismatch_);
        });
      }
      int32_t mismatch = 0;
      CheckCUDA(cudaMemcpyAsync(&mismatch, ptr<int32_t>(tp2_qsa_global_mismatch_),
                                sizeof(mismatch), cudaMemcpyDeviceToHost, stream));
      CheckCUDA(cudaStreamSynchronize(stream));
      TVM_FFI_ICHECK(mismatch >= 0) << "mapped QSA transport failure at epoch " << -mismatch;
      TVM_FFI_ICHECK_EQ(mismatch, 0)
          << "TP2 QSA witness mismatch; abort experimental run, layer=" << layer_cursor_
          << " start=" << start << " row=" << (mismatch - 1) / stride_
          << " ordinal=" << (mismatch - 1) % stride_;
      if (deep_) ticket_ = {};
      ++tp2_qsa_witness_calls_;
    }
    return true;
  }

  void RunTile(Layer& st, int first_patch, int start, int rows,
               const __half* q, const __half* k, const __half* v,
               const __half* index_q, const __half* index_k, const __half* index_weight,
               __half* out, cudaStream_t stream, int* unpacked, const float* rope, int rope_origin) {
    if (bits_k_) SealOld(st, start, rows, stream);
    if (unpacked && *unpacked < st.sealed_until) {
      const auto pool = SealPool(st);
      const int until = std::min(st.sealed_until, kSink + reuse_positions_);
      const int offset = (*unpacked - kSink) * kHeadDim;
      for (auto side : {VSC_SIDE_K, VSC_SIDE_V}) {
        auto* dst = ptr<__half>(side == VSC_SIDE_K ? gathered_k_ : gathered_v_);
        CheckCUDA(vsc_decode_range(&pool, stream, side, *unpacked, until - *unpacked, dst + offset));
      }
      *unpacked = until;
    }
    if (!rope && rope_table_.defined() && start + rows <= rope_table_->shape[0]) {
      rope = ptr<float>(rope_table_);
    }
    if (text49_==2 && rows==1 && n_rows_==1 && !provisional_ && start>=kSink &&
        tile_append_>=3 && first_patch<0 && rotary_dim_==64 && rope) {
      CheckCUDA(prepare_text49(q,k,v,index_q,index_k,index_weight,ptr<__half>(q_rot_),
                ptr<__half>(q_index_rot_),ptr<__half>(st.ktail),ptr<__half>(st.vtail),
                ptr<__half>(st.index_raw),ptr<__half>(st.pool),start,tail_capacity_,tile_append_+16,
                rope,rope_origin,eps_,stream));
    } else {
      prepare_qkv(q, k, v, ptr<__half>(q_rot_),
                  ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                  ptr<__half>(st.vtail), start, rows, tail_capacity_, rotary_dim_, theta_, stream, rope,
                  first_patch, rope_origin);
      prepare_index(index_q, index_k, index_weight,
                    ptr<__half>(q_index_rot_), ptr<__half>(st.index_raw), ptr<__half>(st.pool),
                    start, rows, tile_append_ + 16, rotary_dim_, theta_, eps_, stream, rope, first_patch,
                    rope_origin);
    }
    // Every row attends a fixed stride: the top groups plus the incomplete tail, -1 padded.
    const int visible_groups = (start + rows) / kIndexGroup;
    const bool sparse = visible_groups > groups_;
    const int stride = sparse ? stride_ : start + rows;
    TVM_FFI_ICHECK(!deep_ || start < deep_start_ || !unpacked);
    const bool tp2 = sparse && SelectTp2(st, first_patch, start, rows, visible_groups, stream);
    if (sparse && !tp2) {
      const auto scratch_bytes = unpacked ? prefill_bytes_ : select_bytes_;
      const bool compact = compact_qsa_ && rows >= 8 && (start + 1) / kIndexGroup > groups_ &&
                           visible_groups > 2048;
      int qsa = unpacked && select_scratch_bytes(rows, visible_groups) <= scratch_bytes
                    ? rows : qsa_tile_;
      if (compact) {
        // Shape for the last row so every preceding batch also fits. A multiple
        // of four preserves the same WMMA query-row alignment as the fallback.
        int lo = 0, hi = (rows + 3) / 4;
        while (lo < hi) {
          const int mid = (lo + hi + 1) / 2;
          if (select_prefill_scratch_bytes(std::min(rows, 4 * mid), visible_groups) <=
              scratch_bytes) {
            lo = mid;
          } else {
            hi = mid - 1;
          }
        }
        // Keep the legacy path when even an eight-row batch would not fit.
        if (lo > 1) qsa = std::min(rows, 4 * lo);
      }
      for (int i = 0; i < rows; i += qsa) {
        const int count = std::min(rows - i, qsa);
        const int last_visible = (start + i + count) / kIndexGroup;
        auto* dest = ptr<int32_t>(positions_) + i * stride;
        if (last_visible <= groups_) {
          make_positions(dest, nullptr, start + i, count, groups_, stride, stream);
        } else if (compact && count >= 4 &&
                   select_prefill_scratch_bytes(count, last_visible) <= scratch_bytes) {
          CheckCUDA(select_prefill_positions(ptr<__half>(q_index_rot_) + i * kIndexHeads * kIndexDim,
                                             ptr<__half>(st.pool), start + i, count, last_visible,
                                             stride, ptr<void>(select_work_), scratch_bytes, dest,
                                             stream));
        } else {
          CheckCUDA(select_positions(ptr<__half>(q_index_rot_) + i * kIndexHeads * kIndexDim,
                                     ptr<__half>(st.pool), start + i, count, last_visible, groups_,
                                     stride, ptr<void>(select_work_), scratch_bytes, dest, stream));
        }
      }
    } else if (!tp2) {
      make_positions(ptr<int32_t>(positions_), nullptr, start, rows, groups_, stride, stream);
    }
    // Only the ranked Seal4 path is widened. All other consumers keep the
    // physical tile size; the QSA workspace is dead until the next RunTile.
    const bool wide = bounded_ && !unpacked && sparse && rows>32 &&
                      start>=kSink+kSealCold+kBlock;
    const int tile = wide ? push_tile(start, rows, select_bytes_) : (unpacked ? reuse_rows_ : gqa_tile_);
    for (int i = 0; i < rows; i += tile) {
      const int count = std::min(rows - i, tile);
      const int32_t* pos = ptr<int32_t>(positions_) + i * stride;
      if (direct_mirror_ || unpacked) {
        attention_mirrored(ptr<__half>(q_rot_) + i * kQueryHeads * kHeadDim, pos, start + i,
                           ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                           ptr<__half>(st.vtail), tail_capacity_,
                           ptr<__half>(unpacked ? gathered_k_ : st.mirror_k),
                           ptr<__half>(unpacked ? gathered_v_ : st.mirror_v), count, stride,
                           ptr<float>(unpacked ? select_work_ : work_),
                           out + i * kQueryHeads * kHeadDim, stream);
        continue;
      }
      if (wide && count>32) {
        TVM_FFI_ICHECK((start+i+count-1-kSealCold)/kBlock*kBlock <= st.sealed_until);
        CheckCUDA(bounded_attention(SealPool(st), ptr<__half>(q_rot_)+i*kQueryHeads*kHeadDim,
                   pos,start+i,count,ptr<__half>(st.ksink),ptr<__half>(st.vsink),ptr<__half>(st.ktail),
                   ptr<__half>(st.vtail),tail_capacity_,ptr<__half>(gathered_k_),ptr<__half>(gathered_v_),
                   ptr<int32_t>(tile_rank_),ptr<void>(select_work_),select_bytes_,
                   out+i*kQueryHeads*kHeadDim,stream));
        continue;
      }
      if (pair_gather_ && count == 1) {
        // A rollback may leave sealed_until ahead of this query's boundary.
        // Preserve the query's own causal choice of sealed versus dense rows.
        const int boundary = std::max(kSink, (start + i - kSealCold) / kBlock * kBlock);
        TVM_FFI_ICHECK(boundary <= st.sealed_until);
        const auto pool = SealPool(st);
        CheckCUDA(vsc_gather_pair4(&pool, stream, pos, stride, kSink, boundary,
                                   ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                                   ptr<__half>(st.vtail), tail_capacity_, ptr<__half>(gathered_k_),
                                   ptr<__half>(gathered_v_)));
        attention(ptr<__half>(q_rot_) + i * kQueryHeads * kHeadDim, pos, ptr<__half>(gathered_k_),
                  ptr<__half>(gathered_v_), count, stride, ptr<float>(work_),
                  out + i * kQueryHeads * kHeadDim, stream);
        continue;
      }
      if (tile_rank_.defined() && sparse && rows >= 32 && count >= 8 &&
          start + i + count - 1 >= kSink + kSealCold + kBlock) {
        // Each row's selected group order is untouched. Rank lookup applies
        // only to its own sealed positions, including at boundary crossover.
        const int boundary = std::max(kSink, (start + i + count - 1 - kSealCold) / kBlock * kBlock);
        TVM_FFI_ICHECK(boundary <= st.sealed_until);
        const auto pool = SealPool(st);
        CheckCUDA(vsc_stage_tile4(&pool, stream, pos, start + i, count, stride, kSink,
                                  kSealCold, boundary, ptr<int32_t>(tile_rank_),
                                  ptr<int32_t>(tile_list_), ptr<__half>(gathered_k_),
                                  ptr<__half>(gathered_v_)));
        attention_ranked(ptr<__half>(q_rot_) + i * kQueryHeads * kHeadDim, pos, start + i,
                         ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                         ptr<__half>(st.vtail), tail_capacity_, ptr<__half>(gathered_k_),
                         ptr<__half>(gathered_v_), ptr<int32_t>(tile_rank_), count, stride,
                         ptr<float>(work_), out + i * kQueryHeads * kHeadDim, stream);
        continue;
      }
      const int32_t* dense = pos;
      if (mirror_) {
        gather_mirrored(pos, start + i, count, stride, ptr<__half>(st.ksink),
                        ptr<__half>(st.vsink), ptr<__half>(st.ktail), ptr<__half>(st.vtail),
                        tail_capacity_, ptr<__half>(st.mirror_k), ptr<__half>(st.mirror_v),
                        ptr<__half>(gathered_k_), ptr<__half>(gathered_v_), stream);
      } else if (bits_k_ && st.sealed_until > kSink) {
        const auto pool = SealPool(st);
        partition_sealed(pos, start + i, count, stride, ptr<int32_t>(packed_positions_),
                         ptr<int32_t>(dense_positions_), stream);
        CheckCUDA(vsc_decode_positions(&pool, stream, VSC_SIDE_K, ptr<int32_t>(packed_positions_),
                                       count * stride, kSink, st.sealed_until,
                                       ptr<__half>(gathered_k_)));
        CheckCUDA(vsc_decode_positions(&pool, stream, VSC_SIDE_V, ptr<int32_t>(packed_positions_),
                                       count * stride, kSink, st.sealed_until,
                                       ptr<__half>(gathered_v_)));
        dense = ptr<int32_t>(dense_positions_);
      }
      if (!mirror_) {
        gather_tail(dense, count * stride, kSink, ptr<__half>(st.ksink), ptr<__half>(st.vsink),
                    ptr<__half>(st.ktail), ptr<__half>(st.vtail), tail_capacity_,
                    ptr<__half>(gathered_k_), ptr<__half>(gathered_v_), stream);
      }
      attention(ptr<__half>(q_rot_) + i * kQueryHeads * kHeadDim, pos, ptr<__half>(gathered_k_),
                 ptr<__half>(gathered_v_), count, stride, ptr<float>(work_),
                 out + i * kQueryHeads * kHeadDim, stream);
    }
  }

  vsc_pool SealPool(Layer& l) const {
    auto* mapped = l.mapped ? static_cast<uint8_t*>(l.mapped->device) : nullptr;
    return {(context_ + kBlock - 1) / kBlock,
            {mapped ? mapped : ptr<uint8_t>(l.packed_k), ptr<__half>(l.scale_k), ptr<__half>(l.mean_k), bits_k_},
            {mapped ? mapped + l.mapped->bytes / 2 : ptr<uint8_t>(l.packed_v), ptr<__half>(l.scale_v), ptr<__half>(l.mean_v), bits_v_},
            ptr<__half>(seal_table_), ptr<int8_t>(seal_signs_)};
  }

  void SealOld(Layer& l, int committed, int rows, cudaStream_t stream) {
    // Encode from the old, committed tail before appending anything to its ring.
    // A rejected speculative token is therefore never part of a sealed block.
    const int limit = std::max(kSink, (committed + rows - 1 - kSealCold) / kBlock * kBlock);
    TVM_FFI_ICHECK(limit <= std::max(kSink, committed));
    const auto pool = SealPool(l);
    while (l.sealed_until < limit) {
      const int pos = l.sealed_until % tail_capacity_;
      const int n = std::min(limit - l.sealed_until, tail_capacity_ - pos) / kBlock;
      CheckCUDA(vsc_encode_blocks(&pool, stream, ptr<__half>(l.ktail) + pos * kHeadDim,
                                  ptr<__half>(l.vtail) + pos * kHeadDim,
                                  l.sealed_until / kBlock, n));
      if (mirror_) {
        auto offset = static_cast<std::size_t>(l.sealed_until - kSink) * kHeadDim;
        CheckCUDA(vsc_decode_range(&pool, stream, VSC_SIDE_K, l.sealed_until, n * kBlock,
                                  ptr<__half>(l.mirror_k) + offset));
        CheckCUDA(vsc_decode_range(&pool, stream, VSC_SIDE_V, l.sealed_until, n * kBlock,
                                  ptr<__half>(l.mirror_v) + offset));
      }
      l.sealed_until += n * kBlock;
    }
  }

  // The 2x512K layout has a fixed, 256-byte-aligned size for each tensor.
  // A view retains its backing store. ptr() includes the view's byte offset.
  void AllocatePacked(Slot& slot) {
    TVM_FFI_ICHECK(slots_.size()==2 && layers_==10 && !mirror_ && bits_k_==4 && bits_v_==4);
    TVM_FFI_ICHECK(context_==524288 && tile_append_==224 && tail_capacity_==496);
    constexpr int64_t size = 1813176320;
    const int n = context_ / kBlock;
    Tensor slab = Tensor::Empty({size}, kUInt8, device_);
    int64_t offset = 0;
    auto reserve = [&](Tensor& dst, tvm::ffi::Shape shape, DLDataType type) {
      const int64_t bytes = shape.Product() * (type.bits / 8) * type.lanes;
      TVM_FFI_ICHECK(bytes > 0 && !(bytes & 255) && bytes <= size - offset);
      dst = slab.CreateView(shape, type, offset);
      TVM_FFI_ICHECK(ptr<uint8_t>(dst)==ptr<uint8_t>(slab)+offset);
      offset += bytes;
    };
    std::vector<Layer> allocated(layers_);
    for (Layer& l : allocated) {
        reserve(l.ksink, {kSink, kHeadDim}, kFloat16);
        reserve(l.vsink, {kSink, kHeadDim}, kFloat16);
        reserve(l.ktail, {tail_capacity_, kHeadDim}, kFloat16);
        reserve(l.vtail, {tail_capacity_, kHeadDim}, kFloat16);
        reserve(l.index_raw, {tile_append_ + 16, kIndexDim}, kFloat16);
        reserve(l.pool, {(context_ + 3) / 4, kIndexDim}, kFloat16);
        reserve(l.packed_k, {n, 2, kBlock, 16 * bits_k_}, kUInt8);
        reserve(l.packed_v, {n, 2, kBlock, 16 * bits_v_}, kUInt8);
        reserve(l.scale_k, {n, 2, kBlock}, kFloat16);
        reserve(l.scale_v, {n, 2, kBlock}, kFloat16);
        reserve(l.mean_k, {n, VSC_MEAN_HALF_WORDS}, kFloat16);
        reserve(l.mean_v, {n, VSC_MEAN_HALF_WORDS}, kFloat16);
    }
    TVM_FFI_ICHECK(offset == size);
    slot.layers = std::move(allocated);
  }

  void AllocateMulti(Slot& slot) {
    TVM_FFI_ICHECK(slots_.size() >= 3 && slots_.size() <= kMaxBatch56 && layers_==10 && !mirror_ && bits_k_==4 && bits_v_==4);
    const int n=(context_+kBlock-1)/kBlock;
    std::vector<Layer> allocated(layers_);
    Tensor slab;
    int64_t limit=0;
    for (int pass=0; pass<2; ++pass) {
      int64_t bytes=0;
      auto reserve = [&](Tensor& t,tvm::ffi::Shape shape,DLDataType type) {
        bytes=(bytes+255)&~int64_t{255};
        const int64_t size=shape.Product()*(type.bits/8)*type.lanes;
        TVM_FFI_ICHECK(size>0 && size<(1LL<<30));
        if (pass) {
          TVM_FFI_ICHECK(bytes+size<=limit);
          t=slab.CreateView(shape,type,bytes);
          TVM_FFI_ICHECK(ptr<uint8_t>(t)==ptr<uint8_t>(slab)+bytes);
        }
        bytes+=size;
      };
      for (int i=0;i<layers_;++i) {
        auto& l=allocated[i];
        reserve(l.ksink,{kSink,kHeadDim},kFloat16);
        reserve(l.vsink,{kSink,kHeadDim},kFloat16);
        reserve(l.ktail,{tail_capacity_,kHeadDim},kFloat16);
        reserve(l.vtail,{tail_capacity_,kHeadDim},kFloat16);
        reserve(l.index_raw,{tile_append_+16,kIndexDim},kFloat16);
        reserve(l.pool,{(context_+3)/4,kIndexDim},kFloat16);
        if (i<mapped_layers_) {
          if (pass) {
            l.mapped=std::make_shared<MappedCodes>();
            l.mapped->Init(static_cast<size_t>(n)*kBlock*256);
          }
        } else {
          reserve(l.packed_k,{n,2,kBlock,16*bits_k_},kUInt8);
          reserve(l.packed_v,{n,2,kBlock,16*bits_v_},kUInt8);
        }
        reserve(l.scale_k,{n,2,kBlock},kFloat16);
        reserve(l.scale_v,{n,2,kBlock},kFloat16);
        reserve(l.mean_k,{n,VSC_MEAN_HALF_WORDS},kFloat16);
        reserve(l.mean_v,{n,VSC_MEAN_HALF_WORDS},kFloat16);
      }
      if (!pass) {
        limit=bytes;
        slab=Tensor::Empty({limit},kUInt8,device_);
      } else {
        TVM_FFI_ICHECK(bytes==limit);
      }
    }
    slot.layers=std::move(allocated);
  }

  void Allocate(Slot& slot) {
    if (slots_.size() > 2) return AllocateMulti(slot);
    const char* packed = std::getenv("MLC_SEAL_PACK_SLOTS");
    if (packed && !std::strcmp(packed,"1")) return AllocatePacked(slot);
    std::vector<Layer> allocated(layers_);
    for (Layer& l : allocated) {
      l.ksink = Tensor::Empty({kSink, kHeadDim}, kFloat16, device_);
      l.vsink = Tensor::Empty({kSink, kHeadDim}, kFloat16, device_);
      l.ktail = Tensor::Empty({tail_capacity_, kHeadDim}, kFloat16, device_);
      l.vtail = Tensor::Empty({tail_capacity_, kHeadDim}, kFloat16, device_);
      l.index_raw = Tensor::Empty({tile_append_ + 16, kIndexDim}, kFloat16, device_);
      l.pool = Tensor::Empty({(context_ + 3) / 4, kIndexDim}, kFloat16, device_);
      if (bits_k_) {
        const int n = (context_ + kBlock - 1) / kBlock;
        l.packed_k = Tensor::Empty({n, 2, kBlock, 16 * bits_k_}, kUInt8, device_);
        l.packed_v = Tensor::Empty({n, 2, kBlock, 16 * bits_v_}, kUInt8, device_);
        l.scale_k = Tensor::Empty({n, 2, kBlock}, kFloat16, device_);
        l.scale_v = Tensor::Empty({n, 2, kBlock}, kFloat16, device_);
        l.mean_k = Tensor::Empty({n, VSC_MEAN_HALF_WORDS}, kFloat16, device_);
        l.mean_v = Tensor::Empty({n, VSC_MEAN_HALF_WORDS}, kFloat16, device_);
        if (mirror_) {
          l.mirror_k = Tensor::Empty({context_ - kSink, kHeadDim}, kFloat16, device_);
          l.mirror_v = Tensor::Empty({context_ - kSink, kHeadDim}, kFloat16, device_);
        }
      }
    }
    slot.layers = std::move(allocated);
  }

  void CheckSlot(int i) const {
    TVM_FFI_ICHECK(i >= 0 && i < static_cast<int>(slots_.size()));
  }

  void ClearActive() {
    active_slot_ = -1;
    paired_ = false;
    batch56_width_ = 0;
    waiting_accept_ = false;
    provisional_ = false;
  }

  void Advance(int count) { Advance(slots_[active_slot_], count); }

  static void Advance(Slot& st, int count) {
    st.length += count;
    st.rewind_floor = std::max(st.rewind_floor, st.length - 8);
  }

  void CheckTensor(const Tensor& t) const {
    TVM_FFI_ICHECK(t->device.device_type == device_.device_type &&
                   t->device.device_id == device_.device_id && SameType(t->dtype, kFloat16));
    TVM_FFI_ICHECK(t.IsContiguous());
  }

  void CheckShape(const Tensor& t, int rows, int heads, int dim) const {
    TVM_FFI_ICHECK(t->ndim == 4 && t->shape[0] == ActiveWidth() && t->shape[1] == rows &&
                   t->shape[2] == heads && t->shape[3] == dim);
  }

  cudaStream_t Stream() const {
    return static_cast<cudaStream_t>(DeviceAPI::Get(device_)->GetCurrentStream(device_));
  }

  DLDevice device_;
  int layers_, context_, max_append_;
  float theta_;
  int rotary_dim_, groups_;
  float eps_;
  int stride_;
  int pool_groups_ = 0;
  int bits_k_ = 0, bits_v_ = 0, tail_capacity_ = 0, tile_append_ = 0;
  int qsa_tile_ = kQSAQueryTile, gqa_tile_ = kGQAQueryTile;
  int reuse_positions_ = 0, reuse_rows_ = 0;
  bool bounded_ = false;
  bool compact_qsa_ = false;
  int tile_gather_start_ = 524288;
  bool pair_gather_ = false;
  std::size_t select_bytes_ = 0, tp2_work_bytes_ = 0, prefill_bytes_ = 0;
  std::vector<Slot> slots_;
  std::unordered_map<int64_t, HostPrefix> prefixes_;
  int active_slot_ = -1, n_rows_ = 0, layer_cursor_ = 0;
  bool paired_ = false;
  std::bitset<kMaxBatch56> reset_mask_{};
  int batch56_width_ = 0;
  int64_t batch56_runs_ = 0;
  int64_t batch8_layers_ = 0, batch8_seals_ = 0;
  bool batch8_layout_ = false;
  std::array<int, kMaxBatch56> active_slots58_{};
  int ActiveLogicalSlot58(int row) const {
    TVM_FFI_ICHECK(row >= 0 && row < ActiveWidth());
    return batch56_width_ ? active_slots58_[row] : active_slot_ + row;
  }
  bool provisional_ = false, waiting_accept_ = false, mirror_ = false, direct_mirror_ = false;
  Tensor q_rot_, q_index_rot_, positions_, gathered_k_, gathered_v_, work_, select_work_;
  Tensor deep_scratch_;
  std::size_t deep_bytes_ = 0;
  Tensor packed_positions_, dense_positions_;
  Tensor tile_rank_, tile_list_;
  Tensor seal_table_, seal_signs_, rope_table_, rope_slice_;
  int tp2_qsa_rank_ = -1;
  bool tp2_qsa_witness_ = false;
  int64_t tp2_qsa_calls_ = 0, tp2_qsa_witness_calls_ = 0;
  Tensor tp2_qsa_send_, tp2_qsa_recv_, tp2_qsa_reference_;
  Tensor tp2_qsa_local_mismatch_, tp2_qsa_global_mismatch_;
  int pair51_ = 0;
  int64_t joined51_ = 0;
  bool indexed54_ = false;
  std::array<int64_t, 4> pair54_hits_{};
  int text49_ = 0;
  int64_t prep49_runs_ = 0;
  int64_t dual_runs_ = 0;
  bool dual_attention_ = false;
  int mapped_layers_ = 0;
  DualAttentionStreams dual_streams_;
  QsaCollectiveStream tp2_qsa_stream_;
  bool deep_ = false;
  int deep_start_ = 0, deep_batch_ = 0;
  deep_tp::Ticket ticket_{};
  cudaStream_t deep_stream_ = nullptr;
};

class LongCache : public ObjectRef {
 public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NOTNULLABLE(LongCache, ObjectRef, LongCacheObj);
  explicit LongCache(tvm::ffi::ObjectPtr<LongCacheObj> obj) : ObjectRef(std::move(obj)) {}
  LongCacheObj* mutable_object() const { return const_cast<LongCacheObj*>(operator->()); }
};

// One Disco call per committed step. Reuse the input tensor for both embedding
// and PLE; the existing compiled functions handle their own broadcasts.
Tensor ForwardGreedyImpl(const LongCache& cache, const ObjectRef& rnn, const tvm::ffi::Function& embed,
                         const tvm::ffi::Function& forward, const tvm::ffi::Array<tvm::ffi::Any>& params,
                         const Tensor& ids, const Tensor& last_position, const Tensor& workspace,
                         const Tensor& answer, int slot, int hidden_size, int active_vocab,
                         bool prefill, int32_t* guarded_next, const Tensor* ple = nullptr,
                         bool rank_top1 = false) {
  using tvm::ffi::Function;
  using tvm::ffi::Shape;
  auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] > 0 && ids->shape[0] <= kMaxBulkAppend &&
                 SameType(ids->dtype, kInt32) && hidden_size > 0 && active_vocab > 0);
  TVM_FFI_ICHECK(workspace->ndim == 1 && workspace->shape[0] == gguf_native::kGreedyScratchWords &&
                 SameType(workspace->dtype, kInt32) && answer->ndim == 1 && answer->shape[0] == 1 &&
                 SameType(answer->dtype, kInt32));
  for (const auto* tensor : {&ids, &last_position, &workspace, &answer}) {
    TVM_FFI_ICHECK((*tensor)->device.device_type == kDLCUDA &&
                   (*tensor)->device.device_id == device.device_id && tensor->IsContiguous());
  }
  static Function use_history = Function::GetGlobalRequired("vm.builtin.rnn_state_set_use_history_mode");
  static Function begin = Function::GetGlobalRequired("vm.builtin.kv_state_begin_forward");
  static Function end = Function::GetGlobalRequired("vm.builtin.kv_state_end_forward");
  const int64_t count = ids->shape[0];
  auto* state = cache.mutable_object();
  state->Begin(slot, count, false, /*with_embedding=*/true);
  try {
    use_history(rnn, false);
    begin(rnn, Shape{slot}, Shape{count});
    Tensor embedding = embed(ids, params).cast<Tensor>();
    state->OverlayImage(embedding);
    auto shaped = embedding.CreateView(Shape{1, count, hidden_size}, embedding->dtype);
    auto raw = ids.CreateView(Shape{1, count}, kInt32);
    auto values = (prefill ? forward(shaped, raw, last_position, cache, rnn, params)
                           : ple ? forward(shaped, raw, *ple, cache, rnn, params)
                                 : rank_top1 ? forward(shaped, raw, cache, rnn, Shape{active_vocab}, params)
                                 : forward(shaped, raw, cache, rnn, params))
                      .cast<tvm::ffi::Array<tvm::ffi::Any>>();
    end(rnn);
    Tensor logits = values[0].cast<Tensor>();
    if (rank_top1) {
      TVM_FFI_ICHECK(logits.IsContiguous() && SameType(logits->dtype, kInt32) &&
                     logits->ndim == 1 && logits->shape[0] == 1);
    } else {
      TVM_FFI_ICHECK(logits.IsContiguous() && SameType(logits->dtype, kFloat32) && logits->ndim == 3 &&
                     logits->shape[0] == 1 && logits->shape[1] == 1 && logits->shape[2] >= active_vocab);
      auto stream = static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
      CheckCUDA(gguf_native::greedy_reduce(ptr<float>(logits), active_vocab, ptr<int32_t>(workspace),
                                           ptr<int32_t>(answer), stream, guarded_next));
    }
    state->End();
    return rank_top1 ? logits : answer;
  } catch (...) {
    state->Abort();
    throw;
  }
}

// One Disco call, one embed and one decoder invocation per pair. The compiled
// graph broadcasts both raw ids independently of the embedding broadcast.
Tensor ForwardPairSlots(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                        tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                        Tensor ids, Tensor workspace, Tensor answer, int hidden_size,
                        int active_vocab, int first) {
  using tvm::ffi::Function;
  using tvm::ffi::Shape;
  const auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  auto local = [device](const Tensor& t, DLDataType dtype) {
    return t->device.device_type == kDLCUDA && t->device.device_id == device.device_id &&
           SameType(t->dtype, dtype) && t.IsContiguous();
  };
  TVM_FFI_ICHECK(hidden_size == 2048 && active_vocab > 0);
  TVM_FFI_ICHECK(local(ids, kInt32) && ids->ndim == 1 && ids->shape[0] == 2);
  TVM_FFI_ICHECK(local(workspace, kInt32) && workspace->ndim == 2 && workspace->shape[0] == 2 &&
                 workspace->shape[1] == gguf_native::kGreedyScratchWords);
  TVM_FFI_ICHECK(local(answer, kInt32) && answer->ndim == 1 && answer->shape[0] == 2);
  static const auto history = Function::GetGlobalRequired("vm.builtin.rnn_state_set_use_history_mode");
  static const auto begin = Function::GetGlobalRequired("vm.builtin.kv_state_begin_forward");
  auto* state = cache.mutable_object();
  state->BeginPair(device, first);
  try {
    history(rnn, false);
    // TVM resolves logical ids to physical seq/history slots on each Begin.
    // In particular, after reset the physical rows may be reversed.
    begin(rnn, Shape{first, first + 1}, Shape{1, 1});
    Tensor embedding = embed(ids, params).cast<Tensor>();
    TVM_FFI_ICHECK(local(embedding, kFloat16) && embedding->ndim == 2 &&
                   embedding->shape[0] == 2 && embedding->shape[1] == hidden_size);
    state->OverlayImage(embedding);
    auto shaped = embedding.CreateView(Shape{2, 1, hidden_size}, kFloat16);
    auto raw = ids.CreateView(Shape{2, 1}, kInt32);
    auto values = decode(shaped, raw, cache, rnn, params).cast<tvm::ffi::Array<tvm::ffi::Any>>();
    TVM_FFI_ICHECK(values.size() == 3);
    Tensor logits = values[0].cast<Tensor>();
    TVM_FFI_ICHECK(local(logits, kFloat32) && logits->ndim == 3 && logits->shape[0] == 2 &&
                   logits->shape[1] == 1 && logits->shape[2] >= active_vocab);
    const auto stream = static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
    for (int b = 0; b < 2; ++b) {
      // The physical row stride includes any inactive vocabulary padding.
      CheckCUDA(gguf_native::greedy_reduce(ptr<float>(logits) + b * logits->shape[2], active_vocab,
                                           ptr<int32_t>(workspace) + b * gguf_native::kGreedyScratchWords,
                                           ptr<int32_t>(answer) + b, stream));
    }
    state->EndPair(rnn);
  } catch (...) {
    state->Abort();
    throw;
  }
  return answer;
}

// One call to the tensor embed and one full-width decoder invocation. The
// graph broadcasts IDs separately for embeddings and PLE. Neither the graph
// nor the cache interprets the batch dimension as a sequence of B tokens.
template<bool Local8>
Tensor ForwardBatchImpl(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                    tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                    Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab,
                    tvm::ffi::Shape logical) {
  using tvm::ffi::Function;
  using tvm::ffi::Shape;
  const auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1);
  const auto device = worker->default_device;
  const auto local = [device](const Tensor& t, DLDataType dtype) {
    return t.defined() && t->data && t->device.device_type == kDLCUDA &&
           t->device.device_id == device.device_id && SameType(t->dtype, dtype) && t.IsContiguous();
  };
  TVM_FFI_ICHECK(hidden_size == 2048 && active_vocab > 0);
  TVM_FFI_ICHECK(local(ids, kInt32) && ids->ndim == 1 && ids->shape[0] >= 3 &&
                 ids->shape[0] <= kMaxBatch56 && ids->shape[0] <= cache->SlotCount());
  const int batch = static_cast<int>(ids->shape[0]);
  TVM_FFI_ICHECK(logical.size() == batch);
  if constexpr (Local8) TVM_FFI_ICHECK(batch==8 && active_vocab<=2*124160);
  TVM_FFI_ICHECK(local(workspace, kInt32) && workspace->ndim == 2 && workspace->shape[0] == batch &&
                 workspace->shape[1] == gguf_native::kGreedyScratchWords);
  TVM_FFI_ICHECK(local(answer, kInt32) && answer->ndim == 1 && answer->shape[0] == batch);
  TVM_FFI_ICHECK(Separate56(ids, workspace) && Separate56(ids, answer) && Separate56(workspace, answer));

  static const auto history = Function::GetGlobalRequired("vm.builtin.rnn_state_set_use_history_mode");
  static const auto begin = Function::GetGlobalRequired("vm.builtin.kv_state_begin_forward");
  static const auto storage = Function::GetGlobalRequired("vm.builtin.rnn_state_storage");
  const Tensor state0 = storage(rnn, 0, 0).cast<Tensor>();
  TVM_FFI_ICHECK(local(state0, kFloat32) && state0->ndim >= 3 && state0->shape[0] == cache->SlotCount() &&
                 state0->shape[1] == 1);
  // These are logical sequence IDs. BeginForward resolves their current
  // physical RNN rows on both ranks, including after a reordered reset.
  std::array<int64_t, kMaxBatch56> ones;
  for (int b = 0; b < batch; ++b) ones[b] = 1;
  auto* state = cache.mutable_object();
  state->BeginBatch(device, batch, logical);
  try {
    history(rnn, false);
    begin(rnn, logical, Shape(ones.begin(), ones.begin() + batch));
    Tensor embedding = embed(ids, params).cast<Tensor>();
    TVM_FFI_ICHECK(local(embedding, kFloat16) && embedding->ndim == 2 &&
                   embedding->shape[0] == batch && embedding->shape[1] == hidden_size);
    state->OverlayImage(embedding);
    auto shaped = embedding.CreateView(Shape{batch, 1, hidden_size}, kFloat16);
    auto raw = ids.CreateView(Shape{batch, 1}, kInt32);
    auto values = decode(shaped, raw, cache, rnn, params).cast<tvm::ffi::Array<tvm::ffi::Any>>();
    TVM_FFI_ICHECK(values.size() == 3);
    Tensor logits = values[0].cast<Tensor>();
    if constexpr (Local8) {
      constexpr int pitch=124160;
      TVM_FFI_ICHECK(local(logits,kFloat16) && logits->ndim==3 && logits->shape[0]==8 &&
                    logits->shape[1]==1 && logits->shape[2]==pitch &&
                    Separate56(logits,workspace) && Separate56(logits,answer));
      const auto stream=static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
      const int offset=worker->worker_id*pitch;
      const int count=std::max(0,std::min(pitch,active_vocab-offset));
      static thread_local Tensor mine, gathered;
      if (!mine.defined()) {
        mine=Tensor::Empty({16},kInt32,device);
        gathered=Tensor::Empty({32},kInt32,device);
      }
      TVM_FFI_ICHECK(local(mine,kInt32) && local(gathered,kInt32));
      CheckCUDA(gguf_native::greedy_local8(ptr<__half>(logits),pitch,count,offset,
                  ptr<int32_t>(workspace),ptr<int32_t>(mine),stream));
      static const auto gather=Function::GetGlobalRequired("runtime.disco.allgather");
      gather(mine,true,gathered);
      CheckCUDA(gguf_native::greedy_merge8(ptr<int32_t>(gathered),ptr<int32_t>(answer),stream));
    } else {
      TVM_FFI_ICHECK(local(logits, kFloat32) && logits->ndim == 3 && logits->shape[0] == batch &&
                     logits->shape[1] == 1 && logits->shape[2] >= active_vocab &&
                     logits->shape[2] <= std::numeric_limits<int>::max());
      TVM_FFI_ICHECK(Separate56(logits, workspace) && Separate56(logits, answer));
      const auto stream = static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
      for (int b = 0; b < batch; ++b) {
        // Ignore the inactive vocabulary tail, but retain the physical row pitch.
        CheckCUDA(gguf_native::greedy_reduce(ptr<float>(logits) + b * logits->shape[2], active_vocab,
                                            ptr<int32_t>(workspace) + b * gguf_native::kGreedyScratchWords,
                                            ptr<int32_t>(answer) + b, stream));
      }
    }
    state->EndBatch(rnn);
  } catch (...) {
    state->Abort();
    throw;
  }
  return answer;
}

Tensor ForwardBatchSubset(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                    tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                    Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab,
                    tvm::ffi::Shape logical) {
  return ForwardBatchImpl<false>(cache,rnn,embed,decode,params,ids,workspace,answer,
                                      hidden_size,active_vocab,logical);
}

Tensor ForwardBatchLocal8(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                    tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                    Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab,
                    tvm::ffi::Shape logical) {
  return ForwardBatchImpl<true>(cache,rnn,embed,decode,params,ids,workspace,answer,
                                      hidden_size,active_vocab,logical);
}

Tensor ForwardBatch(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                    tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                    Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab) {
  using tvm::ffi::Shape;
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] == cache->SlotCount());
  std::array<int64_t, kMaxBatch56> logical;
  const int batch = static_cast<int>(ids->shape[0]);
  TVM_FFI_ICHECK(batch >= 3 && batch <= kMaxBatch56);
  for (int i = 0; i < batch; ++i) logical[i] = i;
  return ForwardBatchSubset(cache, rnn, embed, decode, params, ids, workspace, answer,
                            hidden_size, active_vocab, Shape(logical.begin(), logical.begin() + batch));
}

Tensor ForwardPair(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                   tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                   Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab) {
  return ForwardPairSlots(cache, rnn, embed, decode, params, ids, workspace, answer,
                          hidden_size, active_vocab, 0);
}

Tensor ForwardGreedy(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                     tvm::ffi::Function forward, tvm::ffi::Array<tvm::ffi::Any> params,
                     Tensor ids, Tensor last_position, Tensor workspace, Tensor answer,
                     int slot, int hidden_size, int active_vocab, bool prefill) {
  return ForwardGreedyImpl(cache, rnn, embed, forward, params, ids, last_position, workspace,
                           answer, slot, hidden_size, active_vocab, prefill, nullptr);
}

const tvm::ffi::Function& ScalarEmbedding(const tvm::ffi::Function& original) {
  static const bool enabled = [] {
    const char* mode = std::getenv("MV_DIRECT_EMBED");
    return mode && !std::strcmp(mode, "1");
  }();
  if (!enabled) return original;
  static const auto direct = tvm::ffi::Function::GetGlobalRequired("mlc.qwen4.tp2_exchange.scalar_embed");
  return direct;
}

// Submit one scalar and synchronously return one scalar, with no tensor RPC or lookahead.
int DecodeToken(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                Tensor ids, Tensor position, Tensor workspace, Tensor answer,
                int slot, int hidden, int vocab, int token) {
  auto device=tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  TVM_FFI_ICHECK(token>=0 && token<vocab && ids->ndim==1 && ids->shape[0]==1 && SameType(ids->dtype,kInt32)
      && ids->device.device_type==kDLCUDA && ids->device.device_id==device.device_id && ids.IsContiguous());
  DeviceAPI::Get(device)->SetDevice(device);
  auto stream=static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
  CheckCUDA(cudaMemcpyAsync(ptr<int32_t>(ids),&token,sizeof(int),cudaMemcpyHostToDevice,stream));
  ForwardGreedyImpl(cache,rnn,ScalarEmbedding(embed),decode,params,ids,position,workspace,answer,slot,hidden,vocab,false,nullptr);
  int next=-1;
  CheckCUDA(cudaMemcpyAsync(&next,ptr<int32_t>(answer),sizeof(int),cudaMemcpyDeviceToHost,stream));
  CheckCUDA(cudaStreamSynchronize(stream));
  return next;
}

// Same paired graph and commit as forward_pair; only the Disco payload changes.
int64_t DecodePairTokensSlots(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                              tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                              Tensor ids, Tensor workspace, Tensor answer, int hidden_size,
                              int active_vocab, int token0, int token1, int first) {
  const auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  TVM_FFI_ICHECK(token0 >= 0 && token0 < active_vocab && token1 >= 0 && token1 < active_vocab);
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] == 2 && SameType(ids->dtype, kInt32) &&
                 ids->device.device_type == kDLCUDA && ids->device.device_id == device.device_id &&
                 ids.IsContiguous());
  DeviceAPI::Get(device)->SetDevice(device);
  const auto stream = static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
  const int32_t input[2] = {token0, token1};
  CheckCUDA(cudaMemcpyAsync(ptr<int32_t>(ids), input, sizeof(input), cudaMemcpyHostToDevice, stream));
  ForwardPairSlots(cache, rnn, ScalarEmbedding(embed), decode, params, ids, workspace, answer, hidden_size, active_vocab, first);
  int32_t next[2] = {-1, -1};
  CheckCUDA(cudaMemcpyAsync(next, ptr<int32_t>(answer), sizeof(next), cudaMemcpyDeviceToHost, stream));
  CheckCUDA(cudaStreamSynchronize(stream));
  // Slot 0 occupies the low word. Never shift a negative reduction sentinel.
  for (int32_t token : next) {
    if (token < 0 || token >= active_vocab) return -1;
  }
  return (int64_t{next[1]} << 32) | next[0];
}

int64_t DecodePairTokens(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                         tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                         Tensor ids, Tensor workspace, Tensor answer, int hidden_size,
                         int active_vocab, int token0, int token1) {
  return DecodePairTokensSlots(cache, rnn, embed, decode, params, ids, workspace, answer,
                               hidden_size, active_vocab, token0, token1, 0);
}

Tensor DecodeGreedyBlock(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                         tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                         Tensor seed, Tensor spare_position, Tensor workspace, Tensor trajectory,
                         int slot, int hidden_size, int active_vocab, int steps) {
  using tvm::ffi::Shape;
  TVM_FFI_ICHECK(steps > 0 && steps <= 128 && trajectory.IsContiguous() &&
                 trajectory->ndim == 1 && trajectory->shape[0] == steps &&
                 SameType(trajectory->dtype, kInt32) && seed->ndim == 1 && seed->shape[0] == 1 &&
                 SameType(seed->dtype, kInt32));
  for (int i = 0; i < steps; ++i) {
    Tensor output = trajectory.CreateView(Shape{1}, kInt32,
                                          static_cast<uint64_t>(i) * sizeof(int32_t));
    // No provisional rows and no batching: the next seed is the current
    // greedy result. Computations execute in order on the same worker stream.
    ForwardGreedyImpl(cache, rnn, embed, decode, params, seed, spare_position, workspace, output,
                       slot, hidden_size, active_vocab, false, ptr<int32_t>(seed));
  }
  return trajectory;
}

Tensor ForwardGreedyWithPLE(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                            tvm::ffi::Function forward, tvm::ffi::Array<tvm::ffi::Any> params,
                            Tensor ids, Tensor last_position, Tensor workspace, Tensor answer,
                            Tensor ple, String hex, int slot, int hidden_size, int active_vocab) {
  constexpr int kPLEBytes = 4096;
  auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] == 1 && ple.IsContiguous() &&
                 ple->device.device_type == kDLCUDA && ple->device.device_id == device.device_id &&
                 SameType(ple->dtype, kFloat16) && ple->ndim == 3 && ple->shape[0] == 1 &&
                 ple->shape[1] == 1 && ple->shape[2] == 2048 && hex.size() == 2 * kPLEBytes);
  auto nibble = [](char ch) {
    if ('0' <= ch && ch <= '9') return ch - '0';
    TVM_FFI_ICHECK('a' <= ch && ch <= 'f') << "invalid internal PLE payload";
    return ch - 'a' + 10;
  };
  std::array<uint8_t, kPLEBytes> decoded;
  const char* payload = hex.data();
  for (int i = 0; i < kPLEBytes; ++i) {
    decoded[i] = static_cast<uint8_t>((nibble(payload[2 * i]) << 4) | nibble(payload[2 * i + 1]));
  }
  // The controller completed the file read/validation before starting either
  // rank. Upload before embedding/layer 0; there is no mid-model D2H wait.
  ple.CopyFromBytes(decoded.data(), decoded.size());
  return ForwardGreedyImpl(cache, rnn, embed, forward, params, ids, last_position, workspace,
                           answer, slot, hidden_size, active_vocab, false, nullptr, &ple);
}

Tensor ForwardRankGreedy(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                          tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                          Tensor ids, Tensor last_position, Tensor workspace, Tensor answer,
                          int slot, int hidden_size, int active_vocab) {
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] == 1);
  return ForwardGreedyImpl(cache, rnn, embed, decode, params, ids, last_position, workspace,
                           answer, slot, hidden_size, active_vocab, false, nullptr, nullptr, true);
}

TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::GlobalDef()
      .def("mlc.qwen4_long_cache.image", [](LongCache self, int slot, int first_patch, Tensor image) {
        self.mutable_object()->Image(slot, first_patch, image);
      })
      .def("mlc.qwen4_long_cache.written", [](LongCache self, int slot) { return self->Written(slot); })
      .def("mlc.qwen4_long_cache.host_prefix",
           [](LongCache self, ObjectRef rnn, int slot, int length, int64_t handle, bool load) {
             return self.mutable_object()->Prefix(rnn, slot, length, handle, load);
           })
      .def("mlc.qwen4_long_cache.drop_prefix", [](LongCache self, int64_t handle) {
        return self.mutable_object()->DropPrefix(handle);
      })
      .def("mlc.qwen4_long_cache.forward_greedy", ForwardGreedy)
      .def("mlc.qwen4_long_cache.decode_token", DecodeToken)
      .def("mlc.qwen4_long_cache.forward_batch_subset", ForwardBatchSubset)
      .def("mlc.qwen4_long_cache.forward_batch_local8", ForwardBatchLocal8)
      .def("mlc.qwen4_long_cache.forward_batch", ForwardBatch)
      .def("mlc.qwen4_long_cache.batch56_runs", [](LongCache self) { return self->Batch56Runs(); })
      .def("mlc.qwen4_long_cache.forward_pair", ForwardPair)
      .def("mlc.qwen4_long_cache.forward_pair_slots", ForwardPairSlots)
      .def("mlc.qwen4_long_cache.decode_pair_tokens", DecodePairTokens)
      .def("mlc.qwen4_long_cache.decode_pair_tokens_slots", DecodePairTokensSlots)
      .def("mlc.qwen4_long_cache.rr8_mapped_bytes",
           [](LongCache self, int slot) { return self->MappedBytes(slot); })
      .def("mlc.qwen4_long_cache.rr8_rnn_bytes",
           [](LongCache self, ObjectRef rnn) { return self->RecurrentBytes(rnn); })
      .def("mlc.qwen4_long_cache.decode8_count", [](LongCache self,bool seals) {
        return self->Decode8Count(seals);
      })
      .def("mlc.qwen4_long_cache.slot_count", [](LongCache self) { return self->SlotCount(); })
      .def("mlc.qwen4_long_cache.forward_greedy_with_ple", ForwardGreedyWithPLE)
      .def("mlc.qwen4_long_cache.forward_rank_greedy", ForwardRankGreedy)
      .def("mlc.qwen4_long_cache.decode_greedy_block", DecodeGreedyBlock)
      .def("mlc.qwen4_long_cache.cuda_profiler", [](bool start) {
        auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
        DeviceAPI::Get(device)->StreamSync(device, nullptr);
        CheckCUDA(start ? cudaProfilerStart() : cudaProfilerStop());
      })
      .def("vm.builtin.mlc_qwen4_long_cache_create",
           [](int layers, int slots, int context, int max_append, double theta, int rotary,
              int budget, double eps, String format) -> LongCache {
             auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
             return LongCache(tvm::ffi::make_object<LongCacheObj>(
                 worker->default_device, layers, slots, context, max_append, theta, rotary,
                 budget, eps, format));
           })
      .def("mlc.qwen4_long_cache.begin",
           [](LongCache self, int slot, int rows, bool provisional) {
             self.mutable_object()->Begin(slot, rows, provisional);
           })
      .def("mlc.qwen4_long_cache.end", [](LongCache self) { self.mutable_object()->End(); })
      .def("mlc.qwen4_long_cache.accept",
           [](LongCache self, int keep) { self.mutable_object()->Accept(keep); })
      .def("mlc.qwen4_long_cache.abort", [](LongCache self) { self.mutable_object()->Abort(); })
      .def("mlc.qwen4_long_cache.reset",
           [](LongCache self, int slot) { self.mutable_object()->Reset(slot); })
      .def("mlc.qwen4_long_cache.release",
           [](LongCache self) { self.mutable_object()->Release(); })
      .def("mlc.qwen4_long_cache.length",
           [](LongCache self, int slot) { return self->Length(slot); })
      .def("mlc.qwen4_long_cache.available",
           [](LongCache self, int slot) { return self->Available(slot); })
      .def("mlc.qwen4_long_cache.indexed54_hits",
           [](LongCache self, int first) { return self->Indexed54Hits(first); })
      .def("mlc.qwen4_long_cache.pair51_runs", [](LongCache self) {return self->Pair51Runs();})
      .def("mlc.qwen4_long_cache.prep49_runs", [](LongCache self) { return self->Prep49Runs(); })
      .def("mlc.qwen4_long_cache.dual_runs", [](LongCache self) { return self->DualRuns(); })
      .def("mlc.qwen4_long_cache.qsa_tp2_calls",
           [](LongCache self, bool witnessed) { return self->Tp2QsaCalls(witnessed); })
      .def("mlc.qwen4_long_cache.qsa_selection_counts", []() {
        unsigned counts[2]{};
        const auto err = read_qsa_selection_counts(counts);
        if (err != cudaSuccess) {
          TVM_FFI_LOG_AND_THROW(RuntimeError) << cudaGetErrorString(err);
        }
        return int64_t((uint64_t(counts[1]) << 32) | counts[0]);
      })
      .def("mlc.qwen4_long_cache.resident_bytes",
           [](LongCache self, int slot) { return self->ResidentBytes(slot); })
      .def("mlc.qwen4_long_cache.free_bytes", []() -> int64_t {
        const auto dev = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
        DeviceAPI::Get(dev)->SetDevice(dev);
        size_t free, total;
        CheckCUDA(cudaMemGetInfo(&free, &total));
        return static_cast<int64_t>(free);
      })
      .def("mlc.qwen4_long_cache.rollback",
           [](LongCache self, int slot, int count) { self.mutable_object()->Rollback(slot, count); })
      .def("vm.builtin.mlc_qwen4_long_attention",
           [](LongCache self, int layer, Tensor q, Tensor k, Tensor v, Tensor iq, Tensor ik,
              Tensor kw, Tensor out) { self.mutable_object()->Run(layer, q, k, v, iq, ik, kw, out); });
}
}  // namespace
}  // namespace mlc::llm
#endif  // MLC_QWEN4_VOLTA_QSA
