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
constexpr int kMaxBulkAppend = 8192;
constexpr int kImageHidden = 2048;
constexpr int64_t kImageBytes = kImagePatches * kImageHidden * sizeof(__half);

template <typename T>
T* ptr(const Tensor& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t->data) + t->byte_offset);
}

void CheckCUDA(cudaError_t result) {
  TVM_FFI_ICHECK_EQ(result, cudaSuccess) << cudaGetErrorString(result);
}

bool SameType(DLDataType x, DLDataType y) {
  return x.code == y.code && x.bits == y.bits && x.lanes == y.lanes;
}

struct Layer {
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

class LongCacheObj : public Object {
 public:
  LongCacheObj(DLDevice device, int layers, int slots, int context, int max_append,
               float theta, int rotary_dim, int budget, float eps, String format)
      : device_(device), layers_(layers), context_(context), max_append_(max_append),
        theta_(theta), rotary_dim_(rotary_dim), groups_(budget / kIndexGroup), eps_(eps) {
    TVM_FFI_ICHECK(device.device_type == kDLCUDA);
    TVM_FFI_ICHECK(layers > 0 && layers <= 64 && slots > 0 && slots <= 2);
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
    // Long-cache compute scratch is shared by slots and reused across layers;
    // it is bounded by the prefill chunk, not the logical context length.
    DeviceAPI::Get(device_)->SetDevice(device_);
    const char* rope = std::getenv("MLC_VOLTA_ROPE_TABLE");
    if (rotary_dim_ > 0 && rope && std::strcmp(rope, "1") == 0) {
      // Bound memory independently of capacity. Cross-boundary launches use
      // the original FP64 coefficients for the entire tile, never wrap angles.
      const int prefix = std::min(context_, 32768 + 512);
      rope_table_ = Tensor::Empty({prefix, rotary_dim_}, kFloat32, device_);
      CheckCUDA(make_rope_table(ptr<float>(rope_table_), prefix, rotary_dim_, theta_, Stream()));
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
    const char* compact = std::getenv("MLC_SEAL_COMPACT_WORKSPACE");
    const bool compact_workspace = bits_k_ && !mirror_ && compact && std::strcmp(compact, "1") == 0;
    if (bits_k_ && !mirror_ && !compact_workspace) {
      packed_positions_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
      dense_positions_ = Tensor::Empty({tile_append_, stride_}, kInt32, device_);
    }
    const int gather_rows = std::min(max_append, gqa_tile_);
    if (!direct_mirror_) {
      gathered_k_ = Tensor::Empty({gather_rows, stride_, kHeadDim}, kFloat16, device_);
      gathered_v_ = Tensor::Empty({gather_rows, stride_, kHeadDim}, kFloat16, device_);
    }
    select_bytes_ = select_scratch_bytes(std::min(max_append, qsa_tile_), pool_groups_);
    const int64_t work_words = attention_workspace(gather_rows, stride_);
    const int64_t select_words = (select_bytes_ + 3) / 4;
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
    const char* reuse = std::getenv("MLC_SEAL_REUSE_GATHER");
    if (!mirror_ && bits_k_ == 4 && bits_v_ == 4 && reuse && std::strcmp(reuse, "1") == 0) {
      reuse_positions_ = gather_rows * stride_;
      // QSA finishes on the same stream before the split partials start.
      // Reuse its scratch rather than growing the decode working set.
      const size_t per_row = attention_workspace(1, stride_) * sizeof(float);
      reuse_rows_ = std::min<size_t>(tile_append_, select_bytes_ / per_row);
    }
    slots_.resize(slots);
  }

  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("mlc.Qwen4LongCache", LongCacheObj, Object);

  // Only the combined worker entry may open a paired append. Logical slot
  // order is also the row order passed to RNN BeginForward, not a physical
  // RNN storage index. Check BOTH capacities before touching either slot.
  void BeginPair(DLDevice worker) {
    TVM_FFI_ICHECK(worker.device_type == device_.device_type && worker.device_id == device_.device_id);
    TVM_FFI_ICHECK(!reset_mask_ && active_slot_ == -1 && !waiting_accept_ && slots_.size() == 2);
    for (const Slot& slot : slots_) TVM_FFI_ICHECK(!slot.image_aborted && slot.length < context_);
    DeviceAPI::Get(device_)->SetDevice(device_);
    for (Slot& slot : slots_) {
      if (slot.layers.empty()) Allocate(slot);
    }
    active_slot_ = 0;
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
    for (Slot& slot : slots_) Advance(slot, 1);
    ClearActive();
  }

  void Begin(int slot, int rows, bool provisional, bool with_embedding = false) {
    TVM_FFI_ICHECK(!reset_mask_);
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
    TVM_FFI_ICHECK(!paired_);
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
    // Neither length is committed. Require reset of BOTH sequences, including
    // the controller's usual RNN remove/add, before any further append.
    if (paired_) reset_mask_ = 3;
    for (int b = 0; b < (paired_ ? 2 : 1); ++b) {
      Slot& s = slots_[active_slot_ + b];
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
    reset_mask_ &= ~(1 << slot);
    for (Layer& layer : s.layers) layer.sealed_until = kSink;
  }

  void Image(int slot, int first_patch, const Tensor& image) {
    CheckSlot(slot);
    Slot& s = slots_[slot];
    TVM_FFI_ICHECK(!reset_mask_ && active_slot_ == -1 && !waiting_accept_ && !s.image_aborted &&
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
    const int batch = paired_ ? 2 : 1;
    for (int b = 0; b < batch; ++b) {
      Slot& s = slots_[active_slot_ + b];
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
    slots_.clear();
    prefixes_.clear();
    q_rot_ = q_index_rot_ = positions_ = gathered_k_ = gathered_v_ = work_ = select_work_ = Tensor();
    packed_positions_ = dense_positions_ = Tensor();
    seal_table_ = seal_signs_ = rope_table_ = Tensor();
  }

  int Length(int slot) const {
    CheckSlot(slot);
    return slots_[slot].length;
  }

  int Available(int slot) const { return Length(slot) - slots_[slot].rewind_floor; }

  // size: handle=0; save: positive fresh handle; load: existing handle.
  // This ABI is only used by the committed Qwen4-35B TP2 service (history=1).
  int64_t Prefix(const ObjectRef& rnn, int slot, int length, int64_t handle, bool load) {
    using tvm::ffi::Function;
    using tvm::ffi::Shape;
    CheckSlot(slot);
    Slot& s = slots_[slot];
    // Prefix keys contain text IDs, not the projected image or M-RoPE origin.
    if (s.first_patch >= 0 || s.image_aborted) return -1;
    TVM_FFI_ICHECK(!reset_mask_ && active_slot_ == -1 && !waiting_accept_ && !s.layers.empty());
    TVM_FFI_ICHECK(length > 0 && length <= context_ && handle >= 0 && layers_ == 10 &&
                   bits_k_ == 4 && bits_v_ == 4 && !mirror_ && slots_.size() == 2);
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

    struct Range { uint8_t* device; size_t bytes; };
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
      for (const Tensor* t : {&l.packed_k, &l.packed_v, &l.scale_k, &l.scale_v, &l.mean_k, &l.mean_v}) {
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
        TVM_FFI_ICHECK(t->ndim >= 3 && t->shape[0] == 2 && t->shape[1] == 1);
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
    for (const auto& span : spans) {
      if (load) {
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
    TVM_FFI_ICHECK(!reset_mask_ && !slots_[slot].image_aborted && active_slot_ == -1 &&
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
    // Reuse attention scratch on this stream. A batch row changes the slot
    // and tensor offset, never the causal position within another sequence.
    for (int b = 0; b < (paired_ ? 2 : 1); ++b) {
      Slot& slot = slots_[active_slot_ + b];
      int unpacked = kSink;
      const bool reuse = reuse_rows_ > 0 && rows >= 64 &&
                         slot.length + rows <= kSink + reuse_positions_;
      for (int i = 0; i < rows; i += tile_append_) {
        // Only a bulk append can seal rows written by an earlier tile.
        const int offset = b * rows + i;
        RunTile(slot.layers[layer], slot.first_patch, slot.length + i, std::min(rows - i, tile_append_),
                ptr<__half>(q) + offset * kQueryHeads * kHeadDim, ptr<__half>(k) + offset * kHeadDim,
                ptr<__half>(v) + offset * kHeadDim, ptr<__half>(index_q) + offset * kIndexHeads * kIndexDim,
                ptr<__half>(index_k) + offset * kIndexDim, ptr<__half>(index_weight),
                ptr<__half>(out) + offset * kQueryHeads * kHeadDim, stream, reuse ? &unpacked : nullptr);
      }
    }
    CheckCUDA(cudaGetLastError());
    ++layer_cursor_;
  }

 private:
  void RunTile(Layer& st, int first_patch, int start, int rows,
               const __half* q, const __half* k, const __half* v,
               const __half* index_q, const __half* index_k, const __half* index_weight,
               __half* out, cudaStream_t stream, int* unpacked) {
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
    const float* rope = rope_table_.defined() && start + rows <= rope_table_->shape[0]
                            ? ptr<float>(rope_table_) : nullptr;
    prepare_qkv(q, k, v, ptr<__half>(q_rot_),
                ptr<__half>(st.ksink), ptr<__half>(st.vsink), ptr<__half>(st.ktail),
                ptr<__half>(st.vtail), start, rows, tail_capacity_, rotary_dim_, theta_, stream, rope,
                first_patch);
    prepare_index(index_q, index_k, index_weight,
                  ptr<__half>(q_index_rot_), ptr<__half>(st.index_raw), ptr<__half>(st.pool),
                  start, rows, tile_append_ + 16, rotary_dim_, theta_, eps_, stream, rope, first_patch);
    // Every row attends a fixed stride: the top groups plus the incomplete tail, -1 padded.
    const int visible_groups = (start + rows) / kIndexGroup;
    const bool sparse = visible_groups > groups_;
    const int stride = sparse ? stride_ : start + rows;
    if (sparse) {
      const int qsa = unpacked && select_scratch_bytes(rows, visible_groups) <= select_bytes_
                          ? rows : qsa_tile_;
      for (int i = 0; i < rows; i += qsa) {
        const int count = std::min(rows - i, qsa);
        const int last_visible = (start + i + count) / kIndexGroup;
        auto* dest = ptr<int32_t>(positions_) + i * stride;
        if (last_visible <= groups_) {
          make_positions(dest, nullptr, start + i, count, groups_, stride, stream);
        } else {
          CheckCUDA(select_positions(ptr<__half>(q_index_rot_) + i * kIndexHeads * kIndexDim,
                                     ptr<__half>(st.pool), start + i, count, last_visible, groups_,
                                     stride, ptr<void>(select_work_), select_bytes_, dest, stream));
        }
      }
    } else {
      make_positions(ptr<int32_t>(positions_), nullptr, start, rows, groups_, stride, stream);
    }
    const int tile = unpacked ? reuse_rows_ : gqa_tile_;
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
    return {(context_ + kBlock - 1) / kBlock,
            {ptr<uint8_t>(l.packed_k), ptr<__half>(l.scale_k), ptr<__half>(l.mean_k), bits_k_},
            {ptr<uint8_t>(l.packed_v), ptr<__half>(l.scale_v), ptr<__half>(l.mean_v), bits_v_},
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

  void Allocate(Slot& slot) {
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
    TVM_FFI_ICHECK(t->ndim == 4 && t->shape[0] == (paired_ ? 2 : 1) && t->shape[1] == rows &&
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
  bool pair_gather_ = false;
  std::size_t select_bytes_ = 0;
  std::vector<Slot> slots_;
  std::unordered_map<int64_t, HostPrefix> prefixes_;
  int active_slot_ = -1, n_rows_ = 0, layer_cursor_ = 0;
  bool paired_ = false;
  int reset_mask_ = 0;
  bool provisional_ = false, waiting_accept_ = false, mirror_ = false, direct_mirror_ = false;
  Tensor q_rot_, q_index_rot_, positions_, gathered_k_, gathered_v_, work_, select_work_;
  Tensor packed_positions_, dense_positions_;
  Tensor seal_table_, seal_signs_, rope_table_;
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
Tensor ForwardPair(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                   tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                   Tensor ids, Tensor workspace, Tensor answer, int hidden_size, int active_vocab) {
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
  state->BeginPair(device);
  try {
    history(rnn, false);
    // TVM resolves logical ids to physical seq/history slots on each Begin.
    // In particular, after reset the physical rows may be reversed.
    begin(rnn, Shape{0, 1}, Shape{1, 1});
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
int64_t DecodePairTokens(LongCache cache, ObjectRef rnn, tvm::ffi::Function embed,
                         tvm::ffi::Function decode, tvm::ffi::Array<tvm::ffi::Any> params,
                         Tensor ids, Tensor workspace, Tensor answer, int hidden_size,
                         int active_vocab, int token0, int token1) {
  const auto device = tvm::runtime::DiscoWorker::ThreadLocal()->default_device;
  TVM_FFI_ICHECK(token0 >= 0 && token0 < active_vocab && token1 >= 0 && token1 < active_vocab);
  TVM_FFI_ICHECK(ids->ndim == 1 && ids->shape[0] == 2 && SameType(ids->dtype, kInt32) &&
                 ids->device.device_type == kDLCUDA && ids->device.device_id == device.device_id &&
                 ids.IsContiguous());
  DeviceAPI::Get(device)->SetDevice(device);
  const auto stream = static_cast<cudaStream_t>(DeviceAPI::Get(device)->GetCurrentStream(device));
  const int32_t input[2] = {token0, token1};
  CheckCUDA(cudaMemcpyAsync(ptr<int32_t>(ids), input, sizeof(input), cudaMemcpyHostToDevice, stream));
  ForwardPair(cache, rnn, ScalarEmbedding(embed), decode, params, ids, workspace, answer, hidden_size, active_vocab);
  int32_t next[2] = {-1, -1};
  CheckCUDA(cudaMemcpyAsync(next, ptr<int32_t>(answer), sizeof(next), cudaMemcpyDeviceToHost, stream));
  CheckCUDA(cudaStreamSynchronize(stream));
  // Slot 0 occupies the low word. Never shift a negative reduction sentinel.
  for (int32_t token : next) {
    if (token < 0 || token >= active_vocab) return -1;
  }
  return (int64_t{next[1]} << 32) | next[0];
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
      .def("mlc.qwen4_long_cache.forward_pair", ForwardPair)
      .def("mlc.qwen4_long_cache.decode_pair_tokens", DecodePairTokens)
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
