// SPDX-License-Identifier: Apache-2.0
#ifdef MLC_QWEN4_VOLTA_QSA
#include "gdn_front.h"
#include "compact8.h"
#include <cstdint>
extern "C" int64_t gguf_mhc47_calls();
extern "C" int64_t score48_calls();
extern "C" int64_t score50_calls();
extern "C" int64_t radix50_calls();
extern "C" int64_t gather50_calls();
extern "C" int64_t gdn48_calls();
#include "gdn_prefill.h"
#include "gdn_qkv.h"
#include "gdn_serial_pipe.h"
#include "gguf_blas_group.h"
#include "gguf_blas_prefill.h"
#include "gguf_decode_fast.h"
#include "gguf_dispatch.h"
#include "embed_layout.h"
#include "gguf_exact_group.h"
#include "gguf_exact_q8.h"
#include "gguf_exact_tiled.h"
#include "gguf_kernels.h"
#include "gguf_prefill.h"
#include "gguf_prefill_precise.h"
#include "gguf_routed_decode.h"
#include "greedy_reduce.h"
#include "mhc_mix_fast.h"
#include "mhc_mix50.h"
#include "moe_down_fast.h"
#include "moe_wmma_v2.h"
#include "q8_direct_v2.h"
#include "q8fast.h"
#include "route_pair.h"
#include "router_topk.h"
#include "tp2_exchange.h"
#include "../sealkv/deep_tp.h"
#include "mhc_pair.h"
#include "push_q8.h"
#include "shared.h"

#ifdef __linux__
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#endif

#include <tvm/ffi/container/array.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/disco/disco_worker.h>
#include <tvm/runtime/tensor.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <unordered_map>
#include <vector>

namespace mlc::llm::gguf_native {
cudaError_t dense8_raw(const __half*,const uint8_t*,const int32_t*,int,__half*,cudaStream_t);
cudaError_t unpack_blocks8(const uint8_t*,uint8_t*,int,cudaStream_t);
cudaError_t dense8_bf(const __half*,const uint8_t*,const int32_t*,int,__half*,cudaStream_t);
cudaError_t launch_parallel_down(const __half*,const int*,const uint8_t*,const int*,const __half*,
                                const uint8_t*,const int*,__half*,__half*,cudaStream_t);
cudaError_t launch_parallel_down_pair(const __half*,const int*,const uint8_t*,const int*,const __half*,
                                     const uint8_t*,const int*,__half*,__half*,cudaStream_t);
cudaError_t launch_parallel(const __half*,const __half*,const uint8_t*,const int32_t*,__half*,__half*,cudaStream_t);
cudaError_t launch_parallel_pair(const __half*,const __half*,const uint8_t*,const int32_t*,__half*,__half*,cudaStream_t);
cudaError_t gate_pp(const __half*,const __half*,__half*,int,cudaStream_t);
cudaError_t router_weights(const __half*,int,__half*,int32_t*,cudaStream_t);
cudaError_t gdn_tail(const float*,const __half*,const __half*,__half*,int,cudaStream_t);
cudaError_t gdn_front56(const __half* input, const __half* weight, __half* storage,
                        const int32_t* seq, const int32_t* hist, const float* log_a, const float* dt,
                        __half* q, __half* k, __half* v, __half* z, float* gate, float* beta,
                        int history, cudaStream_t stream, int batch);
cudaError_t gdn_tail56(const float* x, const __half* scale, const __half* z, __half* out,
                       int batch, cudaStream_t stream);
cudaError_t moe_tail(const __half*,const __half*,const __half*,const __half*,const __half*,__half*,int,cudaStream_t,bool);
cudaError_t tp2_write(void*,int,const __half*,const __half*,const __half*,__half*,uint32_t*,int,cudaStream_t,bool);
cudaError_t route_two(const __half*, const int32_t*, const uint8_t*, const int32_t*, __half*, cudaStream_t);
cudaError_t down_two(const __half*, const int32_t*, const uint8_t*, const int32_t*, __half*, cudaStream_t);
cudaError_t route56(const __half*,const int*,const uint8_t*,const int*,__half*,cudaStream_t,int);
cudaError_t gate56(const __half*,const __half*,const uint8_t*,const int*,__half*,__half*,cudaStream_t,int);
cudaError_t down56(const __half*,const int*,const uint8_t*,const int*,const __half*,const uint8_t*,
                   const int*,__half*,__half*,cudaStream_t,int);
cudaError_t mhc_down56(const __half*,const uint8_t*,const int*,int,__half*,__half*,cudaStream_t,int);
cudaError_t pair_q8(const __half*, const uint8_t*, int, __half*, cudaStream_t);
cudaError_t expand_q8(const uint8_t*, int, __half*, cudaStream_t);
cudaError_t pair_exchange(void*,int,const void*,void*,uint32_t*,cudaStream_t);
namespace {
using tvm::runtime::DeviceAPI;
using tvm::runtime::Tensor;

template <typename T>
T* Data(const Tensor& t) {
  return reinterpret_cast<T*>(static_cast<char*>(t->data) + t->byte_offset);
}

const int32_t* Columns(const Tensor& columns) {
  return all_columns_identity ? nullptr : Data<int32_t>(columns);
}

bool EnableTensorCorePrefill() {
  static const bool enabled = [] {
    const char* mode = std::getenv("MLC_NATIVE_WMMA_PREFILL");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  return enabled;
}

// Hybrid dispatch threshold (rows). 0 keeps the dispatchers exclusive. With a
// positive value and the exact tiling enabled, tiles below the threshold keep
// the same-order kernels (short prompts and chat increments stay bit-identical
// to the reference) and only larger tiles take the tensor-core/cuBLAS path.
int TensorCoreMinRows() {
  static const int rows = [] {
    const char* mode = std::getenv("MLC_NATIVE_TC_MIN_ROWS");
    return mode ? std::max(16, std::atoi(mode)) : 0;
  }();
  return rows;
}

// Select independently so short expert buckets can stay on the baseline even
// for long prompts. Never combine the exact and approximate dispatchers.
bool ExactTiled(bool grouped) {
  static const int mode = [] {
    const char* value = std::getenv("MLC_NATIVE_EXACT_TILED");
    if (!value || std::strcmp(value, "0") == 0) return 0;
    if (std::strcmp(value, "dense") == 0) return 1;
    if (std::strcmp(value, "group") == 0) return 2;
    TVM_FFI_ICHECK_EQ(std::strcmp(value, "1"), 0) << "unknown MLC_NATIVE_EXACT_TILED";
    return 3;
  }();
  return (mode & (grouped ? 2 : 1)) != 0;
}

bool EnablePrecisePrefill() {
  static const bool enabled = [] {
    const char* mode = std::getenv("MLC_NATIVE_PRECISE_PREFILL");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  return enabled;
}

const char* NativeDecodeMode() {
  static const char* mode = std::getenv("MLC_NATIVE_DECODE_FAST");
  return mode;
}

void Launch(cudaError_t code);

// Exact Q8_0 SoA of the vocabulary shard, optional GDN inputs or mHC down.
// Other graph entry points still use the untouched original packed bytes.
bool RepackedDecode(Tensor x, Tensor packed, Tensor rows, Tensor out, int n, int k,
                    cudaStream_t stream) {
  static const bool disabled = [] {
    const char* mode = std::getenv("MLC_NATIVE_DISABLE_REPACK");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  if (disabled) return false;
  static const bool head = [] {
    const char* mode = std::getenv("MLC_NATIVE_Q8_HEAD_SOA");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  static const bool mhc = [] {
    const char* mode = std::getenv("MLC_NATIVE_Q8_MHC_SOA");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  const bool dense = NativeDecodeMode() && std::strcmp(NativeDecodeMode(), "qwen4-dense") == 0;
  const bool gdn = dense && n == 6176 && k == 2048 && packed->shape[0] == 13438976;
  if (!gdn && !(head && n == 124160 && k == 2048) && !(mhc && (n == 256 || n == 260) && k == 8192)) {
    return false;
  }
  struct Entry {
    Tensor original;
    Tensor descriptors;
    Tensor soa;
    cudaStream_t stream;
  };
  static thread_local std::unordered_map<const uint8_t*, Entry> cache;
  static thread_local std::size_t reserved = 0;
  const std::size_t budget = (dense ? 672 : 512) * 1024 * 1024ULL;
  const uint8_t* key = Data<uint8_t>(packed);
  const auto bytes = decode_fast_q8_repack_size(n, k);
  auto it = cache.find(key);
  if (it == cache.end()) {
    // Allocation and the one-time repack cannot run during graph capture.
    // Bound process-lifetime cache ownership, including when loading a new model.
    cudaStreamCaptureStatus capture;
    Launch(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone || !bytes || reserved > budget || bytes > budget - reserved) return false;
    std::size_t free, total;
    Launch(cudaMemGetInfo(&free, &total));
    if (free < bytes + 768 * 1024 * 1024ULL) return false;
    auto soa = Tensor::Empty({static_cast<int64_t>(bytes)}, DLDataType{kDLUInt, 8, 1}, packed->device);
    Launch(decode_fast_q8_repack(key, Data<int32_t>(rows), n, k, Data<uint8_t>(soa), bytes, stream));
    it = cache.emplace(key, Entry{packed, rows, soa, stream}).first;
    reserved += bytes;
  }
  const auto& entry = it->second;
  if (entry.stream != stream || Data<int32_t>(entry.descriptors) != Data<int32_t>(rows)) return false;
  Launch(decode_fast_repacked(Data<__half>(x), key, Data<int32_t>(rows), n, k,
                              Data<uint8_t>(entry.soa), bytes, Data<__half>(out), stream));
  return true;
}

bool EnableBlasPrefill() {
  static const bool enabled = [] {
    const char* mode = std::getenv("MLC_NATIVE_BLAS_PREFILL");
    return mode && std::strcmp(mode, "1") == 0;
  }();
  return enabled;
}

int BlasGroupTile() {
  static const int tile = [] {
    const char* mode = std::getenv("MLC_NATIVE_BLAS_GROUP");
    if (!mode) return 0;
    if (std::strcmp(mode, "16") == 0) return 16;
    if (std::strcmp(mode, "32") == 0 || std::strcmp(mode, "1") == 0) return 32;
    if (std::strcmp(mode, "64") == 0) return 64;
    return 0;
  }();
  return tile;
}

class BlasPrefill {
 public:
  static constexpr std::size_t kDenseScratchBytes = 32 * 1024 * 1024;
  static constexpr std::size_t kGroupScratchBytes = 640 * 1024 * 1024;

  bool Ready(cudaStream_t stream, DLDevice device, bool grouped = false) {
    const auto reserve = grouped ? kGroupScratchBytes : kDenseScratchBytes;
    if (!handle_) {
      stream_ = stream;
      device_ = device;
      auto status = cublasCreate(&handle_);
      TVM_FFI_ICHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "create native prefill handle";
      status = gguf_blas_prefill_configure(handle_, stream);
      TVM_FFI_ICHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "configure native prefill handle";
      workspace_ = Tensor::Empty({static_cast<int64_t>(reserve)}, DLDataType{kDLUInt, 8, 1}, device);
      capacity_ = reserve;
    }
    return stream == stream_ && device.device_id == device_.device_id;
  }

  void Run(const Tensor& x, const Tensor& packed, const Tensor& rows, const Tensor& columns,
           int m, int n, int k, Tensor out) {
    const auto status = gguf_blas_prefill_linear(
        handle_, Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows), Columns(columns),
        m, n, k, Data<__half>(out), Data<uint8_t>(workspace_), capacity_);
    TVM_FFI_ICHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "native cuBLAS prefill failed";
  }

  void FromPlane(const Tensor& x, const uint8_t* q, Tensor out, int m, int n) {
    TVM_FFI_ICHECK(2ULL * n * 2048 <= capacity_);
    auto* tmp = Data<__half>(workspace_);
    Launch(expand_q8(q,n,tmp,stream_));
    const float a=1.f,b=0.f;
    TVM_FFI_ICHECK_EQ(cublasGemmEx(handle_,CUBLAS_OP_T,CUBLAS_OP_N,n,m,2048,&a,tmp,CUDA_R_16F,2048,
                                  Data<__half>(x),CUDA_R_16F,2048,&b,Data<__half>(out),CUDA_R_16F,n,
                                  CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),CUBLAS_STATUS_SUCCESS);
  }

  void RunGroup(const Tensor& x, const Tensor& indptr, const Tensor& packed, const Tensor& rows,
                const Tensor& columns, int m, int e, int n, int k, int tile, Tensor out) {
    const auto status = gguf_blas_group(
        handle_, Data<__half>(x), Data<int32_t>(indptr), Data<uint8_t>(packed),
        Data<int32_t>(rows), Columns(columns), m, e, n, k, tile, Data<__half>(out),
        Data<uint8_t>(workspace_), capacity_);
    TVM_FFI_ICHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "native grouped cuBLAS prefill failed";
  }

  ~BlasPrefill() {
    if (handle_) {
      // This state is owned by a Disco worker thread, not shared across rank streams.
      // The worker may already be tearing down; destructors must not throw.
      cudaSetDevice(device_.device_id);
      cudaStreamSynchronize(stream_);
      cublasDestroy(handle_);
    }
  }

 private:
  cublasHandle_t handle_ = nullptr;
  cudaStream_t stream_ = nullptr;
  DLDevice device_{kDLCUDA, 0};
  Tensor workspace_;
  std::size_t capacity_ = 0;
};

int Extent(const Tensor& tensor, int dim) {
  TVM_FFI_ICHECK(dim < tensor->ndim && tensor->shape[dim] > 0 &&
                 tensor->shape[dim] <= std::numeric_limits<int>::max());
  return static_cast<int>(tensor->shape[dim]);
}

void Type(const Tensor& tensor, int code, int bits) {
  TVM_FFI_ICHECK(tensor.IsContiguous() && tensor->dtype.code == code &&
                 tensor->dtype.bits == bits && tensor->dtype.lanes == 1);
}

cudaStream_t GetStream(const Tensor& packed, std::initializer_list<const Tensor*> tensors) {
  auto device = packed->device;
  TVM_FFI_ICHECK(device.device_type == kDLCUDA);
  for (auto* t : tensors) {
    TVM_FFI_ICHECK((*t)->device.device_type == kDLCUDA && (*t)->device.device_id == device.device_id);
  }
  auto* api = DeviceAPI::Get(device);
  api->SetDevice(device);
  return static_cast<cudaStream_t>(api->GetCurrentStream(device));
}

void CheckPacked(const Tensor& packed, const Tensor& rows, const Tensor& columns, int64_t n, int k) {
  Type(packed, kDLUInt, 8);
  Type(rows, kDLInt, 32);
  Type(columns, kDLInt, 32);
  TVM_FFI_ICHECK(packed->ndim == 1 && packed->shape[0] > 0 && rows->ndim == 2 &&
                 rows->shape[0] == n && rows->shape[1] == 2 && columns->ndim == 1 &&
                 columns->shape[0] == k);
}

void Launch(cudaError_t code) { TVM_FFI_ICHECK_EQ(code, cudaSuccess) << cudaGetErrorString(code); }

// Keep each device tensor alive for the entire graph lifetime. In compact
// mode its address stays fixed and only the byte layout changes, before
// first use and after the synchronized teardown of graph closures.
struct PlaneEntry {
  Tensor original, descriptors;
  int n;
  size_t offset;
};
struct PlaneCache {
  Tensor slab;
  std::unordered_map<const uint8_t*, PlaneEntry> entries;
  size_t cursor = 0, logical_limit = 0;
  bool compact = false;
  cudaStream_t owner = nullptr;
};
thread_local PlaneCache planes;

int PlaneOpen(int64_t bytes) {
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1);
  TVM_FFI_ICHECK(bytes > 0 && bytes <= (600LL << 20) && !planes.slab.defined());
  auto dev = worker->default_device;
  DeviceAPI::Get(dev)->SetDevice(dev);
  size_t free, total;
  Launch(cudaMemGetInfo(&free, &total));
  if (free < static_cast<size_t>(bytes) + (290ULL << 20)) return 0;
  planes.slab = Tensor::Empty({bytes}, DLDataType{kDLUInt, 8, 1}, dev);
  return 1;
}

int PlaneOpenCompact8(int64_t logical_bytes) {
  TVM_FFI_ICHECK(logical_bytes>=2176LL*2048 && logical_bytes<=(600LL<<20));
  if (!PlaneOpen(kCompact8Scratch)) return 0;
  const auto dev=planes.slab->device;
  planes.owner=static_cast<cudaStream_t>(DeviceAPI::Get(dev)->GetCurrentStream(dev));
  planes.logical_limit=logical_bytes;
  planes.compact=true;
  return 1;
}

// These synchronous host copies only run before graph capture or during
// teardown. At most two temporary host buffers of one LM-head shard each.
// No host mapping of model files is modified or used as an output.
void Rearrange8(Tensor packed,int n,bool unpack) {
  TVM_FFI_ICHECK(n==124160 || n==6176 || n==2048);
  const size_t bytes=size_t(n)*2176;
  TVM_FFI_ICHECK(packed->ndim==1 && packed->shape[0]==bytes && planes.compact);
  auto stream=GetStream(packed,{&planes.slab});
  TVM_FFI_ICHECK(stream==planes.owner);
  cudaStreamCaptureStatus capture;
  Launch(cudaStreamIsCapturing(stream,&capture));
  TVM_FFI_ICHECK(capture==cudaStreamCaptureStatusNone);
  std::vector<uint8_t> source(bytes),converted(bytes);
  packed.CopyToBytes(source.data(),bytes);
  TransposeBlocks8(source.data(),converted.data(),size_t(n)*64,unpack);
  packed.CopyFromBytes(converted.data(),bytes);
  Launch(cudaStreamSynchronize(stream));
}

void InsertCompact8(Tensor packed,Tensor rows,int n) {
  auto* key=Data<uint8_t>(packed);
  const auto p=reinterpret_cast<uintptr_t>(key);
  TVM_FFI_ICHECK(!(p&7));
  const size_t bytes=size_t(n)*2176;
  for (const auto& item:planes.entries) {
    const auto q=reinterpret_cast<uintptr_t>(item.first);
    TVM_FFI_ICHECK(p>q ? p-q>=size_t(item.second.n)*2176 : q-p>=bytes);
  }
  Rearrange8(packed,n,false);
  TVM_FFI_ICHECK(planes.entries.emplace(key,PlaneEntry{packed,rows,n,0}).second);
}

int PrepareHead(Tensor packed, Tensor rows, Tensor columns) {
  constexpr int n=124160, k=2048;
  CheckPacked(packed, rows, columns, n, k);
  auto bytes=decode_fast_q8_repack_size(n,k);
  TVM_FFI_ICHECK(!Columns(columns) && planes.slab.defined() && !planes.cursor &&
      bytes==packed->shape[0] && (planes.compact || bytes<=planes.slab->shape[0]) && planes.entries.empty());
  auto stream=GetStream(packed,{&rows,&columns,&planes.slab});
  std::vector<int32_t> desc(2*n);
  rows.CopyToBytes(desc.data(),desc.size()*sizeof(int32_t));
  for (int i=0;i<n;++i) TVM_FFI_ICHECK(desc[2*i]==i*2176 && desc[2*i+1]==kQ8_0);
  auto* key=Data<uint8_t>(packed);
  if (planes.compact) {
    InsertCompact8(packed,rows,n);
    return n;
  }
  auto* dst=Data<uint8_t>(planes.slab);
  Launch(decode_fast_q8_repack(key,Data<int32_t>(rows),n,k,dst,bytes,stream));
  Launch(cudaMemcpyAsync(key,dst,bytes,cudaMemcpyDeviceToDevice,stream));
  Launch(cudaStreamSynchronize(stream));
  planes.entries.emplace(key, PlaneEntry{packed,rows,n,0});
  return n;
}

int PreparePlane(Tensor packed, Tensor rows, Tensor columns) {
  const int n = Extent(rows, 0), k = Extent(columns, 0);
  CheckPacked(packed, rows, columns, n, k);
  TVM_FFI_ICHECK(planes.slab.defined() && k == 2048 && (n == 6176 || n == 2048));
  if (Columns(columns)) return 0;
  const size_t bytes = decode_fast_q8_repack_size(n, k);
  TVM_FFI_ICHECK(bytes && static_cast<size_t>(packed->shape[0]) == bytes &&
                 planes.cursor + bytes <= (planes.compact ? planes.logical_limit : static_cast<size_t>(planes.slab->shape[0])));
  auto stream = GetStream(packed, {&rows, &columns, &planes.slab});
  cudaStreamCaptureStatus capture;
  Launch(cudaStreamIsCapturing(stream, &capture));
  TVM_FFI_ICHECK_EQ(capture, cudaStreamCaptureStatusNone);
  // A matching byte count alone does not guarantee a homogeneous Q8_0 matrix.
  std::vector<int32_t> descriptors(2 * n);
  rows.CopyToBytes(descriptors.data(), descriptors.size() * sizeof(int32_t));
  for (int i = 0; i < n; ++i) {
    if (descriptors[2 * i] != i * 2176 || descriptors[2 * i + 1] != kQ8_0) return 0;
  }
  auto* key = Data<uint8_t>(packed);
  if (planes.compact) {
    InsertCompact8(packed,rows,n);
    planes.cursor+=bytes;
    return n;
  }
  auto* dst = Data<uint8_t>(planes.slab) + planes.cursor;
  Launch(decode_fast_q8_repack(key, Data<int32_t>(rows), n, k, dst, bytes, stream));
  TVM_FFI_ICHECK(planes.entries.emplace(key, PlaneEntry{packed, rows, n, planes.cursor}).second);
  planes.cursor += bytes;
  return n;
}

int PlaneClose() {
  if (planes.slab.defined()) {
    auto dev = planes.slab->device;
    auto* api = DeviceAPI::Get(dev);
    api->SetDevice(dev);
    api->StreamSync(dev, api->GetCurrentStream(dev));
    if (planes.compact) {
      for (const auto& item:planes.entries) Rearrange8(item.second.original,item.second.n,true);
    }
    planes = PlaneCache{};
  }
  return 1;
}

bool DecodePlane(const Tensor& x, const Tensor& packed, const Tensor& rows, const Tensor& out,
                 int n, cudaStream_t stream) {
  if (planes.entries.empty() || (reinterpret_cast<uintptr_t>(Data<__half>(x)) & 7)) return false;
  auto it = planes.entries.find(Data<uint8_t>(packed));
  if (it == planes.entries.end()) return false;
  const auto& p = it->second;
  TVM_FFI_ICHECK(p.n == n && Data<int32_t>(rows) == Data<int32_t>(p.descriptors));
  // The immutable packed address is valid on the VM's capture stream.
  // Only the writable unpack workspace is restricted to the preparation stream.
  auto* buf = (n == 124160 || planes.compact) ? Data<uint8_t>(packed) : Data<uint8_t>(planes.slab) + p.offset;
  if (x->shape[0] > 2) {
    Launch(push_q8(Data<__half>(x),buf,n,Extent(x,0),Data<__half>(out),stream,0));
    return true;
  }
  static const int modes[6] = {
    std::getenv("MV_SINGLE_2048") ? std::atoi(std::getenv("MV_SINGLE_2048")) : 0,
    std::getenv("MV_SINGLE_6176") ? std::atoi(std::getenv("MV_SINGLE_6176")) : 0,
    std::getenv("MV_SINGLE_HEAD") ? std::atoi(std::getenv("MV_SINGLE_HEAD")) : 0,
    std::getenv("MV_PAIR_2048") ? std::atoi(std::getenv("MV_PAIR_2048")) : 0,
    std::getenv("MV_PAIR_6176") ? std::atoi(std::getenv("MV_PAIR_6176")) : 0,
    std::getenv("MV_PAIR_HEAD") ? std::atoi(std::getenv("MV_PAIR_HEAD")) : 0
  };
  const int mode = modes[3*(x->shape[0]-1) + (n==2048 ? 0 : n==6176 ? 1 : 2)];
  if (mode) Launch(push_q8(Data<__half>(x),buf,n,Extent(x,0),Data<__half>(out),stream,mode));
  else if (x->shape[0] == 2) Launch(pair_q8(Data<__half>(x),buf,n,Data<__half>(out),stream));
  else Launch(q8fast(Data<__half>(x),buf,n,2048,Data<__half>(out),stream));
  return true;
}

void Linear(Tensor x, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
  Type(x, kDLFloat, 16);
  Type(out, kDLFloat, 16);
  int m = Extent(x, 0), k = Extent(x, 1), n = Extent(out, 1);
  TVM_FFI_ICHECK(x->ndim == 2 && out->ndim == 2 && out->shape[0] == m);
  CheckPacked(packed, rows, columns, n, k);
  auto stream = GetStream(packed, {&x, &rows, &columns, &out});
  if (m <= 128 && k == 2048 && !Columns(columns) && DecodePlane(x, packed, rows, out, n, stream)) return;
  if (n==124160 && k==2048) TVM_FFI_ICHECK(!planes.entries.count(Data<uint8_t>(packed)));
  // Share the regular cuBLAS workspace with compact prefill. A nonstandard
  // tail is unpacked losslessly on the same stream for the existing kernels.
  static thread_local BlasPrefill blas;
  if (planes.compact && k==2048 && (n==6176 || n==2048)) {
    auto it=planes.entries.find(Data<uint8_t>(packed));
    if (it!=planes.entries.end()) {
      TVM_FFI_ICHECK(!Columns(columns) && it->second.n==n && stream==planes.owner &&
          packed->shape[0]==n*2176 && Data<int32_t>(rows)==Data<int32_t>(it->second.descriptors));
      const int tc=TensorCoreMinRows();
      if(m==512 && (!tc || m>=tc) && EnableBlasPrefill() && !EnablePrecisePrefill() &&
         gguf_blas_prefill_scratch_bytes(n,k)<=BlasPrefill::kDenseScratchBytes &&
         blas.Ready(stream,x->device)) {
        blas.FromPlane(x,Data<uint8_t>(packed),out,m,n);
        return;
      }
      Launch(unpack_blocks8(Data<uint8_t>(packed),Data<uint8_t>(planes.slab),n,stream));
      packed=planes.slab.CreateView({2176LL*n},packed->dtype);
    }
  }
  static const bool raw8=[] {
    const auto* s=std::getenv("MLC_DECODE8_DENSE");
    return !s || std::strcmp(s,"0");
  }();
  if (raw8 && m==8 && k==2048 && (n==640 || n==8192 || n==2048) &&
      !Columns(columns) && packed->shape[0]==4096LL*n && !(uintptr_t(Data<__half>(x))&3) &&
      !(uintptr_t(Data<uint8_t>(packed))&3) && !(uintptr_t(Data<int32_t>(rows))&7)) {
    Launch(dense8_bf(Data<__half>(x),Data<uint8_t>(packed),Data<int32_t>(rows),n,
                    Data<__half>(out),stream));
    return;
  }
  if (raw8 && m==8 && k==2048 && (n==2048 || n==4608 || n==6176 || n==8192 || n==124160) &&
      !Columns(columns) && packed->shape[0]==2176LL*n && !(uintptr_t(Data<__half>(x))&3) &&
      !(uintptr_t(Data<uint8_t>(packed))&1) && !(uintptr_t(Data<int32_t>(rows))&7)) {
    Launch(dense8_raw(Data<__half>(x),Data<uint8_t>(packed),Data<int32_t>(rows),n,
                      Data<__half>(out),stream));
    return;
  }
  // The unrepacked Q8 attention input and 16-bit indexer can reuse each
  // weight for both tokens. Validate row descriptors in the kernel as well:
  // byte count alone does not establish the GGML type or alignment.
  static const bool twin = [] {
    const char* value = std::getenv("MV_TWIN_DENSE");
    return value && std::strcmp(value, "1") == 0;
  }();
  static const bool ple = [] {
    const char* value = std::getenv("MV_TWIN_PLE");
    return value && std::strcmp(value, "1") == 0;
  }();
  if (twin && k == 2048 && !Columns(columns) &&
      ((m == 2 && n == 4608 && packed->shape[0] == 2176 * n) ||
       (m <= 2 && (n == 640 || (ple && (n == 8192 || n == 2048))) && packed->shape[0] == 4096 * n)) &&
      !((uintptr_t(Data<__half>(x)) | uintptr_t(Data<int32_t>(rows)) | uintptr_t(Data<uint8_t>(packed))) & 7)) {
    Launch(dense_short(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows), m, n,
                       Data<__half>(out), stream));
    return;
  }
  if (m==2) {
    for(int i=0;i<2;++i) Linear(x.CreateView({1,k},x->dtype,2ULL*i*k),packed,rows,columns,
                               out.CreateView({1,n},out->dtype,2ULL*i*n));
    return;
  }
  if (m == 1 && !Columns(columns) && RepackedDecode(x, packed, rows, out, n, k, stream)) return;
  const char* decode_mode = NativeDecodeMode();
  if (m == 1 && !Columns(columns) && decode_mode && k % 32 == 0) {
    DecodeFastMode mode = DecodeFastMode::kExact;
    bool supported = true;
    if (std::strcmp(decode_mode, "qwen4-dense") == 0) {
      // Match the eight-matrix rotating benchmark. The byte length is only
      // a dispatch hint: decode_fast checks every descriptor on the GPU.
      const bool q8_size = packed->shape[0] == static_cast<int64_t>(n) * (k / 32) * 34;
      static const bool direct = [] {
        const char* opt = std::getenv("MLC_NATIVE_Q8_DIRECT");
        return opt && std::strcmp(opt, "1") == 0;
      }();
      if (direct && q8_size && k == 2048 &&
          (n == 512 || n == 2048 || n == 4608 || n == 6176 || n == 124160)) {
        // Selected on SM70 with rotating weight buffers. Preserve the 32
        // scalar chains even on the subwarp routes, with no SoA allocation.
        const auto schedule = n == 512 ? Q8DirectMode::kStaged8 :
                              n == 2048 ? Q8DirectMode::kPair16 :
                              n == 6176 ? Q8DirectMode::kShuffle4 : Q8DirectMode::kPair8;
        const int threads = n == 512 ? 256 : (n == 2048 || n == 4608) ? 64 : 128;
        Launch(q8_direct_v2(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                            n, k, Data<__half>(out), stream, schedule, threads));
        return;
      }
      if (q8_size && k == 2048 && n == 512) mode = DecodeFastMode::kExactWarp;
      else if (q8_size && ((k == 2048 && (n == 2048 || n == 4608 || n == 6176 || n == 124160)) ||
                          (k == 256 && n == 2048))) mode = DecodeFastMode::kExactPair;
      else supported = false;
    } else if (std::strcmp(decode_mode, "qwen4") == 0) {
      // The measured mixed GDN input projection prefers warp, while the
      // large Q8_0 vocabulary shard benefits from coalesced pair loads.
      if (n == 6176 && k == 2048) mode = DecodeFastMode::kExactWarp;
      else if (n == 124160 && k == 2048) mode = DecodeFastMode::kExactPair;
      else supported = false;
    } else if (std::strcmp(decode_mode, "pair") == 0) mode = DecodeFastMode::kExactPair;
    else if (std::strcmp(decode_mode, "warp") == 0) mode = DecodeFastMode::kExactWarp;
    else if (std::strcmp(decode_mode, "exact") != 0 && std::strcmp(decode_mode, "1") != 0) supported = false;
    if (supported) {
      Launch(decode_fast(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows), n, k,
                         Data<__half>(out), stream, mode));
      return;
    }
  }
  const int tc_min_rows = TensorCoreMinRows();
  if (m >= 16 && ExactTiled(false) && (!tc_min_rows || m < tc_min_rows)) {
    static const bool tall = [] {
      const char* mode = std::getenv("MLC_NATIVE_EXACT_Q8");
      return mode && std::strcmp(mode, "tall") == 0;
    }();
    if (tall && !Columns(columns) && k % 256 == 0 &&
        packed->shape[0] == static_cast<int64_t>(n) * (k / 32) * 34) {
      Launch(linear_exact_q8(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows), nullptr,
                             m, n, k, Data<__half>(out), stream, ExactQ8Mode::kTall));
      return;
    }
    static const bool dense_fast = [] {
      const char* mode = std::getenv("MLC_NATIVE_DENSE_FAST");
      return mode && std::strcmp(mode, "1") == 0;
    }();
    if (dense_fast) {
      // Same mixed-row 32x16x256 schedule as the grouped experts, with a
      // single virtual expert. Bitwise-identical to the tiling below on every
      // tested row format; small M, gathers and unaligned views fall back.
      Launch(linear_exact_fast(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                               Columns(columns), m, n, k, Data<__half>(out), stream));
      return;
    }
    Launch(linear_exact_tiled(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                              Columns(columns), m, n, k, Data<__half>(out), stream));
    return;
  }
  if (m >= 16 && EnablePrecisePrefill()) {
    Launch(linear_prefill_precise(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                                  Columns(columns), m, n, k, Data<__half>(out), stream));
    return;
  }
  if (m >= 128 && (!tc_min_rows || m >= tc_min_rows) && (k % 8) == 0 && EnableBlasPrefill() &&
      gguf_blas_prefill_scratch_bytes(n, k) <= BlasPrefill::kDenseScratchBytes) {
    if (blas.Ready(stream, x->device)) {
      static const bool fast=std::getenv("MLC_NEXT_EXPAND") && std::atoi(std::getenv("MLC_NEXT_EXPAND"))==1;
      if(fast && k==2048 && m==512 && (n==6176 || n==2048)) {
        auto it=planes.entries.find(Data<uint8_t>(packed));
        if(it!=planes.entries.end()) {
          TVM_FFI_ICHECK(it->second.n==n && Data<int32_t>(rows)==Data<int32_t>(it->second.descriptors));
          blas.FromPlane(x,Data<uint8_t>(planes.slab)+it->second.offset,out,m,n);
          return;
        }
      }
      blas.Run(x, packed, rows, columns, m, n, k, out);
      return;
    }
  }
  auto projection = (m >= 16 && (!tc_min_rows || m >= tc_min_rows) && EnableTensorCorePrefill())
                       ? linear_prefill : linear;
  Launch(projection(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                    Columns(columns), m, n, k, Data<__half>(out), stream));
}

void Embedding(Tensor ids, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
  Type(ids, kDLInt, 32);
  Type(out, kDLFloat, 16);
  int m = Extent(ids, 0), k = Extent(out, 1), n = Extent(rows, 0);
  TVM_FFI_ICHECK(ids->ndim == 1 && out->ndim == 2 && out->shape[0] == m);
  CheckPacked(packed, rows, columns, n, k);
  auto stream = GetStream(packed, {&ids, &rows, &columns, &out});
  Launch(embedding(Data<int32_t>(ids), Data<uint8_t>(packed), Data<int32_t>(rows),
                   Columns(columns), m, n, k, Data<__half>(out), stream));
}

tvm::ffi::Array<Tensor> GdnFront(Tensor input, Tensor weight, Tensor storage, Tensor seq, Tensor hist,
                                 Tensor a, Tensor dt, Tensor q, Tensor k, Tensor v, Tensor z,
                                 Tensor gate, Tensor beta) {
  const int b = Extent(seq,0);
  TVM_FFI_ICHECK(b <= 128 && storage->ndim == 4 && storage->shape[0] >= b);
  if (b > 2) {
    TVM_FFI_ICHECK(seq->ndim == 1 && hist->ndim == 1 && hist->shape[0] == b);
    TVM_FFI_ICHECK(input->ndim == 3 && input->shape[0] == b && input->shape[1] == 1 &&
                   input->shape[2] == 6176);
    for (const auto* row : {&q, &k, &v}) {
      TVM_FFI_ICHECK((*row)->ndim == 4 && (*row)->shape[0] == b && (*row)->shape[1] == 1 &&
                     (*row)->shape[2] == (row == &v ? 16 : 8) && (*row)->shape[3] == 128);
    }
    for (const auto* row : {&z, &gate, &beta}) {
      TVM_FFI_ICHECK((*row)->ndim == 3 && (*row)->shape[0] == b && (*row)->shape[1] == 1 &&
                     (*row)->shape[2] == (row == &z ? 2048 : 16));
    }
  }
  for (auto* t : {&input, &weight, &storage, &q, &k, &v, &z}) Type(*t, kDLFloat, 16);
  for (auto* t : {&a, &dt, &gate, &beta}) {
    Type(*t, kDLFloat, 32);
    TVM_FFI_ICHECK_EQ(t->Shape().Product(), (t==&gate || t==&beta) ? 16*b : 16);
  }
  for (auto* t : {&seq, &hist}) {
    Type(*t, kDLInt, 32);
    TVM_FFI_ICHECK_EQ(t->Shape().Product(), b);
  }
  TVM_FFI_ICHECK(input.Shape().Product() == 6176*b && weight->ndim == 3 &&
                 weight->shape[0] == 4096 && weight->shape[1] == 1 && weight->shape[2] == 4 &&
                 storage->ndim == 4 && storage->shape[0] > 0 && storage->shape[2] == 3 &&
                 storage->shape[3] == 4096 && q.Shape().Product() == 1024*b &&
                 k.Shape().Product() == 1024*b && v.Shape().Product() == 2048*b &&
                 z.Shape().Product() == 2048*b);
  auto stream = GetStream(input, {&weight, &storage, &seq, &hist, &a, &dt, &q, &k, &v, &z, &gate, &beta});
  const auto front = b <= 2 ? gdn_front : gdn_front56;
  Launch(front(Data<__half>(input),Data<__half>(weight),Data<__half>(storage),Data<int32_t>(seq),
                   Data<int32_t>(hist),Data<float>(a),Data<float>(dt),Data<__half>(q),Data<__half>(k),
                   Data<__half>(v),Data<__half>(z),Data<float>(gate),Data<float>(beta),Extent(storage,1),stream,b));
  return {q, k, v, z, gate, beta, storage};
}

template <bool Serial, bool Step = false, bool Chunk = false>
tvm::ffi::Array<Tensor> GdnRun(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta,
                               Tensor state, Tensor seq_slot, Tensor hist_slot, Tensor output) {
  for (const auto* x : {&q, &k, &v}) Type(*x, kDLFloat, 16);
  for (const auto* x : {&gate, &beta, &state}) Type(*x, kDLFloat, 32);
  for (const auto* x : {&seq_slot, &hist_slot}) Type(*x, kDLInt, 32);
  const int b = Extent(q, 0), t = Extent(q, 1), history = Extent(state, 1);
  auto shape4 = [b, t](const Tensor& x, int heads) {
    return x->ndim == 4 && x->shape[0] == b && x->shape[1] == t &&
           x->shape[2] == heads && x->shape[3] == 128;
  };
  auto shape3 = [b, t](const Tensor& x) {
    return x->ndim == 3 && x->shape[0] == b && x->shape[1] == t && x->shape[2] == 16;
  };
  TVM_FFI_ICHECK((b == 1 || (Step && b <= 128 && t == 1)) && t <= 8192 && shape4(q, 8) && shape4(k, 8) &&
                 shape4(v, 16) && shape3(gate) && shape3(beta) &&
                  state->ndim == 5 && state->shape[0] >= b && state->shape[2] == 16 && state->shape[3] == 128 &&
                 state->shape[4] == 128 && seq_slot->ndim == 1 && seq_slot->shape[0] == b &&
                 hist_slot->ndim == 1 && hist_slot->shape[0] == b);
  if constexpr (Step || Chunk) {
    static_assert(Serial);
    Type(output, kDLFloat, 32);
    TVM_FFI_ICHECK((!Step || t == 1) && shape4(output, 16));
  } else {
    output = Tensor::Empty({b, t, 16, 128}, DLDataType{kDLFloat, 32, 1}, state->device);
  }
  auto stream = GetStream(state, {&q, &k, &v, &gate, &beta, &seq_slot, &hist_slot, &output});
  if constexpr (Serial) {
    // Interleave projections but preserve the serial dot order. Unlike the
    // projected approximation below this path never forms a separate Q.K.
    Launch(gdn_serial_pipe(Data<__half>(q), Data<__half>(k), Data<__half>(v), Data<float>(gate),
                           Data<float>(beta), Data<float>(state), Data<int32_t>(seq_slot),
                           Data<int32_t>(hist_slot), b, t, history, Data<float>(output), stream));
    return {output, state};
  }
  // Worker-local scratch is reused only on its owning stream. Keep the
  // recurrent output's allocation visible to the caller via the returned tuple.
  static thread_local Tensor qk;
  static thread_local cudaStream_t qk_stream = stream;
  TVM_FFI_ICHECK_EQ(qk_stream, stream);
  if (!qk.defined()) qk = Tensor::Empty({8192, 8}, DLDataType{kDLFloat, 32, 1}, state->device);
  TVM_FFI_ICHECK_EQ(qk->device.device_id, state->device.device_id);
  Launch(gdn_prefill(Data<__half>(q), Data<__half>(k), Data<__half>(v), Data<float>(gate),
                     Data<float>(beta), Data<float>(state), Data<int32_t>(seq_slot),
                     Data<int32_t>(hist_slot), b, t, history, GdnPrefillHistory::kFinal,
                     GdnPrefillMath::kProjected, Data<float>(qk), Data<float>(output), stream));
  return {output, state};
}

template <bool Serial>
tvm::ffi::Array<Tensor> GdnPrefill(Tensor q, Tensor k, Tensor v, Tensor gate, Tensor beta,
                                   Tensor state, Tensor seq_slot, Tensor hist_slot) {
  return GdnRun<Serial>(q, k, v, gate, beta, state, seq_slot, hist_slot, Tensor());
}

template <bool Group>
void Experts(Tensor x, Tensor routing, int e, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
  Type(x, kDLFloat, 16);
  Type(routing, kDLInt, 32);
  Type(out, kDLFloat, 16);
  int x_rows = Extent(x, 0), k = Extent(x, 1), m = Extent(out, 0), n = Extent(out, 1);
  TVM_FFI_ICHECK(e > 0 && x->ndim == 2 && out->ndim == 2);
  CheckPacked(packed, rows, columns, static_cast<int64_t>(n) * e, k);
  auto stream = GetStream(packed, {&x, &routing, &rows, &columns, &out});
  if constexpr (Group) {
    TVM_FFI_ICHECK(x_rows == m && routing->ndim == 1 && routing->shape[0] == e + 1);
    if (m >= 8LL * e && ExactTiled(true) &&
        (!TensorCoreMinRows() || m < 8LL * TensorCoreMinRows())) {
      static const bool fast = [] {
        const char* mode = std::getenv("MLC_NATIVE_EXACT_GROUP");
        return mode && std::strcmp(mode, "1") == 0;
      }();
      const auto project = fast ? moe_group_exact_fast : moe_group_exact_tiled;
      Launch(project(Data<__half>(x), Data<int32_t>(routing), Data<uint8_t>(packed),
                     Data<int32_t>(rows), Columns(columns), m, e, n, k, Data<__half>(out), stream));
      return;
    }
    const int tile = BlasGroupTile();
    if (tile && m >= 8LL * e && !EnablePrecisePrefill()) {
      const auto bytes = gguf_blas_group_scratch_bytes(m, e, n, k, tile);
      if (bytes > 0 && bytes <= BlasPrefill::kGroupScratchBytes) {
        static thread_local BlasPrefill blas_group;
        if (blas_group.Ready(stream, x->device, true)) {
          blas_group.RunGroup(x, routing, packed, rows, columns, m, e, n, k, tile, out);
          return;
        }
      }
    }
    static const bool wmma_v2 = [] {
      const char* opt = std::getenv("MLC_NATIVE_GROUP_WMMA_V2");
      return opt && std::strcmp(opt, "1") == 0;
    }();
    const auto tensor_project = wmma_v2 ? moe_group_prefill_v2 : moe_group_prefill;
    auto projection = m >= 2LL * e && EnablePrecisePrefill() ? moe_group_prefill_precise
                      : m >= 2LL * e && EnableTensorCorePrefill() ? tensor_project : moe_group;
    Launch(projection(Data<__half>(x), Data<int32_t>(routing), Data<uint8_t>(packed),
                      Data<int32_t>(rows), Columns(columns), m, e, n, k,
                      Data<__half>(out), stream));
  } else {
    if(routing->ndim==2 && routing->shape[0]==2) {
      TVM_FFI_ICHECK(routing->shape[1]==8 && m==16 && x_rows==16 && k==256 && n==2048 && e==256);
      if (!Columns(columns) && !(uintptr_t(Data<int32_t>(rows))&7) && !(uintptr_t(Data<__half>(x))&3)) {
        Launch(down_two(Data<__half>(x),Data<int32_t>(routing),Data<uint8_t>(packed),
                        Data<int32_t>(rows),Data<__half>(out),stream));
        return;
      }
      for(int i=0;i<2;i++) Launch(moe_down_fast(Data<__half>(x)+i*8*k,Data<int32_t>(routing)+8*i,
          Data<uint8_t>(packed),Data<int32_t>(rows),Columns(columns),8,8,e,n,k,Data<__half>(out)+i*8*n,stream));
      return;
    }
    TVM_FFI_ICHECK((x_rows == 1 || x_rows == m) && routing->ndim == 2 &&
                   routing->shape[0] == 1 && routing->shape[1] == m);
    static const bool fast_down = [] {
      const char* opt = std::getenv("MLC_NATIVE_DOWN_PAIR");
      return opt && std::strcmp(opt, "1") == 0;
    }();
    const auto project = fast_down ? moe_down_fast : moe_gemv;
    Launch(project(Data<__half>(x), Data<int32_t>(routing), Data<uint8_t>(packed),
                   Data<int32_t>(rows), Columns(columns), m, x_rows, e, n, k,
                   Data<__half>(out), stream));
  }
}

void MhcDownSilu(Tensor x, Tensor packed, Tensor rows, Tensor columns, Tensor act,
                 tvm::ffi::Optional<Tensor> inject = std::nullopt) {
  Type(x, kDLFloat, 16);
  Type(act, kDLFloat, 16);
  const int b = Extent(x,0);
  if (b>2) {
    TVM_FFI_ICHECK(b<=128 && x->ndim==2 && x->shape[1]==8192 && act->ndim==2 &&
                   act->shape[0]==b && act->shape[1]==256);
    const int n = inject.has_value() ? 260 : 256;
    CheckPacked(packed,rows,columns,n,8192);
    TVM_FFI_ICHECK(!Columns(columns));
    auto stream=GetStream(packed,{&x,&rows,&columns,&act});
    __half* raw=nullptr;
    if (inject.has_value()) {
      const auto& t=inject.value(); Type(t,kDLFloat,16);
      TVM_FFI_ICHECK(t->ndim==2 && t->shape[0]==b && t->shape[1]==4);
      GetStream(packed,{&t}); raw=Data<__half>(t);
    }
    Launch(mhc_down56(Data<__half>(x),Data<uint8_t>(packed),Data<int32_t>(rows),n,
                      Data<__half>(act),raw,stream,b & ~1));
    if (b & 1) Launch(mhc_down_silu(Data<__half>(x)+(b-1)*8192,Data<uint8_t>(packed),
                      Data<int32_t>(rows),nullptr,n,Data<__half>(act)+(b-1)*256,
                      raw ? raw+4*(b-1) : nullptr,stream));
    return;
  }
  if(Extent(x,0)==2) {
    TVM_FFI_ICHECK(x->ndim==2 && x->shape[1]==8192 && act->ndim==2 && act->shape[0]==2 && act->shape[1]==256);
    static const int mode = std::getenv("MV_PAIR_MHC") ? std::atoi(std::getenv("MV_PAIR_MHC")) : 3;
    if (mode & 1) {
      const int n = inject.has_value() ? 260 : 256;
      CheckPacked(packed,rows,columns,n,8192);
      auto stream=GetStream(packed,{&x,&rows,&columns,&act});
      __half* raw=nullptr;
      if (inject.has_value()) {
        const auto& t=inject.value(); Type(t,kDLFloat,16);
        TVM_FFI_ICHECK(t->ndim==2 && t->shape[0]==2 && t->shape[1]==4);
        GetStream(packed,{&t});raw=Data<__half>(t);
      }
      Launch(mhc_pair_down(Data<__half>(x),Data<uint8_t>(packed),Data<int32_t>(rows),Columns(columns),
                           n,Data<__half>(act),raw,stream));
      return;
    }
    for(int i=0;i<2;i++) {
      auto a=x.CreateView({1,8192},x->dtype,16384*i);
      auto y=act.CreateView({1,256},act->dtype,512*i);
      if(inject.has_value()) {
        auto t=inject.value(); Type(t,kDLFloat,16);
        TVM_FFI_ICHECK(t->ndim==2 && t->shape[0]==2 && t->shape[1]==4);
        MhcDownSilu(a,packed,rows,columns,y,t.CreateView({1,4},t->dtype,8*i));
      }else MhcDownSilu(a,packed,rows,columns,y);
    }
    return;
  }
  TVM_FFI_ICHECK(x->ndim == 2 && x->shape[0] == 1 && x->shape[1] == 8192 &&
                 act->ndim == 2 && act->shape[0] == 1 && act->shape[1] == 256);
  const int n = inject.has_value() ? 260 : 256;
  CheckPacked(packed, rows, columns, n, 8192);
  if (inject.has_value()) {
    const auto& raw = inject.value();
    Type(raw, kDLFloat, 16);
    TVM_FFI_ICHECK(raw->ndim == 2 && raw->shape[0] == 1 && raw->shape[1] == 4);
    auto stream = GetStream(packed, {&x, &rows, &columns, &act, &raw});
    Launch(mhc_down_silu(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                          Columns(columns), n, Data<__half>(act), Data<__half>(raw), stream));
  } else {
    auto stream = GetStream(packed, {&x, &rows, &columns, &act});
    Launch(mhc_down_silu(Data<__half>(x), Data<uint8_t>(packed), Data<int32_t>(rows),
                          Columns(columns), n, Data<__half>(act), nullptr, stream));
  }
}

#ifdef __linux__
struct LocalExchange {
  void* host = nullptr;
  void* mapped = nullptr;
  uint32_t* state = nullptr;
  int device = -1;
  int bulk = 0;
  uint32_t generation = 0;
  static constexpr size_t wide_bytes = 128 * (kExchangeBytes / 2);
  // Words 0..7 hold the original TP2 status. Each of the 128 wide
  // lanes needs two more words. Keep the sticky QSA fault separate.
  static constexpr size_t deep_word = 8 + 2 * 128;
  size_t wide_offset = 0;
  size_t bytes = kExchangeBytes;
  size_t deep_offset = 0;
  uint32_t deep_epoch = 0;
  uint32_t* deep_fault = nullptr;
  size_t embed_offset = 0;
  int embed_index = -1;
  Tensor embed_packed, embed_rows, embed_out[2];
  cudaStream_t stream = nullptr;
  bool pinned = false, bound = false;

  void Reset() noexcept {
    if (device >= 0) cudaSetDevice(device);
    if (bound) cudaStreamSynchronize(stream);
    // deep_fault aliases the last word of state.
    wide_offset = deep_offset = deep_epoch = 0;
    deep_fault = nullptr;
    if (state) cudaFree(state);
    if (pinned) cudaHostUnregister(host);
    if (host) munmap(host, bytes);
    embed_offset = 0;
    embed_index = -1;
    embed_packed = embed_rows = embed_out[0] = embed_out[1] = Tensor();
    generation = 0;
    bulk = 0;
    bytes = kExchangeBytes;
    state = nullptr;
    host = mapped = nullptr;
    device = -1;
    stream = nullptr;
    pinned = bound = false;
  }
  ~LocalExchange() { Reset(); }
};
thread_local LocalExchange exchange;

int64_t ExchangeOpen(tvm::ffi::String file) {
  const std::string path(file.data(), file.size()), prefix = "/dev/shm/mlc-qwen4-";
  TVM_FFI_ICHECK(!exchange.host && path.compare(0, prefix.size(), prefix) == 0 &&
                 path.find('/', prefix.size()) == std::string::npos && path.find('\0') == std::string::npos);
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1);
  const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC | O_NOFOLLOW);
  TVM_FFI_ICHECK(fd >= 0);
  const char* mode = std::getenv("MLC_TP2_BULK");
  if (mode && !std::strcmp(mode, "3")) {
    exchange.bulk = mode[0] - '0';
    exchange.bytes = kExchangeBytes + kBulkBytes;
  }
  const auto* direct = std::getenv("MV_DIRECT_EMBED");
  if (direct && !std::strcmp(direct, "1")) {
    exchange.embed_offset = exchange.bytes;
    exchange.bytes += kExchangeBytes;
  }
  // The wide region keeps its original offset in every profile. The
  // optional two-slot prefill exchange is appended after all wide rows.
  exchange.wide_offset = exchange.bytes;
  exchange.bytes += LocalExchange::wide_bytes;
  const char* deep = std::getenv("MLC_QSA_PREFILL_TP2");
  if (deep && (!std::strcmp(deep, "mapped") || !std::strcmp(deep, "mapped-witness"))) {
    exchange.deep_offset = exchange.bytes;
    exchange.bytes += deep_tp::kBytes;
  }
  struct stat st{};
  bool valid = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == geteuid() &&
               (st.st_mode & 0777) == 0600 && st.st_size == static_cast<off_t>(exchange.bytes) && st.st_nlink == 1;
  void* ptr = valid ? mmap(nullptr, exchange.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
  close(fd);
  TVM_FFI_ICHECK(ptr != MAP_FAILED);
  exchange.host = ptr;
  exchange.device = worker->default_device.device_id;
  Launch(cudaSetDevice(exchange.device));
  Launch(cudaHostRegister(ptr, exchange.bytes, cudaHostRegisterMapped));
  exchange.pinned = true;
  Launch(cudaHostGetDevicePointer(&exchange.mapped, ptr, 0));
  const size_t state_bytes = (LocalExchange::deep_word + (exchange.deep_offset ? 1 : 0)) *
                             sizeof(uint32_t);
  Launch(cudaMalloc(reinterpret_cast<void**>(&exchange.state), state_bytes));
  Launch(cudaMemset(exchange.state, 0, state_bytes));
  if (exchange.deep_offset) exchange.deep_fault = exchange.state + LocalExchange::deep_word;
  Launch(cudaDeviceSynchronize());
  return worker->worker_id;
}

int PrepareEmbed(Tensor packed, Tensor rows, Tensor columns, Tensor start, int index) {
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && exchange.state && exchange.embed_offset && exchange.embed_index < 0 &&
                 exchange.device == packed->device.device_id && index >= 0);
  constexpr int n = EmbedLayout::rows;
  CheckPacked(packed, rows, columns, n, 2048);
  Type(start, kDLInt, 32);
  TVM_FFI_ICHECK(start->ndim == 1 && start->shape[0] == 1 && EmbedLayout::possible(packed->shape[0]) &&
                 !Columns(columns));
  GetStream(packed, {&rows, &columns, &start});
  int first;
  start.CopyToBytes(&first, sizeof(first));
  TVM_FFI_ICHECK(first == worker->worker_id * n);
  std::vector<int32_t> desc(2 * n);
  rows.CopyToBytes(desc.data(), desc.size() * sizeof(int32_t));
  TVM_FFI_ICHECK(EmbedLayout::valid(desc.data(), desc.size()*sizeof(int32_t), packed->shape[0]));
  for (int b : {1, 2})
    exchange.embed_out[b-1] = Tensor::Empty({b, 2048}, DLDataType{kDLFloat,16,1}, packed->device);
  exchange.embed_packed = packed;
  exchange.embed_rows = rows;
  exchange.embed_index = index;
  return first;
}

// Only DecodeToken and DecodePairTokens stage the IDs on *both* workers.
// Unlike the VM embedding, this function must not be used for tensor RPCs.
Tensor ScalarEmbed(Tensor ids, tvm::ffi::Array<tvm::ffi::Any> params) {
  const int b = Extent(ids, 0);
  Type(ids, kDLInt, 32);
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && exchange.state && exchange.embed_offset && ids->ndim == 1 && b <= 2 &&
                 exchange.embed_index >= 0 && exchange.embed_index < params.size() &&
                 params[exchange.embed_index].cast<Tensor>().same_as(exchange.embed_packed));
  auto& out = exchange.embed_out[b-1];
  auto stream = GetStream(ids, {&exchange.embed_packed, &exchange.embed_rows, &out});
  TVM_FFI_ICHECK(!exchange.bound || exchange.stream == stream);
  exchange.bound = true;
  exchange.stream = stream;
  auto* result = Data<__half>(out);
  Launch(embedding_shard(Data<int32_t>(ids), Data<uint8_t>(exchange.embed_packed),
                         Data<int32_t>(exchange.embed_rows), b, worker->worker_id, result, stream));
  // Each lane only reads and overwrites its own word. Use separate pages and
  // counters so prefill and the 80 layer exchanges keep their original epochs.
  auto* pages = static_cast<uint8_t*>(exchange.mapped) + exchange.embed_offset;
  Launch((b == 2 ? pair_exchange : tp2_exchange)(pages, worker->worker_id, result, result,
                                                exchange.state + 4, stream));
  return out;
}

void ExchangeBulk(Tensor x, Tensor out) {
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1);
  const int rows = Extent(x, 1);
  for (const auto* t : {&x, &out}) {
    Type(*t, kDLFloat, 16);
    TVM_FFI_ICHECK((*t)->ndim == 3 && (*t)->shape[0] == 1 &&
                   (*t)->shape[1] == rows && (*t)->shape[2] == 2048);
  }
  if (rows != 512 || !exchange.bulk) {
    static const auto reduce = tvm::ffi::Function::GetGlobalRequired("runtime.disco.allreduce");
    reduce(x, tvm::ffi::Shape{0}, true, out);
    return;
  }
  auto stream = GetStream(x, {&out});
  TVM_FFI_ICHECK(exchange.state && exchange.device == x->device.device_id &&
                 (!exchange.bound || stream == exchange.stream));
  exchange.bound = true;
  exchange.stream = stream;
  TVM_FFI_ICHECK(exchange.generation != std::numeric_limits<uint32_t>::max());
  Launch(tp2_bulk(static_cast<uint8_t*>(exchange.mapped) + kExchangeBytes, worker->worker_id,
                  Data<__half>(x), Data<__half>(out), ++exchange.generation, exchange.state + 1,
                  exchange.bulk, stream));
}

void ExchangeSum(Tensor x, Tensor out) {
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1 &&
                 exchange.state && exchange.device == x->device.device_id);
  const int b=Extent(x,0); TVM_FFI_ICHECK(b<=2);
  for (const Tensor* t : {&x, &out}) {
    Type(*t, kDLFloat, 16);
    TVM_FFI_ICHECK((*t)->ndim == 3 && (*t)->shape[0] == b && (*t)->shape[1] == 1 &&
                   (*t)->shape[2] == 2048);
  }
  auto stream = GetStream(x, {&out});
  // TVM warms up on the owner stream and records on a private stream. Only
  // recording may use a second stream: execution and replay remain serialized.
  if (exchange.bound && exchange.stream != stream) {
    cudaStreamCaptureStatus capture;
    Launch(cudaStreamIsCapturing(stream, &capture));
    TVM_FFI_ICHECK_EQ(capture, cudaStreamCaptureStatusActive);
  } else {
    exchange.bound = true;
    exchange.stream = stream;
  }
  Launch((b==2 ? pair_exchange : tp2_exchange)(exchange.mapped, worker->worker_id, Data<__half>(x), Data<__half>(out),
                      exchange.state, stream));
}

void ExchangeWrite(Tensor x, Tensor skip, Tensor raw, Tensor out) {
  auto* worker=tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers==2 && worker->num_groups==1 &&
                 exchange.state && exchange.device==x->device.device_id);
  const int b=Extent(x,0); TVM_FFI_ICHECK(b<=128);
  for (auto* t:{&x,&skip,&raw,&out}) {
    Type(*t,kDLFloat,16);
    TVM_FFI_ICHECK((*t)->ndim==3 && (*t)->shape[0]==b && (*t)->shape[1]==1 &&
                   (*t)->shape[2]==(t==&x ? 2048 : t==&raw ? 4 : 8192));
  }
  auto stream=GetStream(x,{&skip,&raw,&out});
  if(exchange.bound && exchange.stream!=stream) {
    cudaStreamCaptureStatus capture;
    Launch(cudaStreamIsCapturing(stream,&capture));
    TVM_FFI_ICHECK_EQ(capture,cudaStreamCaptureStatusActive);
  } else { exchange.bound=true; exchange.stream=stream; }
  static const bool fma=!std::getenv("MV_WRITE_FMA") || std::atoi(std::getenv("MV_WRITE_FMA"))==1;
  if (b > 2) {
    auto* base = static_cast<uint8_t*>(exchange.mapped) + exchange.wide_offset;
    for (int i=0; i<b; i+=8) {
      Launch(tp2_write(base + i*(kExchangeBytes/2),worker->worker_id,Data<__half>(x)+2048*i,
                       Data<__half>(skip)+8192*i,Data<__half>(raw)+4*i,Data<__half>(out)+8192*i,
                       exchange.state+8+2*i,std::min(8,b-i),stream,fma));
    }
    return;
  }
  Launch(tp2_write(exchange.mapped,worker->worker_id,Data<__half>(x),Data<__half>(skip),Data<__half>(raw),
                   Data<__half>(out),exchange.state,b,stream,fma));
}

int64_t ExchangeStatus() {
  TVM_FFI_ICHECK(exchange.state && exchange.bulk);
  Launch(cudaSetDevice(exchange.device));
  uint32_t fault = 0;
  Launch(cudaMemcpyAsync(&fault, exchange.state + 1, sizeof(fault), cudaMemcpyDeviceToHost, exchange.stream));
  Launch(cudaStreamSynchronize(exchange.stream));
  return fault ? -int64_t(fault) : int64_t(exchange.generation);
}

int64_t ExchangeClose() {
  TVM_FFI_ICHECK(exchange.state);
  Launch(cudaSetDevice(exchange.device));
  Launch(cudaStreamSynchronize(exchange.stream));
  uint32_t status[LocalExchange::deep_word]{};
  Launch(cudaMemcpy(status, exchange.state, sizeof(status), cudaMemcpyDeviceToHost));
  uint32_t deep_error = 0;
  if (exchange.deep_fault) {
    Launch(cudaMemcpy(&deep_error, exchange.deep_fault, sizeof(deep_error), cudaMemcpyDeviceToHost));
  }
  for (int i=0; i<128; ++i) TVM_FFI_ICHECK_EQ(status[9+2*i],0) << "wide TP2 fault row " << i;
  const bool direct = exchange.embed_index >= 0;
  exchange.Reset();
  TVM_FFI_ICHECK(!deep_error) << "mapped QSA failure at epoch " << deep_error;
  TVM_FFI_ICHECK(status[1] == 0) << "TP2 exchange timeout at epoch " << status[1];
  TVM_FFI_ICHECK(status[3]==0);
  TVM_FFI_ICHECK(status[5] == 0 && status[7] == 0);
  if (direct) {
    TVM_FFI_ICHECK(status[4] <= status[0] && status[6] <= status[2]);
  }
  return (static_cast<int64_t>(status[2])<<32) | status[0];
}
#endif

template<bool Gate>
void SharedProjection(Tensor x,Tensor packed,Tensor rows,Tensor cols,Tensor out) {
  constexpr int k=Gate?2048:256, n=Gate?512:2048, width=Gate?256:2048;
  Type(x,kDLFloat,16);Type(out,kDLFloat,16);
  int b=Extent(x,0);
  TVM_FFI_ICHECK(b<=2 && x->ndim==2 && x->shape[1]==k && out->ndim==2 &&
                 out->shape[0]==b && out->shape[1]==width);
  CheckPacked(packed,rows,cols,n,k);
  TVM_FFI_ICHECK(!Columns(cols) && packed->shape[0]==n*(k/32)*34);
  auto stream=GetStream(packed,{&x,&rows,&cols,&out});
  Launch((Gate ? shared_gate : shared_down)(Data<__half>(x),Data<uint8_t>(packed),
      Data<int32_t>(rows),b,Data<__half>(out),stream));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::GlobalDef()
      .def("mlc.gguf_native.planes.open", PlaneOpen)
      .def("mlc.gguf_native.planes.open_compact8", PlaneOpenCompact8)
      .def("mlc.gguf_native.planes.prepare", PreparePlane)
      .def("mlc.next.planes.head", PrepareHead)
      .def("mlc.gguf_native.planes.close", PlaneClose)
      .def("mlc.gguf_native.capture.gdn_tail", [](Tensor x, Tensor scale, Tensor z, Tensor out) {
        Type(x,kDLFloat,32);
        for (auto* t : {&scale,&z,&out}) Type(*t,kDLFloat,16);
        const int b=Extent(x,0);
        TVM_FFI_ICHECK(b<=128 && x->ndim==4 && x->shape[1]==1 && x->shape[2]==16 && x->shape[3]==128 &&
                       scale.Shape().Product()==128 && z.Shape().Product()==2048*b && out.Shape().Product()==2048*b);
        auto stream=GetStream(x,{&scale,&z,&out});
        const auto tail = b <= 2 ? gdn_tail : gdn_tail56;
        Launch(tail(Data<float>(x),Data<__half>(scale),Data<__half>(z),Data<__half>(out),b,stream));
      })
      .def("mlc.gguf_native.capture.router_weights", [](Tensor x, Tensor probs, Tensor ids) {
        Type(x,kDLFloat,16);Type(probs,kDLFloat,16);Type(ids,kDLInt,32);
        const int b=Extent(x,0);
        TVM_FFI_ICHECK(b<=128 && x->ndim==2 && x->shape[1]==256 && probs.Shape().Product()==8*b && ids.Shape().Product()==8*b);
        auto stream=GetStream(x,{&probs,&ids});
        Launch(router_weights(Data<__half>(x),b,Data<__half>(probs),Data<int32_t>(ids),stream));
      })
      .def("mlc.gguf_native.capture.moe_tail", [](Tensor x,Tensor w,Tensor sh,Tensor e,Tensor scores,Tensor out){
        for(auto* t:{&x,&w,&sh,&e,&scores,&out}) Type(*t,kDLFloat,16);
        const int b=Extent(x,0);
        TVM_FFI_ICHECK(b<=128 && x->ndim==2 && x->shape[1]==2048 && w.Shape().Product()==2048 &&
                       sh.Shape().Product()==2048*b && e.Shape().Product()==8*2048*b &&
                       scores.Shape().Product()==8*b && out.Shape().Product()==2048*b);
        auto stream=GetStream(x,{&w,&sh,&e,&scores,&out});
        static const bool fma=!std::getenv("MV_MOE_FMA") || std::atoi(std::getenv("MV_MOE_FMA"))==1;
        Launch(moe_tail(Data<__half>(x),Data<__half>(w),Data<__half>(sh),Data<__half>(e),Data<__half>(scores),
                        Data<__half>(out),b,stream,fma));
      })
      .def("mlc.gguf_native.capture.parallel_gate", [](Tensor x, Tensor w, Tensor packed, Tensor rows, Tensor cols,
                                                        Tensor logits, Tensor act){
        for(auto* t:{&x,&w,&logits,&act}) Type(*t,kDLFloat,16);
        CheckPacked(packed,rows,cols,512,2048);
        const int b = Extent(x, 0);
        TVM_FFI_ICHECK(!Columns(cols) && packed->shape[0]==512*2176 &&
                       w->ndim == 2 && w->shape[0] == 256 && w->shape[1] == 2048 &&
                       b <= 128 && x->ndim == 2 && x->shape[1] == 2048 &&
                       logits->ndim == 2 && logits->shape[0] == b && logits->shape[1] == 256 &&
                       act->ndim == 2 && act->shape[0] == b && act->shape[1] == 256);
        auto st=GetStream(packed,{&x,&w,&rows,&cols,&logits,&act});
        TVM_FFI_ICHECK(!((uintptr_t(Data<__half>(x))|uintptr_t(Data<__half>(w)))&15));
        if (b>2) {
          Launch(gate56(Data<__half>(x),Data<__half>(w),Data<uint8_t>(packed),Data<int32_t>(rows),
                        Data<__half>(logits),Data<__half>(act),st,b));
          return;
        }
        const auto run = b == 2 ? launch_parallel_pair : launch_parallel;
        Launch(run(Data<__half>(x),Data<__half>(w),Data<uint8_t>(packed),Data<int32_t>(rows),
                   Data<__half>(logits),Data<__half>(act),st));
      })
      .def("vm.builtin.mlc_gguf_native_gate_prefill", [](Tensor x,Tensor w,Tensor y){
        for(auto* t:{&x,&w,&y})Type(*t,kDLFloat,16);
        int m=Extent(x,0);
        TVM_FFI_ICHECK(x->ndim==2 && x->shape[1]==2048 && w.Shape().Product()==256*2048 && y.Shape().Product()==m*256);
        TVM_FFI_ICHECK(!((uintptr_t(Data<__half>(x))|uintptr_t(Data<__half>(w))|uintptr_t(Data<__half>(y)))&31));
        Launch(gate_pp(Data<__half>(x),Data<__half>(w),Data<__half>(y),m,GetStream(x,{&w,&y})));
      })
      .def("mlc.gguf_native.capture.parallel_down", [](Tensor x, Tensor ids, Tensor packed, Tensor rows, Tensor cols,
                                                       Tensor sx, Tensor sw, Tensor sr, Tensor sc, Tensor y, Tensor sy){
        Type(ids,kDLInt,32);
        for(auto* t:{&x,&sx,&y,&sy}) Type(*t,kDLFloat,16);
        CheckPacked(packed,rows,cols,256*2048,256);
        CheckPacked(sw,sr,sc,2048,256);
        const int b = Extent(ids, 0);
        TVM_FFI_ICHECK(!Columns(cols) && !Columns(sc) && sw.Shape().Product()==2048*272 &&
                       b <= 128 && ids->ndim == 2 && ids->shape[1] == 8 &&
                       x->ndim == 2 && x->shape[0] == b*8 && x->shape[1] == 256 &&
                       sx->ndim == 2 && sx->shape[0] == b && sx->shape[1] == 256 &&
                       y->ndim == 2 && y->shape[0] == b*8 && y->shape[1] == 2048 &&
                       sy->ndim == 2 && sy->shape[0] == b && sy->shape[1] == 2048);
        auto st=GetStream(packed,{&x,&ids,&rows,&cols,&sx,&sw,&sr,&sc,&y,&sy});
        TVM_FFI_ICHECK(!((uintptr_t(Data<int32_t>(rows))|uintptr_t(Data<int32_t>(sr)))&7) &&
                       !(uintptr_t(Data<__half>(x))&3));
        if (b>2) {
          Launch(down56(Data<__half>(x),Data<int>(ids),Data<uint8_t>(packed),Data<int>(rows),
                Data<__half>(sx),Data<uint8_t>(sw),Data<int>(sr),Data<__half>(y),Data<__half>(sy),st,b));
          return;
        }
        const auto run = b == 2 ? launch_parallel_down_pair : launch_parallel_down;
        Launch(run(Data<__half>(x),Data<int>(ids),Data<uint8_t>(packed),Data<int>(rows),
              Data<__half>(sx),Data<uint8_t>(sw),Data<int>(sr),Data<__half>(y),Data<__half>(sy),st));
      })
      .def("mlc.gguf_native.capture.shared_gate", SharedProjection<true>)
      .def("mlc.gguf_native.capture.shared_down", SharedProjection<false>)
      .def("mlc.gguf_native.capture.gdn_front", GdnFront)
      .def("mlc.gguf_native.capture.gdn_qkv", [](Tensor x, Tensor q, Tensor k, Tensor v) {
        for (const auto* t : {&x, &q, &k, &v}) Type(*t, kDLFloat, 16);
        TVM_FFI_ICHECK(x->ndim == 3 && x->shape[0] == 1 && x->shape[1] == 1 && x->shape[2] == 4096);
        for (const auto* t : {&q, &k, &v}) {
          TVM_FFI_ICHECK((*t)->ndim == 4 && (*t)->shape[0] == 1 && (*t)->shape[1] == 1 &&
                         (*t)->shape[2] == (t == &v ? 16 : 8) && (*t)->shape[3] == 128);
        }
        auto s = GetStream(x, {&q, &k, &v});
        Launch(gdn_qkv(Data<__half>(x), Data<__half>(q), Data<__half>(k), Data<__half>(v), s));
      })
#ifdef __linux__
      .def("mlc.qwen4.mhc47_calls", [] { return gguf_mhc47_calls(); })
      .def("mlc.qwen4.score48_calls", [] { return score48_calls(); })
      .def("mlc.qwen4.score50_calls", [] { return score50_calls(); })
      .def("mlc.qwen4.radix50_calls", [] { return radix50_calls(); })
      .def("mlc.qwen4.gather50_calls", [] { return gather50_calls(); })
      .def("mlc.qwen4.gdn48_calls", [] { return gdn48_calls(); })
      .def("mlc.qwen4.tp2_exchange.open", ExchangeOpen)
      .def("mlc.qwen4.tp2_exchange.prepare_embed", PrepareEmbed)
      .def("mlc.qwen4.tp2_exchange.scalar_embed", ScalarEmbed)
      .def("mlc.qwen4.tp2_exchange.status", ExchangeStatus)
      .def("mlc.qwen4.tp2_exchange.wide_lane_epochs", [](int lane) -> int64_t {
        TVM_FFI_ICHECK(exchange.bound && exchange.state && lane>=0 && lane<128);
        Launch(cudaSetDevice(exchange.device));
        Launch(cudaStreamSynchronize(exchange.stream));
        uint32_t counts[2];
        Launch(cudaMemcpy(counts, exchange.state+8+2*lane, sizeof(counts), cudaMemcpyDeviceToHost));
        TVM_FFI_ICHECK_EQ(counts[1], 0) << "wide TP2 fault in physical lane " << lane;
        return counts[0];
      })
      .def("mlc.qwen4.tp2_exchange.wide_epochs", [](int b) -> int64_t {
        TVM_FFI_ICHECK(exchange.bound && exchange.state && b>=3 && b<=128);
        Launch(cudaSetDevice(exchange.device));
        Launch(cudaStreamSynchronize(exchange.stream));
        uint32_t counts[256];
        Launch(cudaMemcpy(counts, exchange.state+8, sizeof(counts), cudaMemcpyDeviceToHost));
        for (int i=0;i<128;++i) {
          TVM_FFI_ICHECK_EQ(counts[2*i+1],0) << "wide TP2 fault row " << i;
          TVM_FFI_ICHECK_EQ(counts[2*i],i<b ? counts[0] : 0u);
        }
        return counts[0];
      })
      .def("mlc.qwen4.tp2_exchange.close", ExchangeClose)
      .def("vm.builtin.mlc_qwen4_tp2_bulk", ExchangeBulk)
      .def("mlc.gguf_native.capture.tp2_sum", ExchangeSum)
      .def("mlc.gguf_native.capture.tp2_write", ExchangeWrite)
      .def("vm.builtin.mlc_gguf_native_tp2_sum", ExchangeSum)
#endif
      .def("vm.builtin.mlc_gguf_native_routed_swiglu",
           [](Tensor x, Tensor route, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
             Type(x, kDLFloat, 16);
             Type(route, kDLInt, 32);
             int b=Extent(x,0); TVM_FFI_ICHECK(b<=128);
             Type(out, kDLFloat, 16);
             TVM_FFI_ICHECK(x->ndim == 2 && x->shape[0] == b && x->shape[1] == 2048 &&
                            route->ndim == 2 && route->shape[0] == b && route->shape[1] == 8 &&
                            out->ndim == 2 && out->shape[0] == 8*b && out->shape[1] == 256);
             CheckPacked(packed, rows, columns, 256 * 512, 2048);
             const auto stream = GetStream(packed, {&x, &route, &rows, &columns, &out});
             static const bool pair = [] {
               const char* opt = std::getenv("MLC_NATIVE_ROUTE_PAIR");
               return opt && std::strcmp(opt, "1") == 0;
             }();
             if (b>2) {
                TVM_FFI_ICHECK(!Columns(columns) && !(uintptr_t(Data<__half>(x))&7) &&
                               !(uintptr_t(Data<int32_t>(rows))&7));
                Launch(route56(Data<__half>(x),Data<int32_t>(route),Data<uint8_t>(packed),
                               Data<int32_t>(rows),Data<__half>(out),stream,b));
                return;
              }
              if (b==2 && !Columns(columns) && !(uintptr_t(Data<__half>(x))&7) && !(uintptr_t(Data<int32_t>(rows))&7)) {
                Launch(route_two(Data<__half>(x),Data<int32_t>(route),Data<uint8_t>(packed),
                                 Data<int32_t>(rows),Data<__half>(out),stream));
                return;
              }
              const auto project = pair ? route_pair : moe_gate_up_swiglu;
             for(int i=0;i<b;++i) Launch(project(Data<__half>(x)+2048*i, Data<int32_t>(route)+8*i, Data<uint8_t>(packed),
                            Data<int32_t>(rows), Columns(columns), Data<__half>(out)+2048*i, stream));
           })
      .def("vm.builtin.mlc_gguf_native_mhc_up_mix",
           [](Tensor act, Tensor normed, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
             for (const auto* x : {&act, &normed, &out}) Type(*x, kDLFloat, 16);
             const int b=Extent(act,0); TVM_FFI_ICHECK(b<=128);
              const auto shape = [b](const Tensor& x, int n) {
               return x->ndim == 2 && x->shape[0] == b && x->shape[1] == n;
             };
             TVM_FFI_ICHECK(shape(act, 256) && shape(normed, 8192) && shape(out, 2048));
             CheckPacked(packed, rows, columns, 8192, 256);
             auto stream = GetStream(packed, {&act, &normed, &rows, &columns, &out});
             static const bool vector_mix = [] {
               const char* opt = std::getenv("MLC_NATIVE_MIX_VECTOR");
               return opt && std::strcmp(opt, "1") == 0;
             }();
             static const int mode = std::getenv("MV_PAIR_MHC") ? std::atoi(std::getenv("MV_PAIR_MHC")) : 3;
              static const int mix50_single = mix50_option("MLC_NATIVE_MIX50_SINGLE");
              static const int mix50_pair = mix50_option("MLC_NATIVE_MIX50_PAIR");
              const int mix50_v = b == 1 ? (vector_mix ? mix50_single : 0)
                                          : ((mode & 2) ? mix50_pair : 0);
              if (mix50_v && mix50_accept(b, mix50_v, Data<__half>(act), Data<uint8_t>(packed),
                                            packed->shape[0], Data<int32_t>(rows), Columns(columns))) {
                Launch(mhc_mix50(b, mix50_v, Data<__half>(act), Data<__half>(normed),
                                 Data<uint8_t>(packed), packed->shape[0], Data<int32_t>(rows),
                                 Columns(columns), Data<__half>(out), stream));
                return;
              }
              if (b==2 && (mode & 2)) {
                Launch(mhc_pair_up(Data<__half>(act),Data<__half>(normed),Data<uint8_t>(packed),
                                   Data<int32_t>(rows),Columns(columns),Data<__half>(out),stream));
                return;
              }
              const auto mix = vector_mix ? mhc_mix_fast : mhc_up_mix;
             for(int i=0;i<b;++i) Launch(mix(Data<__half>(act)+256*i, Data<__half>(normed)+8192*i, Data<uint8_t>(packed),
                        Data<int32_t>(rows), Columns(columns), Data<__half>(out)+2048*i, stream));
           })
      .def("vm.builtin.mlc_gguf_native_mhc_down_silu",
           [](Tensor x, Tensor packed, Tensor rows, Tensor columns, Tensor act) {
             MhcDownSilu(x, packed, rows, columns, act);
           })
      .def("vm.builtin.mlc_gguf_native_mhc_down_inject_silu",
           [](Tensor x, Tensor packed, Tensor rows, Tensor columns, Tensor act, Tensor inject) {
             MhcDownSilu(x, packed, rows, columns, act, inject);
           })
      .def("vm.builtin.mlc_gguf_native_vocab_top1",
           [](Tensor logits, int active_vocab, Tensor out) {
             Type(logits, kDLFloat, 16);
             Type(out, kDLInt, 32);
             auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
             const int n = Extent(logits, 2);
             TVM_FFI_ICHECK(worker->num_workers == 2 && worker->num_groups == 1 &&
                            logits->ndim == 3 && logits->shape[0] == 1 && logits->shape[1] == 1 &&
                            n <= std::numeric_limits<int>::max() / 2 &&
                            active_vocab > 0 && active_vocab <= 2 * n &&
                            out->ndim == 1 && out->shape[0] == 1);
             const auto stream = GetStream(logits, {&out});
             const int offset = worker->worker_id * n;
             const int count = std::max(0, std::min(n, active_vocab - offset));
             static thread_local Tensor work, local, pairs;
             if (!work.defined()) {
               const DLDataType i32{kDLInt, 32, 1};
               work = Tensor::Empty({kGreedyScratchWords}, i32, logits->device);
               local = Tensor::Empty({2}, i32, logits->device);
               pairs = Tensor::Empty({4}, i32, logits->device);
             }
             TVM_FFI_ICHECK_EQ(work->device.device_id, logits->device.device_id);
             Launch(greedy_local(Data<__half>(logits), count, offset, Data<int32_t>(work),
                                 Data<int32_t>(local), stream));
             static const auto allgather = tvm::ffi::Function::GetGlobalRequired("runtime.disco.allgather");
             allgather(local, true, pairs);
             Launch(greedy_merge_two(Data<int32_t>(pairs), Data<int32_t>(out), stream));
           })
      .def("vm.builtin.mlc_qwen4_gdn_prefill_projected", GdnPrefill<false>)
      .def("vm.builtin.mlc_qwen4_gdn_prefill_serial_pipe", GdnPrefill<true>)
      .def("vm.builtin.mlc_qwen4_gdn_chunk_into", GdnRun<true, false, true>)
      .def("mlc.gguf_native.capture.gdn_step", GdnRun<true, true>)
      .def("vm.builtin.mlc_gguf_native_router_topk",
           [](Tensor logits, Tensor scores, Tensor indices) {
             Type(logits, kDLFloat, 16);
             Type(scores, kDLFloat, 32);
             Type(indices, kDLInt, 32);
             const int m = Extent(logits, 0);
             TVM_FFI_ICHECK(logits->ndim == 2 && logits->shape[1] == 256 &&
                            scores->ndim == 2 && scores->shape[0] == m && scores->shape[1] == 8 &&
                            indices->ndim == 2 && indices->shape[0] == m && indices->shape[1] == 8);
             const auto stream = GetStream(logits, {&scores, &indices});
             Launch(router_topk(Data<__half>(logits), m, Data<float>(scores), Data<int32_t>(indices),
                                stream));
           })
       .def("vm.builtin.mlc_gguf_native_linear", Linear)
      .def("mlc.gguf_native.capture.linear",
           [](Tensor x, Tensor packed, Tensor rows, Tensor columns, Tensor out) {
             TVM_FFI_ICHECK_LE(Extent(x, 0), 128);
             Linear(x, packed, rows, columns, out);
           })
       .def("vm.builtin.mlc_gguf_native_embedding", Embedding)
       .def("vm.builtin.mlc_gguf_native_moe_gemv", Experts<false>)
      .def("mlc.gguf_native.capture.moe_gemv", Experts<false>)
       .def("vm.builtin.mlc_gguf_native_moe_group", Experts<true>);
  // Explicit graph-safe aliases only for stateless singleton kernels. Keep
  // all mailbox operations, dynamic KV accesses and disk lookups outside.
  for (const char* op : {"mhc_down_silu", "mhc_down_inject_silu", "mhc_up_mix",
                         "routed_swiglu", "router_topk"}) {
    tvm::ffi::Function::SetGlobal(std::string("mlc.gguf_native.capture.") + op,
        tvm::ffi::Function::GetGlobalRequired(std::string("vm.builtin.mlc_gguf_native_") + op));
  }
}
}  // namespace

void CheckDeepOwner(int device, int rank, cudaStream_t stream) {
#ifdef __linux__
  auto* worker = tvm::runtime::DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker && worker->num_workers == 2 && worker->num_groups == 1 &&
                 rank == worker->worker_id && unsigned(rank) < 2 &&
                 device == exchange.device && exchange.state && exchange.deep_fault &&
                 exchange.mapped && exchange.deep_offset &&
                 exchange.deep_offset == exchange.wide_offset + LocalExchange::wide_bytes &&
                 exchange.deep_fault == exchange.state + LocalExchange::deep_word &&
                 exchange.bytes == exchange.deep_offset + deep_tp::kBytes &&
                 (!exchange.bound || exchange.stream == stream) &&
                 exchange.deep_epoch < 0x7fffffffu) << "invalid mapped QSA owner, stream or epoch";
  cudaStreamCaptureStatus capture;
  Launch(cudaStreamIsCapturing(stream, &capture));
  TVM_FFI_ICHECK_EQ(capture, cudaStreamCaptureStatusNone);
  exchange.bound = true;
  exchange.stream = stream;
#else
  TVM_FFI_ICHECK(false) << "mapped QSA requires a Linux TP2 exchange";
#endif
}

deep_tp::Ticket DeepTicket(int device, int rank, cudaStream_t stream) {
#ifdef __linux__
  TVM_FFI_ICHECK(exchange.bound && exchange.stream == stream && exchange.device == device &&
                 exchange.deep_epoch < 0x7fffffffu);
  return {static_cast<uint8_t*>(exchange.mapped) + exchange.deep_offset,
          exchange.deep_fault, ++exchange.deep_epoch, rank};
#else
  TVM_FFI_ICHECK(false) << "mapped QSA requires a Linux TP2 exchange";
  return {};
#endif
}
}  // namespace mlc::llm::gguf_native
#endif
