// Modified for Qwen4 Volta: native GGUF and SM70 TP2 integration. See NOTICE.
/*!
 * \file multi_gpu_loader.cc
 * \brief Implementation of a multi-GPU loader with loading-time sharding.
 */
#ifndef MLC_SINGLE_GPU_ONLY
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/extra/json.h>
#include <tvm/ffi/function.h>
#include <tvm/ffi/optional.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/device_api.h>
#include <tvm/runtime/disco/builtin.h>
#include <tvm/runtime/disco/disco_worker.h>
#include <tvm/runtime/vm/tensor_cache_support.h>
#ifdef MLC_QWEN4_VOLTA_QSA
#include <cuda_runtime_api.h>
#endif

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../metadata/model.h"
#include "../support/ple_cache_io.h"
#include "../support/progress_bar.h"
#include "../gguf_native/gguf_dispatch.h"
#include "../gguf_native/embed_layout.h"

namespace mlc {
namespace llm {
namespace multi_gpu {

using tvm::Device;
using tvm::runtime::vm::TensorCacheMetadata;
using namespace tvm::runtime;
using tvm::ffi::Array;
using tvm::ffi::Function;
using tvm::ffi::Optional;
using tvm::ffi::TypedFunction;
using DurationType = std::chrono::microseconds;

class RangeTimer {
 public:
  explicit RangeTimer(DurationType* result)
      : start(std::chrono::high_resolution_clock::now()), result(result) {}

  ~RangeTimer() {
    std::chrono::time_point<std::chrono::high_resolution_clock> end =
        std::chrono::high_resolution_clock::now();  //
    auto duration = end - start;
    (*result) += std::chrono::duration_cast<DurationType>(end - start);
  }

 private:
  std::chrono::time_point<std::chrono::high_resolution_clock> start;
  DurationType* result;
};

class PreprocessorPool {
 public:
  explicit PreprocessorPool(const ModelMetadata& model_metadata, Module vm_module) {
    for (const ModelMetadata::Param& param : model_metadata.params) {
      for (const ModelMetadata::Param::Preproc& preproc : param.preprocs) {
        const std::string& func_name = preproc.func_name;
        if (Function f = vm_module.defined()
                             ? vm_module->GetFunction(func_name, true).value_or(Function(nullptr))
                             : nullptr;
            f != nullptr) {
          preproc_funcs[func_name] = f;
        } else if (const auto f = Function::GetGlobal(func_name); f.has_value()) {
          preproc_funcs[func_name] = *f;
        } else {
          LOG(FATAL) << "ValueError: Undefined function: " << func_name;
        }
      }
    }
  }

  Tensor Apply(Tensor param, const ModelMetadata::Param& param_info) const {
    for (const ModelMetadata::Param::Preproc& preproc : param_info.preprocs) {
      const std::string& func_name = preproc.func_name;
      Tensor param_in = param;
      param = Tensor::Empty(preproc.out_shape, preproc.out_dtype, param->device);
      TVM_FFI_ICHECK(preproc_funcs.count(func_name));
      DLTensor dl_param_in = *param_in.operator->();
      DLTensor dl_param = *param.operator->();
      preproc_funcs.at(func_name)(&dl_param_in, &dl_param);
    }
    return param;
  }

 private:
  std::unordered_map<std::string, TypedFunction<void(DLTensor*, DLTensor*)>> preproc_funcs;
};

struct ParamInfo {
  const TensorCacheMetadata::FileRecord* file;
  const TensorCacheMetadata::FileRecord::ParamRecord* param;
};

Tensor RecvFromGlobalWorker0(Device device, const ModelMetadata::Param& param_info) {
  Shape shape = param_info.preprocs.empty() ? param_info.shape : param_info.preprocs[0].in_shape;
  Tensor result = Tensor::Empty(shape, param_info.dtype, device);
  RecvFromWorker0(result);
  return result;
}

Tensor BroadcastOrShardAndScatter(Tensor param, const ModelMetadata::Param& param_info,
                                  int num_shards, const PreprocessorPool& preprocs) {
  bool needs_sharding = !param_info.preprocs.empty();
  if (!needs_sharding) {
    BroadcastFromWorker0(param, /*in_group=*/true, param);
    return param;
  }
  Device device = param->device;
  Shape shape = param_info.preprocs.back().out_shape;
  DataType dtype = param_info.preprocs.back().out_dtype;
  TVM_FFI_ICHECK(shape.size() >= 1 && shape[0] == num_shards)
      << "ValueError: The first dimension of the output shape must be equal to the "
      << "number of shards, but got: " << shape << " and num_shards = " << num_shards;
  param = preprocs.Apply(param, param_info);
  Tensor result = Tensor::Empty(Shape(shape.begin() + 1, shape.end()), dtype, device);
  ScatterFromWorker0(param, /*in_group=*/true, result);
  return result;
}

Tensor ReceiveBroadcastedOrSharded(Device device, const ModelMetadata::Param& param_info,
                                   int num_shards) {
  bool needs_sharding = !param_info.preprocs.empty();
  Tensor result;
  if (needs_sharding) {
    Shape shape = param_info.preprocs.back().out_shape;
    DataType dtype = param_info.preprocs.back().out_dtype;
    result = Tensor::Empty(Shape(shape.begin() + 1, shape.end()), dtype, device);
    ScatterFromWorker0(std::nullopt, /*in_group=*/true, result);
  } else {
    result = Tensor::Empty(param_info.shape, param_info.dtype, device);
    BroadcastFromWorker0(result, /*in_group=*/true, result);
  }
  return result;
}

std::string FormatDuration(DurationType duration) {
  std::ostringstream os;
  auto float_seconds = std::chrono::duration_cast<std::chrono::duration<float>>(duration).count();
  os << std::fixed << std::setprecision(3) << float_seconds << " s";
  return os.str();
}

Array<Optional<Tensor>> LoadMultiGPU(const std::string& model_path, Module vm_module,
                                     const std::string& model_config_str) {
  DiscoWorker* worker = DiscoWorker::ThreadLocal();
  Device device = worker->default_device;
  int worker_id = worker->worker_id;
  int group_size = worker->num_workers / worker->num_groups;
  int num_shards = group_size;
  int group_id = worker_id / group_size;
  LOG(INFO) << "[Worker #" << worker_id << "] Loading model to device: " << device;
  // Step 0. Initialize metadata and paths
  TensorCacheMetadata tensor_cache_metadata = TensorCacheMetadata::Load(model_path);
  tvm::ffi::json::Value model_config = tvm::ffi::json::Parse(model_config_str);
  ModelMetadata model_metadata =
      ModelMetadata::FromModule(vm_module, model_config.cast<tvm::ffi::json::Object>());
  TVM_FFI_ICHECK_EQ(model_metadata.tensor_parallel_shards, num_shards)
      << "ValueError: The model is compiled using `--tensor-parallel-shards="
      << model_metadata.tensor_parallel_shards
      << "`, but mlc-chat-config.json is configured to use " << num_shards << " GPUs. "
      << "Please set \"tensor_parallel_shards\" in mlc-chat-config.json to "
      << model_metadata.tensor_parallel_shards;
  // Step 1. Extract auxiliary information
  PreprocessorPool preprocs(model_metadata, vm_module);
  std::unordered_map<std::string, ModelMetadata::Param> param_name2info;
  for (const ModelMetadata::Param& param : model_metadata.params) {
    param_name2info[param.name] = param;
  }
  // Step 2. Load, preprocess and shard all the parameters
  std::unordered_map<std::string, Tensor> sharded_params;
  if (worker_id == 0) {
    DurationType time_loading(0);
    DurationType time_preproc(0);
    ProgressBar progress_bar(model_metadata.params.size());
    LOG(INFO) << "Loading parameters...";
    for (const TensorCacheMetadata::FileRecord& record : tensor_cache_metadata.records) {
      Array<Tensor> loaded_params;
      {
        RangeTimer _(&time_loading);
        std::string raw_data_buffer;
        loaded_params = record.Load(device, model_path, &raw_data_buffer);
        DeviceAPI::Get(device)->StreamSync(device, nullptr);
      }
      // For each parameter in the shard file, preprocess and shard it
      for (size_t i = 0; i < record.records.size(); ++i, progress_bar.Progress()) {
        RangeTimer _(&time_preproc);
        const std::string& param_name = record.records[i].name;
        const ModelMetadata::Param& param_info = param_name2info.at(param_name);
        for (int group_id : param_info.pipeline_stages) {
          if (group_id == 0) {
            // Broadcast or shard-scatter this parameter to all workers in worker group 0.
            sharded_params[param_name] =
                BroadcastOrShardAndScatter(loaded_params[i], param_info, num_shards, preprocs);
          } else {
            // Send this parameter to the first worker of the worker group of "group_id",
            // and let that first worker to process this parameter.
            SendToWorker(loaded_params[i], /*receiver_id=*/group_id * group_size);
          }
        }
        DeviceAPI::Get(device)->StreamSync(device, nullptr);
      }
    }
    LOG(INFO) << "Loading done. Time used:" << std::fixed << std::setprecision(3)  //
              << " Loading " << FormatDuration(time_loading) << " Preprocessing "
              << FormatDuration(time_preproc) << ".";
  } else {
    for (const TensorCacheMetadata::FileRecord& record : tensor_cache_metadata.records) {
      for (size_t i = 0; i < record.records.size(); ++i) {
        const std::string& param_name = record.records[i].name;
        const ModelMetadata::Param& param_info = param_name2info.at(param_name);
        if (std::find(param_info.pipeline_stages.begin(), param_info.pipeline_stages.end(),
                      group_id) == param_info.pipeline_stages.end()) {
          // This worker group doesn't need to hold a copy of this parameter.
          continue;
        }

        if (worker_id % group_size == 0) {
          // The worker is the first worker of its worker group (while not the first worker group).
          // Receive the full parameter from the global worker 0.
          Tensor full_param = RecvFromGlobalWorker0(device, param_info);
          // Broadcast or shard-scatter this parameter to all workers in its worker group.
          sharded_params[param_name] =
              BroadcastOrShardAndScatter(full_param, param_info, num_shards, preprocs);
        } else {
          // The worker is not the first worker of its worker group.
          // Receive from the first worker in the its worker group.
          sharded_params[param_name] = ReceiveBroadcastedOrSharded(device, param_info, num_shards);
        }
      }
    }
  }

  // Step 3. Reorder the sharded parameters according to the order in model_metadata
  Array<Optional<Tensor>> shards;
  shards.reserve(model_metadata.params.size());
  for (const ModelMetadata::Param& param : model_metadata.params) {
    const auto& it = sharded_params.find(param.name);
    shards.push_back(it == sharded_params.end() ? Optional<Tensor>() : it->second);
  }
  return shards;
}

Array<Optional<Tensor>> LoadMultiGPUPresharded(const std::string& model_path, Module vm_module,
                                               const std::string& model_config_str) {
  DiscoWorker* worker = DiscoWorker::ThreadLocal();
  Device device = worker->default_device;
  int worker_id = worker->worker_id;
  int group_size = worker->num_workers / worker->num_groups;
  int num_shards = group_size;
  int group_id = worker_id / group_size;
  int local_worker_id = worker_id % group_size;
  LOG(INFO) << "[Worker #" << worker_id << "] Loading model to device: " << device;
  // Step 0. Initialize metadata and paths
  TensorCacheMetadata tensor_cache_metadata = TensorCacheMetadata::Load(model_path);
  tvm::ffi::json::Value model_config = tvm::ffi::json::Parse(model_config_str);
  ModelMetadata model_metadata =
      ModelMetadata::FromModule(vm_module, model_config.cast<tvm::ffi::json::Object>());

  std::unordered_map<std::string, ParamInfo> param_info_map;
  for (const TensorCacheMetadata::FileRecord& file_record : tensor_cache_metadata.records) {
    for (const TensorCacheMetadata::FileRecord::ParamRecord& param_record : file_record.records) {
      const std::string& param_name = param_record.name;
      param_info_map[param_name] = ParamInfo{&file_record, &param_record};
    }
  }

  Array<Optional<Tensor>> params;
  const TensorCacheMetadata::FileRecord* current_file_;
  std::string current_file_stream_;
  params.reserve(model_metadata.params.size());
  DurationType time_loading(0);
  for (const ModelMetadata::Param& param : model_metadata.params) {
    RangeTimer _(&time_loading);
    if (std::find(param.pipeline_stages.begin(), param.pipeline_stages.end(), group_id) ==
        param.pipeline_stages.end()) {
      // This worker group doesn't need to hold a copy of this parameter.
      params.push_back(Optional<Tensor>());
      continue;
    }
    bool needs_sharding = !param.preprocs.empty();
    std::string param_name =
        needs_sharding ? static_cast<const std::stringstream&>(
                             std::stringstream() << param.name << "_shard-" << local_worker_id)
                             .str()
                       : std::string(param.name);
    auto it = param_info_map.find(param_name);
    TVM_FFI_ICHECK(it != param_info_map.end())
        << "ValueError: Cannot find parameter: " << param_name;
    const ParamInfo& param_info = (*it).second;
    const TensorCacheMetadata::FileRecord::ParamRecord* param_record = param_info.param;
    const TensorCacheMetadata::FileRecord* file_record = param_info.file;

    if (file_record != current_file_) {
      current_file_ = file_record;
      file_record->Load(device, model_path, &current_file_stream_);
    }

    params.push_back(param_record->Load(device, &current_file_stream_));
  }
  SyncWorker();
  if (worker_id == 0) {
    LOG(INFO) << "Loading done. Time used: " << FormatDuration(time_loading) << ".";
  }
  return params;
}

namespace {

using NativeShard = TensorCacheMetadata::FileRecord;

std::string NativeMapKey(const NativeShard::ParamRecord& rec, const std::string& buffer,
                         bool share_maps) {
  if (!share_maps || rec.format != "raw" || rec.dtype != DataType::Int(32) || rec.nbytes <= 0 ||
      rec.byte_offset < 0 || static_cast<uint64_t>(rec.byte_offset) > buffer.size() ||
      static_cast<uint64_t>(rec.nbytes) > buffer.size() - rec.byte_offset) {
    return {};
  }
  auto ends = [&](const std::string& s) {
    return rec.name.size() >= s.size() &&
           rec.name.compare(rec.name.size() - s.size(), s.size(), s) == 0;
  };
  const bool rows = ends(".rows") && rec.shape.size() == 2 && rec.shape[1] == 2;
  const bool cols = ends(".columns") && rec.shape.size() == 1;
  if (!(rows || cols) || rec.shape[0] <= 0 || rec.nbytes % (rows ? 8 : 4) != 0 ||
      rec.shape[0] != rec.nbytes / (rows ? 8 : 4)) {
    return {};
  }
  // The kind and byte count uniquely specify the checked shape.
  std::string key(1, rows ? 'r' : 'c');
  key.append(buffer.data() + rec.byte_offset, rec.nbytes);
  return key;
}

bool NativeArenaCompatible(const NativeShard& file) {
  if (file.format != "raw-shard" || file.nbytes <= 0 ||
      static_cast<uint64_t>(file.nbytes) > std::numeric_limits<size_t>::max()) {
    return false;
  }
  for (const auto& rec : file.records) {
    if (rec.format != "raw" ||
        !(rec.dtype == DataType::UInt(8) || rec.dtype == DataType::Int(32) ||
          rec.dtype == DataType::Float(16) || rec.dtype == DataType::Float(32))) {
      return false;
    }
    TVM_FFI_ICHECK(rec.byte_offset >= 0 && rec.nbytes >= 0 && rec.byte_offset <= file.nbytes &&
                    rec.nbytes <= file.nbytes - rec.byte_offset)
        << "Out-of-bounds native cache record: " << rec.name;
    if (rec.nbytes == 0) return false;
    int64_t bytes = rec.dtype.bits() / 8;
    for (int64_t extent : rec.shape) {
      TVM_FFI_ICHECK(extent > 0 && bytes <= rec.nbytes / extent) << rec.name;
      bytes *= extent;
    }
    TVM_FFI_ICHECK_EQ(bytes, rec.nbytes) << "Native cache byte count mismatch: " << rec.name;
  }
  return true;
}

void ReadNativeArenaShard(const NativeShard& file, const std::string& dir, std::string* buffer) {
  const std::string path = dir + "/" + file.data_path;
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  TVM_FFI_ICHECK(input && input.tellg() == static_cast<std::streamoff>(file.nbytes) &&
                  file.nbytes <= std::numeric_limits<std::streamsize>::max())
      << "Native cache shard is missing or has an unexpected size: " << path;
  buffer->resize(static_cast<size_t>(file.nbytes));
  input.seekg(0);
  TVM_FFI_ICHECK(input.read(buffer->data(), static_cast<std::streamsize>(file.nbytes)))
      << "Short read of native cache shard: " << path;
}

constexpr size_t kNativeArenaAlignment = 256;
constexpr size_t kNativeArenaSlabBytes = size_t{256} << 20;

// TVM's ordinary Tensor::CreateView leaves the base pointer unchanged and
// sets byte_offset. Use the same allocator/lifetime mechanism, but pass a
// pointer already rebased to this tensor for generated kernels and FFI code.
class NativeArenaSlice {
 public:
  explicit NativeArenaSlice(Tensor owner) : owner_(std::move(owner)) {}

  void AllocData(DLTensor* tensor, size_t offset) {
    auto base = reinterpret_cast<uintptr_t>(owner_->data);
    TVM_FFI_ICHECK(owner_->byte_offset == 0 && base % kNativeArenaAlignment == 0);
    tensor->data = reinterpret_cast<void*>(base + offset);
    tensor->byte_offset = 0;
  }

  void FreeData(DLTensor*) {}  // The allocator retains the slab until this tensor is destroyed.

 private:
  Tensor owner_;
};

struct NativeArenaUsage {
  size_t files = 0, slabs = 0, tensors = 0, payload_bytes = 0, slab_bytes = 0;
};

#ifdef MLC_QWEN4_VOLTA_QSA
// Only the input embedding is a sparse gather. Its bytes are immutable, and
// the native embedding kernel reads ordinary device addresses on the worker.
struct MappedInputEmbedding {
  void* mapping = nullptr;
  void AllocData(DLTensor* tensor, size_t bytes) {
    auto status = cudaHostAlloc(&mapping, bytes, cudaHostAllocMapped);
    TVM_FFI_ICHECK_EQ(status, cudaSuccess) << cudaGetErrorString(status);
    status = cudaHostGetDevicePointer(&tensor->data, mapping, 0);
    if (status != cudaSuccess) {
      cudaFreeHost(mapping);
      mapping = nullptr;
      TVM_FFI_THROW(InternalError) << cudaGetErrorString(status);
    }
    tensor->byte_offset = 0;
  }
  void FreeData(DLTensor*) {
    if (mapping) cudaFreeHost(mapping);
  }
};
#endif

Array<Tensor> LoadNativeArenaFile(const NativeShard& file, const std::string& buffer, Device device,
                                  bool share_maps, const std::unordered_map<std::string, Tensor>& maps,
                                  NativeArenaUsage* usage) {
  constexpr size_t kUnique = std::numeric_limits<size_t>::max();
  struct Placement {
    Tensor shared;
    size_t duplicate = kUnique;
    size_t slab = 0, offset = 0;
  };
  std::vector<Placement> placements(file.records.size());
  std::vector<size_t> slab_sizes;
  std::unordered_map<std::string, size_t> pending;
#ifdef MLC_QWEN4_VOLTA_QSA
  const char* option = std::getenv("MLC_NATIVE_MAP_EMBED");
  const bool map_embed = option && std::strcmp(option, "1") == 0;
#endif
  usage->files++;
  // Resolve aliases before sizing slabs so repeated maps occupy no device space.
  for (size_t i = 0; i < file.records.size(); ++i) {
    const auto& rec = file.records[i];
    auto& p = placements[i];
#ifdef MLC_QWEN4_VOLTA_QSA
    if (map_embed && rec.name == "model.embed_tokens.packed") {
      TVM_FFI_ICHECK(rec.dtype == DataType::UInt(8) && rec.shape.size() == 1 &&
                     rec.nbytes == rec.shape[0] && gguf_native::EmbedLayout::possible(rec.nbytes));
      p.shared = Tensor::FromNDAlloc(MappedInputEmbedding(), rec.shape, rec.dtype, device,
                                     static_cast<size_t>(rec.nbytes));
      cudaPointerAttributes attrs{};
      TVM_FFI_ICHECK_EQ(cudaPointerGetAttributes(&attrs, p.shared->data), cudaSuccess);
      TVM_FFI_ICHECK(attrs.hostPointer && attrs.type == cudaMemoryTypeHost);
      std::memcpy(attrs.hostPointer, buffer.data() + rec.byte_offset, rec.nbytes);
      LOG(INFO) << "Mapped input embedding bytes=" << rec.nbytes;
      continue;
    }
#endif
    auto key = NativeMapKey(rec, buffer, share_maps);
    if (!key.empty()) {
      auto saved = maps.find(key);
      if (saved != maps.end()) {
        p.shared = saved->second;
        continue;
      }
      auto prior = pending.emplace(std::move(key), i);
      if (!prior.second) {
        p.duplicate = prior.first->second;
        continue;
      }
    }
    const size_t bytes = static_cast<size_t>(rec.nbytes);
    size_t offset = 0;
    if (!slab_sizes.empty() && slab_sizes.back() <= kNativeArenaSlabBytes) {
      offset = (slab_sizes.back() + kNativeArenaAlignment - 1) & ~(kNativeArenaAlignment - 1);
    }
    if (slab_sizes.empty() || slab_sizes.back() > kNativeArenaSlabBytes ||
        bytes > kNativeArenaSlabBytes - offset) {
      slab_sizes.push_back(0);
      offset = 0;
    }
    p.slab = slab_sizes.size() - 1;
    p.offset = offset;
    slab_sizes.back() = offset + bytes;
    usage->tensors++;
    usage->payload_bytes += bytes;
  }

  std::vector<Tensor> slabs(slab_sizes.size());
  usage->slabs += slab_sizes.size();
  Array<Tensor> values;
  values.reserve(file.records.size());
  for (size_t i = 0; i < file.records.size(); ++i) {
    const auto& rec = file.records[i];
    const auto& p = placements[i];
    if (p.shared.defined()) {
      values.push_back(p.shared);
    } else if (p.duplicate != kUnique) {
      values.push_back(values[p.duplicate]);
    } else {
      auto& slab = slabs[p.slab];
      if (!slab.defined()) {
        const auto bytes = slab_sizes[p.slab];
        slab = Tensor::Empty({static_cast<int64_t>(bytes)}, DataType::UInt(8), device);
        usage->slab_bytes += bytes;
      }
      Tensor value = Tensor::FromNDAlloc(NativeArenaSlice(slab), rec.shape, rec.dtype, device, p.offset);
      value.CopyFromBytes(buffer.data() + rec.byte_offset, rec.nbytes);
      values.push_back(value);
    }
  }
  return values;
}

}  // namespace

Array<Optional<Tensor>> LoadNativeGGUFRank(const std::string& model_path, Module vm_module,
                                          const std::string& model_config_str,
                                          const std::string& layout_sha256) {
  gguf_native::all_columns_identity = false;
  const char* option = std::getenv("MLC_NATIVE_IDENTITY_COLUMNS");
  bool identity = option != nullptr && std::strcmp(option, "1") == 0;
  size_t checked_columns = 0;
  DiscoWorker* worker = DiscoWorker::ThreadLocal();
  TVM_FFI_ICHECK(worker->num_workers == 2 && worker->num_groups == 1);
  Device device = worker->default_device;
  TVM_FFI_ICHECK_EQ(device.device_type, kDLCUDA);
  DeviceAPI::Get(device)->SetDevice(device);
  auto cfg = tvm::ffi::json::Parse(model_config_str).cast<tvm::ffi::json::Object>();
  auto meta = ModelMetadata::FromModule(vm_module, cfg);
  TVM_FFI_ICHECK(meta.quantization == "gguf_q4_k_m" && meta.tensor_parallel_shards == 2 &&
                  meta.pipeline_parallel_stages == 1 && layout_sha256.size() == 64 &&
                  meta.native_gguf_layout_sha256 == layout_sha256)
      << "Compiled module is not paired with this native GGUF layout.";

  std::string dir = model_path + "/shard-" + std::to_string(worker->worker_id);
  TensorCacheMetadata cache = TensorCacheMetadata::Load(dir);
  std::unordered_map<std::string, const ModelMetadata::Param*> expected;
  for (const auto& p : meta.params) {
    TVM_FFI_ICHECK(p.preprocs.empty()) << p.name << ": rank cache must have no TP preprocessing";
    TVM_FFI_ICHECK(expected.emplace(p.name, &p).second) << p.name;
  }

  std::unordered_map<std::string, Tensor> loaded;
  // Only immutable GGUF descriptor arrays are eligible. Keep this pool local
  // to one rank load, not process-global. Binary string equality checks every
  // byte (including embedded zeros), even in the event of a hash collision.
  const char* share = std::getenv("MLC_NATIVE_SHARE_MAPS");
  const bool share_maps = share && std::strcmp(share, "1") == 0;
  std::unordered_map<std::string, Tensor> maps;
  size_t saved = 0, aliases = 0;
  std::string buffer;
  const char* arena_option = std::getenv("MLC_NATIVE_PARAM_ARENA");
  const bool use_arena = arena_option && std::strcmp(arena_option, "1") == 0;
  NativeArenaUsage arena_usage;
  using Embed = gguf_native::EmbedLayout;
  const auto map_option = std::getenv("MLC_NATIVE_MAP_EMBED");
  const bool map_input = map_option && std::strcmp(map_option, "1") == 0;
  // The packed payload may be larger than a 256 MiB file. Its row index and
  // vocab_start can arrive in separate files. Validate them before returning.
  int64_t embed_bytes = 0;
  std::string embed_rows;
#if defined(__linux__) && !defined(__ANDROID__)
  const bool pages = ple_cache::Enabled();
  ple_cache::Stats totals;
  size_t fallback_files = 0;
  const auto load_start = std::chrono::steady_clock::now();
  if (pages && worker->worker_id == 0) {
    const auto stats = Function::GetGlobalRequired("mlc.disk_table.stats");
    LOG(INFO) << "PLE before shards: "
              << stats(tvm::ffi::String("qwen4_ngram_table_0")).cast<tvm::ffi::String>();
  }
#endif
  for (const auto& file : cache.records) {
    Array<Tensor> values;
    const bool arena_file = use_arena && NativeArenaCompatible(file);
    if (map_input && !arena_file) {
      for (const auto& rec : file.records) {
        TVM_FFI_ICHECK(rec.name.find("model.embed_tokens.") != 0)
            << "mapped input embedding requires raw native arena records";
      }
    }
    bool host_loaded = false;
#if defined(__linux__) && !defined(__ANDROID__)
    ple_cache::Stats io;
    if (pages && file.format == "raw-shard" && file.nbytes > 0 &&
        ple_cache::LoadShard(dir + "/" + file.data_path, file.nbytes, &buffer, &io)) {
      // The host byte source is independent of the device allocation strategy.
      totals.cached += io.cached;
      totals.direct += io.direct;
      totals.buffered += io.buffered;
      totals.runs += io.runs;
      host_loaded = true;
    } else if (pages) {
      ++fallback_files;
    }
#endif
    if (arena_file) {
      if (!host_loaded) ReadNativeArenaShard(file, dir, &buffer);
      values = LoadNativeArenaFile(file, buffer, device, share_maps, maps, &arena_usage);
    } else if (host_loaded) {
      // Keep TVM's per-parameter loader for non-arena shards, including dtype conversions.
      values.reserve(file.records.size());
      for (const auto& rec : file.records) {
        TVM_FFI_ICHECK(rec.byte_offset >= 0 && rec.nbytes >= 0 && rec.byte_offset <= file.nbytes &&
                        rec.nbytes <= file.nbytes - rec.byte_offset);
        values.push_back(rec.Load(device, &buffer));
      }
    } else {
      values = file.Load(device, dir, &buffer);
    }
    // The next file load may overwrite the pinned or pageable host source.
    DeviceAPI::Get(device)->StreamSync(device, nullptr);
    TVM_FFI_ICHECK_EQ(values.size(), file.records.size());
    for (size_t i = 0; i < values.size(); ++i) {
      const auto& rec = file.records[i];
      auto it = expected.find(rec.name);
      TVM_FFI_ICHECK(it != expected.end()) << "Unexpected rank-local parameter " << rec.name;
      const auto& want = *it->second;
      TVM_FFI_ICHECK(rec.dtype == want.dtype && rec.shape.size() == want.shape.size() &&
                      std::equal(rec.shape.begin(), rec.shape.end(), want.shape.begin()))
          << "Native cache shape or dtype mismatch: " << rec.name;
      const std::string suffix = ".columns";
      if (map_input && rec.name.find("model.embed_tokens.") == 0) {
        TVM_FFI_ICHECK(arena_file && buffer.size() >= static_cast<size_t>(rec.byte_offset+rec.nbytes));
        const char* data = buffer.data() + rec.byte_offset;
        if (rec.name == "model.embed_tokens.packed") {
          embed_bytes = rec.nbytes;
        } else if (rec.name == "model.embed_tokens.rows") {
          TVM_FFI_ICHECK(rec.dtype == DataType::Int(32) && rec.nbytes == Embed::rows*8);
          embed_rows.assign(data, rec.nbytes);
        } else if (rec.name == "model.embed_tokens.columns") {
          TVM_FFI_ICHECK(rec.dtype == DataType::Int(32) && rec.nbytes == Embed::columns*4);
          for (int j=0; j<Embed::columns; ++j) TVM_FFI_ICHECK_EQ(Embed::word(data,j), j);
        } else if (rec.name == "model.embed_tokens.vocab_start") {
          TVM_FFI_ICHECK(rec.nbytes == 4 && Embed::word(data,0) == worker->worker_id * Embed::rows);
        }
      }
      if (identity && rec.name.size() >= suffix.size() &&
          rec.name.compare(rec.name.size() - suffix.size(), suffix.size(), suffix) == 0) {
        TVM_FFI_ICHECK(rec.format == "raw" && rec.dtype == DataType::Int(32) &&
                       rec.shape.size() == 1 && rec.nbytes == rec.shape[0] * 4 &&
                       rec.byte_offset >= 0 && rec.nbytes >= 0 &&
                       static_cast<uint64_t>(rec.byte_offset) <= buffer.size() &&
                       static_cast<uint64_t>(rec.nbytes) <= buffer.size() - rec.byte_offset);
        for (int64_t j = 0; j < rec.shape[0]; ++j) {
          int32_t col;
          std::memcpy(&col, buffer.data() + rec.byte_offset + 4 * j, sizeof(col));
          if (col != j) {
            identity = false;
            break;
          }
        }
        ++checked_columns;
      }
      Tensor value = values[i];
      auto key = NativeMapKey(rec, buffer, share_maps);
      if (!key.empty()) {
        auto inserted = maps.emplace(std::move(key), value);
        if (!inserted.second) {
          value = inserted.first->second;
          saved += rec.nbytes;
          ++aliases;
        }
      }
      TVM_FFI_ICHECK(loaded.emplace(rec.name, value).second) << rec.name;
    }
  }
  if (map_input) {
    TVM_FFI_ICHECK(Embed::valid(embed_rows.data(), embed_rows.size(), embed_bytes) &&
                   loaded.count("model.embed_tokens.columns") && loaded.count("model.embed_tokens.vocab_start"))
        << "invalid Q5_K/Q8_0 vocabulary layout or row offsets";
  }
  if (share_maps) {
    LOG(INFO) << "[Worker #" << worker->worker_id << "] shared GGUF maps: unique=" << maps.size()
              << " aliases=" << aliases << " saved_bytes=" << saved;
  }
  if (use_arena) {
    LOG(INFO) << "[Worker #" << worker->worker_id << "] Native parameter arena: files="
              << arena_usage.files << "/" << cache.records.size() << " slabs=" << arena_usage.slabs
              << " unique_tensors=" << arena_usage.tensors
              << " payload_bytes=" << arena_usage.payload_bytes << " slab_bytes=" << arena_usage.slab_bytes;
  }
  Array<Optional<Tensor>> params;
  params.reserve(meta.params.size());
  for (const auto& p : meta.params) {
    auto it = loaded.find(p.name);
    TVM_FFI_ICHECK(it != loaded.end()) << "Missing rank-local parameter " << p.name;
    params.push_back(it->second);
  }
  LOG(INFO) << "[Worker #" << worker->worker_id << "] Native Q4_K_M rank cache loaded: "
             << params.size() << " parameters, no requantization";
#if defined(__linux__) && !defined(__ANDROID__)
  if (pages) {
    // The last upload has synchronized. Release the staging space before
    // warming the table; the two ranks can otherwise hold 500+ MiB here.
    std::string().swap(buffer);
    LOG(INFO) << "[Worker #" << worker->worker_id << "] shard_io cached=" << totals.cached
              << " direct=" << totals.direct << " buffered=" << totals.buffered
              << " runs=" << totals.runs << " fallback_files=" << fallback_files << " seconds="
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - load_start).count();
  }
#endif
  // Both workers read the same GGUF PLE file. Fault its pages in sequentially
  // once, after loading the much larger weight shards. This is deliberately
  // part of model load (before readiness); no prompt or generated IDs are used.
  const char* warm = std::getenv("MLC_NATIVE_PLE_READAHEAD");
  if (worker->worker_id == 0 && warm && std::strcmp(warm, "1") == 0) {
    const auto stats = Function::GetGlobalRequired("mlc.disk_table.stats");
    const auto preload = Function::GetGlobalRequired("mlc.disk_table.warm_page_cache");
    const tvm::ffi::String key("qwen4_ngram_table_0");
    LOG(INFO) << "PLE before preload: " << stats(key).cast<tvm::ffi::String>();
    const auto start = std::chrono::steady_clock::now();
    preload(key);
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    LOG(INFO) << "PLE preload_seconds=" << elapsed.count() << " after: "
              << stats(key).cast<tvm::ffi::String>();
  }
  gguf_native::all_columns_identity = identity && checked_columns != 0;
  if (option != nullptr) {
    LOG(INFO) << "[Worker #" << worker->worker_id << "] native identity-column fast path: "
              << gguf_native::all_columns_identity << " (inspected " << checked_columns << " maps)";
  }
  return params;
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("mlc.multi_gpu.LoadMultiGPU", LoadMultiGPU)
      .def("mlc.multi_gpu.LoadMultiGPUPresharded", LoadMultiGPUPresharded)
      .def("mlc.multi_gpu.LoadNativeGGUFRank", LoadNativeGGUFRank);
}

}  // namespace multi_gpu
}  // namespace llm
}  // namespace mlc

#endif  // MLC_SINGLE_GPU_ONLY
