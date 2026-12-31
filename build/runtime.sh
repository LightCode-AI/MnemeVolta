#!/usr/bin/env bash
set -euo pipefail
if [[ ${MV_MODEL-} == gemma4 ]]; then
    exec /bin/bash "${BASH_SOURCE[0]%/*}/gemma4.sh" build "$@"
fi
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
cd "$QV_ROOT"
fail() { printf '%s\n' "$*" >&2; exit 2; }
[[ $# == 0 && $(uname -s) == Linux ]] || fail '用法：在 Linux 上运行 bash build/runtime.sh'
[[ -x $QV_PYTHON ]] || fail '请按 docs/BUILD.md 创建 .venv 并安装依赖'
for dir in "$QV_WORK" "$TVM_LIBRARY_PATH" "$MLC_LIBRARY_PATH"; do
    [[ ! -L $dir ]] || fail "拒绝写入符号链接：$dir"
done
[[ ! -e $QV_WORK/graph ]] || fail '已有编译图，请在独立工作区重建以免改变正在使用的运行库'
jobs=${JOBS:-4}
[[ $jobs =~ ^[1-9][0-9]*$ ]] || fail 'JOBS 必须是正整数'
llvm=${LLVM_CONFIG:-llvm-config}
for cmd in cmake ninja cargo rustc cc c++ "$llvm" "$CUDA_HOME/bin/nvcc"; do
    command -v "$cmd" >/dev/null || fail "缺少工具：$cmd"
done
for file in "$QV_MLC"/{CMakeLists.txt,3rdparty/tokenizers-cpp/CMakeLists.txt,cpp/gguf_native/gguf_bindings.cc} \
            "$QV_TVM"/{CMakeLists.txt,3rdparty/tvm-ffi/CMakeLists.txt} "$CUDA_HOME/include/cublas_v2.h"; do
    [[ -s $file ]] || fail "缺少源码或 CUDA 开发文件：$file"
done
"$CUDA_HOME/bin/nvcc" --list-gpu-code | grep -w sm_70 || fail 'nvcc 不支持 SM70，请使用 CUDA 12.x'
"$llvm" --version
"$QV_PYTHON" -c 'import importlib.metadata as m, sys; sys.exit(0 if m.version("apache-tvm-ffi") == "0.1.10" else "需要 apache-tvm-ffi==0.1.10")'
common=(-G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
        "-DCMAKE_CUDA_COMPILER=$CUDA_HOME/bin/nvcc" "-DCUDAToolkit_ROOT=$CUDA_HOME"
        "-DUSE_CUDA=$CUDA_HOME" -DUSE_CUBLAS=ON -DUSE_THRUST=ON -DUSE_NCCL=ON
        -DUSE_CUTLASS=OFF -DUSE_FLASHINFER=OFF -DUSE_GTEST=OFF -DUSE_CUDNN=OFF)
if [[ -n ${NCCL_HOME:-} ]]; then
    [[ -s $NCCL_HOME/include/nccl.h ]] || fail 'NCCL_HOME 下缺少 include/nccl.h'
    nccl_lib=$NCCL_HOME/lib/libnccl.so
    [[ -s $nccl_lib ]] || nccl_lib=$NCCL_HOME/lib64/libnccl.so
    [[ -s $nccl_lib ]] || fail '缺少开发版 libnccl.so'
    common+=("-DCMAKE_PREFIX_PATH=$NCCL_HOME" "-DNCCL_ROOT=$NCCL_HOME"
            "-DNCCL_INCLUDE_DIR=$NCCL_HOME/include" "-DNCCL_LIBRARY=$nccl_lib")
    export CPLUS_INCLUDE_PATH="$NCCL_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
cmake -S "$QV_TVM" -B "$TVM_LIBRARY_PATH" "${common[@]}" \
    "-DUSE_LLVM=$(command -v "$llvm") --link-shared" -DBUILD_DUMMY_LIBTVM=OFF
cmake --build "$TVM_LIBRARY_PATH" --parallel "$jobs" --target tvm tvm_runtime
export CPLUS_INCLUDE_PATH="$QV_MLC/3rdparty/tokenizers-cpp/sentencepiece${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
if [[ -n ${QV_ABSL_DIR:-} ]]; then
    [[ -s $QV_ABSL_DIR/abslConfig.cmake ]] || fail 'QV_ABSL_DIR must contain abslConfig.cmake'
    common+=(-DSPM_ABSL_PROVIDER=package "-Dabsl_DIR=$QV_ABSL_DIR")
fi
cmake -S "$QV_MLC" -B "$MLC_LIBRARY_PATH" "${common[@]}" \
    "-DTVM_SOURCE_DIR=$QV_TVM" -DMLC_QWEN4_VOLTA_QSA=ON
cmake --build "$MLC_LIBRARY_PATH" --parallel "$jobs" --target mlc_llm_module mlc_llm
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_70 -Xcompiler=-fPIC --shared \
    "$QV_MLC/cpp/vision/vision.cu" -lcublas -o "$MLC_LIBRARY_PATH/libmneme_vision.so"
"$QV_PYTHON" - <<'PY'
from pathlib import Path
import os
import tvm
import mlc_llm.base
from mlc_llm.quantization import QUANTIZATION

if Path(mlc_llm.base._LIB_PATH).resolve() != Path(os.environ['MLC_LIBRARY_PATH']) / 'libmlc_llm_module.so':
    raise SystemExit('加载了其他 MLC 或仅运行时版 TVM')
if 'gguf_q4_k_m' not in QUANTIZATION:
    raise SystemExit('未注册原生 GGUF，请检查 overlay')
for name in ('tvm.codegen.llvm.GetDefaultTargetTriple', 'mlc.qwen4.tp2_exchange.open',
             'mlc.gguf_native.capture.gdn_step', 'mlc.gguf_native.capture.gdn_front',
             'mlc.gguf_native.capture.tp2_sum', 'mlc.gguf_native.planes.open',
             'mlc.qwen4_long_cache.forward_pair', 'mlc.qwen4_long_cache.decode_pair_tokens',
             'mlc.qwen4_long_cache.forward_batch_subset', 'mlc.qwen4_long_cache.forward_batch_local8',
             'mlc.qwen4_long_cache.qsa_tp2_calls', 'mlc.gguf_native.planes.open_compact8',
             'mlc.qwen4.tp2_exchange.wide_lane_epochs',
             'mlc.next.planes.head', 'vm.builtin.mlc_qwen4_gdn_chunk_into', 'vm.builtin.mlc_qwen4_tp2_bulk',
             'mlc.qwen4.tp2_exchange.status',
             'mlc.qwen4.tp2_exchange.prepare_embed', 'mlc.qwen4.tp2_exchange.scalar_embed',
             'mlc.gguf_native.capture.shared_gate', 'mlc.gguf_native.capture.shared_down',
             'mlc.gguf_native.capture.router_weights', 'mlc.gguf_native.capture.tp2_write',
             'mlc.gguf_native.capture.gdn_tail', 'mlc.gguf_native.capture.moe_tail',
             'mlc.gguf_native.planes.prepare', 'mlc.gguf_native.planes.close',
             'mlc.qwen4_long_cache.host_prefix', 'mlc.qwen4_long_cache.begin',
             'mlc.gguf_native.capture.parallel_gate', 'mlc.gguf_native.capture.parallel_down',
             'vm.builtin.mlc_gguf_native_gate_prefill', 'mlc.qwen4_long_cache.decode_token',
             'mlc.qwen4_long_cache.image', 'mlc.qwen4_long_cache.written'):
    tvm.get_global_func(name)
print('TVM', tvm.__version__, 'MLC', mlc_llm.base._LIB_PATH)
PY
