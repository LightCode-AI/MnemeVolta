#!/usr/bin/env bash
# 供 Bash source；不改变当前目录、shell 选项或可见 GPU。
QV_ROOT=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P) || return 1
export QV_ROOT
export QV_WORK="$QV_ROOT/work" QV_PYTHON="$QV_ROOT/.venv/bin/python"
export QV_MLC="$QV_WORK/mlc-llm" QV_MODEL="$QV_WORK/model"
export QV_TVM="$QV_MLC/3rdparty/tvm" QV_GRAPH="$QV_WORK/graph/qwen4-v100-native.so"
export TVM_LIBRARY_PATH="$QV_WORK/tvm-build" MLC_LIBRARY_PATH="$QV_WORK/mlc-build"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export PATH="$QV_ROOT/.venv/bin:$CUDA_HOME/bin:$PATH"
export PYTHONPATH="$QV_MLC/python:$QV_MLC/scripts:$QV_TVM/python${PYTHONPATH:+:$PYTHONPATH}"
# 必须优先加载独立 TVM 编译器，而不是 MLC 子构建中的占位库。
export LD_LIBRARY_PATH="$TVM_LIBRARY_PATH:$TVM_LIBRARY_PATH/lib:$MLC_LIBRARY_PATH:${NCCL_HOME:+$NCCL_HOME/lib:$NCCL_HOME/lib64:}$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-1}" NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
